"""Video sampler for MOSS-Image: Euler flow matching + CFG + optional SLG.

Mirrors the image sampler semantics — ``shifted_grid`` sigmas snapped to the
discrete training grid down to ``0.0``, 50 steps, CFG 3.0 — denoising ALL
latent frames of a clip jointly through :func:`training.video_model.video_forward`,
then decoding with the Wan 2.1 causal 3D VAE (64-ch), the per-frame
FLUX.2 VAE (128-ch), or the causal 3D-inflated FLUX.2 CV-VAE (``flux2_3d``,
temporally compressed packed 128-ch). The text encoder runs first and is freed before the DiT
loads to minimize peak VRAM.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from training.video_model import (
    inspect_checkpoint_latent_channels,
    load_video_checkpoint,
    resolve_flux_vae_weights,
    resolve_text_encoder_weights,
    video_forward,
)
from training.video_vae_wrapper import (
    decode_clip,
    denormalize_latents,
    encode_clip,
    ensure_wan_vae,
    latent_statistics,
    load_wan_vae,
    normalize_latents,
    pack_video_latents,
)

logger = logging.getLogger(__name__)


@torch.no_grad()
def encode_prompt(prompt: str, bundle: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode the prompt and the shared empty prompt; frees the encoder after."""

    from training.text import bundle_paths, iter_encode_prompts

    tokenizer_path, text_path, _ = bundle_paths(bundle)
    contexts = list(iter_encode_prompts([prompt, ""], tokenizer_path, text_path, device,
                                        text_encoder_weights=resolve_text_encoder_weights(bundle)))
    # iter_encode_prompts hands back CPU tensors; move them onto the sampler device.
    return contexts[0].to(device=device, dtype=torch.bfloat16), contexts[1].to(device=device, dtype=torch.bfloat16)


@torch.no_grad()
def first_frame_ref(
    image_path: Path,
    vae: torch.nn.Module,
    width: int,
    height: int,
    *,
    vae_kind: str = "wan",
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode an init image into a clean packed first latent frame for I2V."""

    from training.images import encode_pixels, load_rgb

    pixels = load_rgb(image_path, width, height).to(next(vae.parameters()).device)
    if vae_kind == "flux2":
        return encode_pixels(vae, pixels.unsqueeze(0))[0]
    if vae_kind == "flux2_3d":
        from training.cv_vae import encode_packed_video

        return encode_packed_video(vae, pixels.unsqueeze(0))[0]
    if mean is None or std is None:
        raise ValueError("Wan VAE encoding requires latent statistics (mean, std).")
    frames = pixels.unsqueeze(0).permute(0, 2, 3, 1)  # [1, H, W, 3] in [-1, 1]
    latents = normalize_latents(encode_clip(vae, frames), mean, std)
    return pack_video_latents(latents)[0]


def build_video_sigmas(
    steps: int,
    shift: float = 5.0,
    *,
    total: int = 1000,
    training_shift: float = 1.0,
) -> torch.Tensor:
    """Build snapped descending sigmas on the training grid plus terminal ``0.0``."""

    from training.schedule import shifted_grid, snap_sigmas

    snapped = snap_sigmas(
        shifted_grid(steps, shift, total),
        training_shift=training_shift,
        total=total,
    )
    return torch.cat((snapped, torch.zeros(1, dtype=snapped.dtype)))


def build_df_sigma_schedule(
    steps: int,
    frames: int,
    shift: float = 5.0,
    df_lag: float = 0.0,
) -> torch.Tensor:
    """Build ``[steps + 1, frames]`` sigmas with an optional causal lag.

    With ``df_lag == 0`` every frame follows the snapped video schedule. With a
    positive lag, frame ``k`` starts its continuous denoising curve later in
    the trajectory while all frames reach sigma zero at the final row.
    """

    if steps < 1 or frames < 1 or shift <= 0:
        raise ValueError("steps, frames, and shift must be positive.")
    if not 0.0 <= df_lag < 1.0:
        raise ValueError(f"df_lag must be in [0, 1), got {df_lag}.")
    if df_lag == 0.0 or frames == 1:
        base = build_video_sigmas(steps, shift)
        return base.view(-1, 1).expand(base.shape[0], frames).clone()
    times = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32).view(-1, 1)
    frame_index = torch.arange(frames, dtype=torch.float32).view(1, -1)
    lag = df_lag * frame_index / (frames - 1)
    progress = ((times - lag) / (1.0 - lag)).clamp(0.0, 1.0)
    remaining = 1.0 - progress
    sigmas = shift * remaining / (1.0 + (shift - 1.0) * remaining)
    sigmas = torch.where(progress <= 0.0, torch.ones_like(sigmas), sigmas)
    sigmas = torch.where(progress >= 1.0, torch.zeros_like(sigmas), sigmas)
    return sigmas


def _low_pass_fft3d(values: torch.Tensor, freq_ratio: float) -> torch.Tensor:
    """Gaussian low-pass filter over time and spatial dimensions of ``[F, C, H, W]``."""

    if not 0.0 < freq_ratio <= 1.0:
        raise ValueError(f"freeinit_freq_ratio must be in (0, 1], got {freq_ratio}.")
    frames, _, height, width = values.shape
    radius = freq_ratio * 0.5
    ft = torch.fft.fftfreq(frames, dtype=torch.float32).to(values.device).view(-1, 1, 1, 1)
    fh = torch.fft.fftfreq(height, dtype=torch.float32).to(values.device).view(1, 1, -1, 1)
    fw = torch.fft.fftfreq(width, dtype=torch.float32).to(values.device).view(1, 1, 1, -1)
    transfer = torch.exp(-0.5 * ((ft / radius) ** 2 + (fh / radius) ** 2 + (fw / radius) ** 2))
    spectrum = torch.fft.fftn(values.float(), dim=(0, 2, 3))
    return torch.fft.ifftn(spectrum * transfer, dim=(0, 2, 3)).real


def _freeinit_resample(clean_estimate: torch.Tensor, fresh_noise: torch.Tensor, freq_ratio: float) -> torch.Tensor:
    """Mix the low-pass clean estimate with the high-pass part of fresh noise."""

    low = _low_pass_fft3d(clean_estimate, freq_ratio)
    noise_low = _low_pass_fft3d(fresh_noise, freq_ratio)
    return low + (fresh_noise.float() - noise_low)


@torch.no_grad()
def sample_video(model, prompt_context: torch.Tensor, empty_context: torch.Tensor,
                 *, frames: int, grid: int, steps: int = 50, cfg: float = 3.0,
                 shift: float = 5.0, skip_layers: tuple[int, ...] = (),
                 ref: torch.Tensor | None = None, seed: int = 0,
                 pyoco_alpha: float = 0.0, i2v_mode: str = "ref",
                 grid_h: int | None = None, grid_w: int | None = None,
                 df_lag: float = 0.0, freeinit_iters: int = 1,
                 freeinit_freq_ratio: float = 0.25,
                 latent_frames: int | None = None,
                 device: torch.device) -> torch.Tensor:
    """Euler-sample packed video latents ``[Lt, C, grid_h, grid_w]``."""

    from training.train_video import sample_pyoco_noise

    grid_h = grid if grid_h is None else grid_h
    grid_w = grid if grid_w is None else grid_w
    if grid_h < 1 or grid_w < 1:
        raise ValueError(f"grid dimensions must be positive, got {grid_h}x{grid_w}.")
    if not 0.0 <= df_lag < 1.0:
        raise ValueError(f"df_lag must be in [0, 1), got {df_lag}.")
    if freeinit_iters < 1:
        raise ValueError(f"freeinit_iters must be >= 1, got {freeinit_iters}.")
    if not 0.0 < freeinit_freq_ratio <= 1.0:
        raise ValueError(f"freeinit_freq_ratio must be in (0, 1], got {freeinit_freq_ratio}.")

    if latent_frames is None:
        latent_frames = frames if model.latent_channels == 128 else 1 + (frames - 1) // 4
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise_shape = (latent_frames, model.latent_channels, grid_h, grid_w)
    x = sample_pyoco_noise(
        noise_shape,
        pyoco_alpha,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=generator,
    ).to(device, torch.bfloat16)
    use_inplace = ref is not None and i2v_mode == "inplace"
    if use_inplace:
        x[0] = ref.to(device=device, dtype=x.dtype)
    sigmas = build_df_sigma_schedule(steps, latent_frames, shift, df_lag).to(device)
    use_df_schedule = df_lag > 0.0 and latent_frames > 1
    if use_df_schedule and use_inplace:
        sigmas[:, 0] = 0.0

    def euler_pass(initial: torch.Tensor) -> torch.Tensor:
        current = initial
        for index in range(sigmas.shape[0] - 1):
            if use_df_schedule:
                sigma_vec = sigmas[index]
                nxt_vec = sigmas[index + 1]
                timestep = 1000.0 * sigma_vec
            else:
                sigma = float(sigmas[index, 0])
                nxt = float(sigmas[index + 1, 0])
                timestep = torch.tensor([1000.0 * sigma], device=device)
            positive = video_forward(model, current, prompt_context, timestep, ref=ref, i2v_mode=i2v_mode)
            if cfg == 1.0 and not skip_layers:
                velocity = positive
            else:
                negative = video_forward(model, current, empty_context, timestep, ref=ref,
                                         skip_layers=list(skip_layers), i2v_mode=i2v_mode)
                velocity = negative + cfg * (positive - negative)
            if use_df_schedule:
                delta = (nxt_vec - sigma_vec).view(-1, 1, 1, 1).to(current.dtype)
                current = current + delta * velocity.to(current.dtype)
                if use_inplace:
                    current[0] = ref.to(device=device, dtype=current.dtype)
            elif use_inplace:
                current[1:] = current[1:] + (nxt - sigma) * velocity[1:].to(current.dtype)
            else:
                current = current + (nxt - sigma) * velocity.to(current.dtype)
        return current

    for iteration in range(freeinit_iters):
        x = euler_pass(x)
        if iteration + 1 < freeinit_iters:
            fresh_noise = sample_pyoco_noise(
                noise_shape,
                pyoco_alpha,
                device=torch.device("cpu"),
                dtype=torch.float32,
                generator=generator,
            ).to(device, x.dtype)
            x = _freeinit_resample(x, fresh_noise, freeinit_freq_ratio).to(x.dtype)
            if use_inplace:
                x[0] = ref.to(device=device, dtype=x.dtype)
    return x


@torch.no_grad()
def decode_to_frames(
    latents: torch.Tensor,
    vae: torch.nn.Module,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
    *,
    vae_kind: str = "wan",
) -> torch.Tensor:
    """Denoise-space packed latents ``[Lt, C, h, w]`` -> RGB frames ``[T, 3, H, W]`` in [0, 1]."""

    if vae_kind == "flux2":
        from training.images import decode_latents

        decoded = [decode_latents(vae, frame.unsqueeze(0))[0].float() for frame in latents]
        return torch.stack(decoded, 0).clamp(-1, 1) / 2 + 0.5
    if vae_kind == "flux2_3d":
        from training.cv_vae import decode_packed_video

        return decode_packed_video(vae, latents, chunked=True).float().clamp(-1, 1) / 2 + 0.5

    from training.latents import unpatchify_latents

    if mean is None or std is None:
        raise ValueError("Wan VAE decoding requires latent statistics (mean, std).")
    unpacked = [unpatchify_latents(frame.unsqueeze(0))[0] for frame in latents.float()]
    stacked = denormalize_latents(torch.stack(unpacked, 1), mean, std)
    frames = decode_clip(vae, stacked).float()  # [T, H, W, 3] in [-1, 1]
    return frames.permute(0, 3, 1, 2).clamp(-1, 1) / 2 + 0.5


def save_video(frames: torch.Tensor, out_path: Path, fps: int = 16) -> None:
    """Write frames ``[T, 3, H, W]`` in [0, 1] as GIF or MP4 by extension."""

    import imageio.v2 as imageio

    array = (frames.clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".gif":
        imageio.mimsave(out_path, array, duration=1000 / fps, loop=0)
    else:
        imageio.mimwrite(out_path, array, fps=fps, quality=8)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sample a video from the MOSS-Image DiT.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", required=True, type=Path, help=".gif or .mp4 destination.")
    parser.add_argument("--dit", required=True, type=Path, help="DiT checkpoint (bundle, dir, or safetensors).")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter; <stem>.io.safetensors is loaded beside it if present.")
    parser.add_argument("--bundle", required=True, type=Path, help="MOSS-Image bundle (tokenizer, text encoder, FLUX.2 VAE).")
    parser.add_argument("--vae", choices=["wan", "flux2", "flux2_3d"], default=None,
                        help="VAE backend (auto-detected from checkpoint channels if omitted).")
    parser.add_argument("--vae-dir", type=Path, default=None, help="Wan VAE directory or CausalFlux2VAE directory.")
    parser.add_argument("--models-dir", type=Path, default=None, help="Directory holding the Wan VAE snapshot.")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--width", type=int, default=None,
                        help="Output width in pixels (multiple of 16; defaults to --resolution).")
    parser.add_argument("--height", type=int, default=None,
                        help="Output height in pixels (multiple of 16; defaults to --resolution).")
    parser.add_argument("--frames", type=int, default=13)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=3.0)
    parser.add_argument("--shift", type=float, default=5.0, help="Inference sigma schedule shift.")
    parser.add_argument("--df-lag", type=float, default=0.0,
                        help="Causal per-frame denoising lag fraction in [0, 1).")
    parser.add_argument("--freeinit-iters", type=int, default=1,
                        help="Number of denoising passes with frequency-domain noise reinitialization.")
    parser.add_argument("--freeinit-freq-ratio", type=float, default=0.25,
                        help="Gaussian low-pass cutoff ratio in (0, 1] for frequency-domain reinitialization.")
    parser.add_argument("--pyoco-alpha", type=float, default=0.0,
                        help="Correlated initial noise alpha matching training --pyoco-alpha.")
    parser.add_argument("--skip", type=int, nargs="*", default=[],
                        help="SLG skip layers. Empty by default (plain CFG).")
    parser.add_argument("--init-image", type=Path, help="Optional first frame for I2V.")
    parser.add_argument("--i2v-mode", choices=["ref", "inplace"], default="ref",
                        help="I2V conditioning mode matching training.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    width = args.resolution if args.width is None else args.width
    height = args.resolution if args.height is None else args.height
    if width <= 0 or width % 16 or height <= 0 or height % 16:
        parser.error("--width/--height (or --resolution fallback) must be positive multiples of 16.")
    if not 0.0 <= args.df_lag < 1.0:
        parser.error("--df-lag must be in [0, 1).")
    if args.freeinit_iters < 1:
        parser.error("--freeinit-iters must be >= 1.")
    if not 0.0 < args.freeinit_freq_ratio <= 1.0:
        parser.error("--freeinit-freq-ratio must be in (0, 1].")
    device = torch.device(args.device)

    from training.lora import inject_lora, load_lora, lora_spec
    from training.text import bundle_paths
    from training.train_video import load_video_io

    # 1) Text first, then free encoder before loading the DiT.
    prompt_context, empty_context = encode_prompt(args.prompt, args.bundle, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2) Resolve target latent channels from --vae or adapter I/O file or checkpoint header.
    requested_channels: int | None = None
    if args.vae is not None:
        requested_channels = 128 if args.vae in {"flux2", "flux2_3d"} else 64
    elif args.adapter is not None and args.adapter.with_suffix(".io.safetensors").is_file():
        requested_channels = inspect_checkpoint_latent_channels(args.adapter.with_suffix(".io.safetensors"))

    model = load_video_checkpoint(args.dit, latent_channels=requested_channels, dtype=torch.bfloat16)
    if args.adapter is not None:
        rank, alpha, targets = lora_spec(args.adapter)
        inject_lora(model, rank=rank, alpha=alpha, targets=targets)
        load_lora(model, args.adapter)
        io_path = args.adapter.with_suffix(".io.safetensors")
        if io_path.is_file():
            load_video_io(model, args.adapter)
        logger.info("loaded adapter %s (rank %d, %d-ch)", args.adapter, rank, model.latent_channels)
    else:
        logger.info("loaded DiT %s (%d-ch)", args.dit, model.latent_channels)
    model.to(device)

    # 3) VAE for I2V ref and decode.
    vae_kind = args.vae or ("flux2" if model.latent_channels == 128 else "wan")
    if vae_kind == "flux2":
        from training.vae import load_vae

        _, _, vae_path = bundle_paths(args.bundle)
        vae = load_vae(vae_path, device, weights_path=resolve_flux_vae_weights(vae_path))
        mean = std = None
    elif vae_kind == "flux2_3d":
        from training.cv_vae import load_cv_vae

        if args.vae_dir is None:
            raise ValueError("--vae-dir is required when --vae flux2_3d.")
        vae = load_cv_vae(args.vae_dir, device)
        mean = std = None
    else:
        vae = load_wan_vae(ensure_wan_vae(args.vae_dir, args.models_dir), device)
        mean, std = latent_statistics(vae, device)
    if vae_kind == "flux2_3d" and (args.frames - 1) % 4:
        raise ValueError(f"--vae flux2_3d requires --frames of form 1+4k, got {args.frames}.")
    grid_h = height // 16
    grid_w = width // 16
    ref = None
    if args.init_image is not None:
        ref = first_frame_ref(args.init_image, vae, width, height,
                              vae_kind=vae_kind, mean=mean, std=std)
    latents = sample_video(model, prompt_context, empty_context, frames=args.frames, grid=grid_h,
                           steps=args.steps, cfg=args.cfg, shift=args.shift,
                           skip_layers=tuple(args.skip), ref=ref, seed=args.seed,
                           pyoco_alpha=args.pyoco_alpha, i2v_mode=args.i2v_mode,
                           grid_h=grid_h, grid_w=grid_w, df_lag=args.df_lag,
                           freeinit_iters=args.freeinit_iters,
                           freeinit_freq_ratio=args.freeinit_freq_ratio,
                           latent_frames=(args.frames if vae_kind == "flux2" else 1 + (args.frames - 1) // 4),
                           device=device)
    frames = decode_to_frames(latents, vae, mean, std, vae_kind=vae_kind)
    save_video(frames, args.out)
    logger.info("saved %s (%d frames, %dx%d)", args.out, frames.shape[0], frames.shape[-1], frames.shape[-2])


if __name__ == "__main__":
    main()
