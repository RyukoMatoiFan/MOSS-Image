"""Video sampler for MOSS-Image: Euler flow matching + CFG + optional SLG.

Mirrors the image sampler semantics — ``shifted_grid`` sigmas snapped to the
discrete training grid down to ``0.0``, 50 steps, CFG 3.0 — denoising ALL
latent frames of a clip jointly through :func:`training.video_model.video_forward`,
then decoding with either the Wan 2.1 causal 3D VAE (64-ch) or the per-frame
FLUX.2 VAE (128-ch). The text encoder runs first and is freed before the DiT
loads to minimize peak VRAM.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from training.video_model import (
    resolve_flux_vae_weights,
    inspect_checkpoint_latent_channels,
    load_video_checkpoint,
    resolve_text_encoder_weights,
    video_forward,
)
from training.video_vae_wrapper import (
    decode_clip, encode_clip, ensure_wan_vae, latent_statistics, load_wan_vae,
    normalize_latents, denormalize_latents, pack_video_latents,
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


@torch.no_grad()
def sample_video(model, prompt_context: torch.Tensor, empty_context: torch.Tensor,
                 *, frames: int, grid: int, steps: int = 50, cfg: float = 3.0,
                 shift: float = 5.0, skip_layers: tuple[int, ...] = (),
                 ref: torch.Tensor | None = None, seed: int = 0,
                 pyoco_alpha: float = 0.0, i2v_mode: str = "ref",
                 device: torch.device) -> torch.Tensor:
    """Euler-sample packed video latents ``[Lt, C, grid, grid]``."""

    from training.train_video import sample_pyoco_noise

    latent_frames = frames if model.latent_channels == 128 else 1 + (frames - 1) // 4
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = sample_pyoco_noise(
        (latent_frames, model.latent_channels, grid, grid),
        pyoco_alpha,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=generator,
    ).to(device, torch.bfloat16)
    use_inplace = ref is not None and i2v_mode == "inplace"
    if use_inplace:
        x[0] = ref.to(device=device, dtype=x.dtype)
    sigmas = build_video_sigmas(steps, shift).to(device)
    for index in range(len(sigmas) - 1):
        sigma, nxt = float(sigmas[index]), float(sigmas[index + 1])
        timestep = torch.tensor([1000.0 * sigma], device=device)
        positive = video_forward(model, x, prompt_context, timestep, ref=ref, i2v_mode=i2v_mode)
        if cfg == 1.0 and not skip_layers:
            velocity = positive
        else:
            negative = video_forward(model, x, empty_context, timestep, ref=ref,
                                     skip_layers=list(skip_layers), i2v_mode=i2v_mode)
            velocity = negative + cfg * (positive - negative)
        if use_inplace:
            x[1:] = x[1:] + (nxt - sigma) * velocity[1:].to(x.dtype)
        else:
            x = x + (nxt - sigma) * velocity.to(x.dtype)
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
    parser.add_argument("--vae", choices=["wan", "flux2"], default=None,
                        help="VAE backend (auto-detected from checkpoint channels if omitted).")
    parser.add_argument("--vae-dir", type=Path, default=None, help="Wan VAE directory.")
    parser.add_argument("--models-dir", type=Path, default=None, help="Directory holding the Wan VAE snapshot.")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--frames", type=int, default=13)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=3.0)
    parser.add_argument("--shift", type=float, default=5.0, help="Inference sigma schedule shift.")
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
        requested_channels = 128 if args.vae == "flux2" else 64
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
    else:
        vae = load_wan_vae(ensure_wan_vae(args.vae_dir, args.models_dir), device)
        mean, std = latent_statistics(vae, device)
    grid = args.resolution // 16
    ref = None
    if args.init_image is not None:
        ref = first_frame_ref(args.init_image, vae, args.resolution, args.resolution,
                              vae_kind=vae_kind, mean=mean, std=std)
    latents = sample_video(model, prompt_context, empty_context, frames=args.frames, grid=grid,
                           steps=args.steps, cfg=args.cfg, shift=args.shift,
                           skip_layers=tuple(args.skip), ref=ref, seed=args.seed,
                           pyoco_alpha=args.pyoco_alpha, i2v_mode=args.i2v_mode, device=device)
    frames = decode_to_frames(latents, vae, mean, std, vae_kind=vae_kind)
    save_video(frames, args.out)
    logger.info("saved %s (%d frames, %dx%d)", args.out, frames.shape[0], frames.shape[-1], frames.shape[-2])


if __name__ == "__main__":
    main()
