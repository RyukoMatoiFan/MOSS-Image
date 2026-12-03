"""Wan 2.1 causal 3D VAE loading, normalization, and video latent packing.

The Wan VAE (AutoencoderKLWan, Apache-2.0, ungated) compresses a clip to
16 channels at 4x8x8 with the FIRST frame compressed spatially only, so a
T-frame clip becomes ``1 + (T - 1) // 4`` latent frames. A 2x2 spatial pack
then yields 64-channel tokens at an effective 16 px stride — the same token
grid MOSS-Image uses with its FLUX.2 VAE, only half the channels.
"""

from __future__ import annotations

from pathlib import Path

import torch

WAN_REPO_ID = "Wan-Ai/Wan2.1-T2V-1.3B-Diffusers"


def download_wan_vae(target_dir: Path) -> Path:
    """Fetch the Wan 2.1 VAE snapshot from Hugging Face into ``target_dir/vae``."""

    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=WAN_REPO_ID, allow_patterns=["vae/*"], local_dir=str(target_dir))
    vae_dir = target_dir / "vae"
    if not (vae_dir / "config.json").is_file():
        raise FileNotFoundError(f"Download finished but {vae_dir}/config.json is missing.")
    return vae_dir


def ensure_wan_vae(vae_dir: Path | None, download_dir: Path | None) -> Path:
    """Resolve an existing Wan VAE directory, downloading it when allowed."""

    if vae_dir is not None:
        vae_dir = Path(vae_dir)
        if (vae_dir / "config.json").is_file():
            return vae_dir
        raise FileNotFoundError(f"Wan VAE config not found at {vae_dir}.")
    if download_dir is None:
        raise ValueError("Specify --vae-dir or --models-dir to locate the Wan VAE.")
    default = download_dir / "vae"
    if (default / "config.json").is_file():
        return default
    print(f"Wan VAE not found at {default}; downloading from {WAN_REPO_ID} ...")
    return download_wan_vae(download_dir)


def load_wan_vae(vae_dir: Path, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """Load the Wan 2.1 VAE in evaluation mode (fp32 by default, like training/vae.py)."""

    from diffusers import AutoencoderKLWan

    model = AutoencoderKLWan.from_pretrained(str(vae_dir), torch_dtype=dtype)
    return model.to(device=device).eval().requires_grad_(False)


def latent_statistics(vae: torch.nn.Module, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-channel ``latents_mean`` and ``latents_std`` tensors ``[C]``."""

    config = vae.config
    mean = getattr(config, "latents_mean", None)
    std = getattr(config, "latents_std", None)
    if mean is None or std is None:
        raise ValueError(
            "Wan VAE config lacks latents_mean/latents_std; this loader expects the "
            "Wan2.1-T2V-1.3B-Diffusers snapshot."
        )
    return (torch.tensor(mean, device=device, dtype=torch.float32),
            torch.tensor(std, device=device, dtype=torch.float32))


@torch.no_grad()
def encode_clip(vae: torch.nn.Module, frames: torch.Tensor, *, mode: bool = True) -> torch.Tensor:
    """Encode a clip with the causal 3D VAE.

    Args:
        vae: Loaded AutoencoderKLWan.
        frames: ``[T, H, W, 3]`` float frames in ``[-1, 1]`` on the VAE device.
        mode: Use the posterior mode (deterministic) instead of a random sample.

    Returns:
        ``[16, latent_frames, H // 8, W // 8]`` raw latents in VAE scale.
    """

    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected [T, H, W, 3] frames, got {tuple(frames.shape)}.")
    sample = frames.permute(3, 0, 1, 2).unsqueeze(0).float()  # [1, 3, T, H, W]
    posterior = vae.encode(sample).latent_dist
    latents = posterior.mode() if mode else posterior.sample()
    return latents[0]


@torch.no_grad()
def decode_clip(vae: torch.nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Decode ``[16, Lt, h, w]`` latents back to ``[T, H, W, 3]`` frames in ``[-1, 1]``."""

    frames = vae.decode(latents.unsqueeze(0).float()).sample[0]  # [3, T, H, W]
    return frames.permute(1, 2, 3, 0)


def normalize_latents(latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Per-channel whitening on ``[16, Lt, h, w]`` (Wan latents_mean/std scheme)."""

    return (latents - mean.view(-1, 1, 1, 1)) / std.view(-1, 1, 1, 1)


def denormalize_latents(latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Invert :func:`normalize_latents`."""

    return latents * std.view(-1, 1, 1, 1) + mean.view(-1, 1, 1, 1)


def pack_video_latents(latents: torch.Tensor) -> torch.Tensor:
    """2x2-pack each latent frame: ``[16, Lt, h, w]`` -> ``[Lt, 64, h // 2, w // 2]``.

    Reuses ``training.latents.patchify_latents`` so the channel order matches the
    MOSS-Image packing convention exactly (channels x (dy, dx) neighborhoods).
    """

    
    from training.latents import patchify_latents

    if latents.ndim != 4:
        raise ValueError(f"Expected [16, Lt, h, w] latents, got {tuple(latents.shape)}.")
    if latents.shape[-2] % 2 or latents.shape[-1] % 2:
        raise ValueError("Latent spatial size must be even (pixel size must be a multiple of 16).")
    frames = [patchify_latents(frame.unsqueeze(0))[0] for frame in latents.permute(1, 0, 2, 3)]
    return torch.stack(frames, 0)
