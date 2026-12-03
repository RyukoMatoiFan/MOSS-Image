"""Linear ridge alignment between Wan 2.1 (64-ch) and FLUX.2 (128-ch) latent spaces.

Computes affine projections ``wan_to_flux`` and ``flux_to_wan`` from paired
image/frame encodings, then composes them with the pretrained MOSS-Image DiT
I/O layers so ``video_embedder`` and ``final_linear_video`` start near the
pretrained latent manifold instead of random initialization.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from safetensors.torch import save_file

logger = logging.getLogger(__name__)
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".avi", ".mov"}


def fit_ridge_alignment(
    src: torch.Tensor,
    dst: torch.Tensor,
    ridge: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit ``dst ≈ src @ weight.T + bias`` via ridge-regularized least squares.

    Args:
        src: ``[N, D_in]`` source latent tokens.
        dst: ``[N, D_out]`` target latent tokens.
        ridge: L2 penalty applied to the weight matrix (bias is unpenalized).

    Returns:
        ``(weight, bias)`` as float32 tensors with shapes ``[D_out, D_in]`` and ``[D_out]``.
    """

    if src.ndim != 2 or dst.ndim != 2 or src.shape[0] != dst.shape[0]:
        raise ValueError(f"Expected matching [N, D] tensors, got {tuple(src.shape)} and {tuple(dst.shape)}.")
    if src.shape[0] < 2:
        raise ValueError("At least 2 token samples are required for affine alignment.")
    if ridge < 0:
        raise ValueError(f"ridge must be non-negative, got {ridge}.")

    x = src.to(torch.float64)
    y = dst.to(torch.float64)
    x_mean = x.mean(dim=0, keepdim=True)
    y_mean = y.mean(dim=0, keepdim=True)
    xc = x - x_mean
    yc = y - y_mean
    gram = xc.T @ xc
    gram.diagonal().add_(ridge)
    weight_t = torch.linalg.solve(gram, xc.T @ yc)
    weight = weight_t.T
    bias = (y_mean - x_mean @ weight_t).squeeze(0)
    return weight.to(torch.float32), bias.to(torch.float32)


def alignment_diagnostics(
    src: torch.Tensor,
    dst: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> dict[str, float]:
    """Compute reconstruction quality metrics for ``dst ≈ src @ weight.T + bias``."""

    pred = src.float() @ weight.float().T + bias.float()
    target = dst.float()
    residual = target - pred
    mse = float(residual.square().mean())
    ss_res = float(residual.square().sum())
    ss_tot = float((target - target.mean(dim=0, keepdim=True)).square().sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rel_l2 = float(residual.norm() / target.norm().clamp_min(1e-12))
    cosine_sim = float(torch.nn.functional.cosine_similarity(pred, target, dim=-1).mean())
    return {
        "r2": round(r2, 6),
        "cosine_sim": round(cosine_sim, 6),
        "mse": round(mse, 6),
        "rel_l2": round(rel_l2, 6),
    }


def build_aligned_io_weights(
    orig_embed_w: torch.Tensor,
    orig_embed_b: torch.Tensor,
    orig_head_w: torch.Tensor,
    wan_to_flux_w: torch.Tensor,
    wan_to_flux_b: torch.Tensor,
    flux_to_wan_w: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compose pretrained 128-ch DiT I/O weights with latent-space alignment maps.

    Satisfies ``new_embed(z_wan) == orig_embed(wan_to_flux_w @ z_wan + wan_to_flux_b)``.
    """

    new_embed_w = (orig_embed_w.to(torch.float64) @ wan_to_flux_w.to(torch.float64)).to(torch.float32)
    new_embed_b = (
        orig_embed_b.to(torch.float64)
        + orig_embed_w.to(torch.float64) @ wan_to_flux_b.to(torch.float64)
    ).to(torch.float32)
    new_head_w = (flux_to_wan_w.to(torch.float64) @ orig_head_w.to(torch.float64)).to(torch.float32)
    return {
        "video_embedder.weight": new_embed_w.contiguous(),
        "video_embedder.bias": new_embed_b.contiguous(),
        "final_linear_video.weight": new_head_w.contiguous(),
    }


def _load_dit_io_tensors(dit_path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read ``video_embedder.{weight,bias}`` and ``final_linear_video.weight`` from a DiT."""

    from training import weights as weights_mod

    directory = weights_mod.transformer_directory(dit_path)
    state = weights_mod.load_tensor_file(directory)
    required = {"video_embedder.weight", "video_embedder.bias", "final_linear_video.weight"}
    aligned = weights_mod._strip_prefix(state, required)
    missing = sorted(required - set(aligned))
    if missing:
        raise ValueError(f"DiT checkpoint {dit_path} is missing I/O weights: {missing}")
    return (
        aligned["video_embedder.weight"].cpu().float(),
        aligned["video_embedder.bias"].cpu().float(),
        aligned["final_linear_video.weight"].cpu().float(),
    )


@torch.no_grad()
def _collect_paired_tokens(
    *,
    images_dir: Path | None,
    videos_dir: Path | None,
    bundle: Path,
    wan_vae_dir: Path,
    max_images: int,
    resolution: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode shared images or frame-0 video stills with both VAEs."""

    from training.images import encode_pixels, load_rgb
    from training.latents import fit_dimensions
    from training.text import bundle_paths
    from training.vae import load_vae
    from training.video_model import resolve_flux_vae_weights
    from training.video_vae_wrapper import encode_clip, latent_statistics, load_wan_vae, normalize_latents, pack_video_latents
    from training.video_windows import decode_window, probe_clip

    frames_rgb: list[torch.Tensor] = []  # [3, H, W] in [-1, 1]
    max_pixels = resolution * resolution
    if images_dir is not None:
        paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in _IMAGE_SUFFIXES)
        for path in paths:
            from PIL import Image

            with Image.open(path) as img:
                w, h = fit_dimensions(img.width, img.height, max_pixels)
            frames_rgb.append(load_rgb(path, w, h))
            if len(frames_rgb) >= max_images:
                break
    elif videos_dir is not None:
        paths = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in _VIDEO_SUFFIXES)
        for path in paths:
            try:
                total, w0, h0, _ = probe_clip(path)
                if total < 1:
                    continue
                w, h = fit_dimensions(w0, h0, max_pixels)
                clip = decode_window(path, start=0, frames=1, width=w, height=h)
                frames_rgb.append(clip[0])
            except Exception as err:
                logger.warning("skipping %s: %s", path.name, err)
                continue
            if len(frames_rgb) >= max_images:
                break
    if not frames_rgb:
        raise RuntimeError("No valid images or video frames found for VAE alignment.")

    _, _, flux_vae_path = bundle_paths(bundle)
    flux_vae = load_vae(flux_vae_path, device, weights_path=resolve_flux_vae_weights(flux_vae_path))
    flux_tokens: list[torch.Tensor] = []
    try:
        for frame in frames_rgb:
            z_flux = encode_pixels(flux_vae, frame.unsqueeze(0).to(device))[0]  # [128, h, w]
            flux_tokens.append(z_flux.flatten(1).T.cpu())
    finally:
        del flux_vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    wan_vae = load_wan_vae(wan_vae_dir, device)
    mean, std = latent_statistics(wan_vae, device)
    wan_tokens: list[torch.Tensor] = []
    try:
        for frame in frames_rgb:
            clip_hwc = frame.unsqueeze(0).permute(0, 2, 3, 1).to(device)  # [1, H, W, 3]
            z_wan = normalize_latents(encode_clip(wan_vae, clip_hwc), mean, std)
            packed = pack_video_latents(z_wan)[0]  # [64, h, w]
            wan_tokens.append(packed.flatten(1).T.cpu())
    finally:
        del wan_vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    wan_all = torch.cat(wan_tokens, dim=0)
    flux_all = torch.cat(flux_tokens, dim=0)
    return wan_all, flux_all, len(frames_rgb)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit linear ridge alignment between Wan and FLUX.2 VAEs.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images-dir", type=Path, help="Directory of images for paired VAE encoding.")
    source.add_argument("--videos-dir", type=Path, help="Directory of videos (frame 0 sampled).")
    parser.add_argument("--bundle", required=True, type=Path, help="MOSS-Image bundle (FLUX.2 VAE + base DiT).")
    parser.add_argument("--dit", type=Path, default=None, help="Optional DiT checkpoint overriding --bundle.")
    parser.add_argument("--wan-vae", required=True, type=Path, help="Wan 2.1 VAE directory.")
    parser.add_argument("--max-images", type=int, default=500, help="Maximum images/frames to pair (e.g. 500 -> ~128k tokens at 256px).")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--out", required=True, type=Path, help="Output aligned I/O .safetensors path.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    device = torch.device(args.device)
    wan_tokens, flux_tokens, num_images = _collect_paired_tokens(
        images_dir=args.images_dir,
        videos_dir=args.videos_dir,
        bundle=args.bundle,
        wan_vae_dir=args.wan_vae,
        max_images=args.max_images,
        resolution=args.resolution,
        device=device,
    )
    w2f_w, w2f_b = fit_ridge_alignment(wan_tokens, flux_tokens, ridge=args.ridge)
    f2w_w, f2w_b = fit_ridge_alignment(flux_tokens, wan_tokens, ridge=args.ridge)
    metrics = {
        "images": int(num_images),
        "tokens": int(wan_tokens.shape[0]),
        "ridge": float(args.ridge),
        "wan_to_flux": alignment_diagnostics(wan_tokens, flux_tokens, w2f_w, w2f_b),
        "flux_to_wan": alignment_diagnostics(flux_tokens, wan_tokens, f2w_w, f2w_b),
    }
    orig_embed_w, orig_embed_b, orig_head_w = _load_dit_io_tensors(args.dit or args.bundle)
    aligned_io = build_aligned_io_weights(orig_embed_w, orig_embed_b, orig_head_w, w2f_w, w2f_b, f2w_w)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(aligned_io, str(args.out))
    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("saved aligned I/O to %s (metrics: %s)", args.out, metrics_path)
    logger.info("alignment metrics: %s", metrics)


if __name__ == "__main__":
    main()
