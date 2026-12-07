"""Precache video latents for MOSS-Image video training.

Input is a JSONL manifest of clips::

    {"video": "clip_0001.mp4", "caption": "a cat walks across a sunny room"}

Each clip yields up to ``--windows-per-clip`` windows. Depending on ``--vae``:

* ``wan`` (default): encodes with the causal 3D Wan 2.1 VAE, 2x2-packs to 64
  channels per token and whitens, giving ``latents: [Lt, 64, h, w]`` where
  ``Lt = 1 + (T - 1) // 4``.
* ``flux2``: encodes each frame independently with the bundle's FLUX.2 VAE,
  2x2-packs to 128 channels and batch-norm whitens, giving ``[T, 128, h, w]``.
* ``flux2_3d``: encodes with a saved causal 3D-inflated FLUX.2 CV-VAE, giving
  temporally compressed ``[Lt, 128, h, w]`` tokens for the native model.

Every window is stored as one safetensors shard::

    latents : [Lt, C, h, w]  whitened packed latents (the noisy target)
    ref     : [C, h, w]      clean whitened first latent frame (I2V conditioning)

with a ``NNNNNN_MM.safetensors.json`` sidecar and a final ``index.jsonl``.
The optional ``--text`` pass reuses the frozen Qwen3.5 encoder from the
MOSS-Image bundle to add a ``context`` tensor to every shard.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from training.video_model import resolve_flux_vae_weights, resolve_text_encoder_weights
from training.video_vae_wrapper import (
    encode_clip,
    ensure_wan_vae,
    latent_statistics,
    load_wan_vae,
    normalize_latents,
    pack_video_latents,
)

logger = logging.getLogger(__name__)
_VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".avi", ".mov"}


def read_manifest(path: Path) -> list[dict[str, object]]:
    """Read a JSONL manifest; relative ``video`` paths resolve against its directory."""

    jobs = []
    root = path.parent
    for line_number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        video = Path(str(row.get("video", "")))
        caption = str(row.get("caption", "")).strip()
        if not video.name or not caption:
            raise ValueError(f"{path}:{line_number} needs non-empty 'video' and 'caption'.")
        jobs.append({
            "video": video if video.is_absolute() else root / video,
            "prompt": caption,
        })
    if not jobs:
        raise ValueError(f"Manifest is empty: {path}")
    return jobs


def precache_videos(
    vae_path: Path,
    output: Path,
    jobs: list[dict[str, object]],
    resolution: int,
    device: torch.device,
    *,
    vae_kind: str = "wan",
    frames: int = 13,
    frame_stride: int = 1,
    windows_per_clip: int = 2,
    static_threshold: float = 0.005,
    limit: int = 0,
    seed: int = 0,
    keep_static: bool = False,
    max_cut_ratio: float | None = None,
    min_start_luma: float = 0.0,
    buckets: list[tuple[int, int]] | None = None,
) -> None:
    """Encode manifest clips into ``output`` (latents phase, no text yet)."""

    from training.images import encode_pixels
    from training.vae import load_vae
    from training.video_windows import sample_windows

    if vae_kind not in {"wan", "flux2", "flux2_3d"}:
        raise ValueError(f"Unsupported --vae {vae_kind!r}; expected 'wan', 'flux2', or 'flux2_3d'.")
    if limit > 0:
        jobs = jobs[:limit]
    if (output / "index.jsonl").exists():
        raise FileExistsError(f"Cache already exists: {output}. Choose a new output directory.")
    if vae_kind == "wan":
        vae = load_wan_vae(vae_path, device)
        mean, std = latent_statistics(vae, device)
        latent_channels = 64
    elif vae_kind == "flux2_3d":
        if (frames - 1) % 4:
            raise ValueError(f"flux2_3d requires frame counts of form 1+4k, got {frames}.")
        from training.cv_vae import load_cv_vae

        vae = load_cv_vae(vae_path, device)
        mean = std = None
        patch_h, patch_w = vae.config.patch_size
        latent_channels = int(patch_h * patch_w * vae.config.latent_channels)
    else:
        vae = load_vae(vae_path, device, weights_path=resolve_flux_vae_weights(vae_path))
        mean = std = None
        latent_channels = 128
    rng = random.Random(seed)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    try:
        for index, job in enumerate(jobs):
            video = Path(str(job["video"]))
            if video.suffix.lower() not in _VIDEO_SUFFIXES or not video.is_file():
                logger.warning("skipping missing clip %s", video)
                continue
            try:
                windows = sample_windows(
                    video, frames=frames, max_pixels=resolution * resolution,
                    windows_per_clip=windows_per_clip, static_threshold=static_threshold, rng=rng,
                    keep_static=keep_static, frame_stride=frame_stride,
                    max_cut_ratio=max_cut_ratio, min_start_luma=min_start_luma,
                    buckets=buckets,
                )
            except Exception as exc:
                logger.warning("skipping unreadable clip %s: %s", video, exc)
                continue
            for window_index, window in enumerate(windows):
                if vae_kind == "wan":
                    latents = encode_clip(vae, window.frames.to(device).permute(0, 2, 3, 1))
                    latents = normalize_latents(latents, mean, std)
                    packed = pack_video_latents(latents).to(torch.bfloat16).cpu()  # [Lt, 64, h, w]
                elif vae_kind == "flux2_3d":
                    from training.cv_vae import encode_packed_video

                    packed = encode_packed_video(vae, window.frames.to(device)).to(torch.bfloat16).cpu()  # [Lt, 128, h, w]
                else:
                    packed = encode_pixels(vae, window.frames.to(device)).to(torch.bfloat16).cpu()  # [T, 128, h, w]
                ref = packed[0].clone()  # clean first latent frame (I2V conditioning)
                name = f"{index:06d}_{window_index:02d}.safetensors"
                save_file({"latents": packed.contiguous(), "ref": ref.contiguous()}, str(output / name))
                (output / f"{name}.json").write_text(json.dumps({
                    "file": name, "prompt": str(job["prompt"]), "source": str(video),
                    "window_start": window.start, "frames": window.num_frames,
                    "frame_stride": frame_stride,
                    "latent_frames": int(packed.shape[0]), "latent_channels": latent_channels,
                    "vae": vae_kind, "vae_kind": vae_kind, "height": window.height, "width": window.width,
                    "motion": round(window.motion, 6),
                }, ensure_ascii=False), encoding="utf-8")
                rows.append({
                    "file": name, "latent": list(packed.shape), "vae": vae_kind,
                    "vae_kind": vae_kind,
                    "latent_channels": latent_channels, "height": window.height,
                    "width": window.width, "frames": window.num_frames,
                })
            if (index + 1) % 100 == 0 or index + 1 == len(jobs):
                logger.info("encoded clip %s/%s (total windows=%d)", index + 1, len(jobs), len(rows))
    finally:
        del vae
        if device.type == "cuda":
            torch.cuda.empty_cache()
    (output / "index.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    logger.info("wrote %s windows to %s", len(rows), output)


def add_text_contexts(output: Path, bundle: Path, device: torch.device) -> None:
    """Second phase: add frozen Qwen3.5 ``context`` tensors to every shard."""

    from training.text import bundle_paths, iter_encode_prompts

    tokenizer_path, text_path, _ = bundle_paths(bundle)
    rows = [json.loads(line) for line in (output / "index.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    prompts = [json.loads((output / f"{str(row['file'])}.json").read_text(encoding="utf-8"))["prompt"]
               for row in rows]

    contexts = list(iter_encode_prompts(prompts + [""], tokenizer_path, text_path, device,
                                        text_encoder_weights=resolve_text_encoder_weights(bundle)))
    empty = contexts.pop()  # one shared negative context, like training/precache.py
    save_file({"context": empty.to(torch.bfloat16).contiguous()}, str(output / "empty.safetensors"))
    for row, context in zip(rows, contexts):
        path = output / str(row["file"])
        shard = load_file(str(path))
        shard["context"] = context.to(torch.bfloat16).contiguous()
        save_file(shard, str(path))
        row["context_tokens"] = int(context.shape[0])
    (output / "index.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Command line for video precaching."""

    parser = argparse.ArgumentParser(description="Precache video latents for MOSS-Image video training.")
    parser.add_argument("--manifest", required=True, type=Path, help="JSONL of {video, caption} rows.")
    parser.add_argument("--out", required=True, type=Path, help="Cache directory (must not exist).")
    parser.add_argument("--vae", choices=["wan", "flux2", "flux2_3d"], default="wan",
                        help="VAE backend: 'wan' (64-ch 3D causal), 'flux2' (128-ch per-frame), or 'flux2_3d' (128-ch causal).")
    parser.add_argument("--vae-dir", type=Path, default=None,
                        help="Wan VAE snapshot dir, or saved CausalFlux2VAE dir for --vae flux2_3d.")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="Directory where the Wan VAE snapshot is stored/downloaded.")
    parser.add_argument("--resolution", type=int, default=256, help="Pixel budget side: budget = resolution^2.")
    parser.add_argument("--buckets", type=str, default=None,
                        help="Comma-separated WIDTHxHEIGHT aspect buckets (e.g. 256x256,320x192,192x320).")
    parser.add_argument("--frames", type=int, default=13,
                        help="Frames per window; 13/17 fit the Wan causal contract cleanly, 1 = image warmup.")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Source-frame stride between sampled frames (e.g. 3 turns 24-30fps into ~8-10fps).")
    parser.add_argument("--windows-per-clip", type=int, default=2)
    parser.add_argument("--static-threshold", type=float, default=0.005, help="Motion cutoff (calibrate on ~50 windows).")
    parser.add_argument("--keep-static", action="store_true",
                        help="Keep ONLY quasi-static windows (static-video warmup).")
    parser.add_argument("--max-cut-ratio", type=float, default=None,
                        help="Drop windows with a frame-diff spike exceeding this multiple of median diff.")
    parser.add_argument("--min-start-luma", type=float, default=0.0,
                        help="Drop windows whose first frame brightness in [0, 1] is below this threshold.")
    parser.add_argument("--limit", type=int, default=0, help="Keep only the first N clips.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--text", action="store_true", help="Also run the Qwen context pass after latents.")
    parser.add_argument("--bundle", type=Path, default=None,
                        help="MOSS-Image bundle (required for --vae flux2 or --text).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = torch.device(args.device)
    if args.text and args.bundle is None:
        parser.error("--bundle is required when --text is set.")
    if args.vae == "flux2":
        if args.bundle is None:
            parser.error("--bundle is required when --vae flux2.")
        from training.text import bundle_paths

        _, _, vae_path = bundle_paths(args.bundle)
    elif args.vae == "flux2_3d":
        if args.vae_dir is None:
            parser.error("--vae-dir is required when --vae flux2_3d.")
        vae_path = args.vae_dir
    else:
        vae_path = ensure_wan_vae(args.vae_dir, args.models_dir)
    buckets = None
    if args.buckets:
        from training.video_windows import parse_aspect_buckets

        buckets = parse_aspect_buckets(args.buckets)
    precache_videos(vae_path, args.out, read_manifest(args.manifest), args.resolution, device,
                    vae_kind=args.vae, frames=args.frames, frame_stride=args.frame_stride,
                    windows_per_clip=args.windows_per_clip,
                    static_threshold=args.static_threshold, limit=args.limit, seed=args.seed,
                    keep_static=args.keep_static, max_cut_ratio=args.max_cut_ratio,
                    min_start_luma=args.min_start_luma, buckets=buckets)
    if args.text:
        add_text_contexts(args.out, args.bundle, device)


if __name__ == "__main__":
    main()
