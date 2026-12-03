"""Video motion gate evaluation: fixed prompts, automatic metrics, and calibration.

Two modes:

* ``sample`` — generate the fixed 16-prompt set (8 explicit-motion, 8 neutral)
  with one model load, save GIFs + ``results.jsonl`` with automatic metrics,
  and a ``scores_template.csv`` for manual evaluation.
* ``calibrate`` — run the same metrics over real clips to establish the
  "live video" band (median) versus "almost static" (>= 0.98 adjacency).

Automatic metrics (CLIP ViT-B/32 image embeddings):
* ``adj_mean``/``adj_p5`` — cosine similarity of consecutive frames; high values
  indicate static frames, while the real-video band comes from ``calibrate``;
* ``anchor`` — cosine similarity between frame 0 and the last frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from pathlib import Path

import torch

from training.sample_video import decode_to_frames, sample_video, save_video
from training.video_model import (
    resolve_flux_vae_weights,
    inspect_checkpoint_latent_channels,
    load_video_checkpoint,
    resolve_text_encoder_weights,
)

logger = logging.getLogger(__name__)

MOTION_PROMPTS = [
    "camera pans left across a mountain landscape",
    "a person waves their hand and smiles",
    "a red car drives forward on a road",
    "a cat jumps down from a table",
    "leaves fall from a tree in the wind",
    "waves crash onto a sandy shore",
    "a woman walks toward the camera",
    "smoke rises and drifts to the right",
]
NEUTRAL_PROMPTS = [
    "a red apple on a wooden table",
    "a quiet city street at noon",
    "a cup of coffee on a desk",
    "a snow-capped mountain under a clear sky",
    "a green houseplant in a white pot",
    "an open book on a chair",
    "a bowl of fruit in sunlight",
    "a calm lake at dawn",
]
PROMPTS = [(prompt, True) for prompt in MOTION_PROMPTS] + [(prompt, False) for prompt in NEUTRAL_PROMPTS]


def _clip_embedder(device: torch.device):
    """Load CLIP ViT-B/32 and return (model, preprocess, tokenizer)."""

    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model.to(device).eval().requires_grad_(False), preprocess, tokenizer


def _raft(device: torch.device):
    """Load RAFT-small for optical-flow metrics (full evaluations only)."""

    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    model = raft_small(weights=Raft_Small_Weights.DEFAULT)
    return model.to(device).eval().requires_grad_(False)


def pixel_metrics(frames: torch.Tensor) -> dict[str, float]:
    """Blurred absolute frame differences at lags 1 and 4 (mean and p90).

    A 4x4 average pool stands in for the Gaussian blur (cheap box blur); the
    upper percentile catches small moving regions that a mean would hide.
    """

    blurred = torch.nn.functional.avg_pool2d(frames, 4, stride=4)
    metrics: dict[str, float] = {}
    for lag in (1, 4):
        if frames.shape[0] <= lag:
            continue
        diff = (blurred[lag:] - blurred[:-lag]).abs().flatten(1).mean(1)
        metrics[f"pix_lag{lag}_mean"] = round(float(diff.mean()), 5)
        metrics[f"pix_lag{lag}_p90"] = round(float(diff.quantile(0.9)), 5)
    return metrics


@torch.no_grad()
def flow_metrics(frames: torch.Tensor, raft_model) -> dict[str, float]:
    """RAFT-small flow magnitude and backward-warp residual for consecutive frames.

    Inputs are [T, 3, H, W] in [0, 1]; RAFT expects [-1, 1] with H, W divisible
    by 8 (256 satisfies this). Motion alone can hallucinate on noise, so the
    warp residual is reported alongside.
    """

    frames = frames.to(next(raft_model.parameters()).device)
    inputs = frames * 2 - 1
    flows = raft_model(inputs[:-1], inputs[1:])[-1]  # final refinement iteration
    magnitude = flows.norm(dim=1).flatten(1)  # [T-1, H*W]
    height, width = frames.shape[-2:]
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, height, device=frames.device),
        torch.linspace(-1, 1, width, device=frames.device), indexing="ij")
    residuals = []
    for index, flow in enumerate(flows):
        sample_grid = torch.stack((
            grid_x + flow[0] * 2 / width,
            grid_y + flow[1] * 2 / height), -1).unsqueeze(0)
        warped = torch.nn.functional.grid_sample(inputs[index + 1].unsqueeze(0), sample_grid,
                                                 align_corners=True)[0]
        residuals.append((warped - inputs[index]).abs().mean())
    return {
        "flow_mean": round(float(magnitude.mean()), 5),
        "flow_p90": round(float(magnitude.flatten().quantile(0.9)), 5),
        "flow_area": round(float((magnitude > 0.5).float().mean()), 5),
        "warp_residual": round(float(torch.stack(residuals).mean()), 5),
    }


@torch.no_grad()
def clip_metrics(frames: torch.Tensor, clip_model, preprocess) -> dict[str, float]:
    """Adjacent-frame and anchor cosine similarities for frames [T, 3, H, W] in [0, 1]."""

    prepared = torch.stack([preprocess(frame.cpu()) for frame in frames]).to(next(clip_model.parameters()).device)
    features = clip_model.encode_image(prepared).float()
    features = features / features.norm(dim=-1, keepdim=True)
    adjacent = torch.nn.functional.cosine_similarity(features[:-1], features[1:])
    anchor = torch.nn.functional.cosine_similarity(features[0], features[-1], dim=0)
    return {
        "adj_mean": round(float(adjacent.mean()), 4),
        "adj_p5": round(float(adjacent.quantile(0.05)), 4),
        "anchor": round(float(anchor), 4),
    }


@torch.no_grad()
def run_gate_sample(adapter: Path | None, out: Path, *, dit: Path, bundle: Path, vae_dir: Path | None,
                    models_dir: Path | None, frames: int, resolution: int, steps: int, cfg: float,
                    shift: float, skip: list[int], device: torch.device,
                    vae_kind: str | None = None, use_flow: bool = False) -> None:
    """Generate the prompt set with one load; write GIFs, metrics, and the manual template."""

    from training.lora import inject_lora, load_lora, lora_spec
    from training.text import bundle_paths, iter_encode_prompts
    from training.train_video import load_video_io
    from training.video_vae_wrapper import ensure_wan_vae, latent_statistics, load_wan_vae

    out.mkdir(parents=True, exist_ok=True)
    prompts = [prompt for prompt, _ in PROMPTS]
    tokenizer_path, text_path, vae_path = bundle_paths(bundle)
    contexts = list(iter_encode_prompts(prompts + [""], tokenizer_path, text_path, device,
                                        text_encoder_weights=resolve_text_encoder_weights(bundle)))
    contexts = [context.to(device=device, dtype=torch.bfloat16) for context in contexts]
    empty = contexts[-1]
    if device.type == "cuda":
        torch.cuda.empty_cache()

    requested_channels: int | None = None
    if vae_kind is not None:
        requested_channels = 128 if vae_kind == "flux2" else 64
    elif adapter is not None and adapter.with_suffix(".io.safetensors").is_file():
        requested_channels = inspect_checkpoint_latent_channels(adapter.with_suffix(".io.safetensors"))

    model = load_video_checkpoint(dit, latent_channels=requested_channels, dtype=torch.bfloat16).to(device)
    if adapter is not None:
        rank, alpha, targets = lora_spec(adapter)
        inject_lora(model, rank=rank, alpha=alpha, targets=targets)
        load_lora(model, adapter)
        if adapter.with_suffix(".io.safetensors").is_file():
            load_video_io(model, adapter)
        model.to(device)
        logger.info("adapter %s (rank %d, %d-ch) loaded", adapter, rank, model.latent_channels)

    resolved_vae = vae_kind or ("flux2" if model.latent_channels == 128 else "wan")
    if resolved_vae == "flux2":
        from training.vae import load_vae

        vae = load_vae(vae_path, device, weights_path=resolve_flux_vae_weights(vae_path))
        mean = std = None
    else:
        vae = load_wan_vae(ensure_wan_vae(vae_dir, models_dir), device)
        mean, std = latent_statistics(vae, device)
    clip_model, preprocess, _ = _clip_embedder(device)
    raft_model = _raft(device) if use_flow else None
    rows = []
    for index, (context, (prompt, expects_motion)) in enumerate(zip(contexts[:-1], PROMPTS)):
        latents = sample_video(model, context, empty, frames=frames, grid=resolution // 16,
                               steps=steps, cfg=cfg, shift=shift, skip_layers=tuple(skip),
                               ref=None, seed=index, device=device)
        frames_tensor = decode_to_frames(latents, vae, mean, std, vae_kind=resolved_vae)
        save_video(frames_tensor, out / f"{index:02d}_{'motion' if expects_motion else 'neutral'}.gif")
        metrics = {**clip_metrics(frames_tensor, clip_model, preprocess),
                   **pixel_metrics(frames_tensor)}
        if raft_model is not None:
            metrics.update(flow_metrics(frames_tensor, raft_model))
        rows.append({"index": index, "prompt": prompt, "expects_motion": expects_motion,
                     "seed": index, **metrics})
        logger.info("%s", rows[-1])
    (out / "results.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    with (out / "scores_template.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "prompt", "expects_motion", "adj_mean", "adj_p5", "anchor", "manual_score_0_2"])
        for row in rows:
            writer.writerow([row["index"], row["prompt"], row["expects_motion"],
                             row["adj_mean"], row["adj_p5"], row["anchor"], ""])
    motion_rows = [row for row in rows if row["expects_motion"]]
    logger.info("motion prompts: adj_mean median %.4f, anchor median %.4f",
                sorted(row["adj_mean"] for row in motion_rows)[len(motion_rows) // 2],
                sorted(row["anchor"] for row in motion_rows)[len(motion_rows) // 2])


@torch.no_grad()
def run_calibrate(
    videos_dir: Path,
    count: int,
    device: torch.device,
    *,
    frames: int = 13,
    use_flow: bool = False,
) -> None:
    """Measure metric bands on real clips plus synthetic static/flicker controls.

    The minimum-motion threshold is the 95th percentile of the static controls
    (frozen, flicker); real motion inside that band is treated as ambiguous.
    """

    from training.video_windows import decode_window

    clip_paths = sorted(path for path in videos_dir.rglob("*")
                        if path.suffix.lower() in {".mp4", ".webm", ".mkv"})
    if not clip_paths:
        raise ValueError(f"No clips under {videos_dir}")
    rng = random.Random(0)
    rng.shuffle(clip_paths)
    clip_model, preprocess, _ = _clip_embedder(device)
    raft_model = _raft(device) if use_flow else None
    bands: dict[str, list[float]] = {}

    def record(label: str, frames01: torch.Tensor) -> None:
        metrics = {**pixel_metrics(frames01), **clip_metrics(frames01, clip_model, preprocess)}
        if raft_model is not None:
            metrics.update(flow_metrics(frames01, raft_model))
        for key, value in metrics.items():
            bands.setdefault(f"{label}:{key}", []).append(value)

    for path in clip_paths[:count]:
        try:
            decoded = decode_window(path, start=0, frames=frames, width=256, height=256)
        except Exception as error:  # decord can fail on exotic codecs; skip cleanly
            logger.warning("skip %s: %s", path.name, error)
            continue
        frames01 = (decoded + 1) / 2
        num_frames = frames01.shape[0]
        record("original", frames01)
        record("frozen", frames01[:1].expand(num_frames, -1, -1, -1))
        record("shuffled", frames01[torch.randperm(num_frames)])
        mid = num_frames // 2
        flicker_idx = [0 if idx % 2 == 0 else mid for idx in range(num_frames)]
        record("flicker", frames01[flicker_idx])
    if not bands:
        raise RuntimeError("No clip could be decoded.")
    for name in sorted(bands):
        values = sorted(bands[name])
        p95 = values[min(len(values) - 1, round(0.95 * (len(values) - 1)))]
        logger.info("%s: median %.5f p75 %.5f p95 %.5f", name,
                    values[len(values) // 2], values[3 * len(values) // 4], p95)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Motion gate: fixed prompts + auto metrics.")
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample", help="Generate the gate set with a checkpoint.")
    sample.add_argument("--adapter", type=Path, help="Optional LoRA adapter.")
    sample.add_argument("--out", required=True, type=Path)
    sample.add_argument("--dit", required=True, type=Path, help="DiT checkpoint (bundle, dir, or safetensors).")
    sample.add_argument("--bundle", required=True, type=Path, help="MOSS-Image bundle.")
    sample.add_argument("--vae", choices=["wan", "flux2"], default=None,
                        help="VAE backend (auto-detected from checkpoint channels if omitted).")
    sample.add_argument("--vae-dir", type=Path, default=None)
    sample.add_argument("--models-dir", type=Path, default=None)
    sample.add_argument("--frames", type=int, default=13)
    sample.add_argument("--resolution", type=int, default=256)
    sample.add_argument("--steps", type=int, default=50)
    sample.add_argument("--cfg", type=float, default=3.0)
    sample.add_argument("--shift", type=float, default=5.0)
    sample.add_argument("--skip", type=int, nargs="*", default=[],
                        help="SLG skip layers; empty by default (plain CFG).")
    sample.add_argument("--flow", action="store_true", help="Add RAFT flow metrics (slower).")
    calibrate = sub.add_parser("calibrate", help="Metric band on real clips + static controls.")
    calibrate.add_argument("--videos", required=True, type=Path)
    calibrate.add_argument("--count", type=int, default=100)
    calibrate.add_argument("--frames", type=int, default=13)
    calibrate.add_argument("--flow", action="store_true", help="Add RAFT flow metrics (slower).")
    for sub_parser in (sample, calibrate):
        sub_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = torch.device(args.device)
    if args.command == "sample":
        run_gate_sample(args.adapter, args.out, dit=args.dit, bundle=args.bundle, vae_dir=args.vae_dir,
                        models_dir=args.models_dir, frames=args.frames, resolution=args.resolution,
                        steps=args.steps, cfg=args.cfg, shift=args.shift, skip=args.skip,
                        device=device, vae_kind=args.vae, use_flow=args.flow)
    else:
        run_calibrate(args.videos, args.count, device, frames=args.frames, use_flow=args.flow)


if __name__ == "__main__":
    main()
