"""Merge a trained LoRA adapter (and optional ``.io.safetensors``) into a full checkpoint.

Supports both 64-channel Wan adapters (with ``<stem>.io.safetensors``) and
128-channel native FLUX.2 adapters (with or without ``.io.safetensors``).
Verifies before/after equivalence on a fixed synthetic probe before saving.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from training.train_video import load_video_io
from training.video_model import inspect_checkpoint_latent_channels, load_video_checkpoint, video_forward

logger = logging.getLogger(__name__)


def probe(model: torch.nn.Module, device: torch.device) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    channels = int(getattr(model, "latent_channels", 64))
    text_dim = int(model.text_embedder.proj.weight.shape[1])
    latents = torch.randn(2, channels, 8, 8, generator=generator).to(device, torch.bfloat16)
    context = torch.randn(32, text_dim, generator=generator).to(device, torch.bfloat16)
    timestep = torch.tensor([500.0], device=device)
    with torch.no_grad():
        return video_forward(model, latents, context, timestep, ref=latents[0]).float().cpu()


def merge_lora_into_checkpoint(
    dit_path: Path,
    adapter_path: Path,
    out_path: Path,
    *,
    device: torch.device | None = None,
) -> float:
    """Merge ``adapter_path`` into ``dit_path`` and write a full checkpoint to ``out_path``."""

    from training.lora import _replace, inject_lora, load_lora, lora_spec
    from training.weights import save_transformer

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    io_path = adapter_path.with_suffix(".io.safetensors")
    requested_channels = inspect_checkpoint_latent_channels(io_path) if io_path.is_file() else None

    torch.manual_seed(0)
    model = load_video_checkpoint(dit_path, latent_channels=requested_channels, dtype=torch.bfloat16)
    rank, alpha, targets = lora_spec(adapter_path)
    inject_lora(model, rank=rank, alpha=alpha, targets=targets)
    load_lora(model, adapter_path)
    if io_path.is_file():
        load_video_io(model, adapter_path)
    model.to(device).eval()
    before = probe(model, device)

    merged = 0
    for _, module in list(model.named_modules()):
        if getattr(module, "lora_A", None) is None or not hasattr(module, "base"):
            continue
        delta = (module.scale * (module.lora_B @ module.lora_A)).to(module.base.weight.dtype)
        module.base.weight.data += delta
        merged += 1
    logger.info("merged %d LoRA layers (rank=%d, alpha=%s, targets=%s)", merged, rank, alpha, targets)

    # Unwrap: replace every LoRALinear with its updated base Linear.
    for qualified, module in list(model.named_modules()):
        if getattr(module, "lora_A", None) is not None and hasattr(module, "base"):
            _replace(model, qualified, module.base)
    after = probe(model, device)
    difference = (before - after).abs().max().item()
    logger.info("probe max |before - after| = %.3e", difference)
    if difference > 0.5:
        raise SystemExit(f"merge is NOT identity (max diff {difference:.3e}) — refusing to save")
    save_transformer(model.cpu(), out_path)
    logger.info("saved full checkpoint: %s", out_path)
    return difference


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge a video LoRA adapter into a full DiT checkpoint.")
    parser.add_argument("--dit", required=True, type=Path, help="Base DiT checkpoint (bundle, dir, or safetensors).")
    parser.add_argument("--adapter", required=True, type=Path, help="Trained LoRA adapter (.safetensors).")
    parser.add_argument("--out", required=True, type=Path, help="Destination full checkpoint (.safetensors).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    merge_lora_into_checkpoint(args.dit, args.adapter, args.out, device=torch.device(args.device))


if __name__ == "__main__":
    main()
