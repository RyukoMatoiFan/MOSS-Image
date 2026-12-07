"""Training-only VideoREPA feature distillation and offline teacher precaching.

VideoREPA aligns an intermediate DiT hidden grid with a frozen video/image
teacher. The projector and loss are used only during training; inference and
validation continue to call the DiT exactly as before.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from training.video_windows import decode_window, probe_clip

logger = logging.getLogger(__name__)

DEFAULT_VJEPA2_MODEL = "facebook/vjepa2-vitl-fpc64-256"
DEFAULT_DINOV2_MODEL = "facebook/dinov2-with-registers-large"
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class RepaProjector(nn.Module):
    """Small fp32 MLP mapping DiT hidden states into the teacher feature space."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 2048) -> None:
        super().__init__()
        if in_dim <= 0 or out_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                f"REPA projector dimensions must be positive, got {in_dim=}, {out_dim=}, {hidden_dim=}."
            )
        # The paper-sized default is 2048. Tiny synthetic tests should not pay
        # for a needlessly wide projector, so the default acts as a cap there.
        width = min(hidden_dim, max(in_dim, out_dim)) if hidden_dim == 2048 else hidden_dim
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(width)
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, out_dim),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project ``[..., in_dim]`` in fp32 for stable TRD/cosine gradients."""

        return self.net(hidden.float())


def align_student_to_teacher_grid(hidden: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
    """Align ``[T_s, h_s, w_s, D]`` student features to ``(T_t, h_t, w_t)``.

    Spatial downsampling uses average pooling when the source dimensions are
    divisible by the target dimensions; otherwise bilinear interpolation is
    used. Time is linearly resampled without mixing spatial locations.
    """

    if hidden.ndim != 4:
        raise ValueError(f"hidden must be [T, h, w, D], got {tuple(hidden.shape)}.")
    if len(target_shape) != 3 or any(int(dim) <= 0 for dim in target_shape):
        raise ValueError(f"target_shape must be positive (T, h, w), got {target_shape}.")
    target_t, target_h, target_w = (int(dim) for dim in target_shape)
    source_t, source_h, source_w = (int(dim) for dim in hidden.shape[:3])
    if (source_t, source_h, source_w) == (target_t, target_h, target_w):
        return hidden

    # [T, h, w, D] -> [T, D, h, w]
    aligned = hidden.permute(0, 3, 1, 2)
    if (source_h, source_w) != (target_h, target_w):
        divisible_downsample = (
            source_h >= target_h
            and source_w >= target_w
            and source_h % target_h == 0
            and source_w % target_w == 0
        )
        if divisible_downsample:
            aligned = F.adaptive_avg_pool2d(aligned, (target_h, target_w))
        else:
            aligned = F.interpolate(
                aligned, size=(target_h, target_w), mode="bilinear", align_corners=False,
            )

    if source_t != target_t:
        if source_t > 1 and target_t == (source_t + 1) // 2:
            # Exact tubelet-2 alignment matching V-JEPA 2's tail-padded pair grouping:
            # e.g. 5 frames -> pairs (0, 1), (2, 3), (4, 4) with centers 0.5, 2.5, 4.0.
            paired = aligned if (source_t % 2 == 0) else torch.cat((aligned, aligned[-1:]), dim=0)
            aligned = paired.reshape(target_t, 2, int(aligned.shape[1]), target_h, target_w).mean(dim=1)
        else:
            # Treat each (channel, h, w) series as an independent 1D signal so the
            # temporal interpolation is strictly linear and never mixes spatial cells.
            feature_dim = int(aligned.shape[1])
            temporal = aligned.permute(1, 2, 3, 0).reshape(feature_dim * target_h * target_w, 1, source_t)
            temporal = F.interpolate(temporal, size=target_t, mode="linear", align_corners=False)
            aligned = temporal.reshape(feature_dim, target_h, target_w, target_t).permute(3, 0, 1, 2)

    return aligned.permute(0, 2, 3, 1).contiguous()


def _chunked_trd_loss(
    z: torch.Tensor,
    f: torch.Tensor,
    margin: float,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Exact TRD hinge loss computed in checkpointed row chunks to bound peak memory."""

    num_tokens = int(z.shape[0])
    z_t = z.transpose(0, 1)
    f_t = f.transpose(0, 1)

    def _chunk_sum(z_chunk: torch.Tensor, f_chunk: torch.Tensor, z_all_t: torch.Tensor, f_all_t: torch.Tensor) -> torch.Tensor:
        rel_z = z_chunk @ z_all_t
        rel_f = f_chunk @ f_all_t
        return F.relu((rel_z - rel_f).abs() - margin).sum()

    total = z.new_zeros(())
    use_ckpt = torch.is_grad_enabled() and z.requires_grad
    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        z_chunk = z[start:end]
        f_chunk = f[start:end]
        if use_ckpt:
            part = checkpoint(_chunk_sum, z_chunk, f_chunk, z_t, f_t, use_reentrant=False)
        else:
            part = _chunk_sum(z_chunk, f_chunk, z_t, f_t)
        total = total + part
    return total / float(num_tokens * num_tokens)


def compute_repa_loss(
    projected: torch.Tensor,
    teacher: torch.Tensor,
    *,
    loss_type: str = "trd",
    margin: float = 0.05,
    cos_weight: float = 0.5,
) -> torch.Tensor:
    """Compute VideoREPA token-relation distillation and/or cosine alignment.

    ``projected`` and ``teacher`` must both be ``[T, h, w, D]``. Token relation
    distillation compares the pairwise spatiotemporal cosine-relation matrices
    with a hinge margin, which is the preferred objective when fine-tuning an
    already pretrained DiT.
    """

    if projected.shape != teacher.shape:
        raise ValueError(
            f"projected and teacher shapes must match after grid alignment, got "
            f"{tuple(projected.shape)} vs {tuple(teacher.shape)}."
        )
    if projected.ndim != 4:
        raise ValueError(f"projected/teacher must be [T, h, w, D], got {tuple(projected.shape)}.")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin must be finite and nonnegative, got {margin}.")
    if loss_type not in {"trd", "cos", "hybrid"}:
        raise ValueError(f"loss_type must be 'trd', 'cos', or 'hybrid', got {loss_type!r}.")
    if loss_type == "hybrid" and not 0.0 <= cos_weight <= 1.0:
        raise ValueError(f"cos_weight must be in [0, 1] for hybrid loss, got {cos_weight}.")

    dim = int(projected.shape[-1])
    z = F.normalize(projected.float().reshape(-1, dim), dim=-1, eps=1e-6)
    f = F.normalize(teacher.float().reshape(-1, dim), dim=-1, eps=1e-6)
    if loss_type == "cos":
        return (1.0 - (z * f).sum(dim=-1)).mean()

    if int(z.shape[0]) > 2048:
        trd_loss = _chunked_trd_loss(z, f, margin)
    else:
        relations_z = z @ z.transpose(0, 1)
        relations_f = f @ f.transpose(0, 1)
        trd_loss = F.relu((relations_z - relations_f).abs() - margin).mean()

    if loss_type == "trd":
        return trd_loss
    cos_loss = (1.0 - (z * f).sum(dim=-1)).mean()
    return (1.0 - cos_weight) * trd_loss + cos_weight * cos_loss


def _imagenet_normalize(frames: torch.Tensor) -> torch.Tensor:
    """Convert decoded ``[-1, 1]`` RGB frames to normalized ``[0, 1]`` space."""

    pixels = (frames.float() + 1.0) * 0.5
    mean = pixels.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = pixels.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (pixels - mean) / std


def _output_last_hidden(output: object) -> torch.Tensor:
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, dict) and "last_hidden_state" in output:
        return output["last_hidden_state"]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError(f"Teacher output does not expose last_hidden_state: {type(output)!r}")


def _teacher_input_dtype(model: nn.Module) -> torch.dtype:
    """Return the teacher's floating parameter dtype (fp32 for parameterless mocks)."""

    model_dtype = getattr(model, "dtype", None)
    if isinstance(model_dtype, torch.dtype):
        return model_dtype
    try:
        parameter = next(model.parameters())
    except StopIteration:
        return torch.float32
    return parameter.dtype if parameter.is_floating_point() else torch.float32


def _model_forward_kwargs(model: nn.Module, preferred: dict[str, object]) -> dict[str, object]:
    """Keep only explicitly supported keyword arguments for simple mocked modules."""

    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError, AttributeError):
        return preferred
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return preferred
    return {key: value for key, value in preferred.items() if key in parameters}


@torch.no_grad()
def _extract_vjepa2_features(
    model: nn.Module,
    frames: torch.Tensor,
    *,
    pixel_height: int,
    pixel_width: int,
    device: torch.device,
) -> torch.Tensor:
    """Run V-JEPA 2 on ``[T, 3, H, W]`` and return ``[T_t, h, w, D]``.

    ``VJEPA2RoPEAttention`` derives 3D RoPE positions from a hardcoded square
    ``crop_size // patch_size`` grid. When ``config.crop_size`` is present and
    the clip uses a different size or aspect ratio (e.g. 320x192 / 192x320),
    resize frames to ``(crop_size, crop_size)`` before encoding so 3D RoPE
    positions stay exact, then bilinearly interpolate the feature grid back to
    ``(pixel_height // 16, pixel_width // 16)``.
    """

    patch_size = int(model.config.patch_size)
    tubelet_size = int(model.config.tubelet_size)
    crop_size = int(getattr(model.config, "crop_size", 0) or 0)
    normalized = _imagenet_normalize(frames)
    if crop_size > 0:
        in_h = crop_size
        in_w = crop_size
        out_h = pixel_height // 16
        out_w = pixel_width // 16
        if tuple(normalized.shape[-2:]) != (in_h, in_w):
            normalized = F.interpolate(normalized, size=(in_h, in_w), mode="bilinear", align_corners=False)
    else:
        in_h = pixel_height
        in_w = pixel_width
        out_h = pixel_height // patch_size
        out_w = pixel_width // patch_size

    inputs = normalized.to(device=device, dtype=_teacher_input_dtype(model)).unsqueeze(0)  # [B, T, C, H, W]
    kwargs = _model_forward_kwargs(model, {"pixel_values_videos": inputs, "skip_predictor": True})
    hidden = _output_last_hidden(model(**kwargs))
    if hidden.ndim != 3 or hidden.shape[0] != 1:
        raise ValueError(f"V-JEPA 2 last_hidden_state must be [1, tokens, D], got {tuple(hidden.shape)}.")

    temporal_tokens = int(frames.shape[0]) // tubelet_size
    grid_h = in_h // patch_size
    grid_w = in_w // patch_size
    expected = temporal_tokens * grid_h * grid_w
    if temporal_tokens < 1 or grid_h < 1 or grid_w < 1 or out_h < 1 or out_w < 1 or int(hidden.shape[1]) != expected:
        raise ValueError(
            f"V-JEPA 2 token count mismatch: got {int(hidden.shape[1])}, expected {expected} "
            f"(T_t={temporal_tokens}, grid={grid_h}x{grid_w}, input={tuple(frames.shape)})."
        )
    features = hidden[0].reshape(temporal_tokens, grid_h, grid_w, int(hidden.shape[-1])).float().cpu()
    if (grid_h, grid_w) != (out_h, out_w):
        features = F.interpolate(
            features.permute(0, 3, 1, 2), size=(out_h, out_w), mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1).contiguous()
    return features


@torch.no_grad()
def _extract_dinov2_features(
    model: nn.Module,
    frames: torch.Tensor,
    *,
    pixel_height: int,
    pixel_width: int,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """Run DINOv2 frame-wise and return patch-grid features ``[T, h, w, D]``."""

    patch_size = int(model.config.patch_size)
    # MOSS packed-latent tokens cover 16x16 source pixels. DINOv2 uses a
    # different patch size (14 for the -with-registers checkpoints), so resize
    # the frame to exactly one teacher patch per latent-token cell.
    grid_h = pixel_height // 16
    grid_w = pixel_width // 16
    if grid_h < 1 or grid_w < 1:
        raise ValueError(f"Pixel grid {pixel_width}x{pixel_height} is too small for 16x16 latent cells.")
    normalized = _imagenet_normalize(frames)
    target_size = (grid_h * patch_size, grid_w * patch_size)
    if tuple(normalized.shape[-2:]) != target_size:
        normalized = F.interpolate(normalized, size=target_size, mode="bilinear", align_corners=False)

    pieces: list[torch.Tensor] = []
    prefix: int | None = None
    for start in range(0, int(normalized.shape[0]), batch_size):
        batch = normalized[start:start + batch_size].to(device=device, dtype=_teacher_input_dtype(model))
        kwargs = _model_forward_kwargs(model, {"pixel_values": batch, "interpolate_pos_encoding": True})
        hidden = _output_last_hidden(model(**kwargs))
        if hidden.ndim != 3:
            raise ValueError(f"DINOv2 last_hidden_state must be [B, tokens, D], got {tuple(hidden.shape)}.")
        if prefix is None:
            prefix = 1 + int(getattr(model.config, "num_register_tokens", 0) or 0)
        expected = int(prefix) + grid_h * grid_w
        if int(hidden.shape[1]) != expected:
            raise ValueError(
                f"DINOv2 token count mismatch: got {int(hidden.shape[1])}, expected {expected} "
                f"(prefix={prefix}, grid={grid_h}x{grid_w})."
            )
        pieces.append(hidden[:, int(prefix):, :].float().cpu())
    tokens = torch.cat(pieces, dim=0)
    return tokens.reshape(int(frames.shape[0]), grid_h, grid_w, int(tokens.shape[-1]))


def _resolve_video_source(source: object, video_root: Path | None) -> Path:
    path = Path(str(source))
    if path.is_file():
        return path
    if video_root is not None:
        candidate = Path(video_root) / path.name
        if candidate.is_file():
            return candidate
        path = candidate
    raise FileNotFoundError(
        f"Source video for REPA precaching is missing: {source!r}"
        + (f" (also tried {path})" if video_root is not None else "")
    )


def _decode_window_end_padded(
    video: Path,
    *,
    start: int,
    frames: int,
    width: int,
    height: int,
    frame_stride: int,
) -> torch.Tensor:
    """Decode a window, repeating the final frame instead of failing at clip end."""

    if frames < 1:
        raise ValueError(f"frames must be positive, got {frames}.")
    total = int(probe_clip(video)[0])
    if start < 0 or start >= total:
        raise ValueError(f"window_start {start} is outside clip of {total} frames: {video}")
    available = total - start
    max_count = 1 + (available - 1) // frame_stride
    request = min(frames, max_count)
    decoded = decode_window(
        video, start, request, width, height, frame_stride=frame_stride, crop_to_aspect=True,
    )
    if int(decoded.shape[0]) != request:
        raise RuntimeError(f"decode_window returned {decoded.shape[0]} frames, expected {request}: {video}")
    if request < frames:
        decoded = torch.cat((decoded, decoded[-1:].repeat(frames - request, 1, 1, 1)), dim=0)
    return decoded


def _decode_vjepa2_window(video: Path, sidecar: dict[str, object]) -> torch.Tensor:
    start = int(sidecar["window_start"])
    frames = int(sidecar["frames"])
    frame_stride = int(sidecar.get("frame_stride", 1))
    width = int(sidecar["width"])
    height = int(sidecar["height"])
    if frame_stride == 2:
        # V-JEPA 2's tubelet size is 2. A stride-2 training window corresponds
        # to twice as many consecutive source frames; at the final valid window
        # exactly one frame may be missing, so repeat the tail instead of failing.
        return _decode_window_end_padded(
            video, start=start, frames=2 * frames, width=width, height=height, frame_stride=1,
        )
    decoded = _decode_window_end_padded(
        video, start=start, frames=frames, width=width, height=height, frame_stride=frame_stride,
    )
    if decoded.shape[0] % 2:
        decoded = torch.cat((decoded, decoded[-1:]), dim=0)
    return decoded


def _decode_dinov2_window(video: Path, sidecar: dict[str, object]) -> torch.Tensor:
    return _decode_window_end_padded(
        video,
        start=int(sidecar["window_start"]),
        frames=int(sidecar["frames"]),
        width=int(sidecar["width"]),
        height=int(sidecar["height"]),
        frame_stride=int(sidecar.get("frame_stride", 1)),
    )


def load_repa_teacher(teacher: str, model_name: str, device: torch.device) -> nn.Module:
    """Load a frozen Hugging Face teacher model (bf16 on bf16-capable CUDA, fp32 otherwise)."""

    from transformers import AutoModel

    use_bf16 = device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModel.from_pretrained(model_name, dtype=dtype)
    model.requires_grad_(False)
    return model.to(device=device, dtype=dtype).eval()


def _shard_fingerprint(
    *,
    teacher: str,
    model_name: str,
    spatial_pool: int,
    sidecar: dict[str, object],
) -> dict[str, str]:
    source_name = Path(str(sidecar.get("source", ""))).name
    return {
        "teacher": str(teacher),
        "model": str(model_name),
        "spatial_pool": str(int(spatial_pool)),
        "source_sig": (
            f"{source_name}:{int(sidecar['window_start'])}:{int(sidecar['frames'])}:"
            f"{int(sidecar.get('frame_stride', 1))}:{int(sidecar['width'])}x{int(sidecar['height'])}"
        ),
    }


def _inspect_existing_repa_shard(path: Path) -> tuple[int, dict[str, str]]:
    with safe_open(str(path), framework="pt") as handle:
        if "repa" not in handle.keys():
            raise KeyError(f"{path} does not contain a 'repa' tensor.")
        shape = tuple(handle.get_slice("repa").get_shape())
        metadata = dict(handle.metadata() or {})
    if len(shape) != 4:
        raise ValueError(f"{path} 'repa' tensor must be [T, h, w, D], got {shape}.")
    return int(shape[-1]), metadata


def precache_repa_features(
    cache: Path,
    out: Path,
    *,
    teacher: str = "vjepa2",
    model_name: str | None = None,
    device: torch.device | str = torch.device("cpu"),
    video_root: Path | None = None,
    spatial_pool: int = 1,
    overwrite: bool = False,
    batch_size: int = 8,
    teacher_model: nn.Module | None = None,
) -> dict[str, object]:
    """Precache frozen teacher features for every shard in a video latent cache.

    The output directory mirrors shard filenames and stores one bf16 tensor
    named ``repa`` with shape ``[T_t, h_t, w_t, D_t]``. Existing output shards
    are skipped unless ``overwrite`` is true.
    """

    cache = Path(cache)
    out = Path(out)
    device = torch.device(device)
    if teacher not in {"vjepa2", "dinov2"}:
        raise ValueError(f"teacher must be 'vjepa2' or 'dinov2', got {teacher!r}.")
    if spatial_pool < 1:
        raise ValueError(f"spatial_pool must be >= 1, got {spatial_pool}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if cache.resolve() == out.resolve():
        raise ValueError("REPA output must be a separate directory from the latent cache.")
    index_path = cache / "index.jsonl"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing video cache index: {index_path}")
    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if not rows:
        raise ValueError(f"Empty video cache index: {index_path}")
    out.mkdir(parents=True, exist_ok=True)

    model_name = model_name or (DEFAULT_VJEPA2_MODEL if teacher == "vjepa2" else DEFAULT_DINOV2_MODEL)
    model = teacher_model
    processed = 0
    skipped = 0
    feature_dim: int | None = None
    for row_index, row in enumerate(rows, start=1):
        filename = str(row["file"])
        sidecar_path = cache / f"{filename}.json"
        if not sidecar_path.is_file():
            raise FileNotFoundError(f"Missing video shard sidecar: {sidecar_path}")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        expected_meta = _shard_fingerprint(
            teacher=teacher, model_name=model_name, spatial_pool=spatial_pool, sidecar=sidecar,
        )
        output_path = out / filename
        if output_path.is_file() and not overwrite:
            shard_dim, existing_meta = _inspect_existing_repa_shard(output_path)
            if existing_meta != expected_meta:
                raise ValueError(
                    f"Existing REPA shard {output_path} metadata {existing_meta} does not match "
                    f"requested {expected_meta}; pass --overwrite or choose a new --out directory."
                )
            if feature_dim is not None and feature_dim != shard_dim:
                raise ValueError(
                    f"Inconsistent REPA feature dimension in existing shard {filename}: "
                    f"{shard_dim}, expected {feature_dim}."
                )
            feature_dim = shard_dim
            skipped += 1
            continue

        if model is None:
            logger.info("loading %s teacher %s on %s", teacher, model_name, device)
            model = load_repa_teacher(teacher, model_name, device)
        video = _resolve_video_source(sidecar.get("source", ""), video_root)
        pixel_width = int(sidecar["width"])
        pixel_height = int(sidecar["height"])
        if teacher == "vjepa2":
            frames = _decode_vjepa2_window(video, sidecar)
            features = _extract_vjepa2_features(
                model, frames, pixel_height=pixel_height, pixel_width=pixel_width, device=device,
            )
        else:
            frames = _decode_dinov2_window(video, sidecar)
            features = _extract_dinov2_features(
                model, frames, pixel_height=pixel_height, pixel_width=pixel_width,
                device=device, batch_size=batch_size,
            )

        if spatial_pool > 1:
            if int(features.shape[1]) % spatial_pool != 0 or int(features.shape[2]) % spatial_pool != 0:
                raise ValueError(
                    f"spatial_pool={spatial_pool} must evenly divide teacher feature grid "
                    f"{int(features.shape[1])}x{int(features.shape[2])} for {filename}."
                )
            pooled = features.permute(0, 3, 1, 2)  # [T, D, h, w]
            pooled = F.avg_pool2d(pooled, kernel_size=spatial_pool, stride=spatial_pool)
            features = pooled.permute(0, 2, 3, 1).contiguous()
        if features.ndim != 4:
            raise RuntimeError(f"Teacher features must be [T, h, w, D], got {tuple(features.shape)}.")
        shard_dim = int(features.shape[-1])
        if feature_dim is not None and feature_dim != shard_dim:
            raise ValueError(
                f"Inconsistent REPA feature dimension in {filename}: {shard_dim}, expected {feature_dim}."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(f"{output_path.name}.tmp")
        save_file({"repa": features.to(torch.bfloat16).contiguous()}, str(tmp_path), metadata=expected_meta)
        os.replace(tmp_path, output_path)
        feature_dim = shard_dim
        processed += 1
        if row_index % 25 == 0 or row_index == len(rows):
            logger.info("REPA precache %d/%d shards (processed=%d, skipped=%d)", row_index, len(rows), processed, skipped)

    if feature_dim is None:
        # This can only happen when every row was resume-skipped and an earlier
        # output shard was removed concurrently; make the failure explicit.
        raise RuntimeError("Could not determine REPA teacher feature dimension.")
    meta: dict[str, object] = {
        "teacher": teacher,
        "model": model_name,
        "feature_dim": feature_dim,
        "spatial_pool": int(spatial_pool),
        "num_shards": len(rows),
        "source_cache": str(cache),
        "processed_shards": processed,
        "skipped_shards": skipped,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote REPA cache metadata to %s", out / "meta.json")
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Precache VideoREPA teacher features for MOSS-Image video training.")
    parser.add_argument("--cache", required=True, type=Path, help="Existing video_precache output directory.")
    parser.add_argument("--out", required=True, type=Path, help="Separate output directory for REPA feature shards.")
    parser.add_argument("--teacher", choices=["vjepa2", "dinov2"], default="vjepa2")
    parser.add_argument("--model", dest="model_name", default=None,
                        help=f"Teacher checkpoint (defaults: {DEFAULT_VJEPA2_MODEL} or {DEFAULT_DINOV2_MODEL}).")
    parser.add_argument("--video-root", type=Path, default=None,
                        help="Fallback directory used when a sidecar source path does not exist locally.")
    parser.add_argument("--spatial-pool", type=int, default=1,
                        help="Optional integer 2D average-pooling factor for teacher features (2 saves ~4x disk).")
    parser.add_argument("--batch-size", type=int, default=8, help="Frame batch size for frame-wise teachers.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute shards that already exist.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    precache_repa_features(
        args.cache,
        args.out,
        teacher=args.teacher,
        model_name=args.model_name,
        device=torch.device(args.device),
        video_root=args.video_root,
        spatial_pool=args.spatial_pool,
        overwrite=args.overwrite,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
