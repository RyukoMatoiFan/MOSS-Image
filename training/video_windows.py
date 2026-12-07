"""Clip probing, window sampling, and motion filtering on decord.

A window is ``frames`` consecutive frames of a clip, resized onto the
``fit_dimensions`` grid (multiple of 16). Quasi-static windows are dropped by a
mean absolute pixel-difference threshold that should be calibrated over ~50 real
windows.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch

from training.latents import fit_dimensions


@dataclass
class Window:
    """One decoded, resized training window."""

    frames: torch.Tensor  # [T, 3, H, W] float in [-1, 1]
    start: int
    height: int
    width: int
    motion: float

    @property
    def num_frames(self) -> int:
        return int(self.frames.shape[0])


def _probe_clip_cv2(path: Path) -> tuple[int, int, int, float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open clip: {path}")
    try:
        total = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video metadata ({total}x{width}x{height}) for {path}")
        return total, width, height, fps
    finally:
        cap.release()


def _decode_frames_cv2(path: Path, start: int, frames: int, frame_stride: int):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open clip: {path}")
    try:
        total = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        span = 1 + (frames - 1) * frame_stride if frames > 0 else 0
        if start < 0 or start + span > total:
            raise ValueError(f"Window [{start}, {start + span}) outside clip of {total} frames: {path}")
        if frames == 0:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))
        selected = []
        for idx in range(span):
            if idx % frame_stride == 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Failed to read frame {start + idx} from {path}")
                selected.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            else:
                if not cap.grab():
                    raise RuntimeError(f"Failed to seek frame {start + idx} from {path}")
        return np.stack(selected, axis=0)
    finally:
        cap.release()


def probe_clip(path: Path) -> tuple[int, int, int, float]:
    """Return ``(frame_count, width, height, avg_fps)`` via decord or OpenCV."""

    try:
        import decord
    except ImportError:
        return _probe_clip_cv2(path)

    reader = decord.VideoReader(str(path), num_threads=2)
    return len(reader), reader[0].shape[1], reader[0].shape[0], float(reader.get_avg_fps())


def motion_score(frames: torch.Tensor) -> float:
    """Mean absolute difference of consecutive frames; ``frames`` is [T, 3, H, W] in [-1, 1]."""

    if frames.shape[0] < 2:
        return 0.0
    diffs = (frames[1:] - frames[:-1]).abs().mean(dim=(1, 2, 3))
    return float(diffs.mean())


def has_shot_cut(frames: torch.Tensor, max_cut_ratio: float, min_cut_diff: float = 0.24) -> bool:
    """Detect an abrupt shot cut inside a window (``frames`` in ``[-1, 1]``).

    Flags a window when the largest consecutive frame delta exceeds both
    ``min_cut_diff`` (~0.12 in ``[0, 1]`` pixel space) and ``max_cut_ratio``
    times the median consecutive delta.
    """

    if frames.shape[0] < 3 or max_cut_ratio <= 0:
        return False
    diffs = (frames[1:] - frames[:-1]).abs().mean(dim=(1, 2, 3))
    peak = float(diffs.max())
    if peak <= min_cut_diff:
        return False
    baseline = max(float(diffs.median()), 0.02)
    return peak > max_cut_ratio * baseline


def start_luma(frames: torch.Tensor) -> float:
    """Mean brightness of the first frame mapped from ``[-1, 1]`` to ``[0, 1]``."""

    if frames.shape[0] < 1:
        return 0.0
    return float((frames[0].mean().item() + 1.0) * 0.5)


def parse_aspect_buckets(spec: str) -> list[tuple[int, int]]:
    """Parse ``\"256x256,320x192\"`` into positive 16-aligned ``(width, height)`` buckets."""

    buckets: list[tuple[int, int]] = []
    for raw_part in spec.split(","):
        part = raw_part.strip().lower()
        if not part:
            continue
        pieces = part.split("x")
        if len(pieces) != 2:
            raise ValueError(f"Invalid aspect bucket {raw_part!r}; expected WIDTHxHEIGHT.")
        try:
            width, height = int(pieces[0]), int(pieces[1])
        except ValueError as exc:
            raise ValueError(f"Invalid aspect bucket {raw_part!r}; dimensions must be integers.") from exc
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError(f"Aspect bucket dimensions must be positive multiples of 16, got {width}x{height}.")
        buckets.append((width, height))
    if not buckets:
        raise ValueError("At least one aspect bucket is required.")
    return buckets


def select_aspect_bucket(src_width: int, src_height: int, buckets: list[tuple[int, int]]) -> tuple[int, int]:
    """Choose the bucket whose aspect ratio is closest in log-ratio space."""

    if src_width <= 0 or src_height <= 0:
        raise ValueError(f"Source dimensions must be positive, got {src_width}x{src_height}.")
    if not buckets:
        raise ValueError("At least one aspect bucket is required.")
    source_ratio = src_width / src_height
    return min(buckets, key=lambda bucket: abs(math.log(source_ratio / (bucket[0] / bucket[1]))))


def decode_window(
    path: Path, start: int, frames: int, width: int, height: int, *, frame_stride: int = 1,
    crop_to_aspect: bool = False
) -> torch.Tensor:
    """Decode ``frames`` frames from ``start`` spaced by ``frame_stride`` and resize.

    When ``crop_to_aspect`` is true, resize preserving aspect ratio to cover the
    target rectangle and center-crop; otherwise resize directly to the target.
    Returns ``[T, 3, H, W]`` float in ``[-1, 1]``.
    """

    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
    try:
        import decord
    except ImportError:
        batch = _decode_frames_cv2(path, start, frames, frame_stride)
    else:
        reader = decord.VideoReader(str(path), num_threads=2)
        total = len(reader)
        span = 1 + (frames - 1) * frame_stride if frames > 0 else 0
        if start < 0 or start + span > total:
            raise ValueError(f"Window [{start}, {start + span}) outside clip of {total} frames: {path}")
        indices = [start + i * frame_stride for i in range(frames)]
        batch = reader.get_batch(indices).asnumpy()  # [T, H, W, 3] uint8
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    if crop_to_aspect:
        src_height, src_width = tensor.shape[-2:]
        scale = max(height / src_height, width / src_width)
        resized_height = max(height, int(math.ceil(src_height * scale)))
        resized_width = max(width, int(math.ceil(src_width * scale)))
        if tensor.shape[-2:] != (resized_height, resized_width):
            tensor = torch.nn.functional.interpolate(
                tensor, size=(resized_height, resized_width), mode="bilinear", align_corners=False
            )
        top = (resized_height - height) // 2
        left = (resized_width - width) // 2
        tensor = tensor[..., top:top + height, left:left + width]
    elif tensor.shape[-2:] != (height, width):
        tensor = torch.nn.functional.interpolate(
            tensor, size=(height, width), mode="bilinear", align_corners=False
        )
    return tensor


def sample_windows(path: Path, *, frames: int = 13, max_pixels: int, windows_per_clip: int = 2,
                   static_threshold: float = 0.005, rng: random.Random | None = None,
                   min_frames: int | None = None, keep_static: bool = False,
                   frame_stride: int = 1, max_cut_ratio: float | None = None,
                   min_start_luma: float = 0.0,
                   buckets: list[tuple[int, int]] | None = None) -> list[Window]:
    """Sample random windows from one clip, filtering by motion.

    Args:
        path: Video file.
        frames: Frames per window. 13 and 17 match the Wan causal contract exactly
            (``1 + (T - 1) // 4`` latent frames without a truncated tail; 16 would
            waste the last 3 frames); 1 turns clips into an image-warmup corpus.
        max_pixels: Pixel budget for :func:`training.latents.fit_dimensions`.
        windows_per_clip: How many windows to draw.
        static_threshold: Motion-score cutoff. By default windows BELOW it are
            dropped (quasi-static); with ``keep_static`` only windows below it are
            KEPT (useful for static-video warmup). Calibrate on ~50 real windows;
            0.005 is a placeholder.
        rng: Seeded RNG for reproducible window starts.
        min_frames: Clips shorter than this are skipped entirely.
        keep_static: Invert the filter — keep only quasi-static windows.
        frame_stride: Source-frame step between consecutive sampled frames (>= 1).
        buckets: Optional fixed ``(width, height)`` aspect buckets. When present,
            the nearest aspect bucket is cover-cropped instead of using the
            aspect-preserving ``fit_dimensions`` rectangle.

    Returns:
        Selected windows (may be fewer than requested, possibly none).
    """

    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
    rng = rng or random.Random()
    total, src_width, src_height, _ = probe_clip(path)
    span = 1 + (frames - 1) * frame_stride if frames > 0 else 0
    needed = max(min_frames or 0, span)
    if total < needed:
        return []
    if buckets is None:
        width, height = fit_dimensions(src_width, src_height, max_pixels)
        crop_to_aspect = False
    else:
        width, height = select_aspect_bucket(src_width, src_height, buckets)
        crop_to_aspect = True
    results: list[Window] = []
    last_start = total - span
    for _ in range(windows_per_clip):
        start = rng.randint(0, max(last_start, 0))
        tensor = decode_window(
            path, start, frames, width, height, frame_stride=frame_stride,
            crop_to_aspect=crop_to_aspect,
        )
        score = motion_score(tensor)
        if frames >= 2 and (score < static_threshold) != keep_static:
            continue  # single-frame windows are the image-warmup corpus — no motion filter
        if max_cut_ratio is not None and has_shot_cut(tensor, max_cut_ratio):
            continue
        if min_start_luma > 0.0 and start_luma(tensor) < min_start_luma:
            continue
        results.append(Window(frames=tensor, start=start, height=height, width=width, motion=score))
    return results
