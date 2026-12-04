"""Clip probing, window sampling, and motion filtering on decord.

A window is ``frames`` consecutive frames of a clip, resized onto the
``fit_dimensions`` grid (multiple of 16). Quasi-static windows are dropped by a
mean absolute pixel-difference threshold that should be calibrated over ~50 real
windows.
"""

from __future__ import annotations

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


def probe_clip(path: Path) -> tuple[int, int, int, float]:
    """Return ``(frame_count, width, height, avg_fps)`` via decord."""

    import decord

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


def decode_window(
    path: Path, start: int, frames: int, width: int, height: int, *, frame_stride: int = 1
) -> torch.Tensor:
    """Decode ``frames`` frames from ``start`` spaced by ``frame_stride`` and resize.

    Returns ``[T, 3, H, W]`` float in ``[-1, 1]``.
    """

    import decord

    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
    reader = decord.VideoReader(str(path), num_threads=2)
    total = len(reader)
    span = 1 + (frames - 1) * frame_stride if frames > 0 else 0
    if start < 0 or start + span > total:
        raise ValueError(f"Window [{start}, {start + span}) outside clip of {total} frames: {path}")
    indices = [start + i * frame_stride for i in range(frames)]
    batch = reader.get_batch(indices).asnumpy()  # [T, H, W, 3] uint8
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    if tensor.shape[-2:] != (height, width):
        tensor = torch.nn.functional.interpolate(
            tensor, size=(height, width), mode="bilinear", align_corners=False
        )
    return tensor


def sample_windows(path: Path, *, frames: int = 13, max_pixels: int, windows_per_clip: int = 2,
                   static_threshold: float = 0.005, rng: random.Random | None = None,
                   min_frames: int | None = None, keep_static: bool = False,
                   frame_stride: int = 1, max_cut_ratio: float | None = None,
                   min_start_luma: float = 0.0) -> list[Window]:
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
    width, height = fit_dimensions(src_width, src_height, max_pixels)
    results: list[Window] = []
    last_start = total - span
    for _ in range(windows_per_clip):
        start = rng.randint(0, max(last_start, 0))
        tensor = decode_window(path, start, frames, width, height, frame_stride=frame_stride)
        score = motion_score(tensor)
        if frames >= 2 and (score < static_threshold) != keep_static:
            continue  # single-frame windows are the image-warmup corpus — no motion filter
        if max_cut_ratio is not None and has_shot_cut(tensor, max_cut_ratio):
            continue
        if min_start_luma > 0.0 and start_luma(tensor) < min_start_luma:
            continue
        results.append(Window(frames=tensor, start=start, height=height, width=width, motion=score))
    return results
