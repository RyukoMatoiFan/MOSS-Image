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


def decode_window(path: Path, start: int, frames: int, width: int, height: int) -> torch.Tensor:
    """Decode ``frames`` frames from ``start`` and resize to ``width x height``.

    Returns ``[T, 3, H, W]`` float in ``[-1, 1]``.
    """

    import decord

    reader = decord.VideoReader(str(path), num_threads=2)
    total = len(reader)
    if start < 0 or start + frames > total:
        raise ValueError(f"Window [{start}, {start + frames}) outside clip of {total} frames: {path}")
    batch = reader.get_batch(list(range(start, start + frames))).asnumpy()  # [T, H, W, 3] uint8
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    if tensor.shape[-2:] != (height, width):
        tensor = torch.nn.functional.interpolate(
            tensor, size=(height, width), mode="bilinear", align_corners=False
        )
    return tensor


def sample_windows(path: Path, *, frames: int = 13, max_pixels: int, windows_per_clip: int = 2,
                   static_threshold: float = 0.005, rng: random.Random | None = None,
                   min_frames: int | None = None, keep_static: bool = False) -> list[Window]:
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

    Returns:
        Selected windows (may be fewer than requested, possibly none).
    """

    rng = rng or random.Random()
    total, src_width, src_height, _ = probe_clip(path)
    needed = min_frames or frames
    if total < needed:
        return []
    width, height = fit_dimensions(src_width, src_height, max_pixels)
    results: list[Window] = []
    last_start = total - frames
    for _ in range(windows_per_clip):
        start = rng.randint(0, max(last_start, 0))
        tensor = decode_window(path, start, frames, width, height)
        score = motion_score(tensor)
        if frames >= 2 and (score < static_threshold) != keep_static:
            continue  # single-frame windows are the image-warmup corpus — no motion filter
        results.append(Window(frames=tensor, start=start, height=height, width=width, motion=score))
    return results
