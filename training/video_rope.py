"""Per-frame ``t`` coordinates for MOSS-Image video RoPE.

Pretraining gives every image token the constant ``t = text_length`` while text
tokens occupy ``t = 0..text_length-1``. Scheme A2 extends video target frames
to ``t = text_length + k`` for frame ``k``:

* text -> image distances stay positive (pretrain prior is preserved);
* the only new non-zero t-distances are frame -> frame, ranging 0..T-1.

Reference frames (``r >= 1``) keep ``t = text_length`` so the first-frame
reference stays indistinguishable from a normal image reference.
"""

from __future__ import annotations

import torch


def rope_coordinates_video(images: list[tuple[int, int, int]], text_length: int,
                            device: torch.device, frame_t: list[int] | None = None) -> torch.Tensor:
    """Build ``(r, t, h, w)`` coordinates with per-grid time.

    Args:
        images: ``(reference_index, height, width)`` grids, target frames first
            with ``reference_index == 0``, references after with ``r >= 1``.
        text_length: Number of real text tokens (at least 1).
        device: Device of the returned tensor.
        frame_t: Optional per-grid ``t`` override, aligned with ``images``.
            Targets get ``text_length + k`` under scheme A2; references default
            to ``text_length``. When ``None`` the output matches the original
            ``rope_coordinates`` exactly.

    Returns:
        Float tensor ``[image_tokens + text_length, 4]``.
    """

    
    from training.model import rope_coordinates

    if frame_t is None:
        return rope_coordinates(images, text_length, device)
    if len(frame_t) != len(images):
        raise ValueError(f"frame_t has {len(frame_t)} entries for {len(images)} grids.")
    parts: list[torch.Tensor] = []
    for (reference_index, height, width), t_value in zip(images, frame_t):
        rows, cols = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        grid = torch.stack(
            (
                torch.full_like(rows, reference_index),
                torch.full_like(rows, t_value),
                rows,
                cols,
            ),
            -1,
        ).flatten(0, 1).float()
        grid[:, 2] -= (height - 1) / 2
        grid[:, 3] -= (width - 1) / 2
        parts.append(grid)
    text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
    text[:, 1] = torch.arange(text_length, device=device)
    return torch.cat((*parts, text), 0)


def frame_times_a2(num_frames: int, text_length: int, num_refs: int = 1) -> list[int]:
    """Scheme A2 times: ``text_length + k`` for targets, ``text_length`` for refs."""

    return [text_length + k for k in range(num_frames)] + [text_length] * num_refs
