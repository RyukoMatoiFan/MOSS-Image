"""Tests for per-frame video RoPE time coordinates."""

from __future__ import annotations

import torch

from training.video_rope import frame_times_a2, rope_coordinates_video


def _frames_to_grids(num_frames: int, grid: int, num_refs: int) -> list[tuple[int, int, int]]:
    return [(0, grid, grid)] * num_frames + [(index + 1, grid, grid) for index in range(num_refs)]


def test_default_matches_reference() -> None:
    from training.model import rope_coordinates

    images = [(0, 4, 6), (1, 4, 6)]
    expected = rope_coordinates(images, 17, torch.device("cpu"))
    actual = rope_coordinates_video(images, 17, torch.device("cpu"))
    assert torch.equal(actual, expected)


def test_a2_preserves_text_to_image_signs() -> None:
    frames, refs, text_length, grid = 16, 1, 40, 8
    images = _frames_to_grids(frames, grid, refs)
    times = frame_times_a2(frames, text_length, refs)
    coords = rope_coordinates_video(images, text_length, torch.device("cpu"), times)
    image_t = coords[: frames * grid * grid + refs * grid * grid, 1]
    text_t = coords[-text_length:, 1]
    distances = image_t.unsqueeze(0) - text_t.unsqueeze(1)
    assert (distances > 0).all(), "text->image t-distances must stay positive under A2"


def test_a2_frame_distances_zero_to_t_minus_one() -> None:
    frames, refs, text_length, grid = 16, 1, 40, 8
    tokens = grid * grid
    images = _frames_to_grids(frames, grid, refs)
    times = frame_times_a2(frames, text_length, refs)
    coords = rope_coordinates_video(images, text_length, torch.device("cpu"), times)
    frame_t = [coords[k * tokens, 1].item() for k in range(frames)]
    assert frame_t == [float(text_length + k) for k in range(frames)]
    ref_t = coords[frames * tokens, 1].item()
    assert ref_t == float(text_length), "reference frame keeps the pretrain t"
