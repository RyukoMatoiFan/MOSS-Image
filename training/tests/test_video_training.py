"""Self-contained synthetic unit tests for MOSS-Image video training and sampling."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

import training.video_repa as video_repa
from training.fused_adafactor import FusedAdafactor
from training.model import MOSSImageTransformer
from training.schedule import shifted_grid
from training.sample_video import build_df_sigma_schedule, build_video_sigmas, sample_video
from training.train_video import sample_pyoco_noise, train
from training.video_align_vae import alignment_diagnostics, build_aligned_io_weights, fit_ridge_alignment
from training.video_merge_lora_full import merge_lora_into_checkpoint
from training.video_model import load_video_checkpoint, video_forward
from training.weights import save_transformer


def _tiny_video_dit(
    *,
    latent_channels: int = 64,
    num_layers: int = 2,
    dtype: torch.dtype = torch.float32,
    gradient_checkpointing: bool = False,
) -> MOSSImageTransformer:
    return MOSSImageTransformer(
        dim=32,
        ffn_dim=64,
        num_heads=4,
        num_layers=num_layers,
        text_dim=16,
        freq_dim=8,
        latent_channels=latent_channels,
        gradient_checkpointing=gradient_checkpointing,
    ).to(dtype)


def _write_synthetic_cache(
    cache_dir: Path,
    *,
    latent_channels: int,
    frames: int = 3,
    grid: int = 2,
    num_clips: int = 2,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(42)
    rows = []
    for idx in range(num_clips):
        latents = torch.randn(frames, latent_channels, grid, grid, generator=gen, dtype=torch.bfloat16)
        ref = latents[0].clone()
        context = torch.randn(4, 16, generator=gen, dtype=torch.bfloat16)
        name = f"{idx:06d}_00.safetensors"
        save_file({"latents": latents, "ref": ref, "context": context}, str(cache_dir / name))
        rows.append({"file": name, "latent": list(latents.shape), "latent_channels": latent_channels})
    empty = torch.randn(3, 16, generator=gen, dtype=torch.bfloat16)
    save_file({"context": empty}, str(cache_dir / "empty.safetensors"))
    (cache_dir / "index.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("latent_channels", [64, 128])
@pytest.mark.parametrize("use_ref", [False, True])
def test_video_forward_shapes_and_gradients(latent_channels: int, use_ref: bool) -> None:
    torch.manual_seed(0)
    model = _tiny_video_dit(latent_channels=latent_channels).train()
    noisy = torch.randn(3, latent_channels, 2, 2, requires_grad=True)
    context = torch.randn(5, 16)
    timestep = torch.tensor([500.0])
    ref = torch.randn(latent_channels, 2, 2) if use_ref else None

    out = video_forward(model, noisy, context, timestep, ref=ref)
    assert out.shape == (3, latent_channels, 2, 2)
    assert torch.isfinite(out).all()

    out.square().mean().backward()
    assert noisy.grad is not None and torch.isfinite(noisy.grad).all()
    assert model.video_embedder.weight.grad is not None and model.video_embedder.weight.grad.abs().sum() > 0
    assert model.final_linear_video.weight.grad is not None and model.final_linear_video.weight.grad.abs().sum() > 0
    assert model.layers[0].proj.q.weight.grad is not None


def test_bf16_fused_adafactor_updates_weights() -> None:
    """Ensure FusedAdafactor at lr=1e-4 updates >50% of bf16 weights (no bf16 underflow)."""

    torch.manual_seed(1)
    model = _tiny_video_dit(latent_channels=64, dtype=torch.bfloat16).train()
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    optimizer = FusedAdafactor(model.named_parameters(), lr=1e-4, weight_decay=0.01).install_hooks()

    for step in range(10):
        noisy = torch.randn(2, 64, 2, 2, dtype=torch.bfloat16)
        context = torch.randn(4, 16, dtype=torch.bfloat16)
        target = torch.randn(2, 64, 2, 2, dtype=torch.bfloat16)
        timestep = torch.tensor([200.0 + step * 50.0])

        optimizer.begin_step()
        optimizer.set_step_enabled(True)
        pred = video_forward(model, noisy, context, timestep)
        torch.nn.functional.mse_loss(pred.float(), target.float()).backward()
        optimizer.finish_backward()

    optimizer.close()
    total_elems = 0
    changed_elems = 0
    for name, param in model.named_parameters():
        diff = param.detach() != before[name]
        total_elems += param.numel()
        changed_elems += int(diff.sum().item())
    fraction_changed = changed_elems / total_elems
    assert fraction_changed > 0.5, f"Only {fraction_changed:.3f} of bf16 weights updated (underflow?)"


@pytest.mark.parametrize("steps", [5, 10, 25])
@pytest.mark.parametrize("shift", [1.0, 5.0])
def test_sample_video_sigma_schedule_and_forward(steps: int, shift: float) -> None:
    sigmas = build_video_sigmas(steps, shift=shift)
    assert sigmas[-1].item() == 0.0
    assert len(sigmas) == steps + 1
    assert torch.all(sigmas[:-1] > sigmas[1:])

    train_grid = shifted_grid(1000, 1.0)
    for val in sigmas[:-1]:
        assert torch.isclose(train_grid, val, atol=1e-6).any(), f"sigma {val} not on training grid"

    model = _tiny_video_dit(latent_channels=128, dtype=torch.bfloat16).eval()
    prompt_ctx = torch.randn(4, 16, dtype=torch.bfloat16)
    empty_ctx = torch.randn(3, 16, dtype=torch.bfloat16)
    out = sample_video(
        model,
        prompt_ctx,
        empty_ctx,
        frames=3,
        grid=2,
        steps=5,
        cfg=2.0,
        shift=shift,
        device=torch.device("cpu"),
    )
    assert out.shape == (3, 128, 2, 2)
    assert torch.isfinite(out).all()


def test_pyoco_correlated_noise_statistics() -> None:
    gen = torch.Generator().manual_seed(7)
    alpha = 0.6
    noise = sample_pyoco_noise(
        (256, 4, 32, 4, 4),
        alpha,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
    )
    # Per-frame marginal variance is 1.0
    frame_var = noise.var(dim=(0, 2, 3, 4))
    torch.testing.assert_close(frame_var, torch.ones(4), atol=0.05, rtol=0.05)

    # Cross-frame correlation between distinct frames equals alpha^2
    f0 = noise[:, 0].flatten()
    f1 = noise[:, 1].flatten()
    f2 = noise[:, 2].flatten()
    corr_01 = float((f0 * f1).mean() / (f0.std() * f1.std()))
    corr_02 = float((f0 * f2).mean() / (f0.std() * f2.std()))
    expected = alpha * alpha
    assert corr_01 == pytest.approx(expected, abs=0.03)
    assert corr_02 == pytest.approx(expected, abs=0.03)


def test_video_align_vae_identity_and_r2() -> None:
    torch.manual_seed(11)
    n, d_wan, d_flux, dim = 512, 16, 32, 24
    true_w2f = torch.randn(d_flux, d_wan) * 0.5
    true_b2f = torch.randn(d_flux) * 0.2
    true_f2w = torch.linalg.pinv(true_w2f)

    z_wan = torch.randn(n, d_wan)
    z_flux = z_wan @ true_w2f.T + true_b2f

    w2f_w, w2f_b = fit_ridge_alignment(z_wan, z_flux, ridge=1e-6)
    diag = alignment_diagnostics(z_wan, z_flux, w2f_w, w2f_b)
    assert diag["r2"] > 0.99

    f2w_w, _ = fit_ridge_alignment(z_flux, z_wan, ridge=1e-6)

    orig_embed = torch.nn.Linear(d_flux, dim)
    orig_head = torch.nn.Linear(dim, d_flux, bias=False)
    aligned = build_aligned_io_weights(
        orig_embed.weight.detach(),
        orig_embed.bias.detach(),
        orig_head.weight.detach(),
        w2f_w,
        w2f_b,
        f2w_w,
    )
    assert aligned["video_embedder.weight"].shape == (dim, d_wan)
    assert aligned["video_embedder.bias"].shape == (dim,)
    assert aligned["final_linear_video.weight"].shape == (d_wan, dim)

    z_test = torch.randn(10, d_wan)
    mapped_flux = z_test @ w2f_w.T + w2f_b
    new_out = z_test @ aligned["video_embedder.weight"].T + aligned["video_embedder.bias"]
    orig_out = orig_embed(mapped_flux)
    torch.testing.assert_close(new_out, orig_out, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="VideoBlockRingOffloader requires CUDA")
@pytest.mark.parametrize("accum", [1, 2])
def test_video_block_ring_offloader_accum_cuda(accum: int) -> None:
    from training.video_block_swap import VideoBlockRingOffloader

    torch.manual_seed(17)
    device = torch.device("cuda")
    model = _tiny_video_dit(
        latent_channels=64, num_layers=6, dtype=torch.bfloat16, gradient_checkpointing=True
    )
    saved_layers = model.layers
    model.layers = torch.nn.ModuleList()
    model.to(device)
    model.layers = saved_layers
    model.offloader = VideoBlockRingOffloader(model.layers, device, blocks_to_swap=4, ring_size=2)
    model.train()

    before = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
    }
    optimizer = FusedAdafactor(
        model.named_parameters(),
        lr=1e-3,
        weight_decay=0.0,
        state_device=device,
        gradient_accumulation_device="cpu" if accum > 1 else "device",
    ).install_hooks()

    optimizer.begin_step()
    for micro in range(accum):
        optimizer.set_step_enabled(micro == accum - 1)
        model.offloader.begin_forward()
        noisy = torch.randn(2, 64, 2, 2, device=device, dtype=torch.bfloat16)
        context = torch.randn(4, 16, device=device, dtype=torch.bfloat16)
        timestep = torch.tensor([500.0], device=device)
        pred = video_forward(model, noisy, context, timestep)
        loss = pred.float().square().mean()
        (loss / accum).backward()
    optimizer.finish_backward()
    model.offloader.offload_all()
    optimizer.close()

    # Check swapped blocks were updated on CPU too
    swapped_changed = 0
    swapped_total = 0
    for idx in model.offloader.swapped_indices:
        for sub_name, param in model.layers[idx].named_parameters():
            full_name = f"layers.{idx}.{sub_name}"
            swapped_total += param.numel()
            swapped_changed += int((param.detach().cpu() != before[full_name]).sum().item())
    assert swapped_changed / swapped_total > 0.4


def test_load_video_checkpoint_preserves_128_and_reinit_64(tmp_path: Path) -> None:
    torch.manual_seed(3)
    base = _tiny_video_dit(latent_channels=128, dtype=torch.bfloat16)
    base_path = tmp_path / "base_128.safetensors"
    save_transformer(base, base_path)

    # 128-ch load preserves exact I/O weights
    loaded_128 = load_video_checkpoint(base_path, latent_channels=128, dtype=torch.bfloat16)
    assert torch.equal(loaded_128.video_embedder.weight, base.video_embedder.weight)
    assert torch.equal(loaded_128.final_linear_video.weight, base.final_linear_video.weight)

    # 64-ch load re-initializes I/O while preserving blocks; optional io_init overrides I/O
    io_path = tmp_path / "aligned_io.safetensors"
    aligned_tensors = {
        "video_embedder.weight": torch.randn(32, 64),
        "video_embedder.bias": torch.randn(32),
        "final_linear_video.weight": torch.randn(64, 32),
    }
    save_file(aligned_tensors, str(io_path))
    loaded_64 = load_video_checkpoint(base_path, latent_channels=64, dtype=torch.bfloat16, io_init=io_path)
    assert loaded_64.latent_channels == 64
    assert torch.equal(loaded_64.video_embedder.weight, aligned_tensors["video_embedder.weight"].bfloat16())
    assert torch.equal(loaded_64.layers[0].proj.q.weight, base.layers[0].proj.q.weight)


@pytest.mark.parametrize("latent_channels", [64, 128])
def test_train_smoke_lora_and_merge(tmp_path: Path, latent_channels: int) -> None:
    torch.manual_seed(5)
    base = _tiny_video_dit(latent_channels=128, dtype=torch.bfloat16)
    dit_path = tmp_path / "base.safetensors"
    save_transformer(base, dit_path)

    cache_dir = tmp_path / f"cache_{latent_channels}"
    _write_synthetic_cache(cache_dir, latent_channels=latent_channels)
    out_dir = tmp_path / f"out_{latent_channels}"

    latest = train(
        cache_dir,
        dit_path,
        out_dir,
        steps=2,
        lr=1e-3,
        rank=4,
        alpha=4.0,
        accum=1,
        ref_dropout=0.0,
        cfg_dropout=0.0,
        device=torch.device("cpu"),
        save_every=2,
        log_every=1,
        seed=0,
        resume=None,
        head_init="default",
        gradient_checkpointing=False,
        warmup_updates=1,
        val_every=2,
        val_count=1,
        pyoco_alpha=0.2,
        ref_noise_max=0.05,
    )
    assert latest.is_file()
    assert latest.with_suffix(".io.safetensors").is_file()
    assert (out_dir / "trainer_state.pt").is_file()
    logs = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(logs) == 2 and "val_loss" in logs[-1]

    merged_path = tmp_path / f"merged_{latent_channels}.safetensors"
    diff = merge_lora_into_checkpoint(dit_path, latest, merged_path, device=torch.device("cpu"))
    assert diff < 0.5
    merged_model = load_video_checkpoint(merged_path, latent_channels=latent_channels, dtype=torch.bfloat16)
    assert merged_model.latent_channels == latent_channels


def test_train_smoke_full_ft_resume_cpu(tmp_path: Path) -> None:
    torch.manual_seed(9)
    base = _tiny_video_dit(latent_channels=128, dtype=torch.bfloat16)
    dit_path = tmp_path / "base_128.safetensors"
    save_transformer(base, dit_path)

    cache_dir = tmp_path / "cache_128"
    _write_synthetic_cache(cache_dir, latent_channels=128)
    out_dir = tmp_path / "out_full"

    latest = train(
        cache_dir,
        dit_path,
        out_dir,
        steps=2,
        lr=1e-4,
        rank=4,
        alpha=4.0,
        accum=2,
        ref_dropout=0.5,
        cfg_dropout=0.0,
        device=torch.device("cpu"),
        save_every=2,
        log_every=1,
        seed=0,
        resume=None,
        head_init="default",
        gradient_checkpointing=True,
        warmup_updates=1,
        val_every=2,
        val_count=1,
        full_ft=True,
        blocks_to_swap=0,
    )
    assert latest.is_file()
    assert (out_dir / "full_step000002.safetensors").is_file()
    state = torch.load(out_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert state["update"] == 2
    assert state["optimizer"]["fused_adafactor"]["global_step"] == 2

    # Resume for 1 more step
    train(
        cache_dir,
        dit_path,
        out_dir,
        steps=1,
        lr=1e-4,
        rank=4,
        alpha=4.0,
        accum=2,
        ref_dropout=0.5,
        cfg_dropout=0.0,
        device=torch.device("cpu"),
        save_every=1,
        log_every=1,
        seed=0,
        resume=out_dir / "full_step000002.safetensors",
        head_init="default",
        gradient_checkpointing=True,
        warmup_updates=1,
        val_every=0,
        val_count=1,
        full_ft=True,
        blocks_to_swap=0,
    )
    assert (out_dir / "full_step000003.safetensors").is_file()
    resumed_state = torch.load(out_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert resumed_state["update"] == 3
    assert resumed_state["optimizer"]["fused_adafactor"]["global_step"] == 3


def test_train_mixed_image_cache_regularization(tmp_path: Path) -> None:
    model = _tiny_video_dit(latent_channels=128)
    dit_path = tmp_path / "base_128.safetensors"
    save_transformer(model, dit_path)
    video_cache = tmp_path / "vid_cache"
    image_cache = tmp_path / "img_cache"
    _write_synthetic_cache(video_cache, latent_channels=128, frames=3, num_clips=2)
    _write_synthetic_cache(image_cache, latent_channels=128, frames=1, num_clips=2)
    out_dir = tmp_path / "mixed_out"

    latest = train(
        video_cache,
        dit_path,
        out_dir,
        steps=2,
        lr=1e-4,
        rank=4,
        alpha=4.0,
        accum=2,
        ref_dropout=0.5,
        cfg_dropout=0.0,
        device=torch.device("cpu"),
        save_every=2,
        log_every=1,
        seed=0,
        resume=None,
        head_init="default",
        gradient_checkpointing=False,
        warmup_updates=1,
        val_every=0,
        val_count=1,
        full_ft=False,
        image_cache=image_cache,
        image_prob=0.5,
    )
    assert latest.is_file()
    assert (out_dir / "video_lora_step000002.safetensors").is_file()


def test_shot_cut_and_start_luma_filters() -> None:
    from training.video_windows import has_shot_cut, start_luma

    smooth = torch.linspace(-0.2, 0.2, 9).view(9, 1, 1, 1).expand(9, 3, 8, 8).clone()
    assert not has_shot_cut(smooth, max_cut_ratio=3.0)
    assert abs(start_luma(smooth) - 0.4) < 1e-5

    cut = smooth.clone()
    cut[4:] = 0.9
    assert has_shot_cut(cut, max_cut_ratio=3.0)

    dark = torch.full((4, 3, 8, 8), -0.95)
    assert start_luma(dark) < 0.05


def test_sample_video_pyoco_alpha_matches_training_prior() -> None:
    from training.sample_video import sample_video

    model = _tiny_video_dit(latent_channels=128)
    model.eval()
    pos = torch.randn(4, 16, dtype=torch.bfloat16)
    neg = torch.zeros(4, 16, dtype=torch.bfloat16)
    out_iid = sample_video(model, pos, neg, frames=4, grid=2, steps=1, cfg=1.0,
                           pyoco_alpha=0.0, seed=7, device=torch.device("cpu"))
    out_corr = sample_video(model, pos, neg, frames=4, grid=2, steps=1, cfg=1.0,
                            pyoco_alpha=0.8, seed=7, device=torch.device("cpu"))
    assert out_iid.shape == (4, 128, 2, 2)
    assert out_corr.shape == (4, 128, 2, 2)
    assert not torch.equal(out_iid, out_corr)


def test_train_video_custom_flow_shift(tmp_path: Path) -> None:
    from training.flow import FlowMatcher

    default_flow = FlowMatcher()
    shifted_flow = FlowMatcher(mu=-1.7, cutoff=0.995)
    gen1 = torch.Generator().manual_seed(0)
    gen2 = torch.Generator().manual_seed(0)
    s_default = default_flow.sample_sigma(512, torch.device("cpu"), generator=gen1)
    s_shifted = shifted_flow.sample_sigma(512, torch.device("cpu"), generator=gen2)
    assert float(s_shifted.mean()) > float(s_default.mean()) + 0.04


def test_inplace_i2v_forward_sampling_and_train(tmp_path: Path) -> None:
    from training.sample_video import sample_video

    model = _tiny_video_dit(latent_channels=128)
    model.eval()
    pos = torch.randn(4, 16, dtype=torch.bfloat16)
    neg = torch.zeros(4, 16, dtype=torch.bfloat16)
    ref = torch.randn(128, 2, 2, dtype=torch.bfloat16)
    out = sample_video(model, pos, neg, frames=4, grid=2, steps=2, cfg=2.0,
                       ref=ref, seed=3, i2v_mode="inplace", device=torch.device("cpu"))
    assert out.shape == (4, 128, 2, 2)
    assert torch.equal(out[0], ref)

    dit_path = tmp_path / "base.safetensors"
    save_transformer(model, dit_path)
    cache_dir = tmp_path / "cache"
    _write_synthetic_cache(cache_dir, latent_channels=128, frames=3, num_clips=2)
    latest = train(
        cache_dir, dit_path, tmp_path / "out",
        steps=2, lr=1e-4, rank=4, alpha=4.0, accum=1,
        ref_dropout=0.0, cfg_dropout=0.0, device=torch.device("cpu"),
        save_every=2, log_every=1, seed=0, resume=None, head_init="default",
        gradient_checkpointing=False, warmup_updates=1, val_every=2, val_count=1,
        full_ft=True, blocks_to_swap=0, i2v_mode="inplace", ref_noise_max=0.05,
    )
    assert latest.is_file()


def test_video_forward_per_frame_timesteps() -> None:
    torch.manual_seed(12)
    model = _tiny_video_dit(latent_channels=64, dtype=torch.float32).eval()
    noisy_base = torch.randn(3, 64, 2, 2)
    context = torch.randn(5, 16)

    with torch.no_grad():
        scalar_out = video_forward(model, noisy_base, context, torch.tensor([500.0]))
        constant_vector_out = video_forward(model, noisy_base, context, torch.full((3,), 500.0))
    torch.testing.assert_close(constant_vector_out, scalar_out, atol=1e-5, rtol=1e-5)

    noisy = noisy_base.clone().requires_grad_(True)
    vector_timestep = torch.tensor([100.0, 500.0, 900.0])
    vector_out = video_forward(model, noisy, context, vector_timestep)
    assert not torch.allclose(vector_out, scalar_out, atol=1e-5)
    vector_out.square().mean().backward()
    assert noisy.grad is not None
    for frame_index in range(3):
        assert noisy.grad[frame_index].abs().sum() > 0

    ref = torch.randn(64, 2, 2)
    with torch.no_grad():
        inplace_a = video_forward(
            model, noisy_base, context, torch.tensor([100.0, 500.0, 900.0]),
            ref=ref, i2v_mode="inplace",
        )
        inplace_b = video_forward(
            model, noisy_base, context, torch.tensor([900.0, 500.0, 900.0]),
            ref=ref, i2v_mode="inplace",
        )
    torch.testing.assert_close(inplace_a, inplace_b, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="one value per frame"):
        video_forward(model, noisy_base, context, torch.tensor([100.0, 500.0]))


def test_train_attention_scope_freezes_ffn_and_text(tmp_path: Path) -> None:
    torch.manual_seed(21)
    base = _tiny_video_dit(latent_channels=128, dtype=torch.bfloat16)
    dit_path = tmp_path / "base_128.safetensors"
    save_transformer(base, dit_path)
    cache_dir = tmp_path / "cache"
    _write_synthetic_cache(cache_dir, latent_channels=128, frames=3, num_clips=2)
    out_dir = tmp_path / "out_attn"

    latest = train(
        cache_dir,
        dit_path,
        out_dir,
        steps=2,
        lr=1e-3,
        rank=4,
        alpha=4.0,
        accum=1,
        ref_dropout=0.0,
        cfg_dropout=0.0,
        device=torch.device("cpu"),
        save_every=2,
        log_every=1,
        seed=0,
        resume=None,
        head_init="default",
        gradient_checkpointing=False,
        warmup_updates=1,
        val_every=0,
        val_count=1,
        full_ft=True,
        blocks_to_swap=0,
        train_scope="attn",
    )
    assert latest.is_file()
    initial = load_file(str(dit_path))
    final = load_file(str(latest))

    assert not torch.equal(initial["layers.0.proj.q.weight"], final["layers.0.proj.q.weight"])
    assert not torch.equal(initial["layers.0.proj.k.weight"], final["layers.0.proj.k.weight"])
    assert not torch.equal(initial["layers.0.norm1.weight"], final["layers.0.norm1.weight"])
    assert not torch.equal(initial["video_embedder.weight"], final["video_embedder.weight"])
    assert not torch.equal(initial["final_linear_video.weight"], final["final_linear_video.weight"])

    assert torch.equal(initial["layers.0.proj.ffn_up_gate.weight"], final["layers.0.proj.ffn_up_gate.weight"])
    assert torch.equal(initial["layers.0.proj.ffn_down.weight"], final["layers.0.proj.ffn_down.weight"])
    assert torch.equal(initial["layers.0.norm2.weight"], final["layers.0.norm2.weight"])
    assert torch.equal(initial["text_embedder.proj.weight"], final["text_embedder.proj.weight"])


def test_train_combined_diffusion_schedule_and_ema(tmp_path: Path) -> None:
    torch.manual_seed(22)
    base = _tiny_video_dit(latent_channels=128, dtype=torch.bfloat16)
    dit_path = tmp_path / "base_128.safetensors"
    save_transformer(base, dit_path)
    cache_dir = tmp_path / "cache"
    _write_synthetic_cache(cache_dir, latent_channels=128, frames=3, num_clips=2)
    out_dir = tmp_path / "out_combined"

    latest = train(
        cache_dir,
        dit_path,
        out_dir,
        steps=3,
        lr=1e-3,
        rank=4,
        alpha=4.0,
        accum=1,
        ref_dropout=0.0,
        cfg_dropout=0.0,
        device=torch.device("cpu"),
        save_every=3,
        log_every=1,
        seed=0,
        resume=None,
        head_init="default",
        gradient_checkpointing=False,
        warmup_updates=1,
        val_every=0,
        val_count=1,
        full_ft=True,
        blocks_to_swap=0,
        diff_loss_weight=0.5,
        diffusion_forcing_prob=1.0,
        lr_schedule="cosine",
        min_lr_ratio=0.1,
        ema_decay=0.9,
    )
    logs = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(logs) == 3
    assert all(math.isfinite(float(entry["loss"])) for entry in logs)
    assert float(logs[0]["lr"]) > float(logs[1]["lr"]) > float(logs[2]["lr"])

    ema_path = out_dir / "latest_ema.safetensors"
    assert ema_path.is_file()
    key = "video_embedder.weight"
    initial_weight = load_file(str(dit_path))[key]
    live_weight = load_file(str(latest))[key]
    ema_weight = load_file(str(ema_path))[key]
    assert not torch.equal(ema_weight, initial_weight)
    assert not torch.equal(ema_weight, live_weight)


def test_sample_video_rectangular_lagged_freeinit_inplace() -> None:
    torch.manual_seed(23)
    model = _tiny_video_dit(latent_channels=128, dtype=torch.bfloat16).eval()
    prompt_ctx = torch.randn(4, 16, dtype=torch.bfloat16)
    empty_ctx = torch.randn(4, 16, dtype=torch.bfloat16)
    ref = torch.randn(128, 3, 2, dtype=torch.bfloat16)

    out = sample_video(
        model,
        prompt_ctx,
        empty_ctx,
        frames=3,
        grid=2,
        grid_h=3,
        grid_w=2,
        steps=2,
        cfg=1.0,
        ref=ref,
        seed=5,
        i2v_mode="inplace",
        df_lag=0.3,
        freeinit_iters=2,
        device=torch.device("cpu"),
    )
    assert out.shape == (3, 128, 3, 2)
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out[0], ref)


def test_df_sigma_schedule_lag_geometry() -> None:
    schedule = build_df_sigma_schedule(6, 4, shift=5.0, df_lag=0.3)
    assert schedule.shape == (7, 4)
    torch.testing.assert_close(schedule[0], torch.ones(4))
    torch.testing.assert_close(schedule[-1], torch.zeros(4))
    assert torch.all(schedule[:-1] >= schedule[1:])
    middle = schedule[2]
    assert middle[0] < middle[-1]

    broadcast = build_df_sigma_schedule(6, 4, shift=5.0, df_lag=0.0)
    base = build_video_sigmas(6, 5.0)
    assert broadcast.shape == (7, 4)
    torch.testing.assert_close(broadcast[:, 0], base)
    torch.testing.assert_close(broadcast[:, 0], broadcast[:, -1])


def test_aspect_bucket_parsing_selection_and_cover_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    from training.video_windows import decode_window, parse_aspect_buckets, select_aspect_bucket

    buckets = parse_aspect_buckets("256x256,320x192,192x320")
    assert buckets == [(256, 256), (320, 192), (192, 320)]
    with pytest.raises(ValueError):
        parse_aspect_buckets("250x256")
    assert select_aspect_bucket(640, 360, buckets) == (320, 192)
    assert select_aspect_bucket(360, 640, buckets) == (192, 320)
    assert select_aspect_bucket(500, 500, buckets) == (256, 256)

    source = np.zeros((2, 32, 64, 3), dtype=np.uint8)
    for x in range(64):
        source[:, :, x, :] = x

    class _Batch:
        def __init__(self, array: np.ndarray) -> None:
            self.array = array

        def asnumpy(self) -> np.ndarray:
            return self.array

    class _Reader:
        def __init__(self, path: str, num_threads: int = 2) -> None:
            self.array = source

        def __len__(self) -> int:
            return int(source.shape[0])

        def get_batch(self, indices: list[int]) -> _Batch:
            return _Batch(self.array[indices].copy())

    monkeypatch.setitem(sys.modules, "decord", types.SimpleNamespace(VideoReader=_Reader))
    cropped = decode_window(Path("synthetic.mp4"), 0, 2, 32, 32, crop_to_aspect=True)
    expected = torch.from_numpy(source[:, :, 16:48, :].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    assert cropped.shape == (2, 3, 32, 32)
    torch.testing.assert_close(cropped, expected)


def test_manifest_filter_balance_and_disjoint_validation(tmp_path: Path) -> None:
    from training.prepare_video_manifest import filter_and_select_records, write_manifest

    dimensions = {
        "portrait": (480, 640),
        "square": (640, 640),
        "landscape": (640, 360),
    }
    records = []
    for aspect, (width, height) in dimensions.items():
        for index in range(3):
            name = f"{aspect}_{index}.mp4"
            records.append({
                "local_file": name,
                "prompt": "" if index == 0 else f"{aspect} motion {index}",
                "rich_prompt": f"{aspect} fallback caption" if index == 0 else "",
                "width": width,
                "height": height,
                "duration_ms": 5000,
                "star_num": 5,
                "work_id": index,
            })
    records.append({
        "local_file": "multishot.mp4",
        "prompt": "shot 1 wide, then shot 2 close",
        "width": 640,
        "height": 360,
        "duration_ms": 5000,
        "star_num": 5,
        "work_id": 99,
    })
    records.append({
        "local_file": "low_star.mp4",
        "prompt": "valid caption",
        "width": 640,
        "height": 360,
        "duration_ms": 5000,
        "star_num": 1,
        "work_id": 100,
    })
    existing = {str(record["local_file"]) for record in records}

    train_rows, val_rows = filter_and_select_records(
        records,
        existing,
        exclude_multishot=True,
        min_stars=4,
        max_clips=6,
        balance_aspects=True,
        val_count=2,
    )
    train_names = {row["local_file"] for row in train_rows}
    val_names = {row["local_file"] for row in val_rows}
    assert len(train_rows) == 4
    assert len(val_rows) == 2
    assert train_names.isdisjoint(val_names)
    assert "multishot.mp4" not in train_names | val_names
    assert "low_star.mp4" not in train_names | val_names

    selected_aspects = [row["aspect"] for row in [*train_rows, *val_rows]]
    assert selected_aspects.count("portrait") == 2
    assert selected_aspects.count("square") == 2
    assert selected_aspects.count("landscape") == 2
    assert all(row["caption"] for row in [*train_rows, *val_rows])

    manifest_path = tmp_path / "train.jsonl"
    write_manifest(
        [{"video": "/videos/example.mp4", "caption": train_rows[0]["caption"]}],
        manifest_path,
    )
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"video": "/videos/example.mp4", "caption": train_rows[0]["caption"]}]


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_video_forward_capture_layer_matches_baseline_and_checkpointing(gradient_checkpointing: bool) -> None:
    torch.manual_seed(30)
    model = _tiny_video_dit(
        latent_channels=64,
        num_layers=4,
        dtype=torch.float32,
        gradient_checkpointing=gradient_checkpointing,
    ).train()
    noisy = torch.randn(3, 64, 2, 2, requires_grad=True)
    context = torch.randn(5, 16)
    timestep = torch.tensor([500.0])
    capture = 1

    baseline = video_forward(model, noisy, context, timestep)
    velocity, hidden = video_forward(model, noisy, context, timestep, capture_layer=capture)
    assert torch.equal(baseline, velocity)
    assert hidden.shape == (3, 2, 2, model.dim)
    assert hidden.requires_grad

    model.zero_grad(set_to_none=True)
    hidden.float().square().mean().backward()
    for layer_index in range(len(model.layers)):
        grad = model.layers[layer_index].proj.q.weight.grad
        if layer_index <= capture:
            assert grad is not None and grad.abs().sum() > 0
        else:
            assert grad is None
    assert noisy.grad is not None and noisy.grad.abs().sum() > 0
    assert model.video_embedder.weight.grad is not None

    with pytest.raises(ValueError, match="cannot be in skipped"):
        video_forward(model, noisy, context, timestep, skip_layers=[capture], capture_layer=capture)
    with pytest.raises(ValueError, match="capture_layer"):
        video_forward(model, noisy, context, timestep, capture_layer=len(model.layers))


def test_repa_trd_and_cos_loss_properties() -> None:
    torch.manual_seed(4)
    base = torch.randn(6, 8)
    noise = torch.randn_like(base)
    teacher = base.reshape(1, 2, 3, 8)

    cos_identical = video_repa.compute_repa_loss(teacher, teacher, loss_type="cos")
    trd_identical = video_repa.compute_repa_loss(teacher, teacher, loss_type="trd")
    assert float(cos_identical) == pytest.approx(0.0, abs=1e-6)
    assert float(trd_identical) == 0.0

    # A tiny perturbation changes token relations by less than the hinge margin,
    # so TRD is exactly zero rather than a noisy nonzero regularizer.
    small = (base + 0.001 * noise).reshape(1, 2, 3, 8)
    assert float(video_repa.compute_repa_loss(small, teacher, margin=0.05)) == 0.0

    large = (base + 0.5 * noise).reshape(1, 2, 3, 8)
    large_trd = video_repa.compute_repa_loss(large, teacher, margin=0.05)
    assert torch.isfinite(large_trd)
    assert float(large_trd) > 0.0

    trd = video_repa.compute_repa_loss(large, teacher, loss_type="trd", margin=0.05)
    cos = video_repa.compute_repa_loss(large, teacher, loss_type="cos", margin=0.05)
    hybrid = video_repa.compute_repa_loss(
        large, teacher, loss_type="hybrid", margin=0.05, cos_weight=0.3,
    )
    torch.testing.assert_close(hybrid, 0.7 * trd + 0.3 * cos)
    with pytest.raises(ValueError, match="loss_type"):
        video_repa.compute_repa_loss(large, teacher, loss_type="invalid")
    with pytest.raises(ValueError, match="cos_weight"):
        video_repa.compute_repa_loss(large, teacher, loss_type="hybrid", cos_weight=1.5)

    # Make the teacher exactly the projector output at the unperturbed input;
    # a larger input perturbation then produces real TRD gradients through the MLP.
    projector = video_repa.RepaProjector(8, 8, hidden_dim=8)
    with torch.no_grad():
        projected_teacher = projector(base).reshape(1, 2, 3, 8).clone()
    projected = projector(base + noise).reshape(1, 2, 3, 8)
    loss = video_repa.compute_repa_loss(projected, projected_teacher, margin=0.05)
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0
    loss.backward()
    grad_sum = sum(
        float(parameter.grad.abs().sum()) for parameter in projector.parameters() if parameter.grad is not None
    )
    assert grad_sum > 0.0

    exact = torch.randn(2, 3, 3, 4)
    assert video_repa.align_student_to_teacher_grid(exact, (2, 3, 3)) is exact

    spatial = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4, 1)
    pooled = video_repa.align_student_to_teacher_grid(spatial, (1, 2, 2))
    torch.testing.assert_close(
        pooled.reshape(2, 2),
        torch.tensor([[2.5, 4.5], [10.5, 12.5]]),
    )

    # Tubelet-2 downsampling (9 -> 5) matches V-JEPA 2 pair grouping with tail repeat:
    # (0,1)->0.5, (2,3)->2.5, (4,5)->4.5, (6,7)->6.5, (8,8)->8.0.
    temporal = torch.arange(9, dtype=torch.float32).reshape(9, 1, 1, 1)
    resampled = video_repa.align_student_to_teacher_grid(temporal, (5, 1, 1))
    torch.testing.assert_close(
        resampled.flatten(),
        torch.tensor([0.5, 2.5, 4.5, 6.5, 8.0]),
    )
    # General non-tubelet temporal ratio falls back to linear interpolation.
    general_temporal = torch.arange(7, dtype=torch.float32).reshape(7, 1, 1, 1)
    general_resampled = video_repa.align_student_to_teacher_grid(general_temporal, (5, 1, 1))
    assert general_resampled.shape == (5, 1, 1, 1)

    # Checkpointed chunked TRD matches dense TRD numerically and backpropagates cleanly.
    z_req = torch.nn.functional.normalize(large.reshape(-1, 8), dim=-1).requires_grad_(True)
    f_norm = torch.nn.functional.normalize(teacher.reshape(-1, 8), dim=-1)
    chunked = video_repa._chunked_trd_loss(z_req, f_norm, margin=0.05, chunk_size=2)
    torch.testing.assert_close(chunked, large_trd)
    chunked.backward()
    assert z_req.grad is not None and torch.isfinite(z_req.grad).all() and z_req.grad.abs().sum() > 0


def test_train_video_with_repa_full_ft_and_image_reg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(31)
    base = _tiny_video_dit(
        latent_channels=128,
        num_layers=3,
        dtype=torch.bfloat16,
        gradient_checkpointing=True,
    )
    dit_path = tmp_path / "base_128.safetensors"
    save_transformer(base, dit_path)
    video_cache = tmp_path / "video_cache"
    image_cache = tmp_path / "image_cache"
    _write_synthetic_cache(video_cache, latent_channels=128, frames=3, grid=2, num_clips=2)
    _write_synthetic_cache(image_cache, latent_channels=128, frames=1, grid=2, num_clips=2)
    rows = [json.loads(line) for line in (video_cache / "index.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]

    projector_initial_states: list[dict[str, torch.Tensor]] = []
    original_projector = video_repa.RepaProjector

    class RecordingRepaProjector(original_projector):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            projector_initial_states.append({
                key: value.detach().cpu().clone() for key, value in self.state_dict().items()
            })

    monkeypatch.setattr(video_repa, "RepaProjector", RecordingRepaProjector)
    teacher_dim = 6

    for spatial_pool in (1, 2):
        repa_cache = tmp_path / f"repa_cache_pool{spatial_pool}"
        repa_cache.mkdir(parents=True)
        teacher_grid = 2 // spatial_pool
        gen = torch.Generator().manual_seed(100 + spatial_pool)
        for row in rows:
            teacher = torch.randn(
                3, teacher_grid, teacher_grid, teacher_dim,
                generator=gen,
                dtype=torch.bfloat16,
            )
            save_file({"repa": teacher}, str(repa_cache / str(row["file"])))

        out_dir = tmp_path / f"out_repa_pool{spatial_pool}"
        latest = train(
            video_cache,
            dit_path,
            out_dir,
            steps=2,
            lr=1e-3,
            rank=4,
            alpha=4.0,
            accum=2,
            ref_dropout=0.0,
            cfg_dropout=0.0,
            device=torch.device("cpu"),
            save_every=2,
            log_every=1,
            seed=0,
            resume=None,
            head_init="default",
            gradient_checkpointing=True,
            warmup_updates=1,
            val_every=2,
            val_count=1,
            full_ft=True,
            blocks_to_swap=0,
            train_scope="attn",
            ema_decay=0.99,
            image_cache=image_cache,
            image_prob=0.5,
            repa_cache=repa_cache,
            repa_layer=1,
            repa_weight=0.5,
            repa_proj_dim=8,
        )
        assert latest.is_file()
        logs = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(logs) == 2
        assert all("repa_loss" in entry for entry in logs)
        assert any(entry["repa_loss"] is not None and float(entry["repa_loss"]) > 0.0 for entry in logs)
        assert "val_loss" in logs[-1]

        state = torch.load(out_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        assert state["update"] == 2
        assert "repa_projector" in state and "repa_optimizer" in state
        initial_projector = projector_initial_states[-1]
        final_projector = state["repa_projector"]
        assert set(final_projector) == set(initial_projector)
        assert any(
            not torch.equal(initial_projector[key], final_projector[key])
            for key in final_projector
        )

        checkpoint_paths = sorted(out_dir.glob("*.safetensors"))
        assert (out_dir / "latest_ema.safetensors") in checkpoint_paths
        for checkpoint_path in checkpoint_paths:
            keys = set(load_file(str(checkpoint_path)))
            assert not any("repa" in key.lower() for key in keys), checkpoint_path
        reloaded = load_video_checkpoint(latest, latent_channels=128, dtype=torch.bfloat16)
        assert reloaded.latent_channels == 128
        reloaded_ema = load_video_checkpoint(out_dir / "latest_ema.safetensors", latent_channels=128, dtype=torch.bfloat16)
        assert reloaded_ema.latent_channels == 128

        if spatial_pool == 1:
            train(
                video_cache,
                dit_path,
                out_dir,
                steps=1,
                lr=1e-3,
                rank=4,
                alpha=4.0,
                accum=2,
                ref_dropout=0.0,
                cfg_dropout=0.0,
                device=torch.device("cpu"),
                save_every=1,
                log_every=1,
                seed=0,
                resume=out_dir / "full_step000002.safetensors",
                head_init="default",
                gradient_checkpointing=True,
                warmup_updates=1,
                val_every=0,
                val_count=1,
                full_ft=True,
                blocks_to_swap=0,
                train_scope="attn",
                ema_decay=0.99,
                image_cache=image_cache,
                image_prob=0.5,
                repa_cache=repa_cache,
                repa_layer=1,
                repa_weight=0.5,
                repa_proj_dim=8,
            )
            resumed_state = torch.load(out_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
            assert resumed_state["update"] == 3
            assert "repa_projector" in resumed_state and "repa_optimizer" in resumed_state


def test_repa_precache_vjepa2_and_dinov2_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_root = tmp_path / "videos"
    video_root.mkdir()
    (video_root / "clip.mp4").write_bytes(b"synthetic placeholder")
    decode_calls: list[dict[str, object]] = []
    probe_paths: list[Path] = []

    def fake_probe(path: Path) -> tuple[int, int, int, float]:
        probe_paths.append(Path(path))
        return 22, 64, 64, 24.0

    def fake_decode(
        path: Path,
        start: int,
        frames: int,
        width: int,
        height: int,
        *,
        frame_stride: int = 1,
        crop_to_aspect: bool = False,
    ) -> torch.Tensor:
        decode_calls.append({
            "path": Path(path), "start": start, "frames": frames,
            "width": width, "height": height, "frame_stride": frame_stride,
            "crop_to_aspect": crop_to_aspect,
        })
        values = torch.linspace(-1.0, 1.0, frames).view(frames, 1, 1, 1)
        return values.expand(frames, 3, height, width).clone()

    monkeypatch.setattr(video_repa, "probe_clip", fake_probe)
    monkeypatch.setattr(video_repa, "decode_window", fake_decode)

    def write_source_cache(
        cache: Path,
        *,
        window_start: int,
        frames: int,
        frame_stride: int,
        width: int,
        height: int,
    ) -> str:
        cache.mkdir(parents=True)
        filename = "000000_00.safetensors"
        save_file({"latents": torch.zeros(1, 1, 1, 1)}, str(cache / filename))
        missing_source = tmp_path / "missing" / "clip.mp4"
        (cache / f"{filename}.json").write_text(json.dumps({
            "file": filename,
            "source": str(missing_source),
            "window_start": window_start,
            "frames": frames,
            "frame_stride": frame_stride,
            "latent_frames": frames,
            "height": height,
            "width": width,
        }), encoding="utf-8")
        (cache / "index.jsonl").write_text(json.dumps({"file": filename}) + "\n", encoding="utf-8")
        return filename

    class FakeVJEPA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(patch_size=16, tubelet_size=2)
            self.calls: list[torch.Tensor] = []

        def forward(self, pixel_values_videos: torch.Tensor, skip_predictor: bool = False):
            assert skip_predictor is True
            self.calls.append(pixel_values_videos.detach().cpu())
            batch, frames, _, height, width = pixel_values_videos.shape
            assert batch == 1
            temporal = frames // 2
            tokens = temporal * (height // 16) * (width // 16)
            hidden = torch.arange(tokens * 5, dtype=torch.float32).reshape(1, tokens, 5) / 100.0
            return types.SimpleNamespace(last_hidden_state=hidden.to(pixel_values_videos.device))

    # Boundary case: start + 2*frames == total + 1 (5 + 18 == 22 + 1).
    # The precacher must decode the 17 available frames and repeat the last one.
    vjepa_cache = tmp_path / "latent_cache_vjepa"
    filename = write_source_cache(
        vjepa_cache, window_start=5, frames=9, frame_stride=2, width=64, height=64,
    )
    fake_vjepa = FakeVJEPA()
    vjepa_out = tmp_path / "repa_vjepa"
    meta = video_repa.precache_repa_features(
        vjepa_cache,
        vjepa_out,
        teacher="vjepa2",
        teacher_model=fake_vjepa,
        video_root=video_root,
        spatial_pool=2,
        device=torch.device("cpu"),
    )
    first_call = decode_calls[0]
    assert first_call["path"] == video_root / "clip.mp4"
    assert first_call["frames"] == 17
    assert first_call["frame_stride"] == 1
    assert first_call["crop_to_aspect"] is True
    assert fake_vjepa.calls[0].shape[1] == 18
    assert torch.equal(fake_vjepa.calls[0][0, -1], fake_vjepa.calls[0][0, -2])
    repa = load_file(str(vjepa_out / filename))["repa"]
    assert repa.shape == (9, 2, 2, 5)
    assert repa.dtype == torch.bfloat16
    assert meta["teacher"] == "vjepa2"
    assert meta["model"] == video_repa.DEFAULT_VJEPA2_MODEL
    assert meta["feature_dim"] == 5
    assert meta["spatial_pool"] == 2
    assert meta["num_shards"] == 1
    disk_meta = json.loads((vjepa_out / "meta.json").read_text(encoding="utf-8"))
    assert disk_meta["source_cache"] == str(vjepa_cache)

    vjepa_calls_before_resume = len(fake_vjepa.calls)
    resume_meta = video_repa.precache_repa_features(
        vjepa_cache,
        vjepa_out,
        teacher="vjepa2",
        teacher_model=fake_vjepa,
        video_root=video_root,
        spatial_pool=2,
        device=torch.device("cpu"),
    )
    assert len(fake_vjepa.calls) == vjepa_calls_before_resume
    assert resume_meta["processed_shards"] == 0
    assert resume_meta["skipped_shards"] == 1

    class FakeDINOv2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(patch_size=14, num_register_tokens=4)
            self.batch_shapes: list[tuple[int, ...]] = []
            self.interpolate_flags: list[bool] = []

        def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False):
            self.batch_shapes.append(tuple(pixel_values.shape))
            self.interpolate_flags.append(interpolate_pos_encoding)
            batch, _, height, width = pixel_values.shape
            patch_tokens = (height // 14) * (width // 14)
            tokens = 1 + 4 + patch_tokens
            hidden = torch.arange(tokens * 7, dtype=torch.float32).reshape(1, tokens, 7) / 100.0
            return types.SimpleNamespace(
                last_hidden_state=hidden.repeat(batch, 1, 1).to(pixel_values.device)
            )

    dino_cache = tmp_path / "latent_cache_dino"
    dino_filename = write_source_cache(
        dino_cache, window_start=0, frames=3, frame_stride=1, width=64, height=32,
    )
    fake_dino = FakeDINOv2()
    dino_out = tmp_path / "repa_dino"
    dino_meta = video_repa.precache_repa_features(
        dino_cache,
        dino_out,
        teacher="dinov2",
        teacher_model=fake_dino,
        video_root=video_root,
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert fake_dino.batch_shapes == [(2, 3, 28, 56), (1, 3, 28, 56)]
    assert fake_dino.interpolate_flags == [True, True]
    dino_features = load_file(str(dino_out / dino_filename))["repa"]
    assert dino_features.shape == (3, 2, 4, 7)
    assert dino_features.dtype == torch.bfloat16
    assert dino_meta["teacher"] == "dinov2"
    assert dino_meta["feature_dim"] == 7
    assert probe_paths

    # Non-square V-JEPA 2 clip (320x192) with crop_size=256 must resize to 256x256
    # for exact 3D RoPE positions, then interpolate output grid back to 12x20.
    class FakeSquareRoPEVJEPA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(patch_size=16, tubelet_size=2, crop_size=256)
            self.seen_shapes: list[tuple[int, ...]] = []

        def forward(self, pixel_values_videos: torch.Tensor, skip_predictor: bool = False):
            self.seen_shapes.append(tuple(pixel_values_videos.shape))
            batch, frames, _, height, width = pixel_values_videos.shape
            assert (height, width) == (256, 256)
            tokens = (frames // 2) * 16 * 16
            return types.SimpleNamespace(
                last_hidden_state=torch.ones(batch, tokens, 4, dtype=torch.float32)
            )

    nonsq_cache = tmp_path / "latent_cache_nonsq"
    nonsq_file = write_source_cache(
        nonsq_cache, window_start=0, frames=9, frame_stride=2, width=320, height=192,
    )
    fake_sq_vjepa = FakeSquareRoPEVJEPA()
    nonsq_out = tmp_path / "repa_nonsq"
    video_repa.precache_repa_features(
        nonsq_cache,
        nonsq_out,
        teacher="vjepa2",
        teacher_model=fake_sq_vjepa,
        video_root=video_root,
        spatial_pool=2,
        device=torch.device("cpu"),
    )
    assert fake_sq_vjepa.seen_shapes == [(1, 18, 3, 256, 256)]
    assert load_file(str(nonsq_out / nonsq_file))["repa"].shape == (9, 6, 10, 4)

    # Resume with mismatched teacher/pooling config must fail rather than relabeling stale shards.
    with pytest.raises(ValueError, match="metadata"):
        video_repa.precache_repa_features(
            nonsq_cache,
            nonsq_out,
            teacher="vjepa2",
            teacher_model=fake_sq_vjepa,
            video_root=video_root,
            spatial_pool=1,
            device=torch.device("cpu"),
        )

    # Non-divisible spatial_pool must raise instead of silently dropping border tokens.
    with pytest.raises(ValueError, match="evenly divide"):
        video_repa.precache_repa_features(
            nonsq_cache,
            tmp_path / "repa_bad_pool",
            teacher="vjepa2",
            teacher_model=fake_sq_vjepa,
            video_root=video_root,
            spatial_pool=5,
            device=torch.device("cpu"),
        )


def test_train_video_repa_weight_zero_disables_cache_and_layer_checks(tmp_path: Path) -> None:
    torch.manual_seed(32)
    base = _tiny_video_dit(latent_channels=128, num_layers=2, dtype=torch.bfloat16)
    dit_path = tmp_path / "base_128_zero.safetensors"
    save_transformer(base, dit_path)
    video_cache = tmp_path / "video_cache_zero"
    _write_synthetic_cache(video_cache, latent_channels=128, frames=2, grid=2, num_clips=1)
    latest = train(
        video_cache,
        dit_path,
        tmp_path / "out_zero",
        steps=1,
        lr=1e-3,
        rank=4,
        alpha=4.0,
        accum=1,
        ref_dropout=1.0,
        cfg_dropout=0.0,
        device=torch.device("cpu"),
        save_every=1,
        log_every=1,
        seed=0,
        resume=None,
        head_init="default",
        gradient_checkpointing=False,
        warmup_updates=1,
        val_every=0,
        full_ft=True,
        blocks_to_swap=0,
        train_scope="attn",
        repa_cache=tmp_path / "does_not_exist",
        repa_layer=99,
        repa_weight=0.0,
    )
    assert latest.is_file()
