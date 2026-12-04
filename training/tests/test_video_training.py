"""Self-contained synthetic unit tests for MOSS-Image video training and sampling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from training.fused_adafactor import FusedAdafactor
from training.model import MOSSImageTransformer
from training.schedule import shifted_grid
from training.sample_video import build_video_sigmas, sample_video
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
