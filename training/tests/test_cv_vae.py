"""Fast CPU tests for the causal FLUX.2 video VAE and its trainer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from training.cv_vae import (
    CausalFlux2VAE,
    decode_packed_video,
    encode_packed_video,
    load_cv_vae,
    save_cv_vae,
)

torch.set_num_threads(2)


def tiny_config(**overrides):
    cfg = dict(
        block_out_channels=(8, 8, 16, 16),
        decoder_block_out_channels=(8, 8, 16, 16),
        latent_channels=2,
        norm_num_groups=4,
        layers_per_block=1,
        patch_size=(2, 2),
        sample_size=32,
    )
    cfg.update(overrides)
    return cfg


def make_pair(seed: int = 0):
    from diffusers import AutoencoderKLFlux2

    torch.manual_seed(seed)
    vae2d = AutoencoderKLFlux2(**tiny_config()).eval()
    with torch.no_grad():
        vae2d.bn.running_mean.copy_(torch.randn_like(vae2d.bn.running_mean) * 0.1)
        vae2d.bn.running_var.copy_(torch.rand_like(vae2d.bn.running_var) + 0.5)
    vae3d = CausalFlux2VAE.from_2d_vae(vae2d).eval()
    return vae2d, vae3d


@pytest.fixture(scope="module")
def pair():
    return make_pair(0)


def test_inflation_tail_and_t1_exact_parity(pair) -> None:
    vae2d, vae3d = pair
    for name, module in vae3d.named_modules():
        if module.__class__.__name__ == "CausalConv3d" and "time_conv" not in name and module.weight.shape[2] > 1:
            assert torch.count_nonzero(module.weight[:, :, :-1]) == 0, name

    torch.manual_seed(10)
    x = torch.randn(1, 3, 1, 64, 64)
    with torch.no_grad():
        posterior2 = vae2d.encode(x[:, :, 0]).latent_dist
        posterior3 = vae3d.encode(x).latent_dist
        torch.testing.assert_close(posterior3.mean, posterior2.mean.unsqueeze(2), atol=1e-5, rtol=0)
        torch.testing.assert_close(posterior3.logvar, posterior2.logvar.unsqueeze(2), atol=1e-5, rtol=0)

        z = torch.randn(1, vae2d.config.latent_channels, 1, 8, 8)
        decode2 = vae2d.decode(z[:, :, 0]).sample
        decode3 = vae3d.decode(z).sample
        torch.testing.assert_close(decode3, decode2.unsqueeze(2), atol=1e-5, rtol=0)


def test_requested_tiny_config_is_accepted() -> None:
    cfg = tiny_config(
        block_out_channels=(32, 32, 64, 64),
        decoder_block_out_channels=(32, 32, 64, 64),
        latent_channels=4,
        norm_num_groups=8,
    )
    model = CausalFlux2VAE(**cfg)
    assert model.config.latent_channels == 4
    assert model.bn.num_features == 16
    assert model.encoder.conv_out.weight.shape[0] == 8


def test_temporal_shape_contract_square(pair) -> None:
    """One causal T=33 encode covers every aligned prefix contract on 64x64 input."""

    _, vae3d = pair
    x = torch.randn(1, 3, 33, 64, 64)
    with torch.no_grad():
        z33 = vae3d.encode(x).latent_dist.mode()
    for latent_frames in (1, 2, 3, 5, 9):
        assert z33[:, :, :latent_frames].shape == (1, 2, latent_frames, 8, 8)
    # Verify the causal prefix property used above on a direct aligned prefix.
    with torch.no_grad():
        z17 = vae3d.encode(x[:, :, :17]).latent_dist.mode()
    torch.testing.assert_close(z17, z33[:, :, :5], atol=1e-6, rtol=0)


@pytest.mark.parametrize("height,width", [(80, 48), (48, 80)])
def test_non_square_encode_decode_shapes(pair, height: int, width: int) -> None:
    _, vae3d = pair
    x = torch.randn(1, 3, 17, height, width)
    with torch.no_grad():
        z = vae3d.encode(x).latent_dist.mode()
        y = vae3d.decode(z).sample
    assert z.shape[:3] == (1, 2, 5)
    assert z.shape[-2:] == (height // 8, width // 8)
    assert y.shape == x.shape


@pytest.mark.parametrize("frames", [1, 9, 17])
def test_chunked_encode_decode_exact_parity(pair, frames: int) -> None:
    torch.manual_seed(20 + frames)
    _, vae3d = pair
    x = torch.randn(1, 3, frames, 16, 16)
    with torch.no_grad():
        full_z = vae3d.encode(x).latent_dist.mean
        chunked_z = vae3d.encode_chunked(x, chunk_frames=4).latent_dist.mean
        torch.testing.assert_close(chunked_z, full_z, atol=1e-4, rtol=1e-4)

        full_x = vae3d.decode(full_z).sample
        chunked_x = vae3d.decode_chunked(full_z, chunk_latents=1).sample
        torch.testing.assert_close(chunked_x, full_x, atol=1e-4, rtol=1e-4)
        assert chunked_x.shape == x.shape


def test_encoder_is_causal(pair) -> None:
    torch.manual_seed(30)
    _, vae3d = pair
    x = torch.randn(1, 3, 17, 16, 16)
    changed = x.clone()
    changed[:, :, 5:] = torch.randn_like(changed[:, :, 5:]) * 8.0
    with torch.no_grad():
        z0 = vae3d.encode(x).latent_dist.mean
        z1 = vae3d.encode(changed).latent_dist.mean
    assert (z0[:, :, :2] - z1[:, :, :2]).abs().max().item() < 1e-6
    assert (z0[:, :, 2:] - z1[:, :, 2:]).abs().max().item() > 1e-4


def test_packed_video_round_trip_shapes_and_bn_frozen(pair) -> None:
    torch.manual_seed(40)
    _, vae3d = pair
    frames = torch.rand(5, 3, 16, 16) * 2 - 1
    packed = encode_packed_video(vae3d, frames)
    assert packed.shape == (2, 8, 1, 1)
    decoded = decode_packed_video(vae3d, packed, chunked=True)
    assert decoded.shape == frames.shape
    assert decoded.min() >= -1 and decoded.max() <= 1

    batched = encode_packed_video(vae3d, frames.permute(1, 0, 2, 3).unsqueeze(0))
    assert batched.shape == (1, 2, 8, 1, 1)

    mean = vae3d.bn.running_mean.clone()
    var = vae3d.bn.running_var.clone()
    count = vae3d.bn.num_batches_tracked.clone()
    vae3d.train()
    x = torch.randn(1, 3, 1, 16, 16)
    loss = vae3d(x, sample_posterior=False).sample.square().mean()
    loss.backward()
    assert torch.equal(vae3d.bn.running_mean, mean)
    assert torch.equal(vae3d.bn.running_var, var)
    assert torch.equal(vae3d.bn.num_batches_tracked, count)
    vae3d.eval()


def test_save_load_round_trip(pair, tmp_path: Path) -> None:
    torch.manual_seed(50)
    _, vae3d = pair
    out = save_cv_vae(vae3d, tmp_path / "cv")
    assert (out / "config.json").is_file()
    assert (out / "diffusion_pytorch_model.safetensors").is_file()
    loaded = load_cv_vae(out, "cpu")
    x = torch.randn(1, 3, 5, 16, 16)
    with torch.no_grad():
        a = vae3d.encode(x).latent_dist.mean
        b = loaded.encode(x).latent_dist.mean
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert torch.equal(loaded.bn.running_mean, vae3d.bn.running_mean)


def _write_tiny_video(path: Path, frames: int = 8, size: int = 48) -> None:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (size, size))
    if not writer.isOpened():
        pytest.skip("OpenCV mp4v writer is unavailable")
    for index in range(frames):
        yy, xx = np.mgrid[:size, :size]
        frame = np.zeros((size, size, 3), dtype=np.uint8)
        frame[:, :, 0] = (xx * 4 + index * 19) % 256
        frame[:, :, 1] = (yy * 4 + index * 11) % 256
        frame[:, :, 2] = 70 + index * 9
        writer.write(frame)
    writer.release()


class AlternatingLibrary:
    """Two-step deterministic wrapper: one video batch, then one image-anchor batch."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def sample_batch(self, batch_size, frames, crop_sizes, image_prob):
        self.calls += 1
        image = self.calls % 2 == 0
        count = 1 if image else frames
        size = crop_sizes[0]
        rows = [
            self.inner.sample_image_frame(size) if image else self.inner.sample_video_frames(count, size)
            for _ in range(batch_size)
        ]
        stacked = torch.stack(rows, 0)
        return {"pixels": stacked.permute(0, 2, 1, 3, 4).contiguous(), "is_image": image, "frames": count, "crop_size": size}


def test_stage1_trainer_smoke_two_steps(tmp_path: Path) -> None:
    from training.train_cv_vae import CVVAETrainConfig, VideoClipLibrary, train

    video = tmp_path / "tiny.mp4"
    _write_tiny_video(video)
    teacher, model = make_pair(100)
    inner = VideoClipLibrary(video_dir=tmp_path, seed=1)
    source = AlternatingLibrary(inner)
    out = tmp_path / "stage1"
    cfg = CVVAETrainConfig(
        stage=1,
        steps=2,
        batch_size=1,
        frames=5,
        crop_sizes=(16,),
        image_prob=0.0,
        dtype="fp32",
        lpips_backend="multiscale",
        lpips_weight=0.01,
        ema_decay=0.9,
        save_every=1,
        sample_posterior=False,
        warmup_steps=0,
    )
    train(model, teacher, source, out, cfg, torch.device("cpu"))
    assert (out / "config.json").is_file()
    assert (out / "latest.safetensors").is_file()
    assert (out / "latest_ema.safetensors").is_file()
    assert (out / "trainer_state.pt").is_file()
    reloaded = load_cv_vae(out, "cpu")
    assert reloaded.config.latent_channels == model.config.latent_channels
    ema_reloaded = load_cv_vae(out / "latest_ema.safetensors", "cpu")
    assert ema_reloaded.config.latent_channels == model.config.latent_channels
    rows = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert [row["is_image"] for row in rows] == [False, True]
    assert all("enc_align" in row and "dec_align" in row and "tdiff" in row for row in rows)


def test_stage2_freeze_gan_and_resume(tmp_path: Path) -> None:
    from training.train_cv_vae import CVVAETrainConfig, VideoClipLibrary, train

    video = tmp_path / "tiny.mp4"
    _write_tiny_video(video)
    teacher, model = make_pair(101)
    before_encoder = {k: v.detach().clone() for k, v in model.encoder.state_dict().items()}
    before_decoder = {k: v.detach().clone() for k, v in model.decoder.state_dict().items()}
    source = VideoClipLibrary(video_dir=tmp_path, seed=2)
    out = tmp_path / "stage2"
    cfg = CVVAETrainConfig(
        stage=2,
        steps=1,
        batch_size=1,
        frames=5,
        crop_sizes=(16,),
        image_prob=0.0,
        dtype="fp32",
        lpips_weight=0.0,
        lpips_backend="none",
        ema_decay=0.0,
        save_every=1,
        sample_posterior=False,
        warmup_steps=0,
        gan_weight=0.05,
        gan_start_step=0,
    )
    train(model, teacher, source, out, cfg, torch.device("cpu"))
    for key, value in model.encoder.state_dict().items():
        assert torch.equal(value, before_encoder[key]), key
    assert any(not torch.equal(value, before_decoder[key]) for key, value in model.decoder.state_dict().items())

    # Resume for one additional optimizer update through trainer_state.pt.
    teacher2, model2 = make_pair(101)
    cfg2 = CVVAETrainConfig(**{**cfg.__dict__, "steps": 2})
    train(model2, teacher2, source, out, cfg2, torch.device("cpu"), resume=out / "trainer_state.pt")
    state = torch.load(out / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 2
    assert "discriminator" in state and "disc_optimizer" in state


def test_video_precache_flux2_3d_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from training.video_precache import precache_videos

    video = tmp_path / "tiny.mp4"
    _write_tiny_video(video)
    monkeypatch.setitem(sys.modules, "decord", None)  # force the OpenCV fallback in video_windows
    teacher, model = make_pair(102)
    del teacher
    vae_dir = save_cv_vae(model, tmp_path / "cv")
    cache = tmp_path / "cache"
    precache_videos(
        vae_dir,
        cache,
        [{"video": video, "prompt": "synthetic motion"}],
        32,
        torch.device("cpu"),
        vae_kind="flux2_3d",
        frames=5,
        windows_per_clip=1,
        static_threshold=-1.0,
    )
    rows = [json.loads(line) for line in (cache / "index.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 1
    sidecar = json.loads((cache / f"{rows[0]['file']}.json").read_text())
    assert sidecar["vae_kind"] == "flux2_3d"
    assert sidecar["latent_frames"] == 2
    shard = load_file(str(cache / rows[0]["file"]))
    assert shard["latents"].shape[0] == 2
    assert shard["latents"].shape[1] == 8


def test_sample_video_flux2_3d_decode_and_i2v_helpers(tmp_path: Path) -> None:
    from PIL import Image

    from training.sample_video import decode_to_frames, first_frame_ref

    _, model = make_pair(103)
    torch.manual_seed(104)
    packed = torch.randn(2, 8, 2, 2) * 0.1
    frames = decode_to_frames(packed, model, vae_kind="flux2_3d")
    assert frames.shape == (5, 3, 32, 32)
    assert frames.min() >= 0 and frames.max() <= 1

    image_path = tmp_path / "init.png"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(image_path)
    ref = first_frame_ref(image_path, model, 32, 32, vae_kind="flux2_3d")
    assert ref.shape == (8, 2, 2)


def test_batched_decode_packed_and_chunk_validation() -> None:
    _, model = make_pair(105)
    packed_batch = torch.randn(2, 2, 8, 2, 2) * 0.1
    decoded = decode_packed_video(model, packed_batch, chunked=True)
    assert decoded.shape == (2, 5, 3, 32, 32)
    with pytest.raises(ValueError, match="multiple of temporal_compression_ratio"):
        model.encode_chunked(torch.randn(1, 3, 5, 32, 32), chunk_frames=1)


def test_cpu_ema_does_not_alias_live_weights() -> None:
    from training.train_cv_vae import _ema_to_device, _state_cpu, _update_ema

    _, model = make_pair(106)
    ema = _ema_to_device(_state_cpu(model), torch.device("cpu"))
    key = "decoder.conv_out.weight"
    live = model.state_dict()[key]
    before = live.clone()
    assert ema[key].data_ptr() != live.data_ptr()
    _update_ema(ema, model, decay=0.5)
    assert torch.equal(live, before)


def test_stage1_to_stage2_transition_and_disc_accum(tmp_path: Path) -> None:
    from training.train_cv_vae import CVVAETrainConfig, VideoClipLibrary, parse_crop_sizes, train

    with pytest.raises(ValueError, match="multiples of 16"):
        parse_crop_sizes("24")

    video = tmp_path / "clip.mp4"
    _write_tiny_video(video, frames=9, size=32)
    source = VideoClipLibrary(video_dir=tmp_path, seed=11)
    teacher, model = make_pair(107)
    s1_dir = tmp_path / "s1"
    train(
        model,
        teacher,
        source,
        s1_dir,
        CVVAETrainConfig(
            stage=1, steps=2, batch_size=1, frames=5, crop_sizes=(32,), image_prob=0.0,
            dtype="fp32", lr=1e-4, warmup_steps=1, accum=1, lpips_weight=0.0, save_every=2,
        ),
        torch.device("cpu"),
    )
    # Transition Stage 1 (step=2) -> Stage 2 (steps=2, accum=2, freeze_encoder=True)
    teacher2, model2 = make_pair(108)
    s2_dir = tmp_path / "s2"
    train(
        model2,
        teacher2,
        VideoClipLibrary(video_dir=tmp_path, seed=12),
        s2_dir,
        CVVAETrainConfig(
            stage=2, steps=2, batch_size=1, frames=5, crop_sizes=(32,), image_prob=0.0,
            dtype="fp32", lr=1e-4, warmup_steps=1, accum=2, lpips_weight=0.0,
            freeze_encoder=True, gan_weight=0.1, gan_start_step=1, save_every=2,
        ),
        torch.device("cpu"),
        resume=s1_dir,
    )
    log_rows = [json.loads(line) for line in (s2_dir / "train_log.jsonl").read_text().splitlines() if line.strip()]
    assert [r["step"] for r in log_rows] == [1, 2]
    assert all(r["stage"] == 2 for r in log_rows)
    assert all("d_loss" in r for r in log_rows)


def test_periodic_val_eval_multiclip_and_prefetch(tmp_path: Path) -> None:
    from training.train_cv_vae import CVVAETrainConfig, VideoClipLibrary, evaluate_cv_vae, train

    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    _write_tiny_video(vid_dir / "clip_a.mp4", frames=9, size=32)
    _write_tiny_video(vid_dir / "clip_b.mp4", frames=9, size=32)

    source = VideoClipLibrary(video_dir=vid_dir, seed=21)
    val_source = VideoClipLibrary(video_dir=vid_dir, seed=22)
    teacher, model = make_pair(109)
    out_dir = tmp_path / "run"
    backup_dir = tmp_path / "backup"

    train(
        model,
        teacher,
        source,
        out_dir,
        CVVAETrainConfig(
            stage=1,
            steps=2,
            batch_size=1,
            frames=5,
            crop_sizes=(32,),
            image_prob=0.0,
            dtype="fp32",
            lr=1e-4,
            warmup_steps=1,
            accum=1,
            lpips_weight=0.0,
            save_every=2,
            log_every=1,
            eval_every=1,
            eval_clips=3,
            eval_lengths=(1, 5),
            prefetch_workers=2,
            backup_dir=backup_dir,
        ),
        torch.device("cpu"),
        val_source=val_source,
    )
    assert len(source._frame_counts) >= 1
    val_rows = [json.loads(line) for line in (out_dir / "val_log.jsonl").read_text().splitlines() if line.strip()]
    assert [r["step"] for r in val_rows] == [1, 2]
    assert val_rows[0]["metrics"]["t1"]["clips"] == 3
    assert val_rows[0]["metrics"]["t5"]["clips"] == 3
    assert (out_dir / "val_eval/step_000001/eval_t5_grid.png").is_file()
    assert (backup_dir / "val_log.jsonl").is_file()
    assert (backup_dir / "val_eval/step_000002/eval_t5_grid.png").is_file()

    # Standalone multi-clip evaluate_cv_vae
    metrics = evaluate_cv_vae(
        model,
        teacher,
        val_source,
        tmp_path / "gate_eval",
        torch.device("cpu"),
        crop_sizes=(32,),
        lengths=(1, 5),
        num_clips=4,
        seed=7,
    )
    assert metrics["t1"]["clips"] == 4
    assert metrics["t5"]["clips"] == 4


def test_max_runtime_chunk_exit_resume_and_backup_cmd(tmp_path: Path) -> None:
    import sys

    from training.train_cv_vae import CVVAETrainConfig, VideoClipLibrary, train

    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    _write_tiny_video(vid_dir / "clip.mp4", frames=9, size=32)

    hook_log = tmp_path / "hook_events.jsonl"
    fail_once = tmp_path / "fail_final_once.flag"
    hook_script = tmp_path / "hook.py"
    hook_script.write_text(
        "import json, os, pathlib, sys\n"
        f"p = pathlib.Path({str(hook_log)!r})\n"
        f"flag = pathlib.Path({str(fail_once)!r})\n"
        "row = {k: os.environ.get(k) for k in ('CV_VAE_OUT_DIR', 'CV_VAE_STEP', 'CV_VAE_STAGE', 'CV_VAE_BACKUP_REASON')}\n"
        "if row['CV_VAE_BACKUP_REASON'] == 'final' and flag.exists():\n"
        "    flag.unlink()\n"
        "    sys.exit(7)\n"
        "with p.open('a', encoding='utf-8') as f: f.write(json.dumps(row) + '\\n')\n",
        encoding="utf-8",
    )
    backup_cmd = f'"{sys.executable}" "{hook_script}"'

    out_dir = tmp_path / "chunk_run"
    teacher, model = make_pair(111)
    status1: dict[str, object] = {}
    # Tiny positive max_runtime_min triggers a clean chunk exit after update 1 (< target 3) with accum=2
    train(
        model,
        teacher,
        VideoClipLibrary(video_dir=vid_dir, seed=31),
        out_dir,
        CVVAETrainConfig(
            stage=1,
            steps=3,
            batch_size=1,
            frames=5,
            crop_sizes=(32,),
            image_prob=0.0,
            dtype="fp32",
            lr=1e-4,
            warmup_steps=1,
            accum=2,
            lpips_weight=0.0,
            save_every=10,
            log_every=1,
            prefetch_workers=2,
            backup_cmd=backup_cmd,
            max_runtime_min=1e-6,
        ),
        torch.device("cpu"),
        run_status=status1,
    )
    assert status1 == {"last_step": 1, "completed": False, "exited_by_runtime": True}
    state1 = torch.load(out_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert state1["step"] == 1
    log1 = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["step"] for r in log1] == [1]
    events1 = [json.loads(line) for line in hook_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(events1) == 1
    assert events1[0]["CV_VAE_STEP"] == "1"
    assert events1[0]["CV_VAE_BACKUP_REASON"] == "chunk_exit"

    # Simulate transient failure in final backup_cmd: local step reaches 3, but backup is unconfirmed
    fail_once.write_text("1", encoding="utf-8")
    teacher2, model2 = make_pair(112)
    with pytest.raises(RuntimeError, match="backup_cmd failed"):
        train(
            model2,
            teacher2,
            VideoClipLibrary(video_dir=vid_dir, seed=32),
            out_dir,
            CVVAETrainConfig(
                stage=1,
                steps=3,
                batch_size=1,
                frames=5,
                crop_sizes=(32,),
                image_prob=0.0,
                dtype="fp32",
                lr=1e-4,
                warmup_steps=1,
                accum=2,
                lpips_weight=0.0,
                save_every=10,
                log_every=1,
                prefetch_workers=2,
                backup_cmd=backup_cmd,
                max_runtime_min=0.0,
            ),
            torch.device("cpu"),
            resume=out_dir,
        )
    log2 = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["step"] for r in log2] == [1, 2, 3]

    # Next resume sees step 3 >= 3 with unconfirmed backup -> retries final backup_cmd and marks completed
    teacher3, model3 = make_pair(113)
    status3: dict[str, object] = {}
    train(
        model3,
        teacher3,
        VideoClipLibrary(video_dir=vid_dir, seed=33),
        out_dir,
        CVVAETrainConfig(
            stage=1,
            steps=3,
            batch_size=1,
            frames=5,
            crop_sizes=(32,),
            image_prob=0.0,
            dtype="fp32",
            lr=1e-4,
            warmup_steps=1,
            accum=2,
            lpips_weight=0.0,
            save_every=10,
            log_every=1,
            backup_cmd=backup_cmd,
            max_runtime_min=0.0,
        ),
        torch.device("cpu"),
        resume=out_dir,
        run_status=status3,
    )
    assert status3 == {"last_step": 3, "completed": True, "exited_by_runtime": False}
    events3 = [json.loads(line) for line in hook_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(events3) == 2
    assert events3[1]["CV_VAE_STEP"] == "3"
    assert events3[1]["CV_VAE_BACKUP_REASON"] == "final"



