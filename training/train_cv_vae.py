"""Two-stage trainer for the causal FLUX.2 video VAE (CV-VAE).

Stage 1 trains the inflated encoder/decoder with reconstruction, temporal
anti-flicker, perceptual, KL, and bidirectional frozen-FLUX.2 latent-space
alignment. Stage 2 can freeze the encoder/quant convolution (locking the latent
interface) and fine-tune the decoder with a lightweight spectral-normalized
PatchGAN hinge loss.

The module intentionally keeps data loading simple and auditable: clips come
from a JSONL manifest or a recursively scanned directory (including unpacked
tar-shard layouts), while image anchors come from an image directory or random
single-frame video windows.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import random
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from training.cv_vae import CausalFlux2VAE, load_cv_vae
from training.latents import normalize_patched, patchify_latents
from training.video_windows import decode_window, probe_clip


def decode_window_robust(
    path: Path,
    start: int,
    frames: int,
    width: int,
    height: int,
    *,
    crop_to_aspect: bool = True,
) -> torch.Tensor:
    """Decode with ``video_windows.decode_window`` and fall back to OpenCV decoding.

    Some minimal ffmpeg/mp4 combinations expose metadata that decord cannot copy
    correctly on Windows. The fallback deliberately mirrors ``decode_window``'s
    scaling/cropping semantics instead of treating the clip as unreadable.
    """

    try:
        return decode_window(path, start, frames, width, height, frame_stride=1, crop_to_aspect=crop_to_aspect)
    except Exception:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open clip: {path}")
        try:
            if start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))
            rows = []
            for index in range(frames):
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"OpenCV failed to read frame {start + index} from {path}")
                rows.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            batch = np.stack(rows, axis=0)
        finally:
            cap.release()
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if crop_to_aspect:
            src_height, src_width = tensor.shape[-2:]
            scale = max(height / src_height, width / src_width)
            resized_height = max(height, int(math.ceil(src_height * scale)))
            resized_width = max(width, int(math.ceil(src_width * scale)))
            tensor = F.interpolate(tensor, size=(resized_height, resized_width), mode="bilinear", align_corners=False)
            top = (resized_height - height) // 2
            left = (resized_width - width) // 2
            return tensor[..., top : top + height, left : left + width]
        return F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".avi", ".mov"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_crop_sizes(spec: str | Iterable[int]) -> tuple[int, ...]:
    """Parse ``"256"`` or ``"256,384"`` into positive crop sizes."""

    if isinstance(spec, str):
        values = tuple(int(part.strip()) for part in spec.split(",") if part.strip())
    else:
        values = tuple(int(v) for v in spec)
    if not values or any(v < 16 or v % 16 for v in values):
        raise ValueError(f"Crop sizes must be positive multiples of 16 (FLUX.2 2x2 packed stride), got {values!r}.")
    return values


def read_video_manifest(path: Path) -> list[Path]:
    """Read a JSONL ``{"video": ...}`` manifest, resolving relative paths."""

    rows = []
    root = path.parent
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        video = Path(str(row.get("video", "")))
        if not video.name:
            raise ValueError(f"{path}:{line_number} has an empty video field.")
        rows.append(video if video.is_absolute() else root / video)
    if not rows:
        raise ValueError(f"Video manifest is empty: {path}")
    return rows


def scan_video_dir(path: Path) -> list[Path]:
    """Recursively scan a video directory or unpacked tar-shard tree."""

    rows = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if not rows:
        raise ValueError(f"No video files found below {path}")
    return rows


def scan_image_dir(path: Path) -> list[Path]:
    rows = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not rows:
        raise ValueError(f"No image files found below {path}")
    return rows


def _tensor_from_pil(image) -> torch.Tensor:
    import numpy as np

    array = np.asarray(image, dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).div(127.5).sub(1.0)


def load_image_random_crop(path: Path, size: int, rng: random.Random, margin: int = 16) -> torch.Tensor:
    """Aspect-preserving cover resize plus random square crop for one image."""

    from PIL import Image, ImageOps

    target = size + margin
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        src_w, src_h = image.size
        scale = max(target / src_w, target / src_h)
        resized = image.resize((max(target, math.ceil(src_w * scale)), max(target, math.ceil(src_h * scale))), Image.Resampling.LANCZOS)
        left0 = max(0, (resized.width - target) // 2)
        top0 = max(0, (resized.height - target) // 2)
        image = resized.crop((left0, top0, left0 + target, top0 + target))
        tensor = _tensor_from_pil(image)
    dx = rng.randint(0, margin)
    dy = rng.randint(0, margin)
    return tensor[:, dy : dy + size, dx : dx + size]


class VideoClipLibrary:
    """Random window sampler over video files and optional image anchors."""

    def __init__(
        self,
        *,
        video_manifest: Path | None = None,
        video_dir: Path | None = None,
        image_dir: Path | None = None,
        seed: int = 0,
    ) -> None:
        if video_manifest is not None and video_dir is not None:
            raise ValueError("Use either video_manifest or video_dir, not both.")
        if video_manifest is not None:
            self.videos = read_video_manifest(video_manifest)
        elif video_dir is not None:
            self.videos = scan_video_dir(video_dir)
        else:
            self.videos = []
        self.images = scan_image_dir(image_dir) if image_dir is not None else []
        if not self.videos and not self.images:
            raise ValueError("At least one video or image source is required.")
        self.rng = random.Random(seed)
        self._frame_counts: dict[Path, int] = {}

    def _probe_frames(self, path: Path) -> int:
        count = self._frame_counts.get(path)
        if count is None:
            count, _, _, _ = probe_clip(path)
            self._frame_counts[path] = int(count)
        return count

    def _random_crop(self, frames: torch.Tensor, size: int, margin: int = 16) -> torch.Tensor:
        if frames.shape[-1] == size and frames.shape[-2] == size:
            return frames
        max_x = frames.shape[-1] - size
        max_y = frames.shape[-2] - size
        if max_x < 0 or max_y < 0:
            raise ValueError(f"Cannot crop {size} from {tuple(frames.shape[-2:])}.")
        dx = self.rng.randint(0, max_x)
        dy = self.rng.randint(0, max_y)
        return frames[..., dy : dy + size, dx : dx + size]

    def sample_video_frames(self, frames: int, size: int) -> torch.Tensor:
        if not self.videos:
            raise ValueError("No video files are available.")
        margin = min(32, max(8, size // 8))
        for _ in range(max(8, len(self.videos) * 2)):
            path = self.rng.choice(self.videos)
            try:
                total = self._probe_frames(path)
                if total < frames:
                    continue
                start = self.rng.randint(0, total - frames)
                decoded = decode_window_robust(
                    path,
                    start,
                    frames,
                    size + margin,
                    size + margin,
                    crop_to_aspect=True,
                )
                return self._random_crop(decoded, size, margin)
            except Exception:
                continue
        raise RuntimeError("Could not decode a valid video window from the supplied sources.")

    def sample_image_frame(self, size: int) -> torch.Tensor:
        if self.images:
            return load_image_random_crop(self.rng.choice(self.images), size, self.rng)
        return self.sample_video_frames(1, size)

    def sample_batch(self, batch_size: int, frames: int, crop_sizes: tuple[int, ...], image_prob: float) -> dict[str, Any]:
        """Sample a homogeneous batch: either a ``T=1`` anchor batch or a video batch."""

        is_image = self.rng.random() < image_prob
        count = 1 if is_image else frames
        size = self.rng.choice(crop_sizes)
        rows = []
        for _ in range(batch_size):
            rows.append(self.sample_image_frame(size) if is_image else self.sample_video_frames(count, size))
        stacked = torch.stack(rows, 0)  # [B, T, 3, H, W]
        return {
            "pixels": stacked.permute(0, 2, 1, 3, 4).contiguous(),
            "is_image": is_image,
            "frames": count,
            "crop_size": size,
        }


class MultiScalePerceptualLoss(nn.Module):
    """Dependency-free multi-scale L1 + image-gradient perceptual fallback."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = (pred - target).abs().mean()
        for scale in (2, 4):
            if min(pred.shape[-2:]) >= scale * 4:
                pred_s = F.avg_pool2d(pred, scale, stride=scale)
                target_s = F.avg_pool2d(target, scale, stride=scale)
                loss = loss + 0.5 * (pred_s - target_s).abs().mean()
        pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
        target_dx = target[..., :, 1:] - target[..., :, :-1]
        pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
        return loss + 0.5 * (pred_dx - target_dx).abs().mean() + 0.5 * (pred_dy - target_dy).abs().mean()


class _LpipsWrapper(nn.Module):
    def __init__(self, net: str, device: torch.device) -> None:
        super().__init__()
        import lpips

        self.net = lpips.LPIPS(net=net, verbose=False).to(device).eval().requires_grad_(False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.net(pred, target).mean()


def build_perceptual_loss(backend: str, device: torch.device) -> nn.Module | None:
    """Build LPIPS when available, otherwise a clearly logged lightweight fallback."""

    if backend == "none":
        return None
    if backend not in {"auto", "lpips", "multiscale"}:
        raise ValueError(f"lpips_backend must be auto/lpips/multiscale/none, got {backend!r}.")
    if backend == "multiscale":
        logger.info("using lightweight multi-scale perceptual fallback")
        return MultiScalePerceptualLoss().to(device)
    try:
        logger.info("using lpips VGG perceptual loss")
        return _LpipsWrapper("vgg", device)
    except Exception as exc:
        if backend == "lpips":
            raise
        logger.warning("lpips package/weights unavailable (%s); using lightweight multi-scale fallback", exc)
        return MultiScalePerceptualLoss().to(device)


class PatchDiscriminator3D(nn.Module):
    """Small spectral-normalized 3D PatchGAN discriminator for hinge GAN training."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv3d(in_channels, base_channels, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1))),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv3d(base_channels, base_channels * 2, (3, 4, 4), stride=(2, 2, 2), padding=(1, 1, 1))),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv3d(base_channels * 2, base_channels * 2, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1))),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv3d(base_channels * 2, 1, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def pack_bn_video(vae: torch.nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Pack ``[B, C, T, h, w]`` raw latents and apply the FLUX.2 bn whitening."""

    batch, channels, frames, height, width = latents.shape
    flat = latents.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    packed = patchify_latents(flat)
    packed = normalize_patched(
        packed,
        vae.bn.running_mean,
        vae.bn.running_var,
        float(vae.config.batch_norm_eps),
    )
    return packed.reshape(batch, frames, packed.shape[1], packed.shape[2], packed.shape[3])


@torch.no_grad()
def encode_keyframes_2d(vae_2d: torch.nn.Module, pixels: torch.Tensor, stride: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode causal key frames with the frozen 2D teacher.

    Returns raw latents ``[B, C, Lt, h, w]`` and packed bn-whitened latents
    ``[B, Lt, C*4, h//2, w//2]``. For ``T=1+4k``, ``::4`` yields exactly ``Lt``.
    """

    keys = pixels[:, :, ::stride]
    batch, channels, frames, height, width = keys.shape
    flat = keys.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    flat = flat.to(device=next(vae_2d.parameters()).device, dtype=vae_2d.dtype)
    z = vae_2d.encode(flat).latent_dist.mode()
    z = z.reshape(batch, frames, z.shape[1], z.shape[2], z.shape[3]).permute(0, 2, 1, 3, 4).contiguous()
    return z, pack_bn_video(vae_2d, z)


def _sampled_frame_pairs(pred: torch.Tensor, target: torch.Tensor, max_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
    frames = int(pred.shape[2])
    count = min(frames, max(1, max_frames))
    indices = torch.linspace(0, frames - 1, count, device=pred.device).round().long().unique()
    pred_sel = pred[:, :, indices].permute(0, 2, 1, 3, 4).flatten(0, 1)
    target_sel = target[:, :, indices].permute(0, 2, 1, 3, 4).flatten(0, 1)
    return pred_sel, target_sel


def cv_vae_generator_losses(
    model: CausalFlux2VAE,
    teacher: torch.nn.Module,
    pixels: torch.Tensor,
    *,
    perceptual: nn.Module | None,
    lpips_weight: float,
    lpips_frames: int,
    tdiff_weight: float,
    kl_weight: float,
    enc_align_weight: float,
    dec_align_weight: float,
    sample_posterior: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute the complete Stage-1/Stage-2 reconstruction and alignment objective."""

    posterior = model.encode(pixels).latent_dist
    z_sample = posterior.sample() if sample_posterior else posterior.mode()
    recon = model.decode(z_sample).sample

    l1 = (recon - pixels).abs().mean()
    if pixels.shape[2] > 1:
        pred_diff = recon[:, :, 1:] - recon[:, :, :-1]
        target_diff = pixels[:, :, 1:] - pixels[:, :, :-1]
        tdiff = (pred_diff - target_diff).abs().mean()
    else:
        tdiff = torch.zeros((), device=pixels.device, dtype=pixels.dtype)

    if perceptual is not None and lpips_weight > 0:
        pred_sel, target_sel = _sampled_frame_pairs(recon, pixels, lpips_frames)
        lpips_loss = perceptual(pred_sel, target_sel)
    else:
        lpips_loss = torch.zeros((), device=pixels.device, dtype=pixels.dtype)

    z2_native, z2_packed = encode_keyframes_2d(teacher, pixels, stride=4)
    z3_packed = pack_bn_video(model, posterior.mean)
    enc_align = (z3_packed - z2_packed.to(z3_packed)).abs().mean()

    cross = model.decode(z2_native.to(device=pixels.device, dtype=z_sample.dtype)).sample
    dec_align = (cross - pixels).abs().mean()

    mean, logvar = posterior.mean, posterior.logvar
    kl = -0.5 * (1.0 + logvar - mean.pow(2) - logvar.exp()).mean()

    total = (
        l1
        + lpips_weight * lpips_loss
        + tdiff_weight * tdiff
        + kl_weight * kl
        + enc_align_weight * enc_align
        + dec_align_weight * dec_align
    )
    metrics = {
        "l1": l1.detach(),
        "tdiff": tdiff.detach(),
        "lpips": lpips_loss.detach(),
        "enc_align": enc_align.detach(),
        "dec_align": dec_align.detach(),
        "kl": kl.detach(),
    }
    return total, metrics, recon, z_sample


def hinge_discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def hinge_generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def adaptive_gan_weight(nll_loss: torch.Tensor, generator_loss: torch.Tensor, last_weight: torch.Tensor) -> torch.Tensor:
    """LDM-style adaptive factor balancing reconstruction and GAN gradients."""

    nll_grad = torch.autograd.grad(nll_loss.float(), last_weight, retain_graph=True, allow_unused=True)[0]
    gan_grad = torch.autograd.grad(generator_loss.float(), last_weight, retain_graph=True, allow_unused=True)[0]
    if nll_grad is None or gan_grad is None:
        return torch.ones((), device=nll_loss.device, dtype=torch.float32)
    nll_norm = torch.linalg.vector_norm(nll_grad.float())
    gan_norm = torch.linalg.vector_norm(gan_grad.float()) + 1e-6
    ratio = nll_norm / gan_norm
    if not torch.isfinite(ratio):
        return torch.zeros((), device=nll_loss.device, dtype=torch.float32)
    return ratio.clamp(0.0, 1e4).detach()


def lr_scale(update: int, total_updates: int, warmup_updates: int, min_lr_ratio: float = 0.0) -> float:
    if warmup_updates > 0 and update <= warmup_updates:
        return min(1.0, update / warmup_updates)
    if warmup_updates > 0:
        progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
    else:
        progress = (update - 1) / max(1, total_updates - 1)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


@dataclass
class CVVAETrainConfig:
    stage: int = 1
    steps: int = 1000
    batch_size: int = 2
    frames: int = 0  # 0 selects 17 for stage 1 and 33 for stage 2
    crop_sizes: tuple[int, ...] = (256,)
    image_prob: float = 0.2
    dtype: str = "fp32"
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 100
    min_lr_ratio: float = 0.0
    accum: int = 1
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    ema_device: str = "cpu"
    gradient_checkpointing: bool = False
    freeze_encoder: bool = False
    gan_weight: float = 0.0
    gan_start_step: int = 0
    gan_adaptive: bool = True
    disc_lr: float | None = None
    lpips_weight: float = 0.1
    lpips_backend: str = "auto"
    lpips_frames: int = 4
    tdiff_weight: float = 0.5
    kl_weight: float = 1e-6
    enc_align_weight: float = 1.0
    dec_align_weight: float = 1.0
    sample_posterior: bool = True
    save_every: int = 100
    log_every: int = 50
    eval_every: int = 0
    eval_clips: int = 16
    eval_lengths: tuple[int, ...] = (1, 17)
    prefetch_workers: int = 0
    seed: int = 0
    backup_dir: Path | None = None
    backup_cmd: str | None = None
    max_runtime_min: float = 0.0


class _BatchPrefetcher:
    """Single-producer background prefetcher that overlaps CPU video decode with GPU steps."""

    def __init__(
        self,
        source: VideoClipLibrary,
        batch_size: int,
        frames: int,
        crop_sizes: tuple[int, ...],
        image_prob: float,
        total_batches: int,
        queue_size: int = 4,
    ) -> None:
        self._source = source
        self._batch_size = batch_size
        self._frames = frames
        self._crop_sizes = crop_sizes
        self._image_prob = image_prob
        self._total = total_batches
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=max(2, queue_size))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cv-vae-prefetch", daemon=True)
        self._thread.start()

    def _put(self, item: tuple[str, Any]) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            for _ in range(self._total):
                if self._stop.is_set():
                    return
                batch = self._source.sample_batch(
                    self._batch_size,
                    self._frames,
                    self._crop_sizes,
                    self._image_prob,
                )
                rng_state = self._source.rng.getstate() if getattr(self._source, "rng", None) is not None else None
                if not self._put(("ok", (batch, rng_state))):
                    return
        except BaseException as exc:
            self._put(("err", exc))

    def next_batch(self) -> tuple[dict[str, Any], Any]:
        kind, payload = self._queue.get()
        if kind == "err":
            raise payload
        return payload

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)


def _state_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone().contiguous() for key, value in module.state_dict().items()}


def _save_safetensors_atomic(state: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save_file(state, str(tmp))
    os.replace(tmp, path)


def _save_torch_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _ema_to_device(state: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().to(device=device).clone() if value.is_floating_point() else value.detach().clone()
        for key, value in state.items()
    }


def _update_ema(ema: dict[str, torch.Tensor], model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for key, value in model.state_dict().items():
            target = ema[key]
            value = value.detach()
            if value.is_floating_point():
                target.mul_(decay).add_(value.to(device=target.device, dtype=target.dtype), alpha=1.0 - decay)
            else:
                target.copy_(value.cpu() if target.device.type == "cpu" else value)


def _ema_cpu(ema: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().contiguous() for key, value in ema.items()}


def save_training_checkpoint(
    out: Path,
    model: CausalFlux2VAE,
    optimizer: torch.optim.Optimizer,
    *,
    update: int,
    stage: int,
    ema: dict[str, torch.Tensor] | None,
    discriminator: torch.nn.Module | None,
    disc_optimizer: torch.optim.Optimizer | None,
    source_rng_state: Any | None = None,
) -> None:
    """Atomically write model, EMA, and complete resume state."""

    out.mkdir(parents=True, exist_ok=True)
    config = {key: (list(value) if isinstance(value, tuple) else value) for key, value in model.to_config_dict().items()}
    config["_class_name"] = "CausalFlux2VAE"
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    _save_safetensors_atomic(_state_cpu(model), out / "latest.safetensors")
    if ema is not None:
        _save_safetensors_atomic(_ema_cpu(ema), out / "latest_ema.safetensors")
    payload = {
        "step": int(update),
        "stage": int(stage),
        "optimizer": optimizer.state_dict(),
        "ema": _ema_cpu(ema) if ema is not None else None,
        "python_rng_state": random.getstate(),
        "source_rng_state": source_rng_state,
        "torch_rng_state": torch.get_rng_state(),
        "time": time.time(),
    }
    if discriminator is not None:
        payload["discriminator"] = _state_cpu(discriminator)
    if disc_optimizer is not None:
        payload["disc_optimizer"] = disc_optimizer.state_dict()
    if torch.cuda.is_available():
        try:
            payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        except RuntimeError:
            pass
    _save_torch_atomic(payload, out / "trainer_state.pt")


def backup_latest(out: Path, backup_dir: Path) -> None:
    """Atomically mirror the latest checkpoint files, logs, and val grids."""

    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "config.json",
        "latest.safetensors",
        "latest_ema.safetensors",
        "trainer_state.pt",
        "train_log.jsonl",
        "val_log.jsonl",
    ):
        source = out / name
        if not source.is_file():
            continue
        target = backup_dir / name
        tmp = backup_dir / (name + ".tmp")
        shutil.copy2(source, tmp)
        os.replace(tmp, target)
    val_eval = out / "val_eval"
    if val_eval.is_dir():
        for src in val_eval.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(out)
            dst = backup_dir / rel
            if dst.is_file() and dst.stat().st_size == src.stat().st_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)


def _run_backup_cmd(cmd: str, out: Path, *, update: int, stage: int, reason: str) -> None:
    """Execute an external backup hook (e.g., gdrive_sync.py upload) with checkpoint env vars."""

    env = os.environ.copy()
    env.update(
        {
            "CV_VAE_OUT_DIR": str(out.resolve()),
            "CV_VAE_STEP": str(int(update)),
            "CV_VAE_STAGE": str(int(stage)),
            "CV_VAE_BACKUP_REASON": reason,
        }
    )
    proc = subprocess.run(cmd, shell=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"backup_cmd failed with exit code {proc.returncode} (step={update}, reason={reason})")


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def resolve_resume_path(resume: Path) -> tuple[Path, Path]:
    """Return ``(trainer_state_path, checkpoint_dir)`` for a file or directory resume argument."""

    if resume.is_dir():
        return resume / "trainer_state.pt", resume
    if resume.name == "trainer_state.pt":
        return resume, resume.parent
    raise ValueError(f"--resume must be a checkpoint directory or trainer_state.pt, got {resume}")


def _set_train_mode(model: CausalFlux2VAE, freeze_encoder: bool) -> None:
    model.train()
    if freeze_encoder:
        model.encoder.eval()
        if model.quant_conv is not None:
            model.quant_conv.eval()


def train(
    model: CausalFlux2VAE,
    teacher: torch.nn.Module,
    source: VideoClipLibrary,
    out: Path,
    config: CVVAETrainConfig,
    device: torch.device,
    *,
    resume: Path | None = None,
    val_source: VideoClipLibrary | None = None,
    run_status: dict[str, Any] | None = None,
) -> Path:
    """Train a ``CausalFlux2VAE`` and return the output checkpoint directory."""

    if config.stage not in {1, 2}:
        raise ValueError(f"stage must be 1 or 2, got {config.stage}.")
    frames = config.frames or (17 if config.stage == 1 else 33)
    if frames != 1 and (frames - 1) % 4:
        raise ValueError(f"Video frame count must be 1 + 4k, got {frames}.")
    if config.batch_size < 1 or config.steps < 1 or config.accum < 1:
        raise ValueError("steps, batch_size, and accum must be positive.")
    if not 0.0 <= config.image_prob <= 1.0:
        raise ValueError(f"image_prob must be in [0, 1], got {config.image_prob}.")
    if not 0.0 <= config.ema_decay < 1.0:
        raise ValueError(f"ema_decay must be in [0, 1), got {config.ema_decay}.")
    crop_sizes = parse_crop_sizes(config.crop_sizes)
    device = torch.device(device)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.seed)
    random.seed(config.seed)
    model.to(device)
    teacher.to(device).eval().requires_grad_(False)
    freeze_encoder = bool(config.freeze_encoder or config.stage == 2)
    model.encoder.requires_grad_(not freeze_encoder)
    if model.quant_conv is not None:
        model.quant_conv.requires_grad_(not freeze_encoder)
    if config.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    _set_train_mode(model, freeze_encoder)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable VAE parameters remain.")
    optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)

    use_gan = config.gan_weight > 0.0
    discriminator = PatchDiscriminator3D(in_channels=model.config.out_channels).to(device) if use_gan else None
    disc_optimizer = (
        torch.optim.AdamW(discriminator.parameters(), lr=config.disc_lr or config.lr, weight_decay=config.weight_decay)
        if discriminator is not None
        else None
    )
    perceptual = build_perceptual_loss(config.lpips_backend, device) if config.lpips_weight > 0 else None

    ema_device = device if config.ema_device in {"device", "cuda", "gpu"} else torch.device("cpu")
    ema = _ema_to_device(_state_cpu(model), ema_device) if config.ema_decay > 0 else None

    start_update = 0
    if resume is not None:
        state_path, checkpoint_dir = resolve_resume_path(resume)
        weights_path = checkpoint_dir / "latest.safetensors"
        if not weights_path.is_file() or not state_path.is_file():
            raise FileNotFoundError(f"Resume requires latest.safetensors and trainer_state.pt in {checkpoint_dir}")
        model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
        model.to(device)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        saved_stage = int(state.get("stage", config.stage))
        stage_transition = saved_stage != int(config.stage)
        if stage_transition:
            start_update = 0
            if ema is not None and state.get("ema") is not None:
                ema = _ema_to_device(state["ema"], ema_device)
            logger.info(
                "transitioning CV-VAE stage %d -> %d from %s (starting stage-local step at 0 with fresh optimizer/GAN)",
                saved_stage,
                config.stage,
                checkpoint_dir,
            )
        else:
            start_update = int(state.get("step", 0))
            try:
                optimizer.load_state_dict(state["optimizer"])
                _move_optimizer_state(optimizer, device)
            except ValueError as exc:
                logger.warning("optimizer state was not resumed because the trainable parameter set changed: %s", exc)
            if discriminator is not None and "discriminator" in state:
                discriminator.load_state_dict(state["discriminator"], strict=True)
            if disc_optimizer is not None and "disc_optimizer" in state:
                disc_optimizer.load_state_dict(state["disc_optimizer"])
                _move_optimizer_state(disc_optimizer, device)
            if ema is not None and state.get("ema") is not None:
                ema = _ema_to_device(state["ema"], ema_device)
            if "torch_rng_state" in state:
                torch.set_rng_state(state["torch_rng_state"])
            if "python_rng_state" in state:
                random.setstate(state["python_rng_state"])
            if state.get("source_rng_state") is not None and getattr(source, "rng", None) is not None:
                source.rng.setstate(state["source_rng_state"])
            if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
                try:
                    torch.cuda.set_rng_state_all(state["cuda_rng_state"])
                except RuntimeError as exc:
                    logger.warning("could not restore CUDA RNG state: %s", exc)
            logger.info("resumed CV-VAE stage %d at update %d from %s", config.stage, start_update, checkpoint_dir)

    backup_marker = out / ".backup_confirmed_step"

    def _confirmed_backup_step() -> int:
        if not backup_marker.is_file():
            return -1
        try:
            return int(backup_marker.read_text(encoding="utf-8").strip())
        except ValueError:
            return -1

    def _run_external_backups(update: int, *, reason: str, mark_confirmed: bool) -> None:
        if config.backup_dir is not None:
            backup_latest(out, Path(config.backup_dir))
        if config.backup_cmd:
            _run_backup_cmd(config.backup_cmd, out, update=update, stage=config.stage, reason=reason)
        if mark_confirmed:
            backup_marker.write_text(f"{int(update)}\n", encoding="utf-8")

    if start_update >= config.steps:
        if (config.backup_dir is not None or config.backup_cmd) and _confirmed_backup_step() < start_update:
            logger.info(
                "retrying unconfirmed final backup for CV-VAE stage %d at update %d",
                config.stage,
                start_update,
            )
            _run_external_backups(start_update, reason="final", mark_confirmed=True)
        logger.info(
            "CV-VAE stage %d already at update %d >= target %d; nothing to run.",
            config.stage,
            start_update,
            config.steps,
        )
        logger.info("CV_VAE_STAGE_DONE stage=%d step=%d target=%d", config.stage, start_update, config.steps)
        if run_status is not None:
            run_status.update(last_step=start_update, completed=True, exited_by_runtime=False)
        return out

    use_bf16 = config.dtype == "bf16"
    if config.dtype not in {"bf16", "fp32"}:
        raise ValueError(f"dtype must be bf16 or fp32, got {config.dtype!r}.")
    log_path = out / "train_log.jsonl"

    def write_log(row: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    last_source_rng_state = source.rng.getstate() if getattr(source, "rng", None) is not None else None

    def save_all(update: int, *, reason: str = "save") -> None:
        save_training_checkpoint(
            out,
            model,
            optimizer,
            update=update,
            stage=config.stage,
            ema=ema,
            discriminator=discriminator,
            disc_optimizer=disc_optimizer,
            source_rng_state=last_source_rng_state,
        )
        _run_external_backups(update, reason=reason, mark_confirmed=True)

    optimizer.zero_grad(set_to_none=True)
    if disc_optimizer is not None:
        disc_optimizer.zero_grad(set_to_none=True)

    val_log_path = out / "val_log.jsonl"
    remaining_micro = (config.steps - start_update) * config.accum
    prefetcher = (
        _BatchPrefetcher(
            source,
            config.batch_size,
            frames,
            crop_sizes,
            config.image_prob,
            total_batches=remaining_micro,
            queue_size=max(2, config.prefetch_workers * 2),
        )
        if config.prefetch_workers > 0 and remaining_micro > 0
        else None
    )
    t_train_start = time.monotonic()
    t_log = time.time()
    updates_since_log = 0
    last_completed_update = start_update
    exited_by_runtime = False
    try:
        for micro in range(start_update * config.accum, config.steps * config.accum):
            update = micro // config.accum + 1
            scale = lr_scale(update, config.steps, config.warmup_steps, config.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = config.lr * scale
            if disc_optimizer is not None:
                for group in disc_optimizer.param_groups:
                    group["lr"] = (config.disc_lr or config.lr) * scale

            if prefetcher is not None:
                batch, last_source_rng_state = prefetcher.next_batch()
            else:
                batch = source.sample_batch(config.batch_size, frames, crop_sizes, config.image_prob)
                last_source_rng_state = source.rng.getstate() if getattr(source, "rng", None) is not None else None
            pixels = batch["pixels"].to(device=device, dtype=torch.float32)
            autocast_enabled = use_bf16 and device.type in {"cuda", "cpu"}
            gan_active = discriminator is not None and update >= config.gan_start_step
            if gan_active:
                for param in discriminator.parameters():
                    param.requires_grad_(False)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                total, metrics, recon, _ = cv_vae_generator_losses(
                    model,
                    teacher,
                    pixels,
                    perceptual=perceptual,
                    lpips_weight=config.lpips_weight,
                    lpips_frames=config.lpips_frames,
                    tdiff_weight=config.tdiff_weight,
                    kl_weight=config.kl_weight,
                    enc_align_weight=config.enc_align_weight,
                    dec_align_weight=config.dec_align_weight,
                    sample_posterior=config.sample_posterior,
                )
                if gan_active:
                    fake_logits = discriminator(recon)
                    g_loss = hinge_generator_loss(fake_logits)
                    weight = (
                        adaptive_gan_weight(total, g_loss, model.decoder.conv_out.weight)
                        if config.gan_adaptive
                        else torch.ones((), device=device)
                    )
                    total = total + config.gan_weight * weight * g_loss
                    metrics["g_loss"] = g_loss.detach()
                    metrics["gan_weight"] = weight.detach() if isinstance(weight, torch.Tensor) else torch.tensor(weight)

            (total.float() / config.accum).backward()

            d_loss_value = None
            if gan_active:
                for param in discriminator.parameters():
                    param.requires_grad_(True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    real_logits = discriminator(pixels)
                    fake_logits_detached = discriminator(recon.detach())
                    d_loss = hinge_discriminator_loss(real_logits, fake_logits_detached)
                (d_loss.float() / config.accum).backward()
                d_loss_value = d_loss.detach()

            if (micro + 1) % config.accum == 0:
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if disc_optimizer is not None and gan_active:
                    if config.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), config.grad_clip)
                    disc_optimizer.step()
                    disc_optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    _update_ema(ema, model, config.ema_decay)

                row = {
                    "step": update,
                    "stage": config.stage,
                    "lr": optimizer.param_groups[0]["lr"],
                    "loss": float(total.detach().float().cpu()),
                    "is_image": bool(batch["is_image"]),
                    "frames": int(batch["frames"]),
                    "crop_size": int(batch["crop_size"]),
                    **{key: float(value.detach().float().cpu()) for key, value in metrics.items()},
                }
                if d_loss_value is not None:
                    row["d_loss"] = float(d_loss_value.float().cpu())
                write_log(row)
                updates_since_log += 1
                if (
                    update == 1
                    or update == config.steps
                    or (config.log_every > 0 and update % config.log_every == 0)
                ):
                    dt = max(1e-6, time.time() - t_log) / max(1, updates_since_log)
                    t_log = time.time()
                    updates_since_log = 0
                    logger.info(
                        "[stage%d step %d/%d] loss=%.4f l1=%.4f lpips=%.4f tdiff=%.4f enc=%.4f dec=%.4f lr=%.2e (%.2fs/upd)",
                        config.stage,
                        update,
                        config.steps,
                        row["loss"],
                        row.get("l1", 0.0),
                        row.get("lpips", 0.0),
                        row.get("tdiff", 0.0),
                        row.get("enc_align", 0.0),
                        row.get("dec_align", 0.0),
                        row["lr"],
                        dt,
                    )
                if (
                    val_source is not None
                    and config.eval_every > 0
                    and (update % config.eval_every == 0 or update == config.steps)
                ):
                    try:
                        val_metrics = evaluate_cv_vae(
                            model,
                            teacher,
                            val_source,
                            out / "val_eval" / f"step_{update:06d}",
                            device,
                            batch_size=1,
                            crop_sizes=(crop_sizes[0],),
                            lengths=config.eval_lengths,
                            num_clips=config.eval_clips,
                            seed=config.seed,
                        )
                    finally:
                        _set_train_mode(model, freeze_encoder)
                    with val_log_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps({"step": update, "stage": config.stage, "metrics": val_metrics}, ensure_ascii=False)
                            + "\n"
                        )
                    summary = " | ".join(
                        f"{k}(psnr={v['psnr']:.2f}, r2={v['latent_r2']:.4f}"
                        + (f", ssim={v['ssim']:.3f}" if "ssim" in v else "")
                        + ")"
                        for k, v in val_metrics.items()
                        if isinstance(v, dict) and "psnr" in v
                    )
                    logger.info("[val stage%d step %d] %s", config.stage, update, summary)
                hit_runtime_limit = (
                    config.max_runtime_min > 0.0
                    and update < config.steps
                    and (time.monotonic() - t_train_start) >= config.max_runtime_min * 60.0
                )
                saved_this_step = False
                if update % max(1, config.save_every) == 0 or update == config.steps:
                    save_all(update, reason="final" if update == config.steps else "save")
                    saved_this_step = True
                    logger.info("saved CV-VAE checkpoint at update %d", update)
                elif (
                    val_source is not None
                    and config.eval_every > 0
                    and update % config.eval_every == 0
                    and not hit_runtime_limit
                ):
                    _run_external_backups(update, reason="val", mark_confirmed=False)
                last_completed_update = update
                if hit_runtime_limit:
                    if not saved_this_step:
                        save_all(update, reason="chunk_exit")
                        logger.info("saved CV-VAE chunk checkpoint at update %d", update)
                    elapsed_s = time.monotonic() - t_train_start
                    logger.info(
                        "CV_VAE_CHUNK_DONE stage=%d step=%d target=%d elapsed_s=%.1f",
                        config.stage,
                        update,
                        config.steps,
                        elapsed_s,
                    )
                    exited_by_runtime = True
                    break
    finally:
        if prefetcher is not None:
            prefetcher.close()

    completed = (not exited_by_runtime) and last_completed_update >= config.steps
    if completed:
        logger.info("CV_VAE_STAGE_DONE stage=%d step=%d target=%d", config.stage, last_completed_update, config.steps)
    if run_status is not None:
        run_status.update(last_step=last_completed_update, completed=completed, exited_by_runtime=exited_by_runtime)

    return out


def psnr_frames(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean per-frame PSNR for ``[B, C, T, H, W]`` tensors in ``[-1, 1]``."""

    pred01 = pred.detach().float().clamp(-1, 1).add(1).mul(0.5)
    target01 = target.detach().float().clamp(-1, 1).add(1).mul(0.5)
    # Reduce over (C, H, W) per (B, T) frame before taking log10.
    mse = (pred01 - target01).pow(2).permute(0, 2, 1, 3, 4).flatten(2).mean(dim=2).clamp_min(1e-12)
    return float((-10.0 * torch.log10(mse)).mean().cpu())


def ssim_frames(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Small 7x7 windowed SSIM implementation for ``[B, C, T, H, W]`` tensors."""

    x = pred.detach().float().clamp(-1, 1).add(1).mul(0.5)
    y = target.detach().float().clamp(-1, 1).add(1).mul(0.5)
    batch, channels, frames, height, width = x.shape
    x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    y = y.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    if height < 7 or width < 7:
        mu_x, mu_y = x.mean(dim=(2, 3), keepdim=True), y.mean(dim=(2, 3), keepdim=True)
    else:
        mu_x = F.avg_pool2d(x, 7, stride=1, padding=3)
        mu_y = F.avg_pool2d(y, 7, stride=1, padding=3)
    if height < 7 or width < 7:
        xx = (x * x).mean(dim=(2, 3), keepdim=True)
        yy = (y * y).mean(dim=(2, 3), keepdim=True)
        xy = (x * y).mean(dim=(2, 3), keepdim=True)
    else:
        xx = F.avg_pool2d(x * x, 7, stride=1, padding=3)
        yy = F.avg_pool2d(y * y, 7, stride=1, padding=3)
        xy = F.avg_pool2d(x * y, 7, stride=1, padding=3)
    sigma_x = xx - mu_x * mu_x
    sigma_y = yy - mu_y * mu_y
    sigma_xy = xy - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2))
    return float(score.mean().cpu())


def latent_r2(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_f = pred.detach().float().flatten()
    target_f = target.detach().float().flatten().to(pred_f.device)
    centered = target_f - target_f.mean()
    denominator = centered.pow(2).sum().clamp_min(1e-12)
    return float((1.0 - (pred_f - target_f).pow(2).sum() / denominator).cpu())


def save_comparison_grid(pred: torch.Tensor, target: torch.Tensor, path: Path, max_frames: int = 5) -> None:
    """Save a GT-over-reconstruction PNG grid for sampled frames."""

    from PIL import Image

    frames = int(pred.shape[2])
    count = min(frames, max_frames)
    indices = torch.linspace(0, frames - 1, count).round().long().unique().cpu()
    rows = []
    for source in (target[0], pred[0]):
        row = []
        for index in indices:
            frame = source[:, int(index)].clamp(-1, 1).add(1).mul(127.5).byte().cpu()
            row.append(frame.permute(1, 2, 0).numpy())
        rows.append(row)
    import numpy as np

    grid = np.concatenate([np.concatenate(row, axis=1) for row in rows], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)


@torch.no_grad()
def evaluate_cv_vae(
    model: CausalFlux2VAE,
    teacher: torch.nn.Module,
    source: VideoClipLibrary,
    out_dir: Path,
    device: torch.device,
    *,
    batch_size: int = 1,
    crop_sizes: tuple[int, ...] = (256,),
    lengths: tuple[int, ...] = (1, 17, 33),
    num_clips: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the built-in exit-gate evaluation averaged over ``num_clips`` clips and save GT/recon grids."""

    model.eval()
    teacher.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {}
    skipped: list[int] = []
    saved_rng = getattr(source, "rng", None)
    if saved_rng is not None:
        source.rng = random.Random(seed)
    clip_runs = max(1, int(num_clips))
    try:
        for length in lengths:
            if length != 1 and (length - 1) % 4:
                continue
            psnrs: list[float] = []
            r2s: list[float] = []
            ssims: list[float] = []
            tdiffs: list[float] = []
            saved_grid = False
            for _ in range(clip_runs):
                try:
                    batch = source.sample_batch(batch_size, length, crop_sizes, 0.0)
                except RuntimeError:
                    continue
                pixels = batch["pixels"].to(device)
                posterior = model.encode(pixels).latent_dist
                recon = model.decode(posterior.mode()).sample
                _, z2_packed = encode_keyframes_2d(teacher, pixels, stride=4)
                z3_packed = pack_bn_video(model, posterior.mean)
                psnrs.append(psnr_frames(recon, pixels))
                r2s.append(latent_r2(z3_packed, z2_packed))
                if length > 1:
                    pred_diff = recon[:, :, 1:] - recon[:, :, :-1]
                    target_diff = pixels[:, :, 1:] - pixels[:, :, :-1]
                    ssims.append(ssim_frames(recon, pixels))
                    tdiffs.append(float((pred_diff - target_diff).abs().mean().cpu()))
                if not saved_grid:
                    save_comparison_grid(recon, pixels, out_dir / f"eval_t{length}_grid.png")
                    saved_grid = True
            if not psnrs:
                skipped.append(int(length))
                continue
            mean_r2 = sum(r2s) / len(r2s)
            row: dict[str, Any] = {
                "psnr": sum(psnrs) / len(psnrs),
                "latent_r2": mean_r2,
                "clips": len(psnrs),
            }
            if length > 1:
                row.update(
                    ssim=sum(ssims) / len(ssims),
                    l_tdiff=sum(tdiffs) / len(tdiffs),
                    keyframe_latent_r2=mean_r2,
                )
            metrics[f"t{length}"] = row
    finally:
        if saved_rng is not None:
            source.rng = saved_rng
    if skipped:
        metrics["skipped_lengths"] = skipped
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the MOSS-Image causal FLUX.2 video VAE.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video-manifest", type=Path)
    source.add_argument("--video-dir", type=Path, help="Video directory or unpacked tar-shard tree.")
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--base-vae", required=True, type=Path, help="Frozen native FLUX.2 AutoencoderKL directory.")
    parser.add_argument("--cv-vae", type=Path, help="Existing CausalFlux2VAE directory; otherwise inflate --base-vae.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--frames", type=int, default=0, help="Video window length; default 17 stage1, 33 stage2.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", default="256", help="Square crop or comma list such as 256,384.")
    parser.add_argument("--image-prob", type=float, default=0.2)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--disc-lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ema-device", choices=["cpu", "device"], default="cpu")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--gan-weight", type=float, default=0.0)
    parser.add_argument("--gan-start-step", type=int, default=0)
    parser.add_argument("--no-gan-adaptive", action="store_true")
    parser.add_argument("--lpips-weight", type=float, default=0.1)
    parser.add_argument("--lpips-backend", choices=["auto", "lpips", "multiscale", "none"], default="auto")
    parser.add_argument("--lpips-frames", type=int, default=4)
    parser.add_argument("--tdiff-weight", type=float, default=0.5)
    parser.add_argument("--kl-weight", type=float, default=1e-6)
    parser.add_argument("--enc-align-weight", type=float, default=1.0)
    parser.add_argument("--dec-align-weight", type=float, default=1.0)
    parser.add_argument("--deterministic-z", action="store_true", help="Use posterior mode instead of sampling.")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-dir", type=Path, help="Optional held-out validation video directory for periodic eval.")
    parser.add_argument("--val-manifest", type=Path, help="Optional held-out validation video JSONL manifest.")
    parser.add_argument("--eval-every", type=int, default=0, help="Run periodic validation every N updates (0 disables).")
    parser.add_argument("--eval-clips", type=int, default=16, help="Number of clips averaged per length during eval.")
    parser.add_argument("--eval-lengths", default="1,17", help="Comma-separated frame lengths for periodic validation.")
    parser.add_argument("--prefetch-workers", type=int, default=0, help="Background prefetch queue depth (>0 enables).")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument(
        "--backup-cmd",
        default=None,
        help="Optional shell hook executed after checkpoint/val saves with CV_VAE_{OUT_DIR,STEP,STAGE,BACKUP_REASON}.",
    )
    parser.add_argument(
        "--max-runtime-min",
        type=float,
        default=0.0,
        help="Soft wall-clock limit in minutes; saves cleanly and emits CV_VAE_CHUNK_DONE when reached (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--eval-final", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = torch.device(args.device)
    crop_sizes = parse_crop_sizes(args.crop_size)

    from training.vae import load_vae
    from training.video_model import resolve_flux_vae_weights

    teacher = load_vae(args.base_vae, device, weights_path=resolve_flux_vae_weights(args.base_vae))
    if args.cv_vae is not None:
        model = load_cv_vae(args.cv_vae, device, dtype=torch.float32)
    else:
        model = CausalFlux2VAE.from_2d_vae(teacher)
    source = VideoClipLibrary(
        video_manifest=args.video_manifest,
        video_dir=args.video_dir,
        image_dir=args.image_dir,
        seed=args.seed,
    )
    val_source = (
        VideoClipLibrary(video_manifest=args.val_manifest, video_dir=args.val_dir, seed=args.seed + 1000)
        if (args.val_dir is not None or args.val_manifest is not None)
        else None
    )
    eval_lengths = tuple(int(part.strip()) for part in args.eval_lengths.split(",") if part.strip()) or (1, 17)
    config = CVVAETrainConfig(
        stage=args.stage,
        steps=args.steps,
        batch_size=args.batch_size,
        frames=args.frames,
        crop_sizes=crop_sizes,
        image_prob=args.image_prob,
        dtype=args.dtype,
        lr=args.lr,
        disc_lr=args.disc_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        accum=args.accum,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        ema_device=args.ema_device,
        gradient_checkpointing=args.gradient_checkpointing,
        freeze_encoder=args.freeze_encoder,
        gan_weight=args.gan_weight,
        gan_start_step=args.gan_start_step,
        gan_adaptive=not args.no_gan_adaptive,
        lpips_weight=args.lpips_weight,
        lpips_backend=args.lpips_backend,
        lpips_frames=args.lpips_frames,
        tdiff_weight=args.tdiff_weight,
        kl_weight=args.kl_weight,
        enc_align_weight=args.enc_align_weight,
        dec_align_weight=args.dec_align_weight,
        sample_posterior=not args.deterministic_z,
        save_every=args.save_every,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_clips=args.eval_clips,
        eval_lengths=eval_lengths,
        prefetch_workers=args.prefetch_workers,
        seed=args.seed,
        backup_dir=args.backup_dir,
        backup_cmd=args.backup_cmd,
        max_runtime_min=args.max_runtime_min,
    )
    if args.evaluate_only:
        metrics = evaluate_cv_vae(
            model,
            teacher,
            val_source or source,
            args.out / "eval",
            device,
            batch_size=args.batch_size,
            crop_sizes=crop_sizes,
            num_clips=args.eval_clips,
            seed=args.seed,
        )
        print(json.dumps(metrics, indent=2))
        return
    run_status: dict[str, Any] = {}
    train(model, teacher, source, args.out, config, device, resume=args.resume, val_source=val_source, run_status=run_status)
    if args.eval_final and run_status.get("completed", False):
        metrics = evaluate_cv_vae(
            model,
            teacher,
            val_source or source,
            args.out / "eval",
            device,
            batch_size=args.batch_size,
            crop_sizes=crop_sizes,
            num_clips=args.eval_clips,
            seed=args.seed,
        )
        logger.info("final exit-gate metrics: %s", json.dumps(metrics))


if __name__ == "__main__":
    main()
