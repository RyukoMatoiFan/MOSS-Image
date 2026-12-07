"""LoRA and full fine-tuning trainer for the MOSS-Image video DiT.

Supports both 64-channel Wan 2.1 shards and 128-channel FLUX.2 shards
(auto-detected from the cache):

* One clip per micro-step with gradient accumulation across ``--accum``
  presentations per optimizer update.
* LoRA mode trains block adapters with AdamW alongside fp32 I/O layers.
* ``--full-ft`` trains all parameters in bf16 using :class:`FusedAdafactor`
  (fp32 temporary updates + stochastic rounding back to bf16) and optional
  async block ring swapping with CPU gradient accumulation.
* ``--ref-dropout`` trains the pure-T2V fraction (clip without first-frame ref),
  ``--ref-noise-max`` perturbs clean reference latents, ``--pyoco-alpha``
  samples temporally correlated PYoCo noise, and ``--cfg-dropout`` swaps in
  the shared empty context.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from training.video_model import (
    inspect_checkpoint_latent_channels,
    load_video_checkpoint,
    video_forward,
)

logger = logging.getLogger(__name__)
VAL_SIGMAS = (0.2, 0.5, 0.8)


def _lr_scale(
    update: int,
    total_updates: int,
    warmup_updates: int,
    schedule: str,
    min_lr_ratio: float,
) -> float:
    """Learning-rate multiplier for one optimizer update."""

    if schedule not in {"constant", "cosine"}:
        raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {schedule!r}.")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}.")
    if update < 1 or total_updates < 1 or warmup_updates < 0:
        raise ValueError("update/total_updates must be positive and warmup_updates nonnegative.")
    if warmup_updates > 0 and update <= warmup_updates:
        return min(1.0, update / warmup_updates)
    if schedule == "constant":
        return 1.0
    if warmup_updates > 0:
        progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
    else:
        progress = (update - 1) / max(1, total_updates - 1)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def sample_pyoco_noise(
    shape: tuple[int, ...] | torch.Size,
    alpha: float,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample PYoCo correlated video noise with marginal ``N(0, I)`` per frame.

    For ``alpha > 0``, ``eps = alpha * eps_shared + sqrt(1 - alpha^2) * eps_ind``
    so each frame keeps unit variance while inter-frame correlation is ``alpha^2``.
    ``shape`` is expected to have time at dimension 1 (``[B, T, C, h, w]``) or
    dimension 0 when 4D (``[T, C, h, w]``).
    """

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"pyoco_alpha must be in [0, 1], got {alpha}.")
    if alpha == 0.0:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    if len(shape) == 5:
        shared_shape = (shape[0], 1, *shape[2:])
    elif len(shape) == 4:
        shared_shape = (1, *shape[1:])
    else:
        raise ValueError(f"Expected 4D or 5D latent shape for PYoCo noise, got {tuple(shape)}.")
    eps_shared = torch.randn(shared_shape, device=device, dtype=torch.float32, generator=generator)
    eps_ind = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    scale_ind = math.sqrt(max(0.0, 1.0 - alpha * alpha))
    return (alpha * eps_shared + scale_ind * eps_ind).to(dtype)


def save_video_checkpoint(model: torch.nn.Module, adapter_path: Path) -> None:
    """Save the LoRA adapter plus the trained I/O base weights beside it.

    The I/O weights live in ``<stem>.io.safetensors`` (fp32) so the video
    interface can be reconstructed alongside the adapter.
    """

    from training.lora import save_lora

    save_lora(model, adapter_path)
    save_file({
        "video_embedder.weight": model.video_embedder.weight.detach().float().cpu(),
        "video_embedder.bias": model.video_embedder.bias.detach().float().cpu(),
        "final_linear_video.weight": model.final_linear_video.weight.detach().float().cpu(),
    }, str(adapter_path.with_suffix(".io.safetensors")))


def load_video_io(model: torch.nn.Module, adapter_path: Path) -> None:
    """Restore I/O weights saved next to an adapter by :func:`save_video_checkpoint`."""

    io_path = adapter_path.with_suffix(".io.safetensors")
    if not io_path.is_file():
        raise FileNotFoundError(f"I/O checkpoint missing beside adapter: {io_path}")
    state = load_file(str(io_path))
    model.video_embedder.load_state_dict({
        "weight": state["video_embedder.weight"].to(model.video_embedder.weight.dtype),
        "bias": state["video_embedder.bias"].to(model.video_embedder.bias.dtype),
    })
    model.final_linear_video.load_state_dict({
        "weight": state["final_linear_video.weight"].to(model.final_linear_video.weight.dtype),
    })


class ClipDataset:
    """Lazy shard reader over a video_precache output directory."""

    def __init__(self, cache: Path) -> None:
        self.cache = cache
        self.rows = [json.loads(line) for line in (cache / "index.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
        if not self.rows:
            raise ValueError(f"Empty index: {cache / 'index.jsonl'}")
        missing = [row["file"] for row in self.rows if not (cache / str(row["file"])).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing shards: {missing[:3]}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        shard = load_file(str(self.cache / str(row["file"])))
        if "context" not in shard:
            raise KeyError(f"{row['file']} has no context; run video_precache with --text.")
        return {
            "latents": shard["latents"],      # [Lt, C, h, w] bf16, whitened
            "ref": shard["ref"],              # [C, h, w] bf16, clean first frame
            "context": shard["context"],      # [seq, text_dim] bf16
        }

    @property
    def latent_channels(self) -> int:
        return int(self[0]["latents"].shape[1])


def train(cache: Path, dit: Path, out: Path, *, steps: int, lr: float, rank: int,
          alpha: float, accum: int, ref_dropout: float, cfg_dropout: float,
          device: torch.device, save_every: int, log_every: int, seed: int,
          resume: Path | None, head_init: str, gradient_checkpointing: bool,
          io_lr: float | None = None, grad_clip: float = 1.0, wd: float = 0.01,
          warmup_updates: int = 150, val_every: int = 250, val_count: int = 8,
          val_cache: Path | None = None, full_ft: bool = False,
          blocks_to_swap: int = 42, pyoco_alpha: float = 0.0,
          ref_noise_max: float = 0.0, io_init: Path | None = None,
          image_cache: Path | None = None, image_prob: float = 0.0,
          flow_mu: float = -1.09, flow_cutoff: float = 0.95,
          i2v_mode: str = "ref", train_scope: str = "all",
          diff_loss_weight: float = 0.0, diffusion_forcing_prob: float = 0.0,
          lr_schedule: str = "constant", min_lr_ratio: float = 0.1,
          ema_decay: float = 0.0, keep_named_steps: set[int] | None = None,
          repa_cache: Path | None = None, repa_layer: int = 14,
          repa_weight: float = 0.5, repa_loss_type: str = "trd",
          repa_margin: float = 0.05, repa_cos_weight: float = 0.5,
          repa_lr: float | None = None, repa_proj_dim: int = 2048) -> Path:
    """Run LoRA or full fine-tuning (FFT); returns the final checkpoint path.

    ``full_ft`` trains all bf16 parameters with :class:`FusedAdafactor`
    (absolute LR, FP32 temporary updates, and stochastic rounding back to bf16)
    and optional :class:`VideoBlockRingOffloader` block swapping with CPU
    gradient accumulation when ``accum > 1``.
    """

    from training.flow import FlowMatcher
    from training.lora import inject_lora, load_lora

    if not 0.0 <= pyoco_alpha <= 1.0:
        raise ValueError(f"pyoco_alpha must be in [0, 1], got {pyoco_alpha}.")
    if not 0.0 <= ref_noise_max <= 1.0:
        raise ValueError(f"ref_noise_max must be in [0, 1], got {ref_noise_max}.")
    if not 0.0 <= image_prob <= 1.0:
        raise ValueError(f"image_prob must be in [0, 1], got {image_prob}.")
    if train_scope not in {"all", "attn"}:
        raise ValueError(f"train_scope must be 'all' or 'attn', got {train_scope!r}.")
    if not math.isfinite(diff_loss_weight) or diff_loss_weight < 0.0:
        raise ValueError(f"diff_loss_weight must be finite and >= 0, got {diff_loss_weight}.")
    if not 0.0 <= diffusion_forcing_prob <= 1.0:
        raise ValueError(f"diffusion_forcing_prob must be in [0, 1], got {diffusion_forcing_prob}.")
    if lr_schedule not in {"constant", "cosine"}:
        raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {lr_schedule!r}.")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}.")
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}.")
    if repa_cache is not None and (not math.isfinite(repa_weight) or repa_weight < 0.0):
        raise ValueError(f"repa_weight must be finite and >= 0 when --repa-cache is set, got {repa_weight}.")
    if repa_loss_type not in {"trd", "cos", "hybrid"}:
        raise ValueError(f"repa_loss_type must be 'trd', 'cos', or 'hybrid', got {repa_loss_type!r}.")
    if not math.isfinite(repa_margin) or repa_margin < 0.0:
        raise ValueError(f"repa_margin must be finite and >= 0, got {repa_margin}.")
    if repa_loss_type == "hybrid" and not 0.0 <= repa_cos_weight <= 1.0:
        raise ValueError(f"repa_cos_weight must be in [0, 1], got {repa_cos_weight}.")
    if repa_lr is not None and (not math.isfinite(repa_lr) or repa_lr < 0.0):
        raise ValueError(f"repa_lr must be finite and >= 0, got {repa_lr}.")
    if repa_proj_dim <= 0:
        raise ValueError(f"repa_proj_dim must be positive, got {repa_proj_dim}.")

    io_lr = lr if io_lr is None else io_lr

    dataset = ClipDataset(cache)
    latent_channels = dataset.latent_channels
    image_dataset = ClipDataset(image_cache) if (image_cache is not None and image_prob > 0.0) else None
    if image_dataset is not None and image_dataset.latent_channels != latent_channels:
        raise ValueError(
            f"image_cache latent_channels ({image_dataset.latent_channels}) does not match "
            f"video cache ({latent_channels})."
        )
    empty_context = load_file(str(cache / "empty.safetensors"))["context"]

    repa_active = repa_cache is not None and repa_weight > 0.0
    repa_teacher_dim: int | None = None
    if repa_active:
        repa_cache = Path(repa_cache)
        if not repa_cache.is_dir():
            raise FileNotFoundError(f"VideoREPA cache directory does not exist: {repa_cache}")
        first_repa_file = repa_cache / str(dataset.rows[0]["file"])
        if not first_repa_file.is_file():
            raise FileNotFoundError(
                f"VideoREPA teacher shard missing for {dataset.rows[0]['file']}: {first_repa_file}"
            )
        from safetensors import safe_open

        with safe_open(str(first_repa_file), framework="pt") as handle:
            if "repa" not in handle.keys():
                raise KeyError(f"VideoREPA shard has no 'repa' tensor: {first_repa_file}")
            teacher_shape = tuple(handle.get_slice("repa").get_shape())
        if len(teacher_shape) != 4:
            raise ValueError(f"VideoREPA tensor must be [T, h, w, D], got {teacher_shape} in {first_repa_file}")
        repa_teacher_dim = int(teacher_shape[-1])
        logger.info("VideoREPA cache %s teacher_dim=%d first_shape=%s", repa_cache, repa_teacher_dim, teacher_shape)
    torch.manual_seed(seed)

    dit_path = resume if (full_ft and resume is not None) else dit
    ckpt_channels = inspect_checkpoint_latent_channels(dit_path)
    if full_ft and latent_channels == 64 and ckpt_channels != 64 and resume is None and io_init is None:
        raise ValueError(
            f"--full-ft with 64-ch latents requires a 64-ch checkpoint, --resume, or --io-init "
            f"(got {dit_path} with I/O width {ckpt_channels})."
        )
    model = load_video_checkpoint(
        dit_path,
        latent_channels=latent_channels,
        dtype=torch.bfloat16,
        gradient_checkpointing=gradient_checkpointing,
        head_init=head_init,
        io_init=io_init,
    )
    logger.info(
        "loaded DiT %s (ckpt_channels=%s, target_channels=%d, full_ft=%s)",
        dit_path, ckpt_channels, latent_channels, full_ft,
    )
    if repa_active and not 0 <= repa_layer < len(model.layers):
        raise ValueError(f"repa_layer must be in [0, {len(model.layers)}), got {repa_layer}.")

    if full_ft:
        from training.fused_adafactor import FusedAdafactor
        from training.video_block_swap import VideoBlockRingOffloader

        if train_scope == "all":
            for parameter in model.parameters():
                parameter.requires_grad_(True)
        else:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            for layer in model.layers:
                for projection in ("q", "k", "v", "o"):
                    for parameter in layer.proj[projection].parameters():
                        parameter.requires_grad_(True)
                for module in (layer.q_norm, layer.k_norm, layer.norm1):
                    for parameter in module.parameters():
                        parameter.requires_grad_(True)
            for module in (
                model.video_embedder,
                model.final_linear_video,
                model.final_norm_video,
                model.time_embedding,
                model.shared_block_modulation,
                model.video_head_modulation,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        use_ring_offload = blocks_to_swap > 0 and device.type == "cuda" and len(model.layers) > 2
        if use_ring_offload:
            if not gradient_checkpointing:
                raise ValueError("full-FT ring swap requires gradient checkpointing")
            # Non-block parameters (embeddings, heads, norms) stay on GPU.
            saved_layers = model.layers
            model.layers = torch.nn.ModuleList()
            model.to(device)
            model.layers = saved_layers
            model.offloader = VideoBlockRingOffloader(
                model.layers, device, blocks_to_swap=blocks_to_swap, ring_size=2,
            )
        else:
            model.offloader = None
            model.to(device)
        model.train()
        accum_device = "cpu" if (accum > 1 and device.type == "cuda" and use_ring_offload) else "device"
        trainable_parameters = [(name, parameter) for name, parameter in model.named_parameters()
                                if parameter.requires_grad]
        if not trainable_parameters:
            raise ValueError(f"train_scope={train_scope!r} selected no trainable parameters.")
        optimizer = FusedAdafactor(
            trainable_parameters,
            lr=lr,
            weight_decay=wd,
            state_device=device,
            gradient_accumulation_device=accum_device,
        )
        optimizer.install_hooks()
        base_lrs = [group["lr"] for group in optimizer.param_groups]
    else:
        # Train the video I/O projections fully alongside block LoRA adapters.
        inject_lora(model, rank=rank, alpha=alpha, targets="blocks")
        for parameter in (*model.video_embedder.parameters(), *model.final_linear_video.parameters()):
            parameter.requires_grad_(True)
        model.video_embedder = model.video_embedder.float()
        model.final_linear_video = model.final_linear_video.float()
        if resume is not None:
            load_lora(model, resume)
            if resume.with_suffix(".io.safetensors").is_file():
                load_video_io(model, resume)
            logger.info("resumed LoRA + I/O from %s", resume)
        model.to(device)  # after inject_lora: adapters created on CPU would otherwise stay there
        model.train()
        adapters = [parameter for name, parameter in model.named_parameters()
                    if parameter.requires_grad and (".lora_A" in name or ".lora_B" in name)]
        io_parameters = [*model.video_embedder.parameters(), *model.final_linear_video.parameters()]
        adapter_ids = {id(parameter) for parameter in adapters}
        assert not any(id(parameter) in adapter_ids for parameter in io_parameters), \
            "optimizer parameter groups must be disjoint"
        optimizer = torch.optim.AdamW([
            {"params": adapters},
            {"params": io_parameters, "lr": io_lr},
        ], lr=lr, weight_decay=wd)
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        trainable_parameters = [(name, parameter) for name, parameter in model.named_parameters()
                                if parameter.requires_grad]

    repa_projector: torch.nn.Module | None = None
    repa_optimizer: torch.optim.AdamW | None = None
    repa_base_lrs: list[float] = []
    if repa_active:
        from training.video_repa import RepaProjector

        if repa_teacher_dim is None:
            raise RuntimeError("VideoREPA teacher dimension was not initialized.")
        repa_lr_value = (5.0 * lr) if repa_lr is None else float(repa_lr)
        # Deliberately detached from the DiT module tree: the projector is a
        # training-only head and must never enter model/EMA/weight checkpoints.
        repa_projector = RepaProjector(model.dim, repa_teacher_dim, hidden_dim=repa_proj_dim).float().to(device)
        repa_projector.train()
        repa_optimizer = torch.optim.AdamW(repa_projector.parameters(), lr=repa_lr_value, weight_decay=wd)
        repa_base_lrs = [group["lr"] for group in repa_optimizer.param_groups]
        logger.info(
            "VideoREPA active: layer=%d teacher_dim=%d weight=%g loss=%s lr=%g",
            repa_layer, repa_teacher_dim, repa_weight, repa_loss_type, repa_lr_value,
        )

    flow = FlowMatcher(mu=flow_mu, cutoff=flow_cutoff)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"
    rng = random.Random(seed)
    start_update = 1
    if resume is not None:
        prior_state = resume.parent / "trainer_state.pt"
        checkpoint_updates = [int(p.stem.replace("full_step", ""))
                              for p in out.glob("full_step*.safetensors")
                              if p.stem.replace("full_step", "").isdigit()]
        weights_update = max(checkpoint_updates) if checkpoint_updates else 0
        if prior_state.is_file():
            saved = torch.load(prior_state, map_location="cpu", weights_only=False)
            state_update = int(saved["update"])
            if weights_update > state_update:
                logger.warning(
                    "trainer_state.pt says update %d but the newest checkpoint is %d: "
                    "resuming at %d with fresh optimizer state",
                    state_update, weights_update, weights_update + 1,
                )
                start_update = weights_update + 1
            else:
                optimizer.load_state_dict(saved["optimizer"])
                if repa_optimizer is not None and repa_projector is not None:
                    if "repa_projector" in saved and "repa_optimizer" in saved:
                        repa_projector.load_state_dict(saved["repa_projector"])
                        repa_optimizer.load_state_dict(saved["repa_optimizer"])
                    else:
                        logger.warning("trainer_state.pt has no VideoREPA state; using a fresh projector")
                start_update = state_update + 1
            torch.set_rng_state(saved["torch_rng"].cpu())
            rng.setstate(saved["rng"])
            logger.info("resumed optimizer/RNG state at update %d", start_update)
        elif weights_update:
            start_update = weights_update + 1
            logger.info("no trainer_state.pt; resuming from checkpoint at update %d", start_update)
    order = list(range(len(dataset)))
    rng.shuffle(order)
    cursor = 0
    image_order = list(range(len(image_dataset))) if image_dataset is not None else []
    rng.shuffle(image_order)
    image_cursor = 0
    latest = out / "latest.safetensors"
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    repa_loss_sum = 0.0
    repa_micro_count = 0
    total_updates = start_update - 1 + steps
    ema_shadow = {
        name: parameter.detach().float().cpu().clone()
        for name, parameter in trainable_parameters
    } if ema_decay > 0.0 else {}

    # Fixed-noise validation probes evaluated over stratified sigmas (0.2, 0.5, 0.8)
    # matching the active conditioning mode (reference-free when ref_dropout >= 1.0).
    val_source = ClipDataset(val_cache) if val_cache is not None else dataset
    val_probes = []
    for probe_index in range(min(val_count, len(val_source))):
        probe_clip = val_source[probe_index]
        generator = torch.Generator().manual_seed(10_000 + probe_index)
        probe_noise = sample_pyoco_noise(
            (1, *probe_clip["latents"].shape),
            pyoco_alpha,
            device=torch.device("cpu"),
            dtype=torch.float32,
            generator=generator,
        )
        val_probes.append((probe_clip, probe_noise))

    @torch.no_grad()
    def validate() -> float:
        if not val_probes:
            return 0.0
        model.eval()
        offloader = getattr(model, "offloader", None)
        if offloader is not None:
            offloader.begin_forward()
        losses = []
        use_ref = ref_dropout < 1.0
        for probe_clip, probe_noise in val_probes:
            clean = probe_clip["latents"].unsqueeze(0).to(device)
            noise_dev = probe_noise.to(device)
            probe_ref = probe_clip["ref"].to(device) if use_ref else None
            probe_ctx = probe_clip["context"].to(device)
            for sigma_val in VAL_SIGMAS:
                probe_sigma = torch.tensor([sigma_val], device=device, dtype=torch.float32)
                noisy, target = flow.noisy_latent(clean, probe_sigma, noise_dev)
                predicted = video_forward(
                    model, noisy[0], probe_ctx, flow.timestep(probe_sigma), ref=probe_ref,
                    i2v_mode=i2v_mode,
                )
                if i2v_mode == "inplace" and probe_ref is not None and predicted.shape[0] > 1:
                    losses.append(torch.nn.functional.mse_loss(predicted[1:].float(), target[0, 1:].float()).item())
                else:
                    losses.append(torch.nn.functional.mse_loss(predicted.float(), target[0].float()).item())
        model.train()
        if offloader is not None:
            offloader.begin_forward()
        return sum(losses) / len(losses)

    def update_ema_shadow(update_index: int) -> None:
        if not ema_shadow:
            return
        effective_decay = min(ema_decay, (1.0 + update_index) / (10.0 + update_index))
        for name, parameter in trainable_parameters:
            shadow = ema_shadow.get(name)
            if shadow is None:
                continue
            shadow.mul_(effective_decay).add_(
                parameter.detach().float().cpu(), alpha=1.0 - effective_decay
            )

    def save_weight_checkpoints(update_index: int) -> None:
        write_named = keep_named_steps is None or update_index in keep_named_steps
        if full_ft:
            from training.weights import save_transformer

            if getattr(model, "offloader", None) is not None:
                model.offloader.offload_all()
            if write_named:
                save_transformer(model, out / f"full_step{update_index:06d}.safetensors")
            save_transformer(model, latest)
        else:
            if write_named:
                save_video_checkpoint(model, out / f"video_lora_step{update_index:06d}.safetensors")
            save_video_checkpoint(model, latest)
        if not ema_shadow:
            return
        live_weights: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, parameter in trainable_parameters:
                    shadow = ema_shadow.get(name)
                    if shadow is None:
                        continue
                    live_weights[name] = parameter.detach().cpu().clone()
                    parameter.copy_(shadow.to(device=parameter.device, dtype=parameter.dtype))
            if full_ft:
                from training.weights import save_transformer

                if write_named:
                    save_transformer(model, out / f"full_step{update_index:06d}_ema.safetensors")
                save_transformer(model, out / "latest_ema.safetensors")
            else:
                if write_named:
                    save_video_checkpoint(model, out / f"video_lora_step{update_index:06d}_ema.safetensors")
                save_video_checkpoint(model, out / "latest_ema.safetensors")
        finally:
            with torch.no_grad():
                for name, parameter in trainable_parameters:
                    live = live_weights.get(name)
                    if live is not None:
                        parameter.copy_(live.to(device=parameter.device, dtype=parameter.dtype))

    # ``steps`` counts optimizer updates; each update consumes ``accum`` clips.
    presentations = steps * accum
    for step in range(1, presentations + 1):
        micro_idx = (step - 1) % accum
        update = start_update + (step - 1) // accum
        if full_ft and micro_idx == 0:
            lr_scale = _lr_scale(update, total_updates, warmup_updates, lr_schedule, min_lr_ratio)
            for group, base in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base * lr_scale
            optimizer.begin_step()
        if full_ft:
            optimizer.set_step_enabled(micro_idx == accum - 1)

        use_image = image_dataset is not None and rng.random() < image_prob
        if use_image:
            if image_cursor >= len(image_order):
                rng.shuffle(image_order)
                image_cursor = 0
            clip_index = image_order[image_cursor]
            clip = image_dataset[clip_index]
            clip_row = image_dataset.rows[clip_index]
            image_cursor += 1
            ref = None
        else:
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            clip_index = order[cursor]
            clip = dataset[clip_index]
            clip_row = dataset.rows[clip_index]
            cursor += 1
            ref = None if rng.random() < ref_dropout else clip["ref"].to(device)
        ref_timestep = None
        if ref is not None and ref_noise_max > 0.0:
            sigma_ref = torch.rand(1, device=device) * ref_noise_max
            ref = flow.noisy_latent(ref.unsqueeze(0), sigma_ref, torch.randn_like(ref.unsqueeze(0)))[0][0]
            ref_timestep = flow.timestep(sigma_ref)
        context = empty_context.to(device) if rng.random() < cfg_dropout else clip["context"].to(device)
        clean = clip["latents"].unsqueeze(0).to(device)
        use_per_frame_sigma = (
            diffusion_forcing_prob > 0.0
            and clean.shape[1] > 1
            and rng.random() < diffusion_forcing_prob
        )
        if use_per_frame_sigma:
            sigma = flow.sample_sigma(clean.shape[1], device)
            noise = sample_pyoco_noise(clean.shape, pyoco_alpha, device=device, dtype=clean.dtype)
            s = sigma.view(1, -1, 1, 1, 1).to(clean.dtype)
            noisy = (1.0 - s) * clean + s * noise
            velocity_target = noise - clean
        else:
            sigma = flow.sample_sigma(1, device)
            noise = sample_pyoco_noise(clean.shape, pyoco_alpha, device=device, dtype=clean.dtype)
            noisy, velocity_target = flow.noisy_latent(clean, sigma, noise)
        if full_ft and getattr(model, "offloader", None) is not None:
            model.offloader.begin_forward()
        capture = repa_layer if (repa_active and not use_image) else None
        forward_output = video_forward(
            model, noisy[0], context, flow.timestep(sigma), ref=ref,
            i2v_mode=i2v_mode, ref_timestep=ref_timestep, capture_layer=capture,
        )
        if capture is None:
            predicted = forward_output
            hidden = None
        else:
            predicted, hidden = forward_output
        if i2v_mode == "inplace" and ref is not None and predicted.shape[0] > 1:
            pred_loss = predicted[1:]
            targ_loss = velocity_target[0, 1:]
        else:
            pred_loss = predicted
            targ_loss = velocity_target[0]
        loss = torch.nn.functional.mse_loss(pred_loss.float(), targ_loss.float())
        if diff_loss_weight > 0.0 and pred_loss.shape[0] >= 2:
            diff_loss = torch.nn.functional.mse_loss(
                (pred_loss[1:] - pred_loss[:-1]).float(),
                (targ_loss[1:] - targ_loss[:-1]).float(),
            )
            loss = loss + diff_loss_weight * diff_loss
        total_loss = loss
        if capture is not None:
            from training.video_repa import align_student_to_teacher_grid, compute_repa_loss

            if repa_projector is None or hidden is None or repa_cache is None:
                raise RuntimeError("VideoREPA capture is active without a projector/cache.")
            teacher_path = repa_cache / str(clip_row["file"])
            if not teacher_path.is_file():
                raise FileNotFoundError(
                    f"VideoREPA teacher shard missing for {clip_row['file']}: {teacher_path}"
                )
            teacher = load_file(str(teacher_path))["repa"].to(device)
            if teacher.ndim != 4:
                raise ValueError(f"VideoREPA tensor must be [T, h, w, D], got {tuple(teacher.shape)} in {teacher_path}")
            projected = repa_projector(hidden)
            projected = align_student_to_teacher_grid(
                projected, tuple(int(dim) for dim in teacher.shape[:3]),
            )
            repa_loss = compute_repa_loss(
                projected, teacher, loss_type=repa_loss_type,
                margin=repa_margin, cos_weight=repa_cos_weight,
            )
            total_loss = loss + repa_weight * repa_loss
            repa_loss_sum += float(repa_loss.detach().float().cpu())
            repa_micro_count += 1
        (total_loss / accum).backward()
        loss_sum += loss.item()
        if step % accum == 0:
            if full_ft:
                optimizer.finish_backward()
                if getattr(model, "offloader", None) is not None:
                    model.offloader.offload_all()
                optimizer.zero_grad(set_to_none=True)
            else:
                lr_scale = _lr_scale(update, total_updates, warmup_updates, lr_schedule, min_lr_ratio)
                for group, base in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base * lr_scale
                torch.nn.utils.clip_grad_norm_(
                    [parameter for group in optimizer.param_groups for parameter in group["params"]],
                    grad_clip,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if repa_optimizer is not None and repa_projector is not None and repa_micro_count > 0:
                lr_scale = _lr_scale(update, total_updates, warmup_updates, lr_schedule, min_lr_ratio)
                for group, base in zip(repa_optimizer.param_groups, repa_base_lrs):
                    group["lr"] = base * lr_scale
                torch.nn.utils.clip_grad_norm_(repa_projector.parameters(), grad_clip)
                repa_optimizer.step()
                repa_optimizer.zero_grad(set_to_none=True)
            update_ema_shadow(update)
            if device.type == "cuda" and (
                torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) > 2 * 2**30
            ):
                torch.cuda.empty_cache()
            if update % log_every == 0 or step == presentations:
                rate = step / (time.perf_counter() - started)
                peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                entry = {"update": update, "clips": step, "loss": round(loss_sum / accum, 5),
                         "lr": optimizer.param_groups[0]["lr"],
                         "io_lr": (optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1
                                   else optimizer.param_groups[0]["lr"]),
                         "sigma": round(float(sigma.mean().item()), 4), "clips_per_s": round(rate, 3),
                         "peak_gib": round(peak, 2)}
                if repa_optimizer is not None:
                    entry["repa_loss"] = (
                        round(repa_loss_sum / repa_micro_count, 5) if repa_micro_count > 0 else None
                    )
                if val_every > 0 and update % val_every == 0:
                    entry["val_loss"] = round(validate(), 5)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry) + "\n")
                logger.info("%s", entry)
            if (save_every > 0 and update % save_every == 0) or step == presentations:
                save_weight_checkpoints(update)
                trainer_state = {"optimizer": optimizer.state_dict(),
                                 "update": update,
                                 "torch_rng": torch.get_rng_state(), "rng": rng.getstate()}
                if repa_optimizer is not None and repa_projector is not None:
                    trainer_state["repa_projector"] = {
                        key: value.detach().cpu() for key, value in repa_projector.state_dict().items()
                    }
                    trainer_state["repa_optimizer"] = repa_optimizer.state_dict()
                torch.save(trainer_state, out / "trainer_state.pt")
            loss_sum = 0.0
            repa_loss_sum = 0.0
            repa_micro_count = 0
    if full_ft:
        optimizer.close()
    return latest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train MOSS-Image video LoRA or full fine-tune.")
    parser.add_argument("--cache", required=True, type=Path, help="video_precache output directory.")
    parser.add_argument("--dit", required=True, type=Path, help="DiT checkpoint (bundle dir or safetensors).")
    parser.add_argument("--out", required=True, type=Path, help="Checkpoint/log directory.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (for --full-ft with FusedAdafactor, typical values are 1e-5..3e-5).")
    parser.add_argument("--io-lr", type=float, default=None,
                        help="LR for the video I/O projections in LoRA mode (defaults to --lr).")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=None, help="Defaults to rank.")
    parser.add_argument("--accum", type=int, default=8, help="Gradient accumulation steps per optimizer update.")
    parser.add_argument("--ref-dropout", type=float, default=0.125, help="Fraction of pure-T2V clips.")
    parser.add_argument("--i2v-mode", choices=["ref", "inplace"], default="ref",
                        help="'ref' appends r=1 edit grid; 'inplace' pins frame 0 at r=0 with per-frame timestep.")
    parser.add_argument("--train-scope", choices=["all", "attn"], default="all",
                        help="Parameter scope for --full-ft: all weights or attention plus video/time-conditioning I/O.")
    parser.add_argument("--diff-loss-weight", type=float, default=0.0,
                        help="Weight for the temporal finite-difference velocity loss (0 disables).")
    parser.add_argument("--diffusion-forcing-prob", type=float, default=0.0,
                        help="Probability of sampling independent per-frame sigmas for multi-frame clips.")
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                        help="Post-warmup learning-rate schedule.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1,
                        help="Final learning-rate ratio for --lr-schedule cosine.")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="CPU fp32 EMA decay for trainable weights (0 disables).")
    parser.add_argument("--repa-cache", type=Path, default=None,
                        help="Optional offline VideoREPA teacher cache from training.video_repa.")
    parser.add_argument("--repa-layer", type=int, default=14,
                        help="0-based DiT block tapped for VideoREPA hidden-state distillation.")
    parser.add_argument("--repa-weight", type=float, default=0.5,
                        help="VideoREPA loss weight when --repa-cache is set (0 disables).")
    parser.add_argument("--repa-loss-type", choices=["trd", "cos", "hybrid"], default="trd",
                        help="Token-relation distillation, cosine alignment, or a weighted hybrid.")
    parser.add_argument("--repa-margin", type=float, default=0.05, help="TRD hinge margin.")
    parser.add_argument("--repa-cos-weight", type=float, default=0.5,
                        help="Cosine blend weight for --repa-loss-type hybrid.")
    parser.add_argument("--repa-lr", type=float, default=None,
                        help="Learning rate for the fp32 REPA projector AdamW (default: 5x --lr).")
    parser.add_argument("--repa-proj-dim", type=int, default=2048,
                        help="Hidden width of the training-only REPA projector MLP.")
    parser.add_argument("--ref-noise-max", type=float, default=0.0,
                        help="Max flow noise sigma applied to clean reference frame (0 disables).")
    parser.add_argument("--pyoco-alpha", type=float, default=0.0,
                        help="PYoCo temporal noise correlation factor in [0, 1] (0 = i.i.d. noise).")
    parser.add_argument("--flow-mu", type=float, default=-1.09,
                        help="Logit-normal mean for FlowMatcher (more negative shifts toward higher sigma).")
    parser.add_argument("--flow-cutoff", type=float, default=0.95,
                        help="Upper truncation cutoff for FlowMatcher in (0, 1].")
    parser.add_argument("--cfg-dropout", type=float, default=0.1, help="Fraction of empty-context clips.")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--keep-named-steps", type=str, default=None,
                        help="Optional comma-separated update numbers for named step checkpoints ('none' keeps only latest).")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient-norm clip for LoRA AdamW.")
    parser.add_argument("--wd", type=float, default=0.01, help="Optimizer weight decay.")
    parser.add_argument("--warmup-updates", type=int, default=150, help="Linear LR warmup length.")
    parser.add_argument("--val-every", type=int, default=250, help="Fixed-noise validation cadence; 0 disables.")
    parser.add_argument("--val-count", type=int, default=8, help="Validation probes count.")
    parser.add_argument("--val-cache", type=Path, help="Held-out cache dir for validation probes.")
    parser.add_argument("--full-ft", action="store_true",
                        help="Full fine-tuning of all bf16 parameters using FusedAdafactor (stochastic bf16 "
                             "rounding) and optional async block ring swapping. --resume takes a full "
                             "checkpoint from save_transformer.")
    parser.add_argument("--blocks-to-swap", type=int, default=42,
                        help="Number of trailing DiT blocks to swap through the CPU/GPU ring in --full-ft.")
    parser.add_argument("--io-init", type=Path, default=None,
                        help="Optional aligned I/O .safetensors from video_align_vae.")
    parser.add_argument("--image-cache", type=Path, default=None,
                        help="Optional single-frame image cache mixed in for spatial regularization.")
    parser.add_argument("--image-prob", type=float, default=0.0,
                        help="Probability of drawing a sample from --image-cache on each micro-step.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--head-init", choices=["default", "zero"], default="default")
    parser.add_argument("--no-checkpointing", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    final = train(args.cache, args.dit, args.out, steps=args.steps, lr=args.lr, rank=args.rank,
                  alpha=args.alpha if args.alpha is not None else args.rank, accum=args.accum,
                  ref_dropout=args.ref_dropout, cfg_dropout=args.cfg_dropout,
                  device=torch.device(args.device), save_every=args.save_every, log_every=args.log_every,
                  seed=args.seed, resume=args.resume, head_init=args.head_init,
                  gradient_checkpointing=not args.no_checkpointing, io_lr=args.io_lr,
                  grad_clip=args.grad_clip, wd=args.wd, warmup_updates=args.warmup_updates,
                  val_every=args.val_every, val_count=args.val_count, val_cache=args.val_cache,
                  full_ft=args.full_ft, blocks_to_swap=args.blocks_to_swap,
                  pyoco_alpha=args.pyoco_alpha, ref_noise_max=args.ref_noise_max,
                  io_init=args.io_init, image_cache=args.image_cache, image_prob=args.image_prob,
                  flow_mu=args.flow_mu, flow_cutoff=args.flow_cutoff, i2v_mode=args.i2v_mode,
                  train_scope=args.train_scope, diff_loss_weight=args.diff_loss_weight,
                  diffusion_forcing_prob=args.diffusion_forcing_prob,
                  lr_schedule=args.lr_schedule, min_lr_ratio=args.min_lr_ratio,
                  ema_decay=args.ema_decay,
                  keep_named_steps=(
                      None if args.keep_named_steps is None else (
                          set() if args.keep_named_steps.strip().lower() in {"", "none"}
                          else {int(x.strip()) for x in args.keep_named_steps.split(",") if x.strip()}
                      )
                  ),
                  repa_cache=args.repa_cache, repa_layer=args.repa_layer,
                  repa_weight=args.repa_weight, repa_loss_type=args.repa_loss_type,
                  repa_margin=args.repa_margin, repa_cos_weight=args.repa_cos_weight,
                  repa_lr=args.repa_lr, repa_proj_dim=args.repa_proj_dim)
    logger.info("final checkpoint: %s", final)


if __name__ == "__main__":
    main()
