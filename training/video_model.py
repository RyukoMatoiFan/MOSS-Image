"""Video transformer adaptation for MOSS-Image: 64-channel Wan or 128-channel FLUX.2 I/O.

Loads the released 5B MOSS-Image DiT. When adapting to 64-channel Wan latents,
re-initializes ONLY the two latent I/O layers (``video_embedder`` and
``final_linear_video``) while keeping the 42 joint blocks, shared modulation,
and text adapter untouched. When training natively on 128-channel FLUX.2
latents, loads the full pretrained weights untouched.

``video_forward`` mirrors ``MOSSImageTransformer._forward_sample`` with two
changes: the target is T latent frames (each its own token grid with per-frame
RoPE time ``t = text_length + k``), and the head predicts velocities for ALL
target frames, not just one grid.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from training.video_rope import frame_times_a2, rope_coordinates_video


VIDEO_LATENT_CHANNELS = 64


def load_video_transformer(path: Path, *, latent_channels: int = VIDEO_LATENT_CHANNELS,
                           dtype: torch.dtype = torch.bfloat16,
                           gradient_checkpointing: bool = False,
                           head_init: str = "default") -> nn.Module:
    """Load the MOSS DiT with re-initialized ``latent_channels`` I/O layers.

    Args:
        path: Bundle root, transformer directory, or single-file Comfy DiT safetensors.
        latent_channels: Packed channels per token (64 for Wan after the 2x2 pack).
        dtype: Parameter dtype for the frozen base (bf16 keeps the host copy small).
        gradient_checkpointing: Recompute joint blocks in backward.
        head_init: ``"default"`` (random, SANA-Video style) or ``"zero"`` for the
            final velocity head.

    Returns:
        Transformer on CPU in ``dtype``, eval mode, with fresh I/O layers.
    """

    
    import json

    from training import weights as weights_mod
    from training.model import MOSSImageTransformer

    if head_init not in {"default", "zero"}:
        raise ValueError(f"head_init must be 'default' or 'zero', got {head_init!r}.")
    directory = weights_mod.transformer_directory(Path(path))
    state = weights_mod.load_tensor_file(directory)
    if "video_embedder.bias" not in state:
        for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
            if prefix + "video_embedder.bias" in state:
                state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
                break
    weights_mod._split_comfy_qkv(state)
    config_path = (directory.parent if directory.is_file() else directory) / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        architecture = {
            "dim": int(config["dim"]), "ffn_dim": int(config["ffn_dim"]),
            "num_heads": int(config["num_heads"]), "num_layers": int(config["num_layers"]),
            "text_dim": int(config.get("text_dim", 4096)), "freq_dim": int(config.get("freq_dim", 256)),
            "latent_channels": latent_channels, "rope_base": float(config.get("rope_base", 10000.0)),
        }
    else:
        architecture = weights_mod.architecture_from_state(state)
        architecture["latent_channels"] = latent_channels
    io_keys = {"video_embedder.weight", "video_embedder.bias", "final_linear_video.weight"}
    with torch.device("meta"):
        model = MOSSImageTransformer(**architecture, gradient_checkpointing=gradient_checkpointing)
    # Replace the meta I/O modules with fresh real ones; the checkpoint's 128-channel
    # versions are intentionally NOT loaded (that is the whole re-initialization).
    model.video_embedder = nn.Linear(latent_channels, architecture["dim"], dtype=dtype)
    model.final_linear_video = nn.Linear(architecture["dim"], latent_channels, bias=False, dtype=dtype)
    if head_init == "zero":
        nn.init.zeros_(model.final_linear_video.weight)
    required = set(model.state_dict()) - {"rope.bands"} - io_keys
    aligned = weights_mod._strip_prefix(state, required)
    missing = sorted(required - set(aligned))
    if missing:
        raise ValueError(f"Checkpoint is missing transformer weights: {missing[:8]}")
    del state
    cast = {key: aligned.pop(key).to(device="cpu", dtype=dtype) for key in required}
    incompatible = model.load_state_dict(cast, strict=False, assign=True)
    leftover = [key for key in incompatible.missing_keys
                if key != "rope.bands" and key not in io_keys]
    if leftover:
        raise ValueError(f"Failed to load transformer weights: {leftover[:8]}")
    model.rope.bands = model.rope.default_bands(torch.device("cpu"))
    model.eval()
    return model


def resolve_text_encoder_weights(bundle: Path) -> Path | None:
    """Return the first Comfy single-file text encoder safetensors in ``bundle``, if any."""

    return next(iter(sorted(Path(bundle, "text_encoders").glob("*.safetensors"))), None)


def resolve_flux_vae_weights(vae_dir: Path) -> Path | None:
    """Return a Comfy single-file FLUX.2 VAE safetensors when Diffusers weights are absent."""

    directory = Path(vae_dir)
    if (directory / "diffusion_pytorch_model.safetensors").is_file() or (directory / "diffusion_pytorch_model.bin").is_file():
        return None
    return next(iter(sorted(directory.glob("*.safetensors"))), None)


def inspect_checkpoint_latent_channels(path: Path) -> int | None:
    """Inspect ``final_linear_video.weight`` output width in a DiT checkpoint header."""

    import json

    from safetensors import safe_open

    from training import weights as weights_mod

    directory = weights_mod.transformer_directory(Path(path))
    shard_paths: list[Path] = []
    if directory.is_file():
        shard_paths = [directory]
    else:
        single = directory / "diffusion_pytorch_model.safetensors"
        index = directory / "diffusion_pytorch_model.safetensors.index.json"
        if single.is_file():
            shard_paths = [single]
        elif index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            for key, filename in mapping.items():
                if key.endswith("final_linear_video.weight"):
                    shard = (directory / filename).resolve()
                    if shard.is_file():
                        shard_paths = [shard]
                    break
    prefixes = ("", "model.diffusion_model.", "diffusion_model.", "transformer.", "model.")
    for shard in shard_paths:
        try:
            with safe_open(str(shard), framework="pt") as handle:
                keys = set(handle.keys())
                for prefix in prefixes:
                    full_key = prefix + "final_linear_video.weight"
                    if full_key in keys:
                        return int(handle.get_slice(full_key).get_shape()[0])
        except Exception:
            continue
    config_path = (directory.parent if directory.is_file() else directory) / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if "latent_channels" in config:
            return int(config["latent_channels"])
    return None


def load_video_checkpoint(
    dit_path: Path,
    *,
    latent_channels: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = False,
    head_init: str = "default",
    io_init: Path | None = None,
) -> nn.Module:
    """Load a video DiT checkpoint, preserving matching I/O weights untouched.

    - If the checkpoint's ``final_linear_video.weight`` matches ``latent_channels``
      (e.g., 128-ch FLUX.2 or a full 64-ch Wan checkpoint), loads the complete
      checkpoint via :func:`training.weights.load_transformer` without I/O re-init.
    - If loading a 128-ch base checkpoint with ``latent_channels=64``, re-initializes
      only the video I/O layers via :func:`load_video_transformer`.
    - When ``io_init`` is provided, loads ``video_embedder.*`` and
      ``final_linear_video.weight`` from that safetensors file.
    """

    from safetensors.torch import load_file

    from training.weights import load_transformer

    ckpt_channels = inspect_checkpoint_latent_channels(dit_path)
    target_channels = ckpt_channels if latent_channels is None else latent_channels
    if target_channels is None:
        target_channels = VIDEO_LATENT_CHANNELS
    if ckpt_channels == target_channels:
        model = load_transformer(dit_path, gradient_checkpointing=gradient_checkpointing, dtype=dtype)
    else:
        model = load_video_transformer(
            dit_path,
            latent_channels=target_channels,
            dtype=dtype,
            gradient_checkpointing=gradient_checkpointing,
            head_init=head_init,
        )
    if io_init is not None:
        io_state = load_file(str(io_init))
        required = ("video_embedder.weight", "video_embedder.bias", "final_linear_video.weight")
        missing = [key for key in required if key not in io_state]
        if missing:
            raise ValueError(f"I/O init file {io_init} is missing keys: {missing}")
        if tuple(io_state["video_embedder.weight"].shape) != tuple(model.video_embedder.weight.shape):
            raise ValueError(
                f"I/O init shape mismatch for video_embedder.weight: "
                f"{tuple(io_state['video_embedder.weight'].shape)} vs {tuple(model.video_embedder.weight.shape)}"
            )
        if tuple(io_state["final_linear_video.weight"].shape) != tuple(model.final_linear_video.weight.shape):
            raise ValueError(
                f"I/O init shape mismatch for final_linear_video.weight: "
                f"{tuple(io_state['final_linear_video.weight'].shape)} vs {tuple(model.final_linear_video.weight.shape)}"
            )
        model.video_embedder.load_state_dict({
            "weight": io_state["video_embedder.weight"].to(dtype=model.video_embedder.weight.dtype),
            "bias": io_state["video_embedder.bias"].to(dtype=model.video_embedder.bias.dtype),
        })
        model.final_linear_video.load_state_dict({
            "weight": io_state["final_linear_video.weight"].to(dtype=model.final_linear_video.weight.dtype),
        })
    return model


@torch.no_grad()
def count_video_tokens(frames: int, height: int, width: int, text_length: int, has_ref: bool) -> int:
    """Joint sequence length for one clip."""

    return frames * height * width + (height * width if has_ref else 0) + text_length


def video_forward(model: nn.Module, noisy: torch.Tensor, context: torch.Tensor, timestep: torch.Tensor,
                  ref: torch.Tensor | None = None,
                  skip_layers: list[int] | tuple[int, ...] | None = None,
                  *,
                  i2v_mode: str = "ref",
                  ref_timestep: torch.Tensor | None = None,
                  capture_layer: int | None = None) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Predict per-frame velocities for one clip.

    Args:
        model: Transformer from :func:`load_video_transformer` (LoRA-wrapped ok).
        noisy: ``[T, C, h, w]`` noisy packed latents (C = model.latent_channels).
        context: Text states ``[seq, text_dim]`` for this clip.
        timestep: Scalar/1-element DiT timestep (``1000 * sigma``), or one
            timestep per frame with shape/length ``[T]`` for independent
            per-frame noise conditioning.
        ref: Optional clean (or lightly noise-augmented) first latent frame ``[C, h, w]``.
        skip_layers: Joint blocks to skip (SLG); empty during training.
        i2v_mode: ``"ref"`` appends ``ref`` as an ``r=1`` edit grid (legacy);
            ``"inplace"`` replaces frame 0 in place at ``r=0, t=text_length`` with
            its own modulation timestep (``ref_timestep``, default 0.0), avoiding
            ``r=1`` copy-ghosting and matching Wan 2.2 TI2V / Diffusion Forcing.
        ref_timestep: Optional scalar/1-element timestep for frame 0 in ``"inplace"`` mode.
        capture_layer: Optional 0-based joint block whose post-block video hidden
            states are returned for training-only feature distillation.

    Returns:
        Velocity ``[T, C, h, w]`` for every target frame. With ``capture_layer``,
        returns ``(velocity, hidden)`` where hidden is ``[T, h, w, model.dim]``.
    """

    from training.model import _linear_dtype, _project_video, _validate_skip_layers, rope_phases

    if i2v_mode not in {"ref", "inplace"}:
        raise ValueError(f"i2v_mode must be 'ref' or 'inplace', got {i2v_mode!r}.")
    if noisy.ndim != 4 or noisy.shape[1] != model.latent_channels:
        raise ValueError(f"noisy must be [T, {model.latent_channels}, h, w], got {tuple(noisy.shape)}.")
    frames, channels, height, width = noisy.shape
    skipped = _validate_skip_layers(skip_layers, len(model.layers))
    has_ref = ref is not None
    if has_ref and (ref.ndim != 3 or ref.shape != (channels, height, width)):
        raise ValueError(f"ref must be [{channels}, {height}, {width}] to match the frames.")
    use_inplace = has_ref and i2v_mode == "inplace"
    append_ref = has_ref and i2v_mode == "ref"
    text_length = context.shape[0]
    grids = [(0, height, width)] * frames + ([(1, height, width)] if append_ref else [])
    times = frame_times_a2(frames, text_length, 1 if append_ref else 0)
    coordinates = rope_coordinates_video(grids, text_length, noisy.device, times)
    rope = rope_phases(coordinates, model.rope.bands)
    pieces = [
        _project_video(model.video_embedder, (ref if (use_inplace and idx == 0) else frame).unsqueeze(0))
        for idx, frame in enumerate(noisy)
    ]
    if append_ref:
        pieces.append(_project_video(model.video_embedder, ref.unsqueeze(0)))
    # I/O may train in fp32 while the backbone is bf16: align embedder outputs
    # with the text dtype so the joint sequence stays single-dtype.
    video = torch.cat(pieces, 1).to(context.dtype)
    rope = rope.to(video.dtype)
    ts_tensor = torch.as_tensor(timestep, device=noisy.device, dtype=torch.float32)
    ref_ts_tensor = (
        None if ref_timestep is None else torch.as_tensor(ref_timestep, device=noisy.device, dtype=torch.float32)
    )
    timestep_count = ts_tensor.numel()
    if timestep_count not in {1, frames}:
        raise ValueError(
            f"timestep must be scalar/1-element or contain one value per frame "
            f"({frames}), got numel={timestep_count}."
        )
    per_frame_timesteps = timestep_count == frames and frames > 1
    if per_frame_timesteps:
        ts_frames = ts_tensor.reshape(frames).clone()
        if use_inplace:
            ts_frames[0] = 0.0 if ref_ts_tensor is None else ref_ts_tensor.reshape(())
        ts_all = torch.cat((ts_frames, ts_frames.mean().reshape(1)), 0)
        modulation, head = model._time_conditions(ts_all, frames + 1, noisy.device)
        frame_tokens = height * width
        token_indices = torch.full(
            (video.shape[1] + text_length,), frames, device=noisy.device, dtype=torch.long
        )
        for frame_index in range(frames):
            start = frame_index * frame_tokens
            token_indices[start:start + frame_tokens] = frame_index
    elif use_inplace:
        ts_main = ts_tensor.reshape(1)
        ts_ref = (
            torch.zeros(1, device=noisy.device, dtype=torch.float32)
            if ref_ts_tensor is None
            else ref_ts_tensor.reshape(1)
        )
        modulation, head = model._time_conditions(torch.cat((ts_ref, ts_main), 0), 2, noisy.device)
        frame_tokens = height * width
        token_indices = torch.ones(video.shape[1] + text_length, device=noisy.device, dtype=torch.long)
        token_indices[:frame_tokens] = 0
    else:
        modulation, head = model._time_conditions(timestep, 1, noisy.device)
        token_indices = None
    text = model.text_embedder(context.unsqueeze(0), rope[:, video.shape[1]:])
    tokens = torch.cat((video, text), 1)
    if model.training and not tokens.requires_grad:
        tokens.requires_grad_(True)
    captured = None
    if capture_layer is None:
        tokens = model._run_layers(tokens, rope, modulation, skipped, token_indices=token_indices)
    else:
        tokens, captured = model._run_layers(
            tokens, rope, modulation, skipped, token_indices=token_indices, capture_layer=capture_layer,
        )
    target_tokens = frames * height * width
    predicted = model.final_norm_video(tokens[:, :target_tokens].to(model.final_norm_video.weight.dtype))
    if token_indices is not None:
        head_idx = token_indices[:target_tokens]
        h_shift = head[:, 0].index_select(0, head_idx).unsqueeze(0)
        h_scale = head[:, 1].index_select(0, head_idx).unsqueeze(0)
        predicted = predicted * (1 + h_scale) + h_shift
    else:
        predicted = predicted * (1 + head[:, 1, None]) + head[:, 0, None]
    predicted = model.final_linear_video(predicted.to(_linear_dtype(model.final_linear_video)))
    velocity = (predicted.transpose(1, 2).reshape(channels, frames, height, width)
                .permute(1, 0, 2, 3))
    if capture_layer is None:
        return velocity
    if captured is None:
        raise RuntimeError(f"capture_layer {capture_layer} did not produce hidden states.")
    hidden = captured[:, :target_tokens].reshape(frames, height, width, model.dim)
    return velocity, hidden
