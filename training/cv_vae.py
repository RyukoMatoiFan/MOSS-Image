"""Causal 3D inflation of the FLUX.2 image VAE used by MOSS-Image.

``CausalFlux2VAE`` mirrors diffusers' ``AutoencoderKLFlux2`` tensor-for-tensor,
but every spatial convolution is a causal temporal convolution. Immediately
after inflation the temporal tail of every inflated kernel carries the original
2D kernel, so a one-frame video is bit-identical to the image VAE. The two
temporal downsample stages follow the video-VAE ``1 + 4k -> 1 + k`` contract:
frame zero is never temporally compressed, while later frames are compressed
causally by two factors of two.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from training.latents import denormalize_patched, normalize_patched, patchify_latents, unpatchify_latents


def _triple(value: int | tuple[int, int, int], name: str) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    if len(value) != 3:
        raise ValueError(f"{name} must be an int or a 3-tuple, got {value!r}.")
    return tuple(int(v) for v in value)


def _as_tuple(value):
    return tuple(value) if isinstance(value, (list, tuple)) else value


class CausalConv3d(nn.Conv3d):
    """Causal temporal convolution with optional exact streaming feature cache.

    The temporal kernel is applied only to current and past frames. At clip
    start, missing history is replicated from frame zero. With ``feat_cache``,
    each instance stores conceptual history and the next global input index.
    Strided temporal convolutions internally evaluate causal endpoints and keep
    endpoints divisible by the temporal stride, making chunked and unchunked
    evaluation exactly equivalent independent of chunk phase.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        *,
        bias: bool = True,
    ) -> None:
        kernel = _triple(kernel_size, "kernel_size")
        stride = _triple(stride, "stride")
        padding = _triple(padding, "padding")
        if padding[0] != 0:
            raise ValueError("CausalConv3d manages temporal padding internally; padding[0] must be zero.")
        super().__init__(
            in_channels,
            out_channels,
            kernel,
            stride=stride,
            padding=padding,
            dilation=1,
            groups=1,
            bias=bias,
            padding_mode="zeros",
        )
        self.cache_key: str | None = None

    @property
    def temporal_kernel(self) -> int:
        return int(self.kernel_size[0])

    @property
    def temporal_stride(self) -> int:
        return int(self.stride[0])

    def _conv_endpoints(self, sequence: torch.Tensor) -> torch.Tensor:
        """Convolve a sequence already containing exactly ``k_t - 1`` history frames."""
        return F.conv3d(
            sequence,
            self.weight,
            self.bias,
            stride=(1, self.stride[1], self.stride[2]),
            padding=(0, self.padding[1], self.padding[2]),
            dilation=self.dilation,
            groups=self.groups,
        )

    def forward(self, x: torch.Tensor, feat_cache: dict[str, dict[str, Any]] | None = None) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"CausalConv3d expects [B, C, T, H, W], got {tuple(x.shape)}.")
        batch_frames = int(x.shape[2])
        if batch_frames < 1:
            raise ValueError("CausalConv3d requires at least one input frame.")
        history = self.temporal_kernel - 1

        if feat_cache is None:
            pos = 0
            if history:
                context = x[:, :, :1].repeat(1, 1, history, 1, 1)
                sequence = torch.cat((context, x), dim=2)
            else:
                sequence = x
        else:
            if not self.cache_key:
                raise RuntimeError("CausalConv3d cache_key has not been assigned.")
            state = feat_cache.setdefault(self.cache_key, {"pos": 0, "cache": None})
            pos = int(state["pos"])
            cached = state["cache"]
            if history:
                if cached is None:
                    cached = x[:, :, :1].repeat(1, 1, history, 1, 1)
                sequence = torch.cat((cached.to(device=x.device, dtype=x.dtype), x), dim=2)
            else:
                sequence = x

        endpoints = self._conv_endpoints(sequence)
        # Exactly k_t-1 history frames precede the new input, so endpoint
        # position j corresponds to global input time pos+j.
        stride_t = self.temporal_stride
        if stride_t == 1:
            out = endpoints
        else:
            first = (-pos) % stride_t
            indices = list(range(first, batch_frames, stride_t))
            out = endpoints[:, :, indices]

        if feat_cache is not None:
            state = feat_cache[self.cache_key]
            if history:
                state["cache"] = sequence[:, :, -history:, :, :].detach().clone()
            state["pos"] = pos + batch_frames
        return out


class CausalGroupNorm(nn.Module):
    """GroupNorm applied independently to every frame of ``[B, C, T, H, W]``."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        y = F.group_norm(y, self.num_groups, self.weight, self.bias, self.eps)
        return y.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)


def _activation(name: str) -> nn.Module:
    if name in {"silu", "swish"}:
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "mish":
        return nn.Mish()
    raise ValueError(f"Unsupported activation {name!r}.")


class CausalResnetBlock3D(nn.Module):
    """3D causal counterpart of diffusers' ``ResnetBlock2D`` (no time embedding)."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        groups: int,
        eps: float = 1e-6,
        non_linearity: str = "silu",
        output_scale_factor: float = 1.0,
        temporal_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.output_scale_factor = float(output_scale_factor)
        self.norm1 = CausalGroupNorm(groups, in_channels, eps=eps)
        self.conv1 = CausalConv3d(
            in_channels,
            out_channels,
            (temporal_kernel_size, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
        )
        self.norm2 = CausalGroupNorm(groups, out_channels, eps=eps)
        self.dropout = nn.Dropout(0.0)
        self.conv2 = CausalConv3d(
            out_channels,
            out_channels,
            (temporal_kernel_size, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
        )
        self.nonlinearity = _activation(non_linearity)
        self.conv_shortcut = None
        if in_channels != out_channels:
            self.conv_shortcut = CausalConv3d(in_channels, out_channels, (1, 1, 1), padding=(0, 0, 0))
        self.gradient_checkpointing = False

    def _forward_impl(self, input_tensor: torch.Tensor, feat_cache=None) -> torch.Tensor:
        hidden_states = self.norm1(input_tensor)
        hidden_states = self.nonlinearity(hidden_states)
        hidden_states = self.conv1(hidden_states, feat_cache)
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.nonlinearity(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.conv2(hidden_states, feat_cache)
        if self.conv_shortcut is not None:
            input_tensor = self.conv_shortcut(input_tensor, feat_cache)
        return (input_tensor + hidden_states) / self.output_scale_factor

    def forward(self, input_tensor: torch.Tensor, feat_cache=None) -> torch.Tensor:
        if torch.is_grad_enabled() and self.gradient_checkpointing and feat_cache is None:
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self._forward_impl, input_tensor, None, use_reentrant=False)
        return self._forward_impl(input_tensor, feat_cache)


def _attention_per_frame(attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
    batch, channels, frames, height, width = x.shape
    y = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    y = attn(y, temb=None)
    return y.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)


class CausalMidBlock3D(nn.Module):
    """Causal mid block whose attention remains strictly spatial/per-frame."""

    def __init__(
        self,
        *,
        in_channels: int,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "silu",
        attention_head_dim: int = 1,
        resnet_groups: int = 32,
        add_attention: bool = True,
        temporal_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        from diffusers.models.attention_processor import Attention

        self.add_attention = bool(add_attention)
        resnets = [
            CausalResnetBlock3D(
                in_channels=in_channels,
                out_channels=in_channels,
                groups=resnet_groups,
                eps=resnet_eps,
                non_linearity=resnet_act_fn,
                temporal_kernel_size=temporal_kernel_size,
            )
        ]
        attentions = []
        if add_attention:
            attentions.append(
                Attention(
                    in_channels,
                    heads=in_channels // attention_head_dim,
                    dim_head=attention_head_dim,
                    rescale_output_factor=1.0,
                    eps=resnet_eps,
                    norm_num_groups=resnet_groups,
                    spatial_norm_dim=None,
                    residual_connection=True,
                    bias=True,
                    upcast_softmax=True,
                    _from_deprecated_attn_block=True,
                )
            )
        else:
            attentions.append(None)
        resnets.append(
            CausalResnetBlock3D(
                in_channels=in_channels,
                out_channels=in_channels,
                groups=resnet_groups,
                eps=resnet_eps,
                non_linearity=resnet_act_fn,
                temporal_kernel_size=temporal_kernel_size,
            )
        )
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        self.gradient_checkpointing = False

    def forward(self, hidden_states: torch.Tensor, feat_cache=None) -> torch.Tensor:
        hidden_states = self.resnets[0](hidden_states, feat_cache)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                hidden_states = _attention_per_frame(attn, hidden_states)
            hidden_states = resnet(hidden_states, feat_cache)
        return hidden_states


class CausalDownsample3d(nn.Module):
    """FLUX.2 convolutional spatial downsample, optionally strided causally in time."""

    def __init__(
        self,
        channels: int,
        out_channels: int,
        *,
        temporal: bool = False,
        temporal_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.out_channels = int(out_channels)
        self.temporal = bool(temporal)
        self.conv = CausalConv3d(
            channels,
            out_channels,
            (temporal_kernel_size, 3, 3),
            stride=(2 if temporal else 1, 2, 2),
            padding=(0, 0, 0),
        )

    def forward(self, hidden_states: torch.Tensor, feat_cache=None) -> torch.Tensor:
        # diffusers Downsample2D(padding=0) explicitly pads the right and bottom
        # spatial edges by one before its valid 3x3/stride-2 convolution.
        hidden_states = F.pad(hidden_states, (0, 1, 0, 1, 0, 0), mode="constant", value=0)
        return self.conv(hidden_states, feat_cache)


class CausalUpsample3d(nn.Module):
    """Nearest-neighbor spatial upsample plus optional causal temporal expansion.

    Temporal expansion maps latent frame zero to one output frame (an exact
    architectural bypass) and each later input frame to two causal output
    frames. ``time_conv`` starts as nearest-neighbor frame replication.
    """

    def __init__(
        self,
        channels: int,
        out_channels: int,
        *,
        temporal: bool = False,
        temporal_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.out_channels = int(out_channels)
        self.temporal = bool(temporal)
        self.cache_key: str | None = None
        if temporal:
            self.time_conv = CausalConv3d(
                channels,
                2 * channels,
                (temporal_kernel_size, 1, 1),
                stride=(1, 1, 1),
                padding=(0, 0, 0),
            )
            self.reset_time_conv_to_replication()
        self.conv = CausalConv3d(
            channels,
            out_channels,
            (temporal_kernel_size, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
        )

    def reset_time_conv_to_replication(self) -> None:
        """Initialize temporal generation as exact nearest-neighbor frame duplication."""
        if not self.temporal:
            return
        with torch.no_grad():
            self.time_conv.weight.zero_()
            if self.time_conv.bias is not None:
                self.time_conv.bias.zero_()
            tail = self.time_conv.weight.shape[2] - 1
            for channel in range(self.channels):
                self.time_conv.weight[channel, channel, tail, 0, 0] = 1.0
                self.time_conv.weight[self.channels + channel, channel, tail, 0, 0] = 1.0

    @staticmethod
    def _pairs(time_conv_out: torch.Tensor) -> torch.Tensor:
        first, second = time_conv_out.chunk(2, dim=1)
        return torch.stack((first, second), dim=3).flatten(2, 3)

    def _expand(self, x: torch.Tensor, conv_out: torch.Tensor, start_pos: int) -> torch.Tensor:
        pieces = []
        for index in range(int(x.shape[2])):
            global_index = start_pos + index
            if global_index == 0:
                pieces.append(x[:, :, index : index + 1])
            else:
                pieces.append(self._pairs(conv_out[:, :, index : index + 1]))
        return torch.cat(pieces, dim=2)

    def _temporal_upsample(self, x: torch.Tensor, feat_cache=None) -> torch.Tensor:
        conv_out = self.time_conv(x, feat_cache)
        if feat_cache is None:
            return self._expand(x, conv_out, 0)
        if not self.cache_key:
            raise RuntimeError("CausalUpsample3d cache_key has not been assigned.")
        state = feat_cache.setdefault(self.cache_key + ":temporal_upsample", {"pos": 0})
        pos = int(state["pos"])
        out = self._expand(x, conv_out, pos)
        state["pos"] = pos + int(x.shape[2])
        return out

    def forward(self, hidden_states: torch.Tensor, feat_cache=None) -> torch.Tensor:
        if self.temporal:
            hidden_states = self._temporal_upsample(hidden_states, feat_cache)
        batch, channels, frames, height, width = hidden_states.shape
        y = hidden_states.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        y = F.interpolate(y, scale_factor=2.0, mode="nearest")
        y = y.reshape(batch, frames, channels, height * 2, width * 2).permute(0, 2, 1, 3, 4)
        return self.conv(y, feat_cache)


class CausalDownEncoderBlock3D(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        resnet_groups: int,
        resnet_act_fn: str,
        add_downsample: bool,
        temporal_downsample: bool,
        temporal_kernel_size: int,
    ) -> None:
        super().__init__()
        resnets = []
        for index in range(num_layers):
            resnets.append(
                CausalResnetBlock3D(
                    in_channels=in_channels if index == 0 else out_channels,
                    out_channels=out_channels,
                    groups=resnet_groups,
                    non_linearity=resnet_act_fn,
                    temporal_kernel_size=temporal_kernel_size,
                )
            )
        self.resnets = nn.ModuleList(resnets)
        self.downsamplers = (
            nn.ModuleList(
                [
                    CausalDownsample3d(
                        out_channels,
                        out_channels,
                        temporal=temporal_downsample,
                        temporal_kernel_size=temporal_kernel_size,
                    )
                ]
            )
            if add_downsample
            else None
        )

    def forward(self, hidden_states: torch.Tensor, feat_cache=None) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, feat_cache)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states, feat_cache)
        return hidden_states


class CausalUpDecoderBlock3D(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        resnet_groups: int,
        resnet_act_fn: str,
        add_upsample: bool,
        temporal_upsample: bool,
        temporal_kernel_size: int,
    ) -> None:
        super().__init__()
        resnets = []
        for index in range(num_layers):
            resnets.append(
                CausalResnetBlock3D(
                    in_channels=in_channels if index == 0 else out_channels,
                    out_channels=out_channels,
                    groups=resnet_groups,
                    non_linearity=resnet_act_fn,
                    temporal_kernel_size=temporal_kernel_size,
                )
            )
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = (
            nn.ModuleList(
                [
                    CausalUpsample3d(
                        out_channels,
                        out_channels,
                        temporal=temporal_upsample,
                        temporal_kernel_size=temporal_kernel_size,
                    )
                ]
            )
            if add_upsample
            else None
        )

    def forward(self, hidden_states: torch.Tensor, feat_cache=None) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, feat_cache)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states, feat_cache)
        return hidden_states


class CausalEncoder3D(nn.Module):
    """Causal 3D equivalent of the diffusers FLUX.2 ``Encoder``."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        down_block_types: tuple[str, ...],
        block_out_channels: tuple[int, ...],
        layers_per_block: int,
        norm_num_groups: int,
        act_fn: str,
        double_z: bool = True,
        mid_block_add_attention: bool = True,
        temporal_down_stages: tuple[int, ...] = (1, 2),
        temporal_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if any(block_type != "DownEncoderBlock2D" for block_type in down_block_types):
            raise ValueError("CausalFlux2VAE supports only DownEncoderBlock2D encoder blocks.")
        self.layers_per_block = int(layers_per_block)
        self.conv_in = CausalConv3d(
            in_channels,
            block_out_channels[0],
            (temporal_kernel_size, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
        )
        self.down_blocks = nn.ModuleList([])
        output_channel = block_out_channels[0]
        for index in range(len(down_block_types)):
            input_channel = output_channel
            output_channel = block_out_channels[index]
            is_final = index == len(block_out_channels) - 1
            self.down_blocks.append(
                CausalDownEncoderBlock3D(
                    in_channels=input_channel,
                    out_channels=output_channel,
                    num_layers=layers_per_block,
                    resnet_groups=norm_num_groups,
                    resnet_act_fn=act_fn,
                    add_downsample=not is_final,
                    temporal_downsample=index in temporal_down_stages,
                    temporal_kernel_size=temporal_kernel_size,
                )
            )
        self.mid_block = CausalMidBlock3D(
            in_channels=block_out_channels[-1],
            resnet_eps=1e-6,
            resnet_act_fn=act_fn,
            attention_head_dim=block_out_channels[-1],
            resnet_groups=norm_num_groups,
            add_attention=mid_block_add_attention,
            temporal_kernel_size=temporal_kernel_size,
        )
        self.conv_norm_out = CausalGroupNorm(norm_num_groups, block_out_channels[-1], eps=1e-6)
        self.conv_act = _activation(act_fn)
        conv_out_channels = 2 * out_channels if double_z else out_channels
        self.conv_out = CausalConv3d(
            block_out_channels[-1],
            conv_out_channels,
            (temporal_kernel_size, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
        )
        self.gradient_checkpointing = False

    def forward(self, sample: torch.Tensor, feat_cache=None) -> torch.Tensor:
        sample = self.conv_in(sample, feat_cache)
        for down_block in self.down_blocks:
            sample = down_block(sample, feat_cache)
        sample = self.mid_block(sample, feat_cache)
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        return self.conv_out(sample, feat_cache)


class CausalDecoder3D(nn.Module):
    """Causal 3D equivalent of the diffusers FLUX.2 ``Decoder``."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        up_block_types: tuple[str, ...],
        block_out_channels: tuple[int, ...],
        layers_per_block: int,
        norm_num_groups: int,
        act_fn: str,
        mid_block_add_attention: bool = True,
        temporal_up_stages: tuple[int, ...] = (1, 2),
        temporal_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if any(block_type != "UpDecoderBlock2D" for block_type in up_block_types):
            raise ValueError("CausalFlux2VAE supports only UpDecoderBlock2D decoder blocks.")
        self.layers_per_block = int(layers_per_block)
        self.conv_in = CausalConv3d(
            in_channels,
            block_out_channels[-1],
            (temporal_kernel_size, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
        )
        self.mid_block = CausalMidBlock3D(
            in_channels=block_out_channels[-1],
            resnet_eps=1e-6,
            resnet_act_fn=act_fn,
            attention_head_dim=block_out_channels[-1],
            resnet_groups=norm_num_groups,
            add_attention=mid_block_add_attention,
            temporal_kernel_size=temporal_kernel_size,
        )
        self.up_blocks = nn.ModuleList([])
        reversed_channels = list(reversed(block_out_channels))
        output_channel = reversed_channels[0]
        for index in range(len(up_block_types)):
            previous_output_channel = output_channel
            output_channel = reversed_channels[index]
            is_final = index == len(block_out_channels) - 1
            self.up_blocks.append(
                CausalUpDecoderBlock3D(
                    in_channels=previous_output_channel,
                    out_channels=output_channel,
                    num_layers=layers_per_block + 1,
                    resnet_groups=norm_num_groups,
                    resnet_act_fn=act_fn,
                    add_upsample=not is_final,
                    temporal_upsample=index in temporal_up_stages,
                    temporal_kernel_size=temporal_kernel_size,
                )
            )
            previous_output_channel = output_channel
        self.conv_norm_out = CausalGroupNorm(norm_num_groups, block_out_channels[0], eps=1e-6)
        self.conv_act = _activation(act_fn)
        self.conv_out = CausalConv3d(
            block_out_channels[0],
            out_channels,
            (temporal_kernel_size, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
        )
        self.gradient_checkpointing = False

    def forward(self, sample: torch.Tensor, feat_cache=None) -> torch.Tensor:
        sample = self.conv_in(sample, feat_cache)
        sample = self.mid_block(sample, feat_cache)
        for up_block in self.up_blocks:
            sample = up_block(sample, feat_cache)
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        return self.conv_out(sample, feat_cache)


class CausalFlux2VAE(nn.Module):
    """Causal 3D video VAE inflated from the native FLUX.2 image VAE."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        down_block_types: tuple[str, ...] = (
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
        ),
        up_block_types: tuple[str, ...] = (
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
        ),
        block_out_channels: tuple[int, ...] = (128, 256, 512, 512),
        decoder_block_out_channels: tuple[int, ...] | None = None,
        layers_per_block: int = 2,
        act_fn: str = "silu",
        latent_channels: int = 32,
        norm_num_groups: int = 32,
        sample_size: int = 1024,
        force_upcast: bool = True,
        use_quant_conv: bool = True,
        use_post_quant_conv: bool = True,
        mid_block_add_attention: bool = True,
        batch_norm_eps: float = 1e-4,
        batch_norm_momentum: float = 0.1,
        patch_size: tuple[int, int] = (2, 2),
        temporal_down_stages: tuple[int, ...] = (1, 2),
        temporal_up_stages: tuple[int, ...] = (1, 2),
        temporal_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        down_block_types = tuple(_as_tuple(down_block_types))
        up_block_types = tuple(_as_tuple(up_block_types))
        block_out_channels = tuple(int(v) for v in _as_tuple(block_out_channels))
        decoder_block_out_channels = tuple(
            int(v) for v in _as_tuple(decoder_block_out_channels or block_out_channels)
        )
        patch_size = tuple(int(v) for v in _as_tuple(patch_size))
        temporal_down_stages = tuple(int(v) for v in _as_tuple(temporal_down_stages))
        temporal_up_stages = tuple(int(v) for v in _as_tuple(temporal_up_stages))
        if len(down_block_types) != len(block_out_channels):
            raise ValueError("down_block_types and block_out_channels must have equal length.")
        if len(up_block_types) != len(decoder_block_out_channels):
            raise ValueError("up_block_types and decoder_block_out_channels must have equal length.")
        if temporal_kernel_size < 1 or temporal_kernel_size % 2 == 0:
            raise ValueError("temporal_kernel_size must be a positive odd integer.")

        self.config = SimpleNamespace(
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            down_block_types=down_block_types,
            up_block_types=up_block_types,
            block_out_channels=block_out_channels,
            decoder_block_out_channels=decoder_block_out_channels,
            layers_per_block=int(layers_per_block),
            act_fn=act_fn,
            latent_channels=int(latent_channels),
            norm_num_groups=int(norm_num_groups),
            sample_size=sample_size,
            force_upcast=bool(force_upcast),
            use_quant_conv=bool(use_quant_conv),
            use_post_quant_conv=bool(use_post_quant_conv),
            mid_block_add_attention=bool(mid_block_add_attention),
            batch_norm_eps=float(batch_norm_eps),
            batch_norm_momentum=float(batch_norm_momentum),
            patch_size=patch_size,
            temporal_down_stages=temporal_down_stages,
            temporal_up_stages=temporal_up_stages,
            temporal_kernel_size=int(temporal_kernel_size),
        )

        self.encoder = CausalEncoder3D(
            in_channels=in_channels,
            out_channels=latent_channels,
            down_block_types=down_block_types,
            block_out_channels=block_out_channels,
            layers_per_block=layers_per_block,
            norm_num_groups=norm_num_groups,
            act_fn=act_fn,
            double_z=True,
            mid_block_add_attention=mid_block_add_attention,
            temporal_down_stages=temporal_down_stages,
            temporal_kernel_size=temporal_kernel_size,
        )
        self.decoder = CausalDecoder3D(
            in_channels=latent_channels,
            out_channels=out_channels,
            up_block_types=up_block_types,
            block_out_channels=decoder_block_out_channels,
            layers_per_block=layers_per_block,
            norm_num_groups=norm_num_groups,
            act_fn=act_fn,
            mid_block_add_attention=mid_block_add_attention,
            temporal_up_stages=temporal_up_stages,
            temporal_kernel_size=temporal_kernel_size,
        )
        self.quant_conv = (
            CausalConv3d(2 * latent_channels, 2 * latent_channels, (1, 1, 1), padding=(0, 0, 0))
            if use_quant_conv
            else None
        )
        self.post_quant_conv = (
            CausalConv3d(latent_channels, latent_channels, (1, 1, 1), padding=(0, 0, 0))
            if use_post_quant_conv
            else None
        )
        self.bn = nn.BatchNorm2d(
            math.prod(patch_size) * latent_channels,
            eps=batch_norm_eps,
            momentum=batch_norm_momentum,
            affine=False,
            track_running_stats=True,
        )
        self.use_slicing = False
        self.use_tiling = False
        self._assign_cache_keys()
        self._freeze_bn()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _assign_cache_keys(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, (CausalConv3d, CausalUpsample3d)):
                module.cache_key = name

    def _freeze_bn(self) -> None:
        self.bn.requires_grad_(False)
        self.bn.eval()

    def train(self, mode: bool = True):
        result = super().train(mode)
        self._freeze_bn()
        return result

    def enable_gradient_checkpointing(self) -> None:
        for module in self.modules():
            if isinstance(module, CausalResnetBlock3D):
                module.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        for module in self.modules():
            if isinstance(module, CausalResnetBlock3D):
                module.gradient_checkpointing = False

    def _encode(self, x: torch.Tensor, feat_cache=None) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected video input [B, C, T, H, W], got {tuple(x.shape)}.")
        enc = self.encoder(x, feat_cache)
        if self.quant_conv is not None:
            enc = self.quant_conv(enc, feat_cache)
        return enc

    def encode(self, x: torch.Tensor, return_dict: bool = True):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from diffusers.models.modeling_outputs import AutoencoderKLOutput

        posterior = DiagonalGaussianDistribution(self._encode(x))
        if not return_dict:
            return (posterior,)
        return AutoencoderKLOutput(latent_dist=posterior)

    @property
    def temporal_compression_ratio(self) -> int:
        return 1 << len(self.config.temporal_down_stages)

    def encode_chunked(self, x: torch.Tensor, chunk_frames: int = 4, return_dict: bool = True):
        """Stream frame zero then causal RGB chunks with exact full-encode parity (inference-only)."""
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from diffusers.models.modeling_outputs import AutoencoderKLOutput

        stride_t = self.temporal_compression_ratio
        if chunk_frames < stride_t or chunk_frames % stride_t != 0:
            raise ValueError(
                f"chunk_frames must be a positive multiple of temporal_compression_ratio ({stride_t}), "
                f"got {chunk_frames}."
            )
        if x.ndim != 5 or x.shape[2] < 1:
            raise ValueError(f"Expected non-empty video input [B, C, T, H, W], got {tuple(x.shape)}.")
        if int(x.shape[2]) > 1 and (int(x.shape[2]) - 1) % stride_t != 0:
            raise ValueError(
                f"Expected T=1 or T=1+{stride_t}k frames for chunked encode, got T={int(x.shape[2])}."
            )
        feat_cache: dict[str, dict[str, Any]] = {}
        pieces = []
        pos = 0
        while pos < int(x.shape[2]):
            end = pos + (1 if pos == 0 else chunk_frames)
            pieces.append(self._encode(x[:, :, pos:end], feat_cache))
            pos = end
        posterior = DiagonalGaussianDistribution(torch.cat(pieces, dim=2))
        if not return_dict:
            return (posterior,)
        return AutoencoderKLOutput(latent_dist=posterior)

    def _decode(self, z: torch.Tensor, feat_cache=None) -> torch.Tensor:
        if z.ndim != 5:
            raise ValueError(f"Expected latent input [B, C, T, H, W], got {tuple(z.shape)}.")
        if self.post_quant_conv is not None:
            z = self.post_quant_conv(z, feat_cache)
        return self.decoder(z, feat_cache)

    def decode(self, z: torch.Tensor, return_dict: bool = True, generator=None):
        from diffusers.models.autoencoders.vae import DecoderOutput

        decoded = self._decode(z)
        if not return_dict:
            return (decoded,)
        return DecoderOutput(sample=decoded)

    def decode_chunked(self, z: torch.Tensor, chunk_latents: int = 1, return_dict: bool = True):
        """Stream latent frame zero then latent chunks with exact full-decode parity."""
        from diffusers.models.autoencoders.vae import DecoderOutput

        if chunk_latents < 1:
            raise ValueError(f"chunk_latents must be positive, got {chunk_latents}.")
        if z.ndim != 5 or z.shape[2] < 1:
            raise ValueError(f"Expected non-empty latent input [B, C, T, H, W], got {tuple(z.shape)}.")
        feat_cache: dict[str, dict[str, Any]] = {}
        pieces = []
        pos = 0
        while pos < int(z.shape[2]):
            end = pos + (1 if pos == 0 else chunk_latents)
            pieces.append(self._decode(z[:, :, pos:end], feat_cache))
            pos = end
        decoded = torch.cat(pieces, dim=2)
        if not return_dict:
            return (decoded,)
        return DecoderOutput(sample=decoded)

    def forward(
        self,
        sample: torch.Tensor,
        sample_posterior: bool = False,
        return_dict: bool = True,
        generator: torch.Generator | None = None,
    ):
        from diffusers.models.autoencoders.vae import DecoderOutput

        posterior = self.encode(sample).latent_dist
        z = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        dec = self.decode(z).sample
        if not return_dict:
            return (dec,)
        return DecoderOutput(sample=dec)

    @classmethod
    def from_2d_vae(cls, vae_2d) -> "CausalFlux2VAE":
        """Inflate an ``AutoencoderKLFlux2`` with exact one-frame image parity.

        Every 2D convolution is placed in the tail (current-frame) tap of its
        causal 3D kernel and preceding temporal taps are zero. Attention,
        normalization, quant convolutions, and latent batch-norm statistics are
        copied verbatim. Extra temporal-upsample generators retain their
        nearest-neighbor replication initialization.
        """
        config = vae_2d.config
        keys = (
            "in_channels",
            "out_channels",
            "down_block_types",
            "up_block_types",
            "block_out_channels",
            "decoder_block_out_channels",
            "layers_per_block",
            "act_fn",
            "latent_channels",
            "norm_num_groups",
            "sample_size",
            "force_upcast",
            "use_quant_conv",
            "use_post_quant_conv",
            "mid_block_add_attention",
            "batch_norm_eps",
            "batch_norm_momentum",
            "patch_size",
        )
        kwargs = {key: config[key] for key in keys if key in config}
        model = cls(**kwargs)
        source = vae_2d.state_dict()
        destination = model.state_dict()
        missing = []
        copied = {}
        with torch.no_grad():
            for key, value in source.items():
                if key not in destination:
                    missing.append(key)
                    continue
                target = destination[key]
                if value.ndim == 4 and target.ndim == 5:
                    if tuple(target.shape[:2]) != tuple(value.shape[:2]) or tuple(target.shape[-2:]) != tuple(value.shape[-2:]):
                        raise ValueError(f"Cannot inflate {key}: {tuple(value.shape)} -> {tuple(target.shape)}.")
                    inflated = torch.zeros_like(target)
                    inflated[:, :, -1, :, :] = value.to(device=target.device, dtype=target.dtype)
                    copied[key] = inflated
                elif tuple(value.shape) == tuple(target.shape):
                    copied[key] = value.to(device=target.device, dtype=target.dtype)
                else:
                    raise ValueError(f"State shape mismatch for {key}: {tuple(value.shape)} vs {tuple(target.shape)}.")
            if missing:
                raise ValueError(f"2D VAE tensors have no causal destination: {missing[:5]}")
            incompatible = model.load_state_dict(copied, strict=False)
            unexpected_missing = [
                k for k in incompatible.missing_keys if ".time_conv." not in k
            ]
            if unexpected_missing or incompatible.unexpected_keys:
                raise ValueError(
                    f"Incomplete 2D->3D inflation: missing={unexpected_missing[:5]}, "
                    f"unexpected={incompatible.unexpected_keys[:5]}"
                )
        model._freeze_bn()
        return model

    def to_config_dict(self) -> dict[str, Any]:
        return {key: value for key, value in vars(self.config).items()}


def save_cv_vae(model: CausalFlux2VAE, out_dir: str | Path) -> Path:
    """Save a causal VAE as ``config.json`` plus ``diffusion_pytorch_model.safetensors``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = model.to_config_dict()
    config = {key: (list(value) if isinstance(value, tuple) else value) for key, value in config.items()}
    config["_class_name"] = "CausalFlux2VAE"
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, str(out / "diffusion_pytorch_model.safetensors"))
    return out


def load_cv_vae(path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> CausalFlux2VAE:
    """Load a saved/training-checkpoint CV-VAE directory (or explicit safetensors file)."""
    root = Path(path)
    explicit_weights = None
    if root.is_file():
        explicit_weights = root
        root = root.parent
    config_path = root / "config.json"
    weights_path = explicit_weights or root / "diffusion_pytorch_model.safetensors"
    if not weights_path.is_file() and (root / "latest.safetensors").is_file():
        # Training checkpoints are themselves loadable CV-VAE directories: they
        # contain config.json plus latest.safetensors/latest_ema.safetensors.
        weights_path = root / "latest.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            "Causal VAE directory must contain config.json and either "
            f"diffusion_pytorch_model.safetensors or latest.safetensors: {root}"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("_class_name", None)
    config.pop("_diffusers_version", None)
    model = CausalFlux2VAE(**config)
    state = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device=torch.device(device), dtype=dtype)
    model.eval()
    model._freeze_bn()
    return model


def _whitening_stats(vae: CausalFlux2VAE) -> tuple[torch.Tensor, torch.Tensor, float]:
    return vae.bn.running_mean, vae.bn.running_var, float(vae.config.batch_norm_eps)


@torch.no_grad()
def encode_packed_video(vae: CausalFlux2VAE, frames: torch.Tensor) -> torch.Tensor:
    """Encode pixels in ``[-1, 1]`` to MOSS-Image packed whitened video tokens.

    Accepts unbatched ``[T, 3, H, W]`` or batched ``[B, 3, T, H, W]`` input and
    returns ``[Lt, C*4, h//2, w//2]`` or ``[B, Lt, C*4, h//2, w//2]``. For the
    native FLUX.2 shape this is the DiT's 128-channel stride-16 token grid.
    """
    unbatched = frames.ndim == 4
    if unbatched:
        if frames.shape[1] != vae.config.in_channels:
            raise ValueError(f"Expected [T, {vae.config.in_channels}, H, W], got {tuple(frames.shape)}.")
        x = frames.permute(1, 0, 2, 3).unsqueeze(0)
    elif frames.ndim == 5:
        x = frames
    else:
        raise ValueError(f"Expected [T, C, H, W] or [B, C, T, H, W], got {tuple(frames.shape)}.")
    x = x.to(device=vae.device, dtype=vae.dtype)
    posterior = vae.encode(x).latent_dist
    latents = posterior.mode()
    batch, channels, latent_frames, height, width = latents.shape
    flat = latents.permute(0, 2, 1, 3, 4).reshape(batch * latent_frames, channels, height, width)
    packed = patchify_latents(flat)
    mean, variance, eps = _whitening_stats(vae)
    packed = normalize_patched(packed, mean, variance, eps)
    packed = packed.reshape(batch, latent_frames, packed.shape[1], packed.shape[2], packed.shape[3])
    return packed[0] if unbatched else packed


@torch.no_grad()
def decode_packed_video(vae: CausalFlux2VAE, packed: torch.Tensor, *, chunked: bool = True) -> torch.Tensor:
    """Decode MOSS-Image packed whitened tokens back to frames in ``[-1, 1]``.

    Accepts ``[Lt, C*4, h, w]`` or ``[B, Lt, C*4, h, w]`` and returns
    ``[T, 3, H, W]`` or ``[B, T, 3, H, W]`` respectively.
    """
    unbatched = packed.ndim == 4
    if unbatched:
        work = packed.unsqueeze(0)
    elif packed.ndim == 5:
        work = packed
    else:
        raise ValueError(f"Expected [Lt, C, h, w] or [B, Lt, C, h, w], got {tuple(packed.shape)}.")
    work = work.to(device=vae.device, dtype=vae.dtype)
    batch, latent_frames, packed_channels, height, width = work.shape
    flat = work.reshape(batch * latent_frames, packed_channels, height, width)
    mean, variance, eps = _whitening_stats(vae)
    native = denormalize_patched(flat, mean, variance, eps)
    unpacked = unpatchify_latents(native)
    channels = unpacked.shape[1]
    z = unpacked.reshape(batch, latent_frames, channels, height * 2, width * 2).permute(0, 2, 1, 3, 4)
    decoded = vae.decode_chunked(z).sample if chunked else vae.decode(z).sample
    decoded = decoded.clamp(-1.0, 1.0)
    if unbatched:
        return decoded[0].permute(1, 0, 2, 3)
    return decoded.permute(0, 2, 1, 3, 4)
