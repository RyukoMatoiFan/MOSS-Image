"""Bidirectional async block swap for full-FT MOSS-Image on limited VRAM.

Keeps `ring_size` (default 2) DiT blocks resident on GPU. Before block N's
forward, asynchronously prefetches block N+1 from pinned CPU memory on a
dedicated CUDA stream. During backward (which runs in reverse), prefetches
the previous block. After backward, iterates blocks for the optimizer step.

This gives ~5-6 GiB VRAM for a 5B model (2 blocks × ~250MB weights + working
memory), with async transfers overlapping computation.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)


class _BlockFlat:
    """A block's parameters flattened into one contiguous pinned CPU tensor."""

    __slots__ = ("cpu", "gpu", "layout", "block_idx", "slot")

    def __init__(self, block_idx: int) -> None:
        self.block_idx = block_idx
        self.cpu: torch.Tensor | None = None      # pinned flat CPU buffer
        self.gpu: torch.Tensor | None = None       # GPU ring slot (flat)
        self.layout: list[tuple[str, nn.Module, int, int, torch.dtype, torch.Size]] = []
        self.slot: int = -1


class VideoBlockRingOffloader:
    """Async bidirectional block swap with double-buffered GPU ring.

    Usage in the training loop's forward:
        offloader.begin_forward()
        for i, block in enumerate(model.layers):
            offloader.ensure_loaded(i)        # wait for block i on GPU
            offloader.prefetch(i + 1)         # start loading block i+1
            output = block(input)             # compute (weights on GPU)
        # ... loss.backward() calls blocks in reverse via checkpointing ...

    Usage for the optimizer step:
        Attach per-parameter hooks (e.g. ``FusedAdafactor.install_hooks()``) so
        each block's parameters update on GPU during backward while loaded, then
        call ``offloader.offload_all()`` before saving checkpoints.
    """

    def __init__(
        self,
        blocks: nn.ModuleList,
        device: torch.device,
        blocks_to_swap: int = 40,
        ring_size: int = 2,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("VideoBlockRingOffloader requires CUDA")
        self.blocks = blocks
        self.num_blocks = len(blocks)
        self.device = device
        self.blocks_to_swap = min(blocks_to_swap, self.num_blocks - 2)
        self.ring_size = min(ring_size, self.num_blocks - self.blocks_to_swap)
        self.stream = torch.cuda.Stream(device=device)

        # Blocks [0, swap_boundary) stay resident on GPU.
        # Blocks [swap_boundary, num_blocks) are swapped through the ring.
        self.swap_boundary = self.num_blocks - self.blocks_to_swap
        self.swapped_indices = list(range(self.swap_boundary, self.num_blocks))

        # Flatten each swapped block's parameters into pinned CPU tensors.
        self._flats: dict[int, _BlockFlat] = {}
        self._gpu_slots: list[torch.Tensor | None] = [None] * self.ring_size
        self._slot_free: list[bool] = [True] * self.ring_size
        self._slot_owner: list[int] = [-1] * self.ring_size
        self._load_events: dict[int, torch.cuda.Event] = {}
        self._load_counter: int = 0
        self._free_events: list[torch.cuda.Event | None] = [None] * self.ring_size

        self._prepare()
        logger.info(
            "VideoBlockRingOffloader: %d blocks (%d resident + %d swapped, ring=%d, "
            "pinned CPU %.2f GiB, GPU ring %.2f GiB)",
            self.num_blocks, self.swap_boundary, self.blocks_to_swap, self.ring_size,
            sum(f.cpu.numel() for f in self._flats.values()) / 2**30,
            sum(s.numel() for s in self._gpu_slots if s is not None) / 2**30,
        )

    def _prepare(self) -> None:
        """Flatten swapped blocks into pinned CPU buffers; allocate GPU ring."""
        for idx in self.swapped_indices:
            block = self.blocks[idx]
            flat = _BlockFlat(idx)
            # Collect all parameters: store actual byte size for views and
            # aligned byte size for the next parameter's offset in the flat buffer.
            offset = 0
            for module in block.modules():
                for name, param in module.named_parameters(recurse=False):
                    if param is None:
                        continue
                    actual = param.numel() * param.element_size()
                    aligned = (actual + 255) // 256 * 256
                    flat.layout.append((name, module, offset, actual, param.dtype, param.shape))
                    offset += aligned
            total = offset
            flat.cpu = torch.empty(total, dtype=torch.uint8, pin_memory=True)
            for name, module, off, actual, dtype, shape in flat.layout:
                view = flat.cpu[off : off + actual].view(dtype).view(shape)
                param = dict(module.named_parameters())[name]
                view.copy_(param.data.cpu())
                param.data = view
            self._flats[idx] = flat

        if self._flats:
            max_size = max(f.cpu.numel() for f in self._flats.values())
            for slot in range(self.ring_size):
                self._gpu_slots[slot] = torch.empty(max_size, dtype=torch.uint8, device=self.device)
                self._slot_free[slot] = True

        for idx in range(self.swap_boundary):
            self.blocks[idx].to(self.device)

    def _bind_to_gpu(self, flat: _BlockFlat, gpu_buffer: torch.Tensor) -> None:
        """Point a block's parameters at views into the GPU ring slot."""
        for name, module, off, actual, dtype, shape in flat.layout:
            view = gpu_buffer[off : off + actual].view(dtype).view(shape)
            param = dict(module.named_parameters())[name]
            param.data = view

    def _bind_to_cpu(self, flat: _BlockFlat) -> None:
        """Point a block's parameters back at the pinned CPU flat buffer."""
        for name, module, off, actual, dtype, shape in flat.layout:
            view = flat.cpu[off : off + actual].view(dtype).view(shape)
            param = dict(module.named_parameters())[name]
            param.data = view


    def _load_async(self, block_idx: int) -> None:
        """Start an async copy of block into its ring slot (round-robin).

        Slot = load_counter % ring_size, so block i always reuses the slot of
        block i-2 (same parity) — the ring invariant that guarantees the evicted
        block was consumed two steps ago in forward, and two steps later in
        backward (recompute order N→0: at recompute of i, slots hold i+1, i+2,
        so evicting i+2's slot is always safe).
        """
        flat = self._flats[block_idx]
        if flat.slot >= 0:
            return  # already on GPU
        slot = self._load_counter % self.ring_size
        self._load_counter += 1
        owner = self._slot_owner[slot]
        if owner >= 0 and owner != block_idx:
            # Evict the previous occupant: write its (possibly updated) weights
            # back to its CPU master, rebind its params to CPU views.
            self._evict(owner)
        # Wait for that writeback before overwriting the slot.
        free_event = self._free_events[slot]
        if free_event is not None:
            self.stream.wait_event(free_event)
            self._free_events[slot] = None
        flat.slot = slot
        flat.gpu = self._gpu_slots[slot]
        self._slot_free[slot] = False
        self._slot_owner[slot] = block_idx
        # Async copy on the dedicated stream. Wait on the default stream so we
        # never overwrite a slot while compute/optimizer kernels still use it.
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            flat.gpu.copy_(flat.cpu, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.stream)
            self._load_events[block_idx] = event

    def _evict(self, block_idx: int) -> None:
        """Async copy block from GPU ring back to pinned CPU; free the slot.

        Waits on the current stream before issuing D2H so forward, backward,
        and optimizer kernels finish writing ``flat.gpu`` first. Records a
        free_event so the slot is not overwritten by a subsequent H2D load
        until this D2H writeback completes.
        """
        flat = self._flats[block_idx]
        if flat.slot < 0:
            return
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            flat.cpu.copy_(flat.gpu, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.stream)
        # Rebind parameters to CPU views immediately (safe: views point at the
        # CPU buffer, not the ring slot being written back).
        self._bind_to_cpu(flat)
        self._free_events[flat.slot] = event
        self._slot_free[flat.slot] = True
        self._slot_owner[flat.slot] = -1
        flat.slot = -1
        flat.gpu = None

    def ensure_loaded(self, block_idx: int) -> None:
        """Wait until block is on GPU and bind parameters to GPU views."""
        if block_idx < self.swap_boundary:
            return  # resident block, always on GPU
        flat = self._flats[block_idx]
        if flat.slot < 0:
            # Not on GPU yet: load synchronously.
            self._load_async(block_idx)
        # Wait for the async copy to complete.
        event = self._load_events.get(block_idx)
        if event is not None:
            event.synchronize()
        # ALWAYS rebind parameters to GPU views — even for prefetched blocks,
        # because the previous step may have left them pointing at CPU views.
        if flat.gpu is not None:
            self._bind_to_gpu(flat, flat.gpu)

    def prefetch(self, block_idx: int) -> None:
        """Start async loading of the next block (call right after ensure_loaded)."""
        if block_idx < self.swap_boundary or block_idx >= self.num_blocks:
            return
        if block_idx not in self._flats:
            return
        flat = self._flats[block_idx]
        if flat.slot < 0:
            self._load_async(block_idx)

    def make_forward_hook(self, block_idx: int):
        """Return a hook that ensures the block is loaded and prefetches the next."""
        def hook(module, input, output):
            # Prefetch the next block (forward direction).
            self.prefetch(block_idx + 1)
            return output
        return hook

    def make_backward_hook(self, block_idx: int):
        """Return a hook that ensures the block is loaded for gradient computation.

        During backward, blocks are processed in reverse (N→0). When the gradient
        for block N's output arrives, we need block N's weights on GPU to compute
        gradients, and we should prefetch block N-1 (the next in backward order).
        """
        def hook(grad):
            # Ensure this block's weights are on GPU for gradient computation.
            self.ensure_loaded(block_idx)
            # Prefetch the previous block (backward direction).
            if block_idx > 0:
                self.prefetch(block_idx - 1)
            return grad
        return hook

    def begin_forward(self) -> None:
        """Call before each forward pass: reset the ring to the preload state.

        Evicts all blocks (writeback), resets the load counter so the preload
        of the first swapped block lands in slot 0 and the ring invariant
        (block i reuses slot of i-2) holds through the whole forward.
        """
        for idx in list(self._flats.keys()):
            if self._flats[idx].slot >= 0:
                self._evict(idx)
        self._load_counter = 0
        if self.swapped_indices:
            self._load_async(self.swapped_indices[0])

    def begin_backward(self) -> None:
        """Call before backward: preload the LAST block (backward goes in reverse)."""
        if self.swapped_indices:
            last = self.swapped_indices[-1]
            self._load_async(last)

    def offload_block(self, block_idx: int) -> None:
        """Evict one swapped block after its optimizer step (grads are consumed)."""
        if block_idx in self._flats and self._flats[block_idx].slot >= 0:
            self._evict(block_idx)

    def offload_all(self) -> None:
        """Evict all blocks to CPU and wait for D2H copies to complete."""
        for idx in list(self._flats.keys()):
            if self._flats[idx].slot >= 0:
                self._evict(idx)
        self.stream.synchronize()

    @property
    def gpu_bytes(self) -> int:
        return sum(s.numel() for s in self._gpu_slots if s is not None)
