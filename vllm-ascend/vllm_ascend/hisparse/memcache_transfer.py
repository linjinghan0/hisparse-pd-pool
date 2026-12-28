# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Eager MemCache DMA for HiSparse. The CPU only sees descriptors, never KV."""

from __future__ import annotations

import numpy as np
import torch


class MemCacheTransfer:
    def __init__(self, store, device):
        self.store = store
        self.device = device
        self.failed = False
        self._in_flight = None

    def copy(self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor, *, to_host: bool) -> None:
        if self.failed:
            raise RuntimeError("Previous MemCache DMA failed, restart the worker")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("MemCache HiSparse currently requires eager execution")
        if any(
            t.device.type != "cpu" or t.dtype != torch.int64 or t.ndim != 1 or t.shape != src.shape
            for t in (src, dst, sizes)
        ):
            raise ValueError("Expected equally sized CPU int64 DMA vectors")
        if not src.numel():
            return
        if src.numel() >= 2**31 or int(sizes.min()) <= 0 or int(sizes.max()) >= 2**31:
            raise ValueError("MemCache requires positive signed int32 lengths and count")
        if any(bool(((ptr == 0) | (ptr == -1)).any()) for ptr in (src, dst)):
            raise ValueError("Invalid MemCache address")
        stream = torch.npu.current_stream(self.device)
        try:
            if to_host:
                # batch_copy takes the GVA first, and is synchronous with respect
                # to the caller. Honor the source producer on the current stream.
                stream.synchronize()
                status = self.store.batch_copy(
                    dst.numpy().view(np.uint64).tolist(),
                    src.numpy().view(np.uint64).tolist(),
                    sizes.tolist(),
                    direct=0,  # COPY_L2G
                )
                if status != 0:
                    raise RuntimeError(f"MemCache batch_copy L2G failed ({status})")
                return

            # A3 SDMA mapping. Keep all descriptor buffers until the device has
            # consumed them. Even a failed enqueue can have submitted work.
            desc = (
                src.to(self.device),
                dst.to(self.device),
                sizes.to(self.device, dtype=torch.int32),
                torch.tensor([src.numel()], dtype=torch.int32, device=self.device),
            )
            self._in_flight = desc
            try:
                status = self.store.sparse_copy(*(t.data_ptr() for t in desc), int(stream.npu_stream))
                if status != 0:
                    raise RuntimeError(f"MemCache sparse_copy failed ({status})")
            finally:
                stream.synchronize()
                self._in_flight = None
        except BaseException:
            self.failed = True
            raise


class MemCacheLayer:
    """Eager implementation of the compact and masked gather plans."""

    def __init__(self, binding, name: str, row_bytes: int):
        self.binding = binding
        self.name = name
        self.row_bytes = row_bytes
        self.rows = binding.num_blocks * binding.block_size

    def gather(self, hot, source, destination, counts, mask, state, attention, attention_block):
        # The first implementation synchronizes to pack only misses. A future
        # device implementation can replace this without changing R2's plans.
        src = source.cpu().numpy()
        dst = destination.cpu().numpy().astype(np.int64)
        valid = dst >= 0
        if state is not None:
            valid &= state.cpu().numpy()[:, None] >= 0
        block = hot.size(1)
        if attention is not None:
            indices = np.where(valid, dst // block * attention_block + dst % block, -1)
            attention.copy_(torch.from_numpy(indices.astype(np.int32)))
        if counts is not None:
            valid &= np.arange(src.shape[1]) < counts.cpu().numpy()[:, None]
        else:
            valid &= mask.cpu().numpy() != 0
        valid &= src >= 0
        selected = dst[valid]
        if not selected.size:
            return
        if np.any(selected >= hot.size(0) * block):
            raise ValueError("HiSparse hot row outside destination")
        addresses = self.binding.row_addresses(self.name, src[valid].astype(np.int64), 1, self.binding.block_size)
        offsets = (selected // block * hot.stride(0) + selected % block * hot.stride(1)) * hot.element_size()
        targets = (np.uint64(hot.data_ptr()) + offsets.astype(np.uint64)).view(np.int64)
        self.binding.transfer.copy(
            torch.from_numpy(addresses),
            torch.from_numpy(targets),
            torch.full((selected.size,), self.row_bytes, dtype=torch.int64),
            to_host=False,
        )
