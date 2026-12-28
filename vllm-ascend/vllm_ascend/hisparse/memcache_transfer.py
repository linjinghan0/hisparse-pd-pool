# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Address translation and bulk DMA for a single-worker HiSparse pool.

Gather reads the mapped layer directly on the NPU. Only page transfers, row
mirrors and copy-on-write use the Store's GVA-based batch API.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import torch

# Values from MemFabric Hybrid's hybm_def.h, distinct from BM memory types.
_DEVICE = 1
_GET_DATA_FOR_LAYER_WISE = 1  # mmc_def.h, private writes are not READABLE yet.


def parse_dram_pool_gva(value: int | str | None) -> int:
    """Read the current BM Host pool origin, never a local rank or object address."""
    if isinstance(value, str):
        try:
            value = int(value, 0)
        except ValueError as exc:
            raise ValueError("dram_pool_gva requires a decimal or 0x-prefixed address") from exc
    if type(value) is not int or not 0 < value < 2**64 - 1:
        raise ValueError("ascend_memcache requires host_pool_provider.dram_pool_gva for the active BM pool")
    return value


def resolve_dram_pool_gva(store, configured=None) -> int:
    """Only older wheels without a query method require the manual origin."""
    query = getattr(store, "get_dram_pool_gva", None)
    if query is None:
        return parse_dram_pool_gva(configured)
    origin = parse_dram_pool_gva(query())
    if configured is not None and parse_dram_pool_gva(configured) != origin:
        raise ValueError("Configured dram_pool_gva does not match the joined BM Host window")
    return origin


class MemFabricMapper:
    """Query the VA registry used by MemCache, without creating another BM pool."""

    def __init__(self):
        import memfabric_hybrid

        # MemCache imports the same shared library before initializing its Store.
        # TODO: use the Store's Python mapping API once it exposes gva_to_va.
        core = ctypes.CDLL(str(Path(memfabric_hybrid.get_lib_path()) / "libmf_hybm_core.so"))
        self._translate = core.hybm_gva_to_va
        self._translate.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
        self._translate.restype = ctypes.c_int32

    def _lookup(self, gva, kind):
        result = ctypes.c_uint64()
        status = self._translate(gva, kind, ctypes.byref(result))
        return result.value if status == 0 else 0

    def __call__(self, gva: int, size: int) -> int:
        """Check that the object endpoints map linearly into device VA."""
        if not 0 < gva <= (1 << 64) - size or size <= 0:
            raise ValueError("Invalid MemCache object range")
        last = gva + size - 1
        device = self._lookup(gva, _DEVICE)
        if not 0 < device <= (1 << 63) - size:
            raise RuntimeError("MemCache GVA has no valid device mapping on this worker")
        if size > 1 and self._lookup(last, _DEVICE) != device + size - 1:
            raise RuntimeError("MemCache block has no contiguous device mapping for native HiSparse Gather")
        return device


class MemCacheTransfer:
    def __init__(self, store, device):
        self.store = store
        self.device = device
        self.failed = False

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
        # The synchronous Store API takes the global address first in either
        # direction. Its inputs use GVA, never the Gather kernel's device VA.
        global_rows, local_rows = (dst, src) if to_host else (src, dst)
        try:
            torch.npu.current_stream(self.device).synchronize()
            status = self.store.batch_copy(
                global_rows.numpy().view(np.uint64).tolist(),
                local_rows.numpy().view(np.uint64).tolist(),
                sizes.tolist(),
                direct=0 if to_host else 1,  # SMEMB_COPY_L2G / SMEMB_COPY_G2L
                flag=0 if to_host else _GET_DATA_FOR_LAYER_WISE,
            )
            if status != 0:
                raise RuntimeError(f"MemCache batch_copy failed ({status})")
        except BaseException:
            self.failed = True
            raise
