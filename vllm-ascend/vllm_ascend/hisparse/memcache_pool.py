# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""In-process R2 Host pool provider for the A3 MemCache experiment.

A private, unpublished DRAM object holds all layers of one logical block.
The worker owns the Store and the binding. UniProc's scheduler sees a local
endpoint, never a pointer or a device API. No shared prefix publication yet.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

import numpy as np
import torch
from vllm.v1.hisparse.host_pool_provider import HostKVBinding, HostPoolReservation

from vllm_ascend.hisparse.memcache_transfer import MemCacheLayer, MemCacheTransfer

# batch_alloc grants a time-limited *write* hold. Never publish a partially
# written object or use SoftPin as the sole protection for a live address.
_WRITE_TTL_MS = 3_600_000
_DRAIN_MARGIN_S = 60
_SESSIONS: dict[str, MemCacheWorker] = {}


@dataclass(frozen=True)
class Page:
    key: str
    generation: int
    address: int
    deadline: float


class MemCacheBinding(HostKVBinding):
    def __init__(self, transfer, num_blocks: int, block_size: int, layers: dict[str, int]):
        if num_blocks < 2 or block_size <= 0 or not layers or min(layers.values()) <= 0:
            raise ValueError("Invalid HiSparse Host pool dimensions")
        self.transfer = transfer
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.layers = {}
        self.page_bytes = 0
        for name, width in layers.items():
            self.layers[name] = (self.page_bytes, width)
            self.page_bytes += block_size * width
        self.pages: dict[int, Page] = {}

    def _page(self, block: int) -> Page:
        page = self.pages.get(block)
        if page is None or monotonic() >= page.deadline:
            raise RuntimeError(f"HiSparse Host block {block} is missing or expiring")
        return page

    def resolve_rows(self, layer_name, rows, counts):
        offset, width = self.layers[layer_name]
        blocks, local = np.divmod(rows, self.block_size)
        if (
            rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(counts <= 0)
            or np.any(counts > self.block_size - local)
        ):
            raise ValueError("Invalid HiSparse Host run")
        unique, inverse = np.unique(blocks, return_inverse=True)
        bases = np.asarray([self._page(int(i)).address for i in unique], dtype=np.uint64)
        return bases[inverse].reshape(rows.shape) + np.uint64(offset) + local.astype(np.uint64) * width

    def validate_write(self, block_ids):
        for block in np.unique(block_ids):
            self._page(int(block))

    def layer(self, name, runtime):
        _, width = self.layers[name]
        if (
            runtime.row_width * runtime.kv_dtype.itemsize != width
            or runtime.hot.block_size != self.block_size
            or runtime.rows_per_unit != 1
        ):
            raise ValueError("MemCache requires matching single-token MLA rows and block sizes")
        return MemCacheLayer(self, name, width)

    def copy_blocks(self, copies, previous_write):
        previous_write.synchronize()
        # Complete each CoW before the next. Page payloads stay off the CPU.
        scratch = torch.empty(self.page_bytes, dtype=torch.uint8, device=self.transfer.device)
        device = torch.tensor([scratch.data_ptr()], dtype=torch.int64)
        sizes = torch.tensor([self.page_bytes], dtype=torch.int64)
        for copy in copies:
            src = self._page(copy.src_block_id)
            dst = self._page(copy.dst_block_id)
            addresses = np.asarray([src.address, dst.address], dtype=np.uint64).view(np.int64)
            self.transfer.copy(torch.from_numpy(addresses[:1]), device, sizes, to_host=False)
            self.transfer.copy(device, torch.from_numpy(addresses[1:]), sizes, to_host=True)


class MemCacheWorker:
    """All SDK allocations run on a single worker-owned queue.

    Only the UniProc caller mutates the address table. A late allocation can
    therefore only enter the discard queue, never overwrite a newer mapping.
    """

    def __init__(self, session, binding, size, drain):
        self.session = session
        self.binding = binding
        self.size = size
        self.drain = drain
        self.store = binding.transfer.store
        self.prefix = uuid4().hex
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HiSparsePool")
        self.pending: Future | None = None
        self.closed = False
        self.claimed = False

    def bind(self, size):
        if self.closed or size != self.size:
            raise ValueError("MemCache logical Host size changed or provider closed")
        if 0 not in self.binding.pages:
            pages = self.executor.submit(self.allocate, (0,), 0).result()
            if not pages:
                raise RuntimeError("Cannot map HiSparse null block")
            self.binding.pages.update(pages)
        return self.binding

    def allocate(self, ids, generation):
        keys = [f"hisparse-{self.prefix}-{generation}-{i}" for i in ids]
        size = self.binding.page_bytes
        expiry = monotonic() + _WRITE_TTL_MS / 1000 - _DRAIN_MARGIN_S
        addresses = self.store.batch_alloc(keys, [size] * len(ids), media=1, leaseTtlMs=_WRITE_TTL_MS)
        pages = {
            i: Page(key, generation, address, expiry)
            for i, key, address in zip(ids, keys, addresses)
            if 0 < address < 2**64 - 1
        }
        ordered = sorted(p.address for p in pages.values())
        if (
            len(addresses) != len(ids)
            or len(pages) != len(ids)
            or monotonic() >= expiry
            or any(b < a + size for a, b in zip(ordered, ordered[1:]))
            or any(a + size > 2**64 for a in ordered)
        ):
            self.discard(pages)
            return {}
        return pages

    def discard(self, pages):
        if not pages:
            return
        keys = [p.key for p in pages.values()]
        # A nonzero result aborts the private write instead of publishing it.
        status = self.store.batch_write_finish(keys, [-1] * len(keys))
        if list(status) != [0] * len(keys):
            raise RuntimeError("MemCache failed to retire private Host objects")

    def discard_late(self, allocation):
        self.discard(allocation.result())

    def flush(self, deadline):
        if self.pending is not None:
            try:
                self.pending.result(timeout=max(0, deadline - monotonic()))
            except FutureTimeout as exc:
                raise TimeoutError("MemCache retirement not acknowledged") from exc
            self.pending = None

    def close(self):
        if self.closed:
            return
        self.closed = True
        if _SESSIONS.get(self.session) is self:
            del _SESSIONS[self.session]
        self.executor.shutdown(wait=True)
        self.drain()
        try:
            if self.pending is not None:
                self.pending.result()
        finally:
            try:
                self.discard(self.binding.pages)
            finally:
                self.binding.pages.clear()
                self.store.close()


class MemCacheScheduler:
    call_timeout_s = 0.1

    def __init__(self, worker):
        if worker.claimed or 0 not in worker.binding.pages or worker.closed:
            raise RuntimeError("A bound, unclaimed UniProc MemCache worker is required")
        self.worker = worker
        worker.claimed = True
        self.closed = False
        self.last_generation = 0
        self.last_ids = ()

    def reserve_blocks(self, block_ids, generation, deadline):
        worker = self.worker
        binding = worker.binding
        if self.closed or worker.closed or binding.transfer.failed:
            raise RuntimeError("MemCache provider is unavailable")
        if (
            not block_ids
            or len(set(block_ids)) != len(block_ids)
            or generation <= self.last_generation
            or any(not 0 < i < binding.num_blocks or i in binding.pages for i in block_ids)
        ):
            raise ValueError("Invalid or stale HiSparse reservation")
        self.last_generation, self.last_ids = generation, block_ids
        if monotonic() >= deadline:
            return HostPoolReservation.RETRY
        try:
            worker.flush(deadline)
        except TimeoutError:
            return HostPoolReservation.RETRY
        binding._page(0)
        if monotonic() >= deadline:
            return HostPoolReservation.RETRY
        future = worker.executor.submit(worker.allocate, block_ids, generation)
        try:
            pages = future.result(timeout=max(0, deadline - monotonic()))
        except FutureTimeout:
            worker.pending = worker.executor.submit(worker.discard_late, future)
            return HostPoolReservation.RETRY
        if monotonic() >= deadline:
            worker.pending = worker.executor.submit(worker.discard, pages)
            return HostPoolReservation.RETRY
        if not pages:
            return HostPoolReservation.NO_CAPACITY
        binding.pages.update(pages)
        return HostPoolReservation.MAPPED

    def abort_reservation(self, generation, *, may_be_live, deadline):
        if generation != self.last_generation:
            return
        if may_be_live:
            # R2 poisons this session. Retain every page until the worker drains.
            self.closed = True
            return
        self._retire(tuple((i, generation) for i in self.last_ids), deadline=deadline, abort=True)

    def release_blocks(self, block_bindings, *, deadline):
        self._retire(block_bindings, deadline=deadline, abort=False)

    def _retire(self, block_bindings, *, deadline, abort):
        if self.closed or self.worker.closed:
            raise RuntimeError("Cannot release through a closed MemCache session")
        worker = self.worker
        pages = worker.binding.pages
        matching = {i: pages[i] for i, gen in block_bindings if i and i in pages and pages[i].generation == gen}
        if not matching and abort:
            return
        worker.flush(deadline)
        if matching:
            for i in matching:
                del pages[i]
            worker.pending = worker.executor.submit(worker.discard, matching)
            if not abort:
                worker.flush(deadline)

    def close(self):
        self.closed = True


def create_memcache_provider(config, caches, *, is_worker):
    """R2 calls the worker factory during binding, before constructing the scheduler."""
    if (
        config.parallel_config.world_size != 1
        or config.parallel_config.distributed_executor_backend != "uni"
        or caches.hisparse_shared_host_pool
        or not config.model_config.enforce_eager
        or config.kv_transfer_config.kv_connector != "HiSparseConnector"
    ):
        raise ValueError("MemCache requires eager UniProc, one rank and standalone HiSparseConnector")
    session = config.instance_id
    if not is_worker:
        if session not in _SESSIONS:
            raise RuntimeError("MemCache requires the bound worker in the same engine process")
        return MemCacheScheduler(_SESSIONS[session])

    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
    from vllm_ascend.hisparse.host_pool import MemFabricSharedHostRegion

    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_MEMCACHE_SDMA):
        raise ValueError("This HiSparse provider requires A3 SDMA. A5 URMA addressing is not enabled")
    if _SESSIONS:
        raise RuntimeError("Only one MemCache Store per worker process is supported")
    (group_id,) = caches.host_group_ids
    group = caches.kv_cache_groups[group_id]
    count = caches.hisparse_host_num_blocks
    block = group.block_size
    layers = {}
    for name, spec in group.kv_cache_specs.items():
        if not isinstance(spec, MLAAttentionSpec) or spec.block_size != block or spec.unpadded_page_size_bytes % block:
            raise ValueError("MemCache supports dense MLA rows only")
        layers[name] = spec.unpadded_page_size_bytes // block
    (size,) = {t.size for t in caches.kv_cache_tensors if t.host_resident}
    if not count or size < count * block * sum(layers.values()):
        raise ValueError("Insufficient logical Host capacity")
    # This provider exclusively owns the region. R2's _ProviderHostPool skips
    # the tensor-backed allocator, including its TP shared-memory registration.
    device = torch.device("npu", torch.npu.current_device())
    region = MemFabricSharedHostRegion([size])
    try:
        transfer = MemCacheTransfer(region.store, device)
        binding = MemCacheBinding(transfer, count, block, layers)
        worker = MemCacheWorker(session, binding, size, torch.npu.synchronize)
    except BaseException:
        region.store.close()
        raise
    _SESSIONS[session] = worker
    return worker
