# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Dynamic Host blocks for the single-worker R2 MemCache provider.

The scheduler and DMA keep logical IDs. Only the worker's Host attention
table and its recycled-slot invalidations use the aligned device page IDs.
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

from vllm_ascend.hisparse.memcache_transfer import MemCacheTransfer, MemFabricMapper, parse_dram_pool_gva

# Private writes remain unpublished. Limit a smoke-test session to the earliest
# possible hold deadline. TODO: renew holds before supporting long-lived engines.
_WRITE_TTL_MS = 3_600_000
_DRAIN_MARGIN_S = 60
_SESSIONS: dict[str, MemCacheWorker] = {}


@dataclass(frozen=True)
class _Block:
    key: str
    generation: int
    gva: int
    dva: int
    page: int
    padding: int


@dataclass(frozen=True)
class MemCacheLayer:
    binding: MemCacheBinding
    offset: int

    @property
    def device(self):
        return self.binding.transfer.device

    @property
    def row_bytes(self):
        return self.binding.row_bytes

    @property
    def rows(self):
        self.binding.check_live()
        return self.binding.host_rows

    @property
    def device_ptr(self):
        self.binding.check_live()
        return self.binding.base + self.offset


class MemCacheBinding(HostKVBinding):
    def __init__(
        self, transfer, num_blocks: int, block_size: int, layers: dict[str, int], *, dram_pool_gva: int, mapper
    ):
        if num_blocks < 2 or block_size <= 0 or not layers or min(layers.values()) <= 0:
            raise ValueError("Invalid HiSparse Host pool dimensions")
        if len(set(layers.values())) != 1:
            raise ValueError("Shared Resolve plans require uniform MemCache row widths")
        if num_blocks * block_size >= 2**31:
            raise ValueError("HiSparse logical rows must fit int32")
        self.transfer = transfer
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.row_bytes = next(iter(layers.values()))
        self.page_bytes = self.row_bytes * block_size
        # One allocation per logical block: [padding][layer 0]...[layer N][slack].
        self.object_bytes = (len(layers) + 1) * self.page_bytes
        self.layers = {name: MemCacheLayer(self, i * self.page_bytes) for i, name in enumerate(layers)}
        self.blocks: dict[int, _Block] = {}
        # Device slot mapping gathers page numbers through fp32. Resolver rows are int32.
        self.max_pages = min((2**31 - 1) // block_size, 2**24)
        # Fixed-size objects need only two neighbouring buckets for overlap checks.
        self._ranges: dict[str, dict[int, _Block]] = {"gva": {}, "dva": {}}
        # Resolve once on this worker. The first allocation can be anywhere
        # in the pool, including above pages granted on a later request.
        self.mapper = mapper
        self.pool_gva = dram_pool_gva
        self.base = mapper(dram_pool_gva, 1)
        self.host_rows = block_size
        self.deadline = 0.0

    def check_live(self):
        if self.transfer.failed or monotonic() >= self.deadline:
            raise RuntimeError("HiSparse MemCache mapping is unavailable or expiring")

    def place(self, raw):
        """Compute aligned device pages without changing the engine's origin."""
        page = self.page_bytes
        base = self.base
        blocks = {}
        for i, (key, generation, gva, dva) in raw.items():
            if gva < self.pool_gva or dva < base:
                raise ValueError("MemCache object below the configured HiSparse page window")
            padding = (base - dva) % page
            # Page ID 0 is a sentinel in Resolve. A real object can start at
            # the pool origin even when the R2 null block lives elsewhere.
            if i != 0 and dva == base:
                padding = page
            physical = (dva + padding - base) // page
            if physical >= self.max_pages:
                raise ValueError("MemCache DVA falls outside the fixed HiSparse page window")
            blocks[i] = _Block(key, generation, gva, dva, physical, padding)
        for space, active in self._ranges.items():
            staged = {}
            for block in blocks.values():
                addr = getattr(block, space)
                bucket = addr // self.object_bytes
                for j in (bucket - 1, bucket, bucket + 1):
                    other = active.get(j) or staged.get(j)
                    if other is not None and abs(getattr(other, space) - addr) < self.object_bytes:
                        raise ValueError(f"Overlapping MemCache objects in {space}")
                staged[bucket] = block
        return blocks

    def install(self, blocks):
        self.blocks.update(blocks)
        for space, index in self._ranges.items():
            for block in blocks.values():
                index[getattr(block, space) // self.object_bytes] = block
        # HOST_ROWS is constexpr in Gather. Bound recompilations as the window grows.
        needed = (max(b.page for b in blocks.values()) + 1) * self.block_size
        self.host_rows = max(self.host_rows, min(1 << (needed - 1).bit_length(), 2**31 - 1))

    def remove(self, logical):
        block = self.blocks.pop(logical)
        for space, index in self._ranges.items():
            del index[getattr(block, space) // self.object_bytes]

    def copy(self, src, dst, sizes, *, to_host):
        self.check_live()
        if not to_host:
            # Private objects are not published to the Store's read tracker.
            # Check ownership and page boundaries before requesting a direct read.
            active = self._ranges["gva"]
            for addr, size in zip(src.numpy().view(np.uint64).tolist(), sizes.tolist(), strict=True):
                bucket = addr // self.object_bytes
                for j in (bucket, bucket - 1):
                    block = active.get(j)
                    if block is None:
                        continue
                    offset = addr - block.gva - block.padding
                    layer, start = divmod(offset, self.page_bytes)
                    if 0 <= layer < len(self.layers) and 0 < size <= self.page_bytes - start:
                        break
                else:
                    raise ValueError("MemCache read outside a live Host page")
        self.transfer.copy(src, dst, sizes, to_host=to_host)

    def _block(self, logical):
        block = self.blocks.get(int(logical))
        if block is None:
            raise RuntimeError(f"Unreserved HiSparse Host block {logical}")
        return block

    def page_ids(self, logical_ids):
        self.check_live()
        return [self._block(i).page if i else 0 for i in logical_ids]

    def validate_write(self, block_ids):
        self.check_live()
        for i in np.unique(block_ids):
            self._block(i)

    def resolve_rows(self, layer_name, rows, counts):
        self.check_live()
        if (
            rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(counts <= 0)
            or np.any(counts > self.block_size - rows % self.block_size)
        ):
            raise ValueError("Invalid HiSparse Host run")
        logical, local = np.divmod(rows, self.block_size)
        offset = self.layers[layer_name].offset
        unique, inverse = np.unique(logical, return_inverse=True)
        blocks = [self._block(i) for i in unique]
        bases = np.asarray([b.gva + b.padding + offset for b in blocks], dtype=np.uint64)
        return bases[inverse].reshape(rows.shape) + local.astype(np.uint64) * self.row_bytes

    def layer(self, name, runtime):
        self.check_live()
        if (
            runtime.row_width * runtime.kv_dtype.itemsize != self.row_bytes
            or runtime.hot.block_size != self.block_size
            or runtime.rows_per_unit != 1
        ):
            raise ValueError("MemCache requires matching single-token MLA rows and block sizes")
        return self.layers[name]

    def copy_blocks(self, copies, previous_write):
        previous_write.synchronize()
        self.check_live()
        # Keep sequential CoW semantics with one layer's page of HBM scratch.
        scratch = torch.empty(self.page_bytes, dtype=torch.uint8, device=self.transfer.device)
        local = torch.tensor([scratch.data_ptr()], dtype=torch.int64, device="cpu")
        size = torch.tensor([self.page_bytes], dtype=torch.int64, device="cpu")
        for copy in copies:
            rows = np.array([copy.src_block_id, copy.dst_block_id], dtype=np.int64) * self.block_size
            for name in self.layers:
                ptrs = torch.from_numpy(self.row_addresses(name, rows, self.block_size, self.block_size))
                self.copy(ptrs[:1], local, size, to_host=False)
                self.copy(local, ptrs[1:], size, to_host=True)


class MemCacheWorker:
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
        if not self.binding.deadline:
            start = monotonic()
            grant = self.allocate((0,), 0)
            if grant is None:
                raise MemoryError("MemCache could not reserve the R2 null block")
            self.binding.install(grant)
            self.binding.deadline = start + _WRITE_TTL_MS / 1000 - _DRAIN_MARGIN_S
        self.binding.check_live()
        return self.binding

    def allocate(self, ids, generation):
        keys = [f"hisparse-{self.prefix}-{generation}-{i}" for i in ids]
        size = self.binding.object_bytes
        gvas = self.store.batch_alloc(keys, [size] * len(ids), media=1, leaseTtlMs=_WRITE_TTL_MS)
        granted = [k for k, g in zip(keys, gvas) if 0 < g < 2**64 - 1]
        if len(gvas) != len(ids) or len(granted) != len(ids):
            self.discard(granted)
            return None
        try:
            raw = {
                i: (key, generation, int(gva), self.binding.mapper(int(gva), size))
                for i, key, gva in zip(ids, keys, gvas, strict=True)
            }
            return self.binding.place(raw)
        except BaseException:
            self.discard(granted)
            raise

    def discard(self, keys):
        if keys:
            # Abort private writes. Never publish partially populated objects.
            status = self.store.batch_write_finish(keys, [-1] * len(keys))
            if list(status) != [0] * len(keys):
                self.binding.transfer.failed = True
                raise RuntimeError("MemCache failed to retire private Host objects")

    def discard_late(self, future):
        result = future.result()
        if result:
            self.discard([b.key for b in result.values()])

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
        self.binding.deadline = 0
        self.executor.shutdown(wait=True)
        self.drain()
        self.closed = True
        if _SESSIONS.get(self.session) is self:
            del _SESSIONS[self.session]
        try:
            if self.pending is not None:
                self.pending.result()
        finally:
            try:
                self.discard([b.key for b in self.binding.blocks.values()])
            finally:
                self.binding.blocks.clear()
                self.binding._ranges.clear()
                self.store.close()


class MemCacheScheduler:
    call_timeout_s = 0.1

    def __init__(self, worker):
        if worker.claimed or 0 not in worker.binding.blocks or worker.closed:
            raise RuntimeError("A bound, unclaimed UniProc MemCache worker is required")
        worker.binding.check_live()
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
            or any(not 0 < i < binding.num_blocks or i in binding.blocks for i in block_ids)
        ):
            raise ValueError("Invalid or stale HiSparse reservation")
        self.last_generation, self.last_ids = generation, block_ids
        if monotonic() >= deadline:
            return HostPoolReservation.RETRY
        try:
            worker.flush(deadline)
        except TimeoutError:
            return HostPoolReservation.RETRY
        binding.check_live()
        if monotonic() >= deadline:
            return HostPoolReservation.RETRY
        future = worker.executor.submit(worker.allocate, block_ids, generation)
        try:
            grant = future.result(timeout=max(0, deadline - monotonic()))
        except FutureTimeout:
            worker.pending = worker.executor.submit(worker.discard_late, future)
            return HostPoolReservation.RETRY
        if monotonic() >= min(deadline, binding.deadline):
            worker.pending = worker.executor.submit(worker.discard_late, future)
            return HostPoolReservation.RETRY
        if grant is None:
            return HostPoolReservation.NO_CAPACITY
        binding.install(grant)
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
        pages = worker.binding.blocks
        matching = {i: pages[i] for i, gen in block_bindings if i and i in pages and pages[i].generation == gen}
        if not matching and abort:
            return
        worker.flush(deadline)
        if matching:
            for i in matching:
                worker.binding.remove(i)
            worker.pending = worker.executor.submit(worker.discard, [b.key for b in matching.values()])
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
    options = config.kv_transfer_config.kv_connector_extra_config["host_pool_provider"]
    pool_gva = parse_dram_pool_gva(options.get("dram_pool_gva"))
    device = torch.device("npu", torch.npu.current_device())
    region = MemFabricSharedHostRegion([size])
    try:
        transfer = MemCacheTransfer(region.store, device)
        binding = MemCacheBinding(transfer, count, block, layers, dram_pool_gva=pool_gva, mapper=MemFabricMapper())
        worker = MemCacheWorker(session, binding, size, torch.npu.synchronize)
    except BaseException:
        region.store.close()
        raise
    _SESSIONS[session] = worker
    return worker
