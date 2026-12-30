# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Dynamic Host blocks for the R2 MemCache provider.

The scheduler and DMA keep logical IDs. Only the worker's Host attention
table and its recycled-slot invalidations use the aligned device page IDs.
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from threading import Event
from time import monotonic
from uuid import uuid4

import numpy as np
import torch
from vllm.v1.hisparse.host_pool_provider import HostKVBinding, HostPoolReservation, HostViewProvider

from vllm_ascend.hisparse.memcache_ipc import (
    RankClient,
    RankServer,
    ReplicatedScheduler,
    endpoint,
    replica_id,
    topology,
)
from vllm_ascend.hisparse.memcache_layout import MainKVLayout
from vllm_ascend.hisparse.memcache_refs import PublishedPages, PublishedPageUnavailable, page_ref
from vllm_ascend.hisparse.memcache_transfer import MemCacheTransfer, MemFabricMapper, resolve_dram_pool_gva

logger = logging.getLogger(__name__)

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
    borrowed: bool = False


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
        self,
        transfer,
        num_blocks: int,
        block_size: int,
        layers: dict[str, int],
        *,
        dram_pool_gva: int,
        mapper,
        fixed_window: bool = False,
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
        self.layout = MainKVLayout(block_size, self.row_bytes, tuple(layers))
        self.page_bytes = self.layout.page_bytes
        self.object_bytes = self.layout.object_bytes
        self.layers = {name: MemCacheLayer(self, i * self.page_bytes) for i, name in enumerate(layers)}
        self.blocks: dict[int, _Block] = {}
        self._aliases: dict[int, int] = {}
        self.max_pages = self.layout.max_pages
        # Fixed-size objects need only two neighbouring buckets for overlap checks.
        self._ranges: dict[str, dict[int, _Block]] = {"gva": {}, "dva": {}}
        # Resolve once on this worker. The first allocation can be anywhere
        # in the pool, including above pages granted on a later request.
        self.mapper = mapper
        self.pool_gva = dram_pool_gva
        self.base = mapper(dram_pool_gva, 1)
        # Resolve captures host_rows by value and Gather specializes on it. A
        # replay can address pages mapped long after capture. This bounds row
        # IDs only. place() and page_ids() still validate each live mapping.
        self.fixed_window = fixed_window
        self.host_rows = self.layout.max_pages * block_size if fixed_window else block_size
        self.deadline = 0.0

    def check_live(self):
        if self.transfer.failed or monotonic() >= self.deadline:
            raise RuntimeError("HiSparse MemCache mapping is unavailable or expiring")

    def place(self, raw, borrowed=()):
        """Compute aligned device pages without changing the engine's origin."""
        blocks = {}
        for i, (key, generation, gva, dva) in raw.items():
            if gva < self.pool_gva:
                raise ValueError("MemCache object below the configured HiSparse page window")
            if i in borrowed:
                physical = self.layout.mapped_page(gva, self.pool_gva, dva, self.base)
                padding = self.layout.payload_gva(gva, self.pool_gva) - gva
            else:
                physical, padding = self.layout.place(dva, self.base, null=i == 0)
            blocks[i] = _Block(key, generation, gva, dva, physical, padding, i in borrowed)
        for space, active in self._ranges.items():
            staged = {}
            for block in blocks.values():
                addr = getattr(block, space)
                bucket = addr // self.object_bytes
                for j in (bucket - 1, bucket, bucket + 1):
                    other = active.get(j) or staged.get(j)
                    if other is not None and abs(getattr(other, space) - addr) < self.object_bytes:
                        if (
                            block.borrowed
                            and other.borrowed
                            and block.key == other.key
                            and block.gva == other.gva
                            and block.dva == other.dva
                        ):
                            continue
                        raise ValueError(f"Overlapping MemCache objects in {space}")
                staged[bucket] = block
        return blocks

    def install(self, blocks):
        self.blocks.update(blocks)
        for block in blocks.values():
            self._aliases[block.gva] = self._aliases.get(block.gva, 0) + 1
        for space, index in self._ranges.items():
            for block in blocks.values():
                index[getattr(block, space) // self.object_bytes] = block
        if not self.fixed_window:
            # Bound eager recompilations as the window grows.
            needed = (max(b.page for b in blocks.values()) + 1) * self.block_size
            self.host_rows = max(self.host_rows, min(1 << (needed - 1).bit_length(), 2**31 - 1))

    def remove(self, logical):
        block = self.blocks.pop(logical)
        self._aliases[block.gva] -= 1
        if self._aliases[block.gva]:
            return
        del self._aliases[block.gva]
        for space, index in self._ranges.items():
            del index[getattr(block, space) // self.object_bytes]

    def copy(self, src, dst, sizes, *, to_host):
        self.check_live()
        # Covers raw descriptors from CoW and mirror paths as well as row_addresses.
        active = self._ranges["gva"]
        host = dst if to_host else src
        for addr, size in zip(host.numpy().view(np.uint64).tolist(), sizes.tolist(), strict=True):
            bucket = addr // self.object_bytes
            for j in (bucket, bucket - 1):
                block = active.get(j)
                if block is None:
                    continue
                offset = addr - block.gva - block.padding
                layer, start = divmod(offset, self.page_bytes)
                if 0 <= layer < len(self.layers) and 0 < size <= self.page_bytes - start:
                    if to_host and block.borrowed:
                        raise RuntimeError("Cannot overwrite a borrowed Host page")
                    break
            else:
                raise ValueError("MemCache DMA outside a live Host page")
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
            if self._block(i).borrowed:
                raise RuntimeError("Cannot overwrite a borrowed Host page")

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
        self.reads = PublishedPages(self.store, _WRITE_TTL_MS)
        self.prefix = uuid4().hex
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="HiSparsePool", initializer=self._select_device
        )
        self.pending: Future | None = None
        self.closed = False
        self.claimed = False
        self.rank = 0
        self.tp = 1
        self.path = None
        self.server = None
        self.pd_layout = None
        self.prefix_lookup = None
        self.owner_path = None
        self.owner_epoch = None
        self.drained_ranks = set()
        self.all_drained = Event()
        self.closing = False

    def _select_device(self):
        # The SDK and VA registry may consult the calling thread's device.
        if self.binding.transfer.device.type == "npu":
            torch.npu.set_device(self.binding.transfer.device)

    def _drained(self, rank, *, deadline):
        if self.rank or not 0 < rank < self.tp:
            raise ValueError("Invalid HiSparse drain acknowledgement")
        self.drained_ranks.add(rank)
        if len(self.drained_ranks) == self.tp - 1:
            self.all_drained.set()

    def _finish_group(self):
        # Never use a collective on teardown. A failed peer might never enter it.
        if self.rank:
            if self.owner_epoch is not None and self.owner_path is not None:
                try:
                    owner = RankClient(self.owner_path, epoch=self.owner_epoch)
                    owner.call("drained", self.rank, deadline=monotonic() + 1)
                except (OSError, RuntimeError):
                    logger.warning("HiSparse owner unavailable at follower shutdown")
            return False
        if self.tp == 1 or len(self.binding.blocks) <= 1:
            return True
        if self.all_drained.wait(timeout=2):
            return True
        logger.warning("Unconfirmed TP drain, leaving residual Store holds to expire")
        return False

    def lookup(self, keys, *, deadline):
        if self.rank or self.prefix_lookup is None or monotonic() >= deadline:
            raise RuntimeError("Prefix lookup unavailable")
        self._select_device()
        return self.prefix_lookup(keys)

    def describe(self, *, deadline):
        layout = self.binding.layout
        return dict(
            origin=self.binding.pool_gva,
            layers=layout.layers,
            block=layout.block_size,
            width=layout.row_bytes,
            count=self.binding.num_blocks,
            pd_layout=self.pd_layout,
        )

    def serve(self):
        if self.path is None or self.server is not None:
            return
        scheduler = MemCacheScheduler(self)
        self.server = RankServer(
            self.path,
            dict(
                describe=self.describe,
                drained=self._drained,
                lookup=self.lookup,
                reserve=scheduler.grant,
                attach=scheduler.attach,
                release=scheduler.release_blocks,
            ),
        )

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
        self.serve()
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

    def borrow(self, ids, generation, candidates):
        keys = [ref.key.decode() for ref in candidates.values()]
        if any(page_ref(key) != ref for key, ref in zip(keys, candidates.values(), strict=True)):
            raise ValueError("Mismatched published KV version")
        # Protect the prefix before allocating private slots under memory pressure.
        try:
            self.reads.acquire(keys)
        except PublishedPageUnavailable:
            # Soft pins can be evicted. R2 may still admit a private import,
            # whose mandatory keyed read reports a miss via failed_recving.
            # Never acknowledge a view without a successful read hold.
            return self.allocate(ids, generation)
        private = {}
        try:
            size = self.binding.object_bytes
            gvas = self.reads.addresses(keys, [size] * len(keys))
            raw = {
                i: (key, generation, gva, self.binding.mapper(gva, size))
                for i, key, gva in zip(candidates, keys, gvas, strict=True)
            }
            remaining = tuple(i for i in ids if i not in candidates)
            if remaining:
                private = self.allocate(remaining, generation)
                if private is not None:
                    raw.update({i: (b.key, generation, b.gva, b.dva) for i, b in private.items()})
            if private is not None:
                return self.binding.place(raw, candidates)
        except BaseException:
            try:
                self.discard([b.key for b in (private or {}).values()])
            finally:
                self.reads.release(keys)
            raise
        self.reads.release(keys)
        return None

    def retire(self, blocks):
        borrowed = [b.key for b in blocks if b.borrowed]
        try:
            self.discard([b.key for b in blocks if not b.borrowed])
        finally:
            if borrowed:
                self.reads.release(borrowed)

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
            self.retire(result.values())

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
        self.closing = True
        self.binding.deadline = 0
        # Keep rank zero listening for matching-session drain acknowledgements.
        # Closing workers no longer accept new grants or attachments.
        try:
            self.drain()
            release_group = self._finish_group()
        finally:
            if self.server is not None:
                self.server.close()
            self.executor.shutdown(wait=True)
        self.closed = True
        if _SESSIONS.get(self.session) is self:
            del _SESSIONS[self.session]
        try:
            if self.pending is not None:
                self.pending.result()
        finally:
            try:
                # Only the null block belongs to a follower. The owner keeps the
                # Store hold until every rank has retired its device mappings.
                owned = (
                    self.binding.blocks if release_group else {i: b for i, b in self.binding.blocks.items() if i == 0}
                )
                self.retire(owned.values())
            finally:
                self.binding.blocks.clear()
                self.binding._ranges.clear()
                self.binding._aliases.clear()
                self.store.close()


def get_memcache_worker(config) -> MemCacheWorker:
    worker = _SESSIONS.get(replica_id(config))
    if worker is None or worker.closed:
        raise RuntimeError("The HiSparse MemCache worker must be bound in this replica")
    return worker


class MemCacheScheduler(HostViewProvider):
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

    def grant(self, ids, generation, keys, *, deadline):
        if self.worker.rank or self.worker.closing or self.worker.drained_ranks:
            raise RuntimeError("HiSparse rank group no longer accepts grants")
        candidates = {i: page_ref(key) for i, key in keys}
        state = self._reserve(tuple(ids), generation, deadline, candidates)
        rows = []
        if state is HostPoolReservation.MAPPED:
            for i in ids:
                b = self.worker.binding.blocks[i]
                rows.append((i, b.key, b.gva, b.padding, b.borrowed))
        return state.name, rows

    def attach(self, rows, generation, owner_epoch, *, deadline):
        binding = self.worker.binding
        binding.check_live()
        if not self.worker.rank or self.closed or generation <= self.last_generation or not rows:
            raise RuntimeError("Invalid rank attachment")
        if self.worker.owner_epoch not in (None, owner_epoch) or not owner_epoch:
            raise RuntimeError("HiSparse owner session changed")
        self.worker.owner_epoch = owner_epoch
        self.worker._select_device()
        self.last_generation = generation
        raw = {}
        borrowed = set()
        for i, key, gva, _, view in rows:
            if not 0 < i < binding.num_blocks or i in raw or i in binding.blocks:
                raise ValueError("Invalid follower logical ID")
            if view:
                borrowed.add(i)
            raw[i] = (key, generation, gva, binding.mapper(gva, binding.object_bytes))
        blocks = binding.place(raw, borrowed)
        if any(blocks[i].padding != padding for i, _, _, padding, _ in rows):
            raise ValueError("Inconsistent aligned payload across TP ranks")
        if monotonic() >= deadline:
            raise TimeoutError("Follower mapping timed out")
        binding.install(blocks)

    def reserve_blocks(self, block_ids, generation, deadline):
        return self._reserve(block_ids, generation, deadline, {})

    def reserve_blocks_with_views(self, block_ids, generation, deadline, *, candidates):
        if not candidates.keys() <= set(block_ids):
            raise ValueError("Unexpected Host view candidate")
        result = self._reserve(block_ids, generation, deadline, dict(candidates))
        if result is not HostPoolReservation.MAPPED:
            return result
        return {i: ref for i, ref in candidates.items() if self.worker.binding.blocks[i].borrowed}

    def _reserve(self, block_ids, generation, deadline, candidates):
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
        if candidates:
            future = worker.executor.submit(worker.borrow, block_ids, generation, candidates)
        else:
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
            if worker.tp > 1:
                # A scheduler acknowledgement is insufficient to order work
                # on another rank's NPU. Drain once per release batch.
                worker._select_device()
                worker.drain()
            for i in matching:
                worker.binding.remove(i)
            if worker.rank:
                return
            worker.pending = worker.executor.submit(worker.retire, tuple(matching.values()))
            if not abort:
                worker.flush(deadline)

    def close(self):
        self.closed = True


def create_memcache_provider(config, caches, *, is_worker):
    """R2 calls the worker factory during binding, before constructing the scheduler."""
    tp = topology(config)
    if config.kv_transfer_config.kv_connector != "HiSparseConnector":
        raise ValueError("MemCache requires a standalone HiSparseConnector")
    session = replica_id(config)
    remote = config.parallel_config.distributed_executor_backend == "mp"
    if not is_worker:
        if remote:
            return ReplicatedScheduler([RankClient(endpoint(config, i)) for i in range(tp)])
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
    device = torch.device("npu", torch.npu.current_device())
    region = MemFabricSharedHostRegion([size])
    try:
        pool_gva = resolve_dram_pool_gva(region.store, options.get("dram_pool_gva"))
        transfer = MemCacheTransfer(region.store, device)
        binding = MemCacheBinding(
            transfer,
            count,
            block,
            layers,
            dram_pool_gva=pool_gva,
            mapper=MemFabricMapper(),
            fixed_window=not config.model_config.enforce_eager,
        )
        worker = MemCacheWorker(session, binding, size, torch.npu.synchronize)
        if remote:
            from vllm.distributed import get_tp_group

            group = get_tp_group()
            worker.tp = tp
            worker.rank = group.rank_in_group
            worker.path = endpoint(config, worker.rank)
            worker.owner_path = endpoint(config, 0)
            binding.shared_tp = tp > 1
            binding.writer = worker.rank == 0
    except BaseException:
        region.store.close()
        raise
    _SESSIONS[session] = worker
    return worker
