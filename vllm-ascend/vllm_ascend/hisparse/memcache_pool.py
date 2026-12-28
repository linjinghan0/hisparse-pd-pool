# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Single-worker R2 provider. Each layer owns one linear MemCache DRAM object.

HiSparse's native Gather indexes a layer by base + row * row_bytes. Reserve
the layer at bind time and recycle logical blocks locally. No second KV pool,
per-token address translation, or per-block publication is needed for 1A.
"""

from __future__ import annotations

import ctypes
from time import monotonic
from uuid import uuid4

import numpy as np
import torch
from vllm.v1.hisparse.host_pool_provider import HostKVBinding, HostPoolReservation

from vllm_ascend.hisparse.memcache_transfer import MemCacheTransfer, MemFabricMapper

# Private objects are never published. Leave time to drain before the SDK
# write hold expires. Long-lived deployments need renewal before enabling this.
_WRITE_TTL_MS = 3_600_000
_DRAIN_MARGIN_S = 60
_SESSIONS: dict[str, MemCacheWorker] = {}


class MemCacheLayer:
    """A zero-copy layer and its device alias. Never cast GVA or DVA to a CPU pointer."""

    def __init__(self, binding, gva, row_bytes, mapper):
        self.binding = binding
        self.device = binding.transfer.device
        self.rows = binding.num_blocks * binding.block_size
        self.row_bytes = row_bytes
        self.nbytes = self.rows * row_bytes
        self.gva = gva
        self._device_ptr, self.host_address = mapper(gva, self.nbytes)

    @property
    def device_ptr(self):
        self.binding.check_live()
        return self._device_ptr

    def host_view(self, dtype):
        self.binding.check_live()
        if self.host_address is None:
            return None
        if self.host_address % dtype.itemsize or self.row_bytes % dtype.itemsize:
            raise ValueError("Misaligned MemCache Host view")
        # The worker owns the Store object through the final device drain.
        # The buffer only describes a verified, local CPU alias of that object.
        buffer = (ctypes.c_uint8 * self.nbytes).from_address(self.host_address)
        tensor = torch.frombuffer(buffer, dtype=torch.uint8).view(dtype).view(self.rows, -1)
        tensor._hisparse_registration = self
        return tensor

    def address_of(self, tensor):
        """Same contract as MappedHostTensor.address_of for genuine CPU aliases."""
        if self.host_address is None or tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("Expected a contiguous mapped MemCache CPU view")
        offset = tensor.data_ptr() - self.host_address
        if offset < 0 or offset + tensor.nbytes > self.nbytes:
            raise ValueError("Host view is outside its MemCache layer")
        return self.device_ptr + offset


class MemCacheBinding(HostKVBinding):
    def __init__(self, transfer, num_blocks: int, block_size: int, layers: dict[str, int]):
        if num_blocks < 2 or block_size <= 0 or not layers or min(layers.values()) <= 0:
            raise ValueError("Invalid HiSparse Host pool dimensions")
        if num_blocks * block_size >= 2**31:
            raise ValueError("HiSparse Gather requires int32 row indices")
        self.transfer = transfer
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.widths = dict(layers)
        self.layers: dict[str, MemCacheLayer] = {}
        self.generations = {0: 0}  # R2 reserves its null block for the session.
        self.deadline = 0.0

    def check_live(self):
        if not self.layers or self.transfer.failed or monotonic() >= self.deadline:
            raise RuntimeError("HiSparse MemCache mapping is unavailable or expiring")

    def validate_write(self, block_ids):
        self.check_live()
        if any(int(i) not in self.generations for i in np.unique(block_ids)):
            raise RuntimeError("Unreserved HiSparse Host block")

    def resolve_rows(self, layer_name, rows, counts):
        if (
            rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(counts <= 0)
            or np.any(counts > self.block_size - rows % self.block_size)
        ):
            raise ValueError("Invalid HiSparse Host run")
        self.validate_write(rows // self.block_size)
        layer = self.layers[layer_name]
        return np.uint64(layer.gva) + rows.astype(np.uint64) * layer.row_bytes

    def layer(self, name, runtime):
        self.check_live()
        layer = self.layers[name]
        if (
            runtime.row_width * runtime.kv_dtype.itemsize != layer.row_bytes
            or runtime.hot.block_size != self.block_size
            or runtime.rows_per_unit != 1
        ):
            raise ValueError("MemCache requires matching single-token MLA rows and block sizes")
        return layer

    def copy_blocks(self, copies, previous_write):
        previous_write.synchronize()
        self.check_live()
        # A logical block spans all layer objects. Preserve sequential CoW
        # semantics and bound HBM scratch to one layer's page.
        scratch = torch.empty(
            max(self.widths.values()) * self.block_size, dtype=torch.uint8, device=self.transfer.device
        )
        local = torch.tensor([scratch.data_ptr()], dtype=torch.int64, device="cpu")
        for copy in copies:
            rows = np.array([copy.src_block_id, copy.dst_block_id], dtype=np.int64) * self.block_size
            for name, width in self.widths.items():
                ptrs = torch.from_numpy(self.row_addresses(name, rows, self.block_size, self.block_size))
                size = torch.tensor([self.block_size * width], dtype=torch.int64, device="cpu")
                self.transfer.copy(ptrs[:1], local, size, to_host=False)
                self.transfer.copy(local, ptrs[1:], size, to_host=True)


class MemCacheWorker:
    def __init__(self, session, binding, size, drain, mapper):
        self.session = session
        self.binding = binding
        self.size = size
        self.drain = drain
        self.mapper = mapper
        self.store = binding.transfer.store
        self.keys: list[str] = []
        self.closed = False
        self.claimed = False

    def bind(self, size):
        if self.closed or size != self.size:
            raise ValueError("MemCache logical Host size changed or provider closed")
        binding = self.binding
        if binding.layers:
            binding.check_live()
            return binding
        prefix = uuid4().hex
        keys = [f"hisparse-{prefix}-{i}" for i in range(len(binding.widths))]
        sizes = [binding.num_blocks * binding.block_size * w for w in binding.widths.values()]
        if sum(sizes) > size:
            raise ValueError("MemCache layer allocation exceeds logical budget")
        binding.deadline = monotonic() + _WRITE_TTL_MS / 1000 - _DRAIN_MARGIN_S
        gvas = self.store.batch_alloc(keys, sizes, media=1, leaseTtlMs=_WRITE_TTL_MS)
        self.keys = [key for key, addr in zip(keys, gvas) if 0 < addr < 2**64 - 1]
        try:
            if len(gvas) != len(keys) or len(self.keys) != len(keys):
                raise MemoryError("Cannot reserve all HiSparse MemCache layers")
            layers = {
                name: MemCacheLayer(binding, int(gva), width, self.mapper)
                for (name, width), gva in zip(binding.widths.items(), gvas, strict=True)
            }
            for field in ("gva", "_device_ptr", "host_address"):
                ranges = sorted(
                    (start, start + layer.nbytes)
                    for layer in layers.values()
                    if (start := getattr(layer, field)) is not None
                )
                if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
                    raise ValueError(f"Overlapping MemCache layers in {field}")
            if monotonic() >= binding.deadline:
                raise TimeoutError("MemCache layer mapping timed out")
            binding.layers = layers
        except BaseException:
            self._discard()
            raise
        return binding

    def _discard(self):
        if self.keys:
            # Abort private writes. Publishing partially populated layers would
            # make stale KV visible to another client.
            status = self.store.batch_write_finish(self.keys, [-1] * len(self.keys))
            if list(status) != [0] * len(self.keys):
                raise RuntimeError("MemCache failed to retire private Host objects")
            self.keys.clear()

    def close(self):
        if self.closed:
            return
        self.binding.deadline = 0
        self.drain()
        self.closed = True
        if _SESSIONS.get(self.session) is self:
            del _SESSIONS[self.session]
        self.binding.layers.clear()
        self.binding.generations.clear()
        try:
            self._discard()
        finally:
            self.store.close()


class MemCacheScheduler:
    """R2 owns admission and orders releases after all accesses complete."""

    call_timeout_s = 0.1

    def __init__(self, worker):
        if worker.claimed or worker.closed:
            raise RuntimeError("A bound, unclaimed UniProc MemCache worker is required")
        worker.binding.check_live()
        self.worker = worker
        worker.claimed = True
        self.closed = False
        self.last_generation = 0
        self.last_ids = ()

    def reserve_blocks(self, block_ids, generation, deadline):
        if self.closed or self.worker.closed:
            raise RuntimeError("MemCache provider is unavailable")
        binding = self.worker.binding
        binding.check_live()
        if (
            not block_ids
            or len(set(block_ids)) != len(block_ids)
            or generation <= self.last_generation
            or any(not 0 < i < binding.num_blocks or i in binding.generations for i in block_ids)
        ):
            raise ValueError("Invalid or stale HiSparse reservation")
        self.last_generation, self.last_ids = generation, block_ids
        if monotonic() >= deadline:
            return HostPoolReservation.RETRY
        binding.generations.update(dict.fromkeys(block_ids, generation))
        return HostPoolReservation.MAPPED

    def abort_reservation(self, generation, *, may_be_live, deadline):
        if generation != self.last_generation:
            return
        if may_be_live:
            self.closed = True
            return
        self.release_blocks(((i, generation) for i in self.last_ids), deadline=deadline)

    def release_blocks(self, block_bindings, *, deadline):
        if self.closed or self.worker.closed:
            raise RuntimeError("Cannot release through a closed MemCache session")
        slots = self.worker.binding.generations
        for block, generation in block_bindings:
            if block and slots.get(block) == generation:
                del slots[block]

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
        worker = MemCacheWorker(session, binding, size, torch.npu.synchronize, MemFabricMapper())
    except BaseException:
        region.store.close()
        raise
    _SESSIONS[session] = worker
    return worker
