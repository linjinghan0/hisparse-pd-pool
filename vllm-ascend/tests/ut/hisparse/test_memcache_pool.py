# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise the R2 lifecycle and original Gather launch with distinct address spaces."""

import ctypes
import unittest
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

try:
    from vllm.v1.hisparse.host_pool_provider import HostPoolReservation as Result
except ModuleNotFoundError as exc:
    if exc.name != "vllm.v1.hisparse.host_pool_provider":
        raise
    raise unittest.SkipTest("Requires the vLLM R2 provider API") from exc

from vllm_ascend.hisparse.memcache_ipc import RankClient, RankServer, ReplicatedScheduler, endpoint, replica_id
from vllm_ascend.hisparse.memcache_pool import MemCacheBinding, MemCacheScheduler, MemCacheWorker
from vllm_ascend.hisparse.memcache_refs import page_ref
from vllm_ascend.hisparse.memcache_transfer import (
    MemCacheTransfer,
    MemFabricMapper,
    parse_dram_pool_gva,
    resolve_dram_pool_gva,
)


class CpuStore:
    """Only CPU aliases are dereferenceable. GVA and DVA have unrelated values."""

    POOL_GVA = 2**63 + 128
    POOL_DVA = 0x400080

    def map_device(self, gva, size):
        if gva == self.POOL_GVA and size == 1:
            return self.POOL_DVA
        return self.aliases(gva, size)[0]

    def __init__(self):
        self.live = {}
        self.serial = 0
        self.fail_last = False
        self.closed = False

    def batch_alloc(self, keys, sizes, *, media, leaseTtlMs):
        addresses = []
        for key, size in zip(keys, sizes, strict=True):
            if self.fail_last and key == keys[-1]:
                addresses.append(0)
                continue
            # Deliberately include a high-bit GVA and uneven gaps between objects.
            gva = self.POOL_GVA + self.serial * 0x100040
            self.serial += 1
            self.live[key] = (gva, ctypes.create_string_buffer(size))
            addresses.append(gva)
        return addresses

    def batch_write_finish(self, keys, codes):
        if any(code == 0 for code in codes):
            raise AssertionError("Must not publish scratch objects")
        for key in keys:
            del self.live[key]
        return [0] * len(keys)

    def aliases(self, gva, size):
        for base, buf in self.live.values():
            if base <= gva and gva + size <= base + len(buf):
                return gva - self.POOL_GVA + self.POOL_DVA, ctypes.addressof(buf) + gva - base
        raise AssertionError("Out-of-range GVA")

    def batch_copy(self, gvas, local, sizes, *, direct, flag):
        if flag != direct:
            raise AssertionError("Only private G2L requires the layer-wise read flag")
        for gva, ptr, size in zip(gvas, local, sizes, strict=True):
            _, host = self.aliases(gva, size)
            if direct == 0:
                ctypes.memmove(host, ptr, size)
            elif direct == 1:
                ctypes.memmove(ptr, host, size)
            else:
                raise AssertionError("Unexpected copy direction")
        return 0

    def close(self):
        self.closed = True


def deadline():
    return monotonic() + 3


class TestMemCachePool(unittest.TestCase):
    def setUp(self):
        self.stream = Mock(npu_stream=42)
        npu = Mock()
        npu.current_stream.return_value = self.stream
        npu.is_current_stream_capturing.return_value = False
        device = patch.object(torch, "npu", npu, create=True)
        device.start()
        self.addCleanup(device.stop)
        self.store = CpuStore()
        self.transfer = MemCacheTransfer(self.store, torch.device("cpu"))
        self.pool = MemCacheBinding(
            self.transfer, 8, 4, {"l0": 656, "l1": 656}, dram_pool_gva=self.store.POOL_GVA, mapper=self.store.map_device
        )
        self.size = (656 + 656) * 8 * 4
        self.worker = MemCacheWorker("test", self.pool, self.size, self.stream.synchronize)
        self.addCleanup(self.worker.close)

    def bind(self):
        self.worker.bind(self.size)
        self.scheduler = MemCacheScheduler(self.worker)

    def reserve(self, blocks=(2, 5), generation=1):
        self.assertIs(self.scheduler.reserve_blocks(blocks, generation, deadline()), Result.MAPPED)

    def copy(self, name, row, tensor, *, write):
        address = self.pool.row_addresses(name, np.array([row]), len(tensor), 4, writing=write)
        local = torch.tensor([tensor.data_ptr()])
        global_ptr = torch.from_numpy(address)
        src, dst = (local, global_ptr) if write else (global_ptr, local)
        self.pool.copy(src, dst, torch.tensor([tensor.nbytes]), to_host=write)

    def test_tp_owner_and_follower_share_storage_and_abort_a_failed_attachment(self):
        temp = TemporaryDirectory(dir="/tmp")
        self.addCleanup(temp.cleanup)
        root = temp.name
        other = MemCacheBinding(
            self.transfer,
            8,
            4,
            {"l0": 656, "l1": 656},
            dram_pool_gva=self.store.POOL_GVA,
            mapper=lambda g, n: self.store.map_device(g, n) + 0x800000,
        )
        follower = MemCacheWorker("follower", other, self.size, Mock())
        follower.rank = 1
        self.addCleanup(follower.close)
        for rank, worker in enumerate((self.worker, follower)):
            worker.tp = 2
            worker.owner_path = f"{root}/0"
            worker.path = f"{root}/{rank}"
            worker.bind(self.size)
            self.addCleanup(worker.server.close)
        sched = ReplicatedScheduler([RankClient(f"{root}/{i}") for i in range(2)])
        self.assertIs(sched.reserve_blocks((2, 5), 1, deadline()), Result.MAPPED)
        self.assertEqual(len(self.store.live), 4)
        self.assertEqual(self.pool.blocks[2].gva, other.blocks[2].gva)
        self.assertNotEqual(self.pool.blocks[2].dva, other.blocks[2].dva)
        sched.release_blocks(((2, 1), (5, 1)), deadline=deadline())
        self.assertEqual(len(self.store.live), 2)
        self.assertEqual(set(other.blocks), {0})
        other.mapper = lambda g, n: self.store.map_device(g, n) + 0x800001
        with self.assertRaisesRegex(RuntimeError, "Inconsistent aligned"):
            sched.reserve_blocks((2,), 2, deadline())
        sched.abort_reservation(2, may_be_live=False, deadline=deadline())
        self.assertEqual(len(self.store.live), 2)

        # A lost reply followed by a stale release must not retire the
        # next generation. A normal group shutdown drains both views.
        other.mapper = lambda g, n: self.store.map_device(g, n) + 0x800000
        self.assertIs(sched.reserve_blocks((2,), 3, deadline()), Result.MAPPED)
        sched.release_blocks(((2, 1),), deadline=deadline())
        self.assertEqual(other.blocks[2].generation, 3)
        follower.close()
        self.assertTrue(self.worker.all_drained.is_set())
        self.assertEqual(len(self.store.live), 2)
        self.worker.close()
        self.assertFalse(self.store.live)

    def test_owner_does_not_retire_unconfirmed_mappings(self):
        self.bind()
        self.worker.tp = 2
        self.reserve()
        live = {self.pool.blocks[i].key for i in (2, 5)}
        with patch.object(self.worker.all_drained, "wait", return_value=False):
            self.worker.close()
        self.assertEqual(set(self.store.live), live)

    def test_rank_timeout_and_stale_session(self):
        with TemporaryDirectory(dir="/tmp") as root:
            path = f"{root}/rank"
            first = RankServer(path, {"release": Mock(side_effect=TimeoutError("busy"))})
            try:
                old = RankClient(path)
                with self.assertRaisesRegex(TimeoutError, "busy"):
                    old.call("release", deadline=deadline())
            finally:
                first.close()
            release = Mock(return_value=None)
            second = RankServer(path, {"release": release})
            try:
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    old.call("release", deadline=deadline())
                release.assert_not_called()
                RankClient(path).call("release", deadline=deadline())
                release.assert_called_once()
            finally:
                second.close()

    def test_two_dp_replicas_share_capacity_but_not_logical_ids(self):
        replicas = [
            SimpleNamespace(
                instance_id="instance",
                parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_index=dp),
                kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
            )
            for dp in (0, 1)
        ]
        self.assertNotEqual(endpoint(replicas[0], 0), endpoint(replicas[1], 0))
        self.bind()
        binding = MemCacheBinding(
            self.transfer, 8, 4, {"l0": 656, "l1": 656}, dram_pool_gva=self.store.POOL_GVA, mapper=self.store.map_device
        )
        peer = MemCacheWorker(replica_id(replicas[1]), binding, self.size, Mock())
        self.addCleanup(peer.close)
        peer.bind(self.size)
        scheduler = MemCacheScheduler(peer)
        self.reserve((2,), 1)
        self.store.fail_last = True
        self.assertIs(scheduler.reserve_blocks((2,), 1, deadline()), Result.NO_CAPACITY)
        self.store.fail_last = False
        self.assertIs(scheduler.reserve_blocks((2,), 2, deadline()), Result.MAPPED)
        self.assertNotEqual(self.pool.blocks[2].gva, binding.blocks[2].gva)
        self.scheduler.release_blocks(((2, 1),), deadline=deadline())
        self.assertIn(binding.blocks[2].key, self.store.live)

    def test_joined_origin_is_authoritative(self):
        origin = self.store.POOL_GVA
        sdk = SimpleNamespace(get_dram_pool_gva=Mock(return_value=origin))
        self.assertEqual(resolve_dram_pool_gva(sdk), origin)
        self.assertEqual(resolve_dram_pool_gva(object(), hex(origin)), origin)
        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_dram_pool_gva(sdk, origin + 4096)
        sdk.get_dram_pool_gva.side_effect = RuntimeError("No BM")
        with self.assertRaisesRegex(RuntimeError, "No BM"):
            resolve_dram_pool_gva(sdk, origin)

    def test_dram_pool_origin_config(self):
        for valid in (self.store.POOL_GVA, str(self.store.POOL_GVA), hex(self.store.POOL_GVA)):
            self.assertEqual(parse_dram_pool_gva(valid), self.store.POOL_GVA)
        for bad in (None, False, True, 1.2, 0, -1, "", "0x", "invalid", 2**64 - 1, 2**64):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "dram_pool_gva"):
                parse_dram_pool_gva(bad)

    def test_missing_pool_mapping_rejected_before_allocation(self):
        mapper = MemFabricMapper.__new__(MemFabricMapper)
        with patch.object(mapper, "_lookup", return_value=0), self.assertRaisesRegex(RuntimeError, "device mapping"):
            MemCacheBinding(self.transfer, 8, 4, {"a": 656}, dram_pool_gva=self.store.POOL_GVA, mapper=mapper)
        self.assertFalse(self.store.live)

    def test_lower_grants_and_business_block_at_pool_start(self):
        self.store.serial = 4
        self.bind()
        null = self.pool.blocks[0]
        self.assertGreater(null.dva, self.pool.base)
        self.assertEqual(self.pool.page_ids([0]), [0])
        self.store.serial = 0
        self.reserve((2, 5))
        self.assertEqual(self.pool.base, self.store.POOL_DVA)
        self.assertEqual(self.pool.page_ids([2]), [1])
        self.assertEqual(self.pool.blocks[2].padding, self.pool.page_bytes)
        self.assertLess(self.pool.blocks[5].dva, null.dva)
        for logical in (0, 2, 5):
            block = self.pool.blocks[logical]
            for layer in self.pool.layers.values():
                self.assertEqual(
                    layer.device_ptr + block.page * self.pool.page_bytes, block.dva + block.padding + layer.offset
                )
                self.assertLessEqual(block.padding + layer.offset + self.pool.page_bytes, self.pool.object_bytes)
        self.scheduler.release_blocks(((2, 1), (5, 1)), deadline=deadline())
        self.reserve((2,), 2)
        self.assertEqual(self.pool.base, self.store.POOL_DVA)
        self.assertEqual(self.pool.blocks[0], null)

    def test_published_padding_is_shared_across_device_windows(self):
        layout = self.pool.layout
        origin = self.store.POOL_GVA
        base = self.store.POOL_DVA
        page = layout.page_bytes
        for offset, expected in ((0, 1), (1, 1), (page, 1), (5 * page + 71, 6)):
            with self.subTest(offset=offset):
                payload = layout.payload_gva(origin + offset, origin)
                self.assertEqual(payload, origin + expected * page)
                # A consumer may map the object at a different page index.
                index = layout.mapped_page(origin + offset, origin, base + offset, base)
                self.assertEqual(base + index * page, base + payload - origin)
        self.assertEqual(layout.mapped_page(origin + 1, origin, base + page + 1, base), 2)
        with self.assertRaisesRegex(ValueError, "padding"):
            layout.mapped_page(origin + 1, origin, base + 2, base)
        for gva in (origin - 1, 2**64 - layout.object_bytes + 1):
            with self.subTest(gva=gva), self.assertRaisesRegex(ValueError, "object range"):
                layout.payload_gva(gva, origin)

    def published(self):
        self.bind()
        self.store.batch_alloc(["pub"], [self.pool.object_bytes], media=1, leaseTtlMs=1000)
        gva, buffer = self.store.live["pub"]
        self.store.batch_add_lease = Mock(return_value=[0])
        self.store.batch_remove_lease = Mock(return_value=0)
        self.store.batch_get_key_info = Mock(
            return_value=[SimpleNamespace(size=lambda: len(buffer), type_list=lambda: [1], gva_list=lambda: [gva])]
        )
        return page_ref("pub")

    def test_mixed_views_aliases_and_release(self):
        ref = self.published()
        grant = self.scheduler.reserve_blocks_with_views
        self.assertEqual(grant((2, 5), 1, deadline(), candidates={2: ref}), {2: ref})
        self.assertEqual(grant((7,), 2, deadline(), candidates={7: ref}), {7: ref})
        self.assertEqual(self.pool.page_ids([2]), self.pool.page_ids([7]))
        self.assertEqual(len(self.store.live), 3)  # null, shared and private
        data = torch.arange(656, dtype=torch.int32).byte().view(1, 656)
        with self.assertRaisesRegex(RuntimeError, "borrowed"):
            self.copy("l0", 8, data, write=True)
        self.copy("l0", 20, data, write=True)
        self.scheduler.release_blocks(((2, 1), (5, 1)), deadline=deadline())
        self.store.batch_remove_lease.assert_not_called()
        self.copy("l0", 28, data, write=False)
        self.scheduler.release_blocks(((7, 2),), deadline=deadline())
        self.store.batch_remove_lease.assert_called_once_with(["pub"])
        self.assertIn("pub", self.store.live)

    def test_evicted_soft_pin_never_acknowledges_a_view(self):
        ref = self.published()
        self.store.batch_add_lease.return_value = [-3102]
        grant = self.scheduler.reserve_blocks_with_views((2,), 1, deadline(), candidates={2: ref})
        self.assertEqual(grant, {})
        self.assertFalse(self.pool.blocks[2].borrowed)
        self.assertNotEqual(self.pool.blocks[2].key, "pub")
        self.assertFalse(self.worker.reads.counts)
        self.store.batch_remove_lease.assert_not_called()

    def test_view_and_private_reservation_roll_back_together(self):
        ref = self.published()
        self.store.fail_last = True
        grant = self.scheduler.reserve_blocks_with_views((1, 2, 3), 1, deadline(), candidates={1: ref})
        self.assertIs(grant, Result.NO_CAPACITY)
        self.assertEqual(set(self.pool.blocks), {0})
        self.store.batch_remove_lease.assert_called_once_with(["pub"])
        self.assertEqual(len(self.store.live), 2)
        self.store.fail_last = False
        original = self.pool.mapper
        self.pool.mapper = lambda gva, size: original(gva, size) + 1
        with self.assertRaisesRegex(ValueError, "padding"):
            self.scheduler.reserve_blocks_with_views((1, 2), 2, deadline(), candidates={1: ref})
        self.assertEqual(len(self.store.live), 2)
        self.assertFalse(self.worker.reads.counts)

    def test_prefill_redirects_null_without_mutating_shared_plan(self):
        from vllm_ascend.hisparse import cache_ops

        self.store.serial = 5
        self.bind()
        self.store.serial = 0
        self.reserve((2,))
        layer = self.pool.layers["l1"]
        kernel = MagicMock()
        src = torch.tensor([[0, 3, 4, 7, -1]], dtype=torch.int32)
        hot = torch.zeros((2, 4, 656), dtype=torch.int8)
        with (
            patch.object(cache_ops, "_check_packed_cache"),
            patch.object(cache_ops, "gather_rows_kernel", kernel),
            patch.object(cache_ops.triton, "next_power_of_2", return_value=1024),
        ):
            ops = cache_ops.HiSparseNPUOps(None, address_layer=layer)
            ops.hisparse_gather_plan(None, hot, src, torch.zeros_like(src), src >= 0)
        first = self.pool.blocks[0].page * 4
        call = kernel.__getitem__.return_value.call_args
        self.assertEqual(call.args[0], self.store.POOL_DVA + self.pool.page_bytes)
        self.assertEqual(call.args[2].tolist(), [[first, first + 3, 4, 7, -1]])
        self.assertEqual(src.tolist(), [[0, 3, 4, 7, -1]])

    def test_dynamic_pages_and_original_address_formula(self):
        self.pool = MemCacheBinding(
            self.transfer,
            8,
            128,
            {"l0": 656, "l1": 656},
            dram_pool_gva=self.store.POOL_GVA,
            mapper=self.store.map_device,
        )
        self.size = 8 * 128 * 656 * 2
        self.worker.binding = self.pool
        self.worker.size = self.size
        self.bind()
        self.assertIs(self.worker.bind(self.size), self.pool)
        self.assertEqual(list(self.pool.blocks), [0])
        self.assertEqual(len(self.store.live), 1)
        self.reserve((2, 7))
        self.assertEqual(len(self.store.live), 3)
        self.assertEqual(self.pool.page_ids((0,)), [0])
        a, b = self.pool.page_ids((2, 7))
        self.assertGreater(b, a + 1)
        self.assertEqual(self.pool.page_bytes, 83968)
        for logical, page in ((2, a), (7, b)):
            obj = self.pool.blocks[logical]
            self.assertGreater(obj.padding, 0)
            self.assertLess(obj.padding, self.pool.page_bytes)
            for name, layer in self.pool.layers.items():
                for token in (0, 127):
                    gva = self.pool.row_addresses(name, np.array([logical * 128 + token]), 1, 128)
                    dva, _ = self.store.aliases(gva.view(np.uint64).item(), 656)
                    self.assertEqual(layer.device_ptr + (page * 128 + token) * 656, dva)

    def test_host_table_staging(self):
        from vllm_ascend.worker.v2.block_table import AscendBlockTables

        self.bind()
        self.reserve()
        table = AscendBlockTables.__new__(AscendBlockTables)
        table.block_sizes = [4, 4, 4]
        table.cp_size = 1
        table.num_kv_cache_groups = 3
        table.num_blocks = SimpleNamespace(np=np.zeros((3, 1), dtype=np.int32))
        table.block_tables = [Mock(gpu=torch.empty((1, 8))) for _ in range(3)]
        table.bind_host_page_mapper(1, self.pool)
        ids = ([3], [0, 2], [8])
        table.append_block_ids(0, ids, overwrite=True)
        self.assertEqual(ids[1], [0, 2])
        table.block_tables[0].stage_write.assert_called_once_with(0, 0, [3])
        table.block_tables[1].stage_write.assert_called_once_with(0, 0, self.pool.page_ids([0, 2]))
        table.block_tables[2].stage_write.assert_called_once_with(0, 0, [8])
        table.append_block_ids(0, ([], [5], []), overwrite=False)
        table.block_tables[1].stage_write.assert_called_with(0, 2, self.pool.page_ids([5]))
        with self.assertRaisesRegex(RuntimeError, "Unreserved"):
            table.append_block_ids(0, ([], [4], []), overwrite=True)
        table.redirect_writes_to_null_block = True
        table.append_block_ids(0, ([], [4], []), overwrite=True)
        table.block_tables[1].stage_write.assert_called_with(0, 0, [0])

    def test_mirror_restore_and_cow(self):
        self.bind()
        self.reserve()
        width = self.pool.row_bytes
        for name in self.pool.layers:
            self.copy(name, 8, torch.full((4, width), 3, dtype=torch.int8), write=True)
            self.copy(name, 9, torch.full((1, width), 42, dtype=torch.int8), write=True)
        event = Mock()
        self.pool.copy_blocks([SimpleNamespace(src_block_id=2, dst_block_id=5)], event)
        event.synchronize.assert_called_once()
        for name in self.pool.layers:
            self.copy(name, 9, torch.full((1, width), 9, dtype=torch.int8), write=True)
            target = torch.empty((4, width), dtype=torch.int8)
            self.copy(name, 20, target, write=False)
            self.assertEqual(target[:, -1].tolist(), [3, 42, 3, 3])

    def test_native_gather_uses_dva_and_original_plans(self):
        from vllm_ascend.hisparse import cache_ops

        self.bind()
        self.reserve()
        layer = self.pool.layers["l1"]
        a, b = self.pool.page_ids((2, 5))
        hot = torch.zeros((2, 6, 656), dtype=torch.int8)[:, :4]
        src = torch.tensor([[a * 4 + 1, b * 4 + 2, -1]], dtype=torch.int32)
        dst = torch.tensor([[5, 1, -1]], dtype=torch.int32)
        counts = torch.tensor([2], dtype=torch.int32)
        mask = torch.tensor([[1, 0, 0]], dtype=torch.bool)
        kernel = MagicMock()
        with (
            patch.object(cache_ops, "_check_packed_cache"),
            patch.object(cache_ops, "gather_rows_kernel", kernel),
            patch.object(cache_ops.triton, "next_power_of_2", return_value=1024),
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Plan returned to CPU")),
            patch.object(self.store, "batch_copy", side_effect=AssertionError("Gather used Store DMA")),
        ):
            ops = cache_ops.HiSparseNPUOps(None, address_layer=layer)
            ops.hisparse_gather_compact(None, hot, src, dst, counts)
            ops.hisparse_gather_plan(None, hot, src, dst, mask)
            compact, masked = kernel.__getitem__.return_value.call_args_list
            self.assertIs(compact.args[4], counts)
            self.assertIs(masked.args[5], mask)
            self.assertEqual(compact.kwargs["PARALLEL_COLUMNS"], 3)
            self.assertEqual(masked.kwargs["PARALLEL_COLUMNS"], 0)
            for call in (compact, masked):
                self.assertEqual(call.args[0], self.pool.base + self.pool.page_bytes)
                self.assertIs(call.args[2], src)
                self.assertIs(call.args[3], dst)
                self.assertGreaterEqual(call.kwargs["HOST_ROWS"], (b + 1) * 4)
                self.assertEqual(call.kwargs["ROW_BYTES"], 656)
                self.assertEqual(call.kwargs["HOT_STRIDE_BYTES"], 6 * 656)

    def test_missing_device_map_rejects_whole_allocation(self):
        self.bind()
        self.pool.mapper = Mock(side_effect=[0x800000, RuntimeError("unmapped")])
        with self.assertRaisesRegex(RuntimeError, "unmapped"):
            self.reserve()
        self.assertEqual(len(self.store.live), 1)
        self.assertEqual(list(self.pool.blocks), [0])

    def test_mapper_rejects_broken_device_span_and_never_fakes_host_alias(self):
        mapper = MemFabricMapper.__new__(MemFabricMapper)
        with (
            patch.object(mapper, "_lookup", side_effect=[4096, 4096 + 656]),
            self.assertRaisesRegex(RuntimeError, "device mapping"),
        ):
            mapper(1000, 656)
        with patch.object(mapper, "_lookup", side_effect=[4096, 4096 + 655, 0]):
            self.assertEqual(mapper(1000, 656), 4096)

    def test_partial_overlapping_and_out_of_range(self):
        self.bind()
        self.store.fail_last = True
        self.assertIs(self.scheduler.reserve_blocks((2, 5), 1, deadline()), Result.NO_CAPACITY)
        self.assertEqual(len(self.store.live), 1)
        self.store.fail_last = False
        self.pool.mapper = lambda addr, size: 0x800000
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.reserve(generation=2)
        for i, bad in enumerate(
            (self.pool.base - 2 * self.pool.page_bytes, self.pool.base + self.pool.max_pages * self.pool.page_bytes), 3
        ):
            self.pool.mapper = Mock(return_value=bad)
            with self.assertRaisesRegex(ValueError, "page window"):
                self.reserve((2,), i)
        self.assertEqual(len(self.store.live), 1)
        self.assertEqual(list(self.pool.blocks), [0])

    def test_generation_reuse_rebinds_page(self):
        self.bind()
        self.reserve((2,), 1)
        first = self.pool.page_ids([2])
        self.scheduler.abort_reservation(1, may_be_live=False, deadline=deadline())
        self.reserve((2,), 2)
        self.assertNotEqual(self.pool.page_ids([2]), first)
        self.scheduler.release_blocks(((2, 1), (0, 0)), deadline=deadline())
        self.assertEqual(self.pool.blocks[2].generation, 2)
        stale = self.pool.row_addresses("l1", np.array([8]), 1, 4)
        self.scheduler.release_blocks(((2, 2), (2, 2)), deadline=deadline())
        self.assertEqual(list(self.pool.blocks), [0])
        self.assertEqual(len(self.store.live), 1)
        with self.assertRaises(RuntimeError):
            self.pool.row_addresses("l1", np.array([8]), 1, 4)
        with self.assertRaisesRegex(ValueError, "outside a live"):
            self.pool.copy(torch.from_numpy(stale), torch.tensor([16]), torch.tensor([656]), to_host=False)

    def test_late_grant_is_discarded(self):
        self.bind()
        gate = Event()
        mapper = self.pool.mapper

        def delayed(gva, size):
            gate.wait(2)
            return mapper(gva, size)

        self.pool.mapper = delayed
        try:
            self.assertIs(self.scheduler.reserve_blocks((2,), 1, monotonic() + 0.02), Result.RETRY)
            self.scheduler.abort_reservation(1, may_be_live=False, deadline=deadline())
        finally:
            gate.set()
        self.worker.flush(deadline())
        self.assertEqual(list(self.pool.blocks), [0])
        self.assertEqual(len(self.store.live), 1)

    def test_live_abort_and_shutdown(self):
        self.bind()
        self.reserve()
        layer = self.pool.layers["l0"]
        self.scheduler.abort_reservation(1, may_be_live=True, deadline=deadline())
        with self.assertRaises(RuntimeError):
            self.scheduler.reserve_blocks((3,), 2, deadline())
        self.worker.close()
        self.worker.close()
        self.stream.synchronize.assert_called_once()
        self.assertTrue(self.store.closed)
        self.assertFalse(self.store.live)
        with self.assertRaises(RuntimeError):
            _ = layer.device_ptr

    def test_invalid_runs_expiry_and_high_address_bit(self):
        self.bind()
        self.reserve()
        for row, count in [(11, 2), (9, 0), (-1, 1), (4, 1)]:
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                self.pool.row_addresses("l0", np.array([row]), count, 4)
        layer = self.pool.layers["l1"]
        src = self.pool.row_addresses("l1", np.array([9]), 1, 4)
        self.assertEqual(
            src.view(np.uint64).item(), self.pool.blocks[2].gva + self.pool.blocks[2].padding + layer.offset + 656
        )
        self.pool.deadline = 0
        with self.assertRaises(RuntimeError):
            _ = layer.device_ptr
        with self.assertRaises(RuntimeError):
            self.pool.row_addresses("l0", np.array([8]), 1, 4)

    def test_failed_submission_stops_reuse(self):
        self.bind()
        self.reserve()
        ptr = torch.tensor([16])
        with patch.object(self.store, "batch_copy", return_value=7), self.assertRaisesRegex(RuntimeError, "failed"):
            self.transfer.copy(ptr, ptr, ptr, to_host=False)
        self.stream.synchronize.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.scheduler.reserve_blocks((1,), 2, deadline())

    def test_deadline_and_duplicate_reservations(self):
        self.bind()
        self.assertIs(self.scheduler.reserve_blocks((3,), 1, monotonic() - 1), Result.RETRY)
        self.scheduler.abort_reservation(1, may_be_live=False, deadline=deadline())
        self.reserve((3,), 2)
        for ids, gen in [((3,), 3), ((4, 4), 4), ((0,), 5), ((8,), 6), ((1,), 2)]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.scheduler.reserve_blocks(ids, gen, deadline=deadline())
        self.assertEqual({i: b.generation for i, b in self.pool.blocks.items()}, {0: 0, 3: 2})

    def test_reject_unsupported_layout_and_dma(self):
        self.bind()
        with self.assertRaisesRegex(ValueError, "uniform"):
            MemCacheBinding(
                self.transfer, 8, 4, {"a": 8, "b": 656}, dram_pool_gva=self.store.POOL_GVA, mapper=self.store.map_device
            )
        with self.assertRaises(ValueError):
            self.worker.bind(128)
        runtime = SimpleNamespace(row_width=1, kv_dtype=torch.int32, hot=SimpleNamespace(block_size=4), rows_per_unit=1)
        with self.assertRaises(ValueError):
            self.pool.layer("l0", runtime)
        for size in (0, -1, 2**31):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.transfer.copy(torch.tensor([16]), torch.tensor([32]), torch.tensor([size]), to_host=False)


class TestMemCacheDecodeGraph(unittest.TestCase):
    def test_replay_window_covers_future_pages_and_reuse(self):
        store = CpuStore()
        binding = MemCacheBinding(
            MemCacheTransfer(store, torch.device("cpu")),
            8,
            128,
            {"layer_0": 656, "layer_1": 656},
            dram_pool_gva=store.POOL_GVA,
            mapper=store.map_device,
            fixed_window=True,
        )
        binding.deadline = deadline()
        layer = binding.layer(
            "layer_1",
            SimpleNamespace(row_width=656, kv_dtype=torch.uint8, hot=SimpleNamespace(block_size=128), rows_per_unit=1),
        )
        captured = (layer.device_ptr, layer.rows)
        self.assertLess(captured[1], 2**31)
        for generation, page in enumerate((4, 131073, binding.max_pages - 1, 17)):
            address = page * binding.page_bytes
            raw = {1: ("a", generation, store.POOL_GVA + address, store.POOL_DVA + address)}
            binding.install(binding.place(raw))
            self.assertEqual(binding.page_ids([0, 1]), [0, page])
            self.assertEqual((layer.device_ptr, layer.rows), captured)
            self.assertLess(page * 128 + 127, captured[1])
            binding.remove(1)
            with self.assertRaisesRegex(RuntimeError, "Unreserved"):
                binding.page_ids([1])
        with self.assertRaisesRegex(ValueError, "window"):
            binding.place({1: ("b", 9, store.POOL_GVA, store.POOL_DVA + captured[1] * 656)})

    def test_only_decode_graph_for_uni_consumer(self):
        from vllm.config import CUDAGraphMode

        from vllm_ascend.hisparse.memcache_ipc import topology

        p = SimpleNamespace(
            world_size=1,
            distributed_executor_backend="uni",
            tensor_parallel_size=1,
            local_world_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        )
        transfer = SimpleNamespace(
            kv_role="kv_consumer",
            kv_connector="HiSparseConnector",
            kv_connector_module_path="vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_consumer",
        )
        sparse = SimpleNamespace(eager_host_mirror=False)
        cfg = SimpleNamespace(
            parallel_config=p,
            kv_transfer_config=transfer,
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
            attention_config=SimpleNamespace(hisparse_config=sparse),
        )
        self.assertEqual(topology(cfg), 1)
        for obj, name, value in (
            (cfg.compilation_config, "cudagraph_mode", CUDAGraphMode.FULL),
            (cfg.compilation_config, "cudagraph_mode", CUDAGraphMode.PIECEWISE),
            (sparse, "eager_host_mirror", True),
            (p, "prefill_context_parallel_size", 2),
            (transfer, "kv_role", "kv_producer"),
            (transfer, "kv_connector_module_path", None),
        ):
            with patch.object(obj, name, value), self.assertRaises(ValueError):
                topology(cfg)

    def test_graph_capture_rejects_store_dma(self):
        store = Mock()
        transfer = MemCacheTransfer(store, torch.device("cpu"))
        with patch.object(torch, "npu", create=True) as npu:
            npu.is_current_stream_capturing.return_value = True
            with self.assertRaisesRegex(RuntimeError, "outside graph"):
                transfer.copy(None, None, None, to_host=True)
            store.batch_copy.assert_not_called()

    def test_expired_mapping_stops_replay_even_without_import(self):
        from vllm_ascend.distributed.kv_transfer.pd_pool import hisparse_consumer as consumer

        connector = object.__new__(consumer.HiSparseConnector)
        connector._vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))
        with (
            patch.object(consumer, "get_memcache_worker") as get_worker,
            patch.object(torch, "npu", create=True) as npu,
        ):
            npu.is_current_stream_capturing.return_value = False
            get_worker.return_value.binding.check_live.side_effect = RuntimeError("expired")
            with self.assertRaisesRegex(RuntimeError, "expired"):
                connector.bind_connector_metadata(None)
