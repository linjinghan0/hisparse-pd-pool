# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise the R2 lifecycle and original Gather launch with distinct address spaces."""

import ctypes
import unittest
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

from vllm_ascend.hisparse.memcache_pool import MemCacheBinding, MemCacheScheduler, MemCacheWorker
from vllm_ascend.hisparse.memcache_transfer import MemCacheTransfer, MemFabricMapper


class CpuStore:
    """Only CPU aliases are dereferenceable. GVA and DVA have unrelated values."""

    def __init__(self):
        self.live = {}
        self.fail_last = False
        self.closed = False

    def batch_alloc(self, keys, sizes, *, media, leaseTtlMs):
        addresses = []
        for key, size in zip(keys, sizes, strict=True):
            if self.fail_last and key == keys[-1]:
                addresses.append(0)
                continue
            # Deliberately include a high-bit GVA and uneven gaps between layers.
            gva = 2**63 + 128 + len(self.live) * 0x100040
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
                return gva - 2**63 + 0x400000, ctypes.addressof(buf) + gva - base
        raise AssertionError("Out-of-range GVA")

    def batch_copy(self, gvas, local, sizes, *, direct):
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
        self.pool = MemCacheBinding(self.transfer, 8, 4, {"l0": 8, "l1": 656})
        self.size = (8 + 656) * 8 * 4
        self.worker = MemCacheWorker("test", self.pool, self.size, self.stream.synchronize, self.store.aliases)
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
        self.transfer.copy(src, dst, torch.tensor([tensor.nbytes]), to_host=write)

    def test_zero_copy_mirror_restore_and_cow(self):
        self.bind()
        self.reserve()
        self.assertIs(self.worker.bind(self.size), self.pool)
        self.assertEqual(len(self.store.live), 2)
        for name, width in self.pool.widths.items():
            layer = self.pool.layers[name]
            host = layer.host_view(torch.int8)
            self.assertEqual(host.data_ptr(), layer.host_address)
            self.assertEqual(host._hisparse_registration.address_of(host[9:]), layer.device_ptr + 9 * width)
            self.assertEqual(host.shape, (32, width))
            self.copy(name, 8, torch.full((4, width), 3, dtype=torch.int8), write=True)
            self.copy(name, 9, torch.full((1, width), 42, dtype=torch.int8), write=True)
            self.assertEqual(host[8:12, -1].tolist(), [3, 42, 3, 3])
        event = Mock()
        self.pool.copy_blocks([SimpleNamespace(src_block_id=2, dst_block_id=5)], event)
        event.synchronize.assert_called_once()
        for name, width in self.pool.widths.items():
            self.copy(name, 9, torch.full((1, width), 9, dtype=torch.int8), write=True)
            target = torch.empty((4, width), dtype=torch.int8)
            self.copy(name, 20, target, write=False)
            self.assertEqual(target[:, -1].tolist(), [3, 42, 3, 3])

    def test_native_gather_uses_dva_and_original_plans(self):
        from vllm_ascend.hisparse import cache_ops

        self.bind()
        self.reserve()
        layer = self.pool.layers["l1"]
        host = layer.host_view(torch.int8)
        hot = torch.zeros((2, 6, 656), dtype=torch.int8)[:, :4]
        src = torch.tensor([[9, 22, -1]], dtype=torch.int32)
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
            for view in (host, None):
                with self.subTest(cpu_alias=view is not None):
                    if view is not None:
                        ops = cache_ops.HiSparseNPUOps(view._hisparse_registration)
                    else:
                        layer.host_address = None
                        self.assertIsNone(layer.host_view(torch.int8))
                        ops = cache_ops.HiSparseNPUOps(None, address_layer=layer)
                    ops.hisparse_gather_compact(view, hot, src, dst, counts)
                    ops.hisparse_gather_plan(view, hot, src, dst, mask)
                    compact, masked = kernel.__getitem__.return_value.call_args_list[-2:]
                    self.assertIs(compact.args[4], counts)
                    self.assertIs(masked.args[5], mask)
                    self.assertEqual(compact.kwargs["PARALLEL_COLUMNS"], 3)
                    self.assertEqual(masked.kwargs["PARALLEL_COLUMNS"], 0)
                    for call in (compact, masked):
                        self.assertEqual(call.args[0], self.store.aliases(layer.gva, 1)[0])
                        self.assertIs(call.args[2], src)
                        self.assertIs(call.args[3], dst)
                        self.assertEqual(call.kwargs["HOST_ROWS"], 32)
                        self.assertEqual(call.kwargs["ROW_BYTES"], 656)
                        self.assertEqual(call.kwargs["HOT_STRIDE_BYTES"], 6 * 656)

    def test_missing_device_map_rejects_whole_allocation(self):
        self.worker.mapper = Mock(side_effect=[(0x1000, None), RuntimeError("unmapped")])
        with self.assertRaisesRegex(RuntimeError, "unmapped"):
            self.worker.bind(self.size)
        self.assertFalse(self.store.live)
        self.assertFalse(self.pool.layers)

    def test_mapper_rejects_broken_device_span_and_never_fakes_host_alias(self):
        mapper = MemFabricMapper.__new__(MemFabricMapper)
        with (
            patch.object(mapper, "_lookup", side_effect=[4096, 4096 + 656]),
            self.assertRaisesRegex(RuntimeError, "device mapping"),
        ):
            mapper(1000, 656)
        with patch.object(mapper, "_lookup", side_effect=[4096, 4096 + 655, 0]):
            self.assertEqual(mapper(1000, 656), (4096, None))

    def test_partial_or_overlapping_layer_allocation_rolls_back(self):
        self.store.fail_last = True
        with self.assertRaises(MemoryError):
            self.worker.bind(self.size)
        self.assertFalse(self.store.live)
        self.store.fail_last = False
        self.worker.mapper = lambda addr, size: (0x400000, None)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.worker.bind(self.size)
        self.assertFalse(self.store.live)

    def test_generation_reuse_keeps_layer_mapping(self):
        self.bind()
        self.reserve((2,), 1)
        self.scheduler.abort_reservation(1, may_be_live=False, deadline=deadline())
        self.reserve((2,), 2)
        self.scheduler.release_blocks(((2, 1), (0, 0)), deadline=deadline())
        self.assertEqual(self.pool.generations[2], 2)
        self.scheduler.release_blocks(((2, 2), (2, 2)), deadline=deadline())
        self.assertEqual(self.pool.generations, {0: 0})
        self.assertEqual(len(self.store.live), 2)
        with self.assertRaises(RuntimeError):
            self.pool.row_addresses("l1", np.array([8]), 1, 4)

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
        self.assertEqual(src.view(np.uint64).item(), layer.gva + 9 * 656)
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
        self.assertEqual(self.pool.generations, {0: 0, 3: 2})

    def test_reject_unsupported_layout_and_dma(self):
        self.bind()
        with self.assertRaises(ValueError):
            self.worker.bind(128)
        runtime = SimpleNamespace(row_width=1, kv_dtype=torch.int32, hot=SimpleNamespace(block_size=4), rows_per_unit=1)
        with self.assertRaises(ValueError):
            self.pool.layer("l0", runtime)
        for size in (0, -1, 2**31):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.transfer.copy(torch.tensor([16]), torch.tensor([32]), torch.tensor([size]), to_host=False)
