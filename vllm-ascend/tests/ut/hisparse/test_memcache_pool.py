# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise the R2 ABI on CPU, including the device descriptor layout."""

import ctypes
import unittest
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

try:
    from vllm.v1.hisparse.host_pool_provider import HostPoolReservation as Result
except ModuleNotFoundError as exc:
    if exc.name != "vllm.v1.hisparse.host_pool_provider":
        raise
    raise unittest.SkipTest("Requires the vLLM R2 provider API") from exc

from vllm_ascend.hisparse.memcache_pool import MemCacheBinding, MemCacheScheduler, MemCacheWorker
from vllm_ascend.hisparse.memcache_transfer import MemCacheTransfer


class CpuStore:
    def __init__(self):
        self.live = {}
        self.fail_last = False
        self.read_count = 0
        self.closed = False

    def batch_alloc(self, keys, sizes, *, media, leaseTtlMs):
        addresses = []
        for key, size in zip(keys, sizes):
            if self.fail_last and key == keys[-1]:
                addresses.append(0)
            else:
                self.live[key] = ctypes.create_string_buffer(size)
                addresses.append(ctypes.addressof(self.live[key]))
        return addresses

    def batch_write_finish(self, keys, codes):
        if any(code == 0 for code in codes):
            raise AssertionError("Must not publish scratch objects")
        for key in keys:
            del self.live[key]
        return [0] * len(keys)

    def batch_copy(self, gvas, local, sizes, *, direct):
        if direct != 0:
            raise AssertionError("Expected local to global")
        for target, source, size in zip(gvas, local, sizes):
            ctypes.memmove(target, source, size)
        return 0

    def sparse_copy(self, src, dst, sizes, count, stream):
        n = ctypes.c_int32.from_address(count).value
        self.read_count += n
        for a, b, size in zip(
            (ctypes.c_uint64 * n).from_address(src),
            (ctypes.c_uint64 * n).from_address(dst),
            (ctypes.c_int32 * n).from_address(sizes),
        ):
            ctypes.memmove(b, a, size)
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
        self.pool = MemCacheBinding(self.transfer, 8, 4, {"l0": 8, "l1": 4})
        self.worker = MemCacheWorker("test", self.pool, 384, self.stream.synchronize)
        self.addCleanup(self.worker.close)
        self.worker.bind(384)
        self.scheduler = MemCacheScheduler(self.worker)

    def reserve(self, blocks=(2, 5), generation=1):
        self.assertIs(self.scheduler.reserve_blocks(blocks, generation, deadline()), Result.MAPPED)

    def write(self, name, row, values):
        address = self.pool.row_addresses(name, np.array([row]), len(values), 4, writing=True)
        source = torch.tensor(values, dtype=torch.int64 if name == "l0" else torch.int32)
        self.transfer.copy(
            torch.tensor([source.data_ptr()]), torch.from_numpy(address), torch.tensor([source.nbytes]), to_host=True
        )

    def test_page_restore_mirror_and_cow(self):
        self.reserve()
        self.write("l0", 8, [10, 11, 12, 13])
        self.write("l1", 8, [20, 21, 22, 23])
        self.write("l1", 9, [42])
        event = Mock()
        self.pool.copy_blocks([SimpleNamespace(src_block_id=2, dst_block_id=5)], event)
        event.synchronize.assert_called_once()
        self.write("l1", 8, [90])
        for name, dtype, expected in [("l0", torch.int64, [10, 11, 12, 13]), ("l1", torch.int32, [20, 42, 22, 23])]:
            target = torch.empty(4, dtype=dtype)
            src = self.pool.row_addresses(name, np.array([20]), 4, 4)
            self.transfer.copy(
                torch.from_numpy(src), torch.tensor([target.data_ptr()]), torch.tensor([target.nbytes]), to_host=False
            )
            self.assertEqual(target.tolist(), expected)

    def test_gather_masks_counts_and_block_gaps(self):
        self.reserve()
        self.write("l1", 8, [10, 11, 12, 13])
        self.write("l1", 20, [20, 21, 22, 23])
        runtime = SimpleNamespace(row_width=1, kv_dtype=torch.int32, hot=SimpleNamespace(block_size=4), rows_per_unit=1)
        layer = self.pool.layer("l1", runtime)
        backing = torch.full((2, 6, 1), -1, dtype=torch.int32)
        hot = backing[:, :4]
        src = torch.tensor([[9, 22, 99], [80, 99, 99]], dtype=torch.int32)
        dst = torch.tensor([[5, 1, 0], [2, 3, 4]], dtype=torch.int32)
        layer.gather(hot, src, dst, torch.tensor([2, 0]), None, None, None, 0)
        self.assertEqual(backing.flatten().tolist(), [-1, 22, -1, -1, -1, -1, -1, 11, -1, -1, -1, -1])
        attention = torch.empty_like(src)
        hot.fill_(-1)
        layer.gather(hot, src, dst, None, torch.tensor([[1, 0, 0], [1, 1, 1]]), torch.tensor([0, -1]), attention, 6)
        self.assertEqual(self.store.read_count, 3)
        self.assertEqual(attention.tolist(), [[7, 1, 0], [-1, -1, -1]])
        self.assertEqual(hot[1, 1].item(), 11)
        self.assertEqual(hot[0, 1].item(), -1)

    def test_partial_rollback_and_generation_reuse(self):
        self.store.fail_last = True
        self.assertIs(self.scheduler.reserve_blocks((1, 2), 1, deadline()), Result.NO_CAPACITY)
        self.scheduler.abort_reservation(1, may_be_live=False, deadline=deadline())
        self.assertEqual(len(self.store.live), 1)
        self.store.fail_last = False
        self.reserve((1,), 2)
        self.scheduler.abort_reservation(2, may_be_live=False, deadline=deadline())
        self.reserve((1,), 3)
        self.scheduler.release_blocks(((1, 2), (0, 0)), deadline=deadline())
        self.assertEqual(self.pool.pages[1].generation, 3)
        self.scheduler.release_blocks(((1, 3), (1, 3)), deadline=deadline())
        self.scheduler.release_blocks(((1, 3),), deadline=deadline())
        self.assertEqual(set(self.pool.pages), {0})
        self.assertEqual(len(self.store.live), 1)

    def test_late_grant_cannot_replace_mapping(self):
        unblock = Event()
        allocate = self.store.batch_alloc

        def slow(*args, **kwargs):
            unblock.wait(3)
            return allocate(*args, **kwargs)

        with patch.object(self.store, "batch_alloc", slow):
            try:
                self.assertIs(self.scheduler.reserve_blocks((2,), 1, monotonic() + 0.02), Result.RETRY)
                self.scheduler.abort_reservation(1, may_be_live=False, deadline=deadline())
                self.assertNotIn(2, self.pool.pages)
            finally:
                unblock.set()
        self.reserve((2,), 2)
        self.assertEqual(self.pool.pages[2].generation, 2)
        self.assertEqual(len(self.store.live), 2)

    def test_live_abort_quarantines_and_drains(self):
        self.reserve()
        self.scheduler.abort_reservation(1, may_be_live=True, deadline=deadline())
        self.assertEqual(len(self.store.live), 3)
        with self.assertRaises(RuntimeError):
            self.scheduler.reserve_blocks((3,), 2, deadline())
        self.worker.close()
        self.worker.close()
        self.stream.synchronize.assert_called_once()
        self.assertTrue(self.store.closed)
        self.assertFalse(self.store.live)

    def test_invalid_runs_expiry_and_high_address_bit(self):
        self.reserve()
        for row, count in [(11, 2), (9, 0), (-1, 1), (4, 1)]:
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                self.pool.row_addresses("l0", np.array([row]), count, 4)
        with (
            patch("vllm_ascend.hisparse.memcache_pool.monotonic", return_value=float("inf")),
            self.assertRaises(RuntimeError),
        ):
            self.pool.row_addresses("l0", np.array([8]), 1, 4)
        with patch.object(self.store, "batch_alloc", return_value=[2**63 + 16]):
            self.reserve((3,), 2)
        self.assertEqual(self.pool.row_addresses("l1", np.array([13]), 1, 4).view(np.uint64).item(), 2**63 + 52)
        del self.pool.pages[3]

    def test_failed_submission_drains_and_stops_reuse(self):
        self.reserve()
        ptr = torch.tensor([16])
        with patch.object(self.store, "sparse_copy", return_value=7), self.assertRaisesRegex(RuntimeError, "failed"):
            self.transfer.copy(ptr, ptr, ptr, to_host=False)
        self.stream.synchronize.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.scheduler.reserve_blocks((1,), 2, deadline())

    def test_deadline_and_duplicate_reservations(self):
        self.assertIs(self.scheduler.reserve_blocks((3,), 1, monotonic() - 1), Result.RETRY)
        self.scheduler.abort_reservation(1, may_be_live=False, deadline=deadline())
        self.reserve((3,), 2)
        for ids, gen in [((3,), 3), ((4, 4), 4), ((0,), 5), ((8,), 6), ((1,), 2)]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.scheduler.reserve_blocks(ids, gen, deadline())
        self.assertEqual(set(self.pool.pages), {0, 3})

    def test_reject_unsupported_layout_and_dma(self):
        with self.assertRaises(ValueError):
            self.worker.bind(128)
        runtime = SimpleNamespace(row_width=1, kv_dtype=torch.int32, hot=SimpleNamespace(block_size=4), rows_per_unit=1)
        with self.assertRaises(ValueError):
            self.pool.layer("l0", runtime)
        for size in (0, -1, 2**31):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.transfer.copy(torch.tensor([16]), torch.tensor([32]), torch.tensor([size]), to_host=False)
        self.assertEqual(self.store.read_count, 0)
