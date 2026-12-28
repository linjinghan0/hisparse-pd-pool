# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import unittest
from types import SimpleNamespace

import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import SharedPoolLayout
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_producer import HiSparseProducerIO, _main_layout

from .test_shared_io import MemoryBackend


class TestHiSparseProducer(unittest.TestCase):
    def setUp(self):
        self.store = MemoryBackend()
        self.spec = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=656, dtype=torch.uint8)
        specs = {f"layers.{i}.attn": self.spec for i in range(2)}
        self.group = SimpleNamespace(kv_cache_specs=specs, block_size=128)
        self.main = _main_layout([self.group])
        self.layout = SharedPoolLayout(
            KeyMetadata("model", 0, 0, 0),
            specs,
            local_tp=1,
            store_tp=1,
            rank=0,
            chunk_size=128,
            hash_block_size=128,
            cache_prefix="hisparse-pd-v1/model",
        )
        self.caches = {}
        for i, name in enumerate(specs):
            # Two kernel pages per block, separated by unused allocator bytes.
            backing = torch.full((6, 64 * 656 + 16), 255, dtype=torch.uint8)
            rows = backing[:, : 64 * 656].view(6, 64, 1, 656)
            rows[2:4].copy_(torch.arange(128, dtype=torch.uint8).view(2, 64, 1, 1) + i)
            self.caches[name] = (rows,)
        self.layout.register(self.caches, 3)
        self.plans = self.layout.objects(0, 1, "prefix")
        (base,) = self.store.batch_alloc([self.plans[0].key], [self.main.object_bytes], 100)
        self.io = HiSparseProducerIO(MemcacheStoreLayoutIO(self.store), self.main, base - 13)

    def send(self, session, name):
        self.io.copy_save_layer(
            (session,), {name}, lambda gvas, addresses, sizes: self.store.batch_copy(gvas, addresses, sizes, 0)
        )

    def test_layerwise_publish_then_read_with_same_padding(self):
        session = self.io.begin(self.plans, writing=True)
        key = session.plans[0].key
        for name in reversed(self.main.layers):
            self.send(session, name)
            self.assertNotIn(key, self.store.readable)
        self.io.finish(session)
        self.assertIn(key, self.store.readable)
        self.assertEqual(len(self.store.objects[key]), 3 * 128 * 656)
        self.assertEqual((session.gvas[0] - self.io.pool_gva) % (128 * 656), 0)
        hit = self.io.begin(self.plans, writing=True)
        self.assertFalse(hit.plans)
        self.io.finish(hit)
        load = self.io.begin(self.layout.objects(0, 2, "prefix"), writing=False)
        self.io.copy(load)
        self.io.finish(load)
        for (rows,) in self.caches.values():
            torch.testing.assert_close(rows[4:6], rows[2:4], atol=0, rtol=0)

    def test_incomplete_or_failed_copy_never_publishes(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                session = self.io.begin(self.plans, writing=True)
                self.send(session, self.main.layers[0])
                if fail:
                    self.store.fail_copy = True
                    with self.assertRaisesRegex(RuntimeError, "copy failed"):
                        self.send(session, self.main.layers[1])
                with self.assertRaisesRegex(RuntimeError, "partially"):
                    self.io.finish(session)
                self.assertFalse(self.store.readable)
