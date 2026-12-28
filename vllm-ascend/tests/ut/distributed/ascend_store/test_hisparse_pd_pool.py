# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import SharedPoolLayout
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_consumer import (
    HiSparseConnector,
    IndexerDestination,
    _Import,
    _Metadata,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_handoff import Handoff, decode_handoff, describe, layout_id
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_producer import (
    HiSparsePoolProducerConnector,
    HiSparseProducerIO,
    _main_layout,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import POOL_PD_PROTOCOL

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

    def test_wire_keys_and_batched_indexer_components(self):
        name = "layers.0.indexer"
        indexer = SharedPoolLayout(
            KeyMetadata("model", 0, 0, 0, 1),
            {name: self.spec},
            local_tp=1,
            store_tp=1,
            rank=0,
            chunk_size=128,
            hash_block_size=128,
            cache_prefix="hisparse-pd-v1/model",
        )
        parts = [torch.arange(6 * 64 * w, dtype=torch.float32).reshape(6, 64, 1, w) for w in (8, 1)]
        indexer.register({name: parts}, 3)
        target = [torch.full_like(t, -1) for t in parts]
        dest = IndexerDestination(SimpleNamespace(block_size=128, kv_cache_specs={name: self.spec}), {name: target}, {})
        layouts = [(0, self.layout, False), (1, indexer, False)]
        info = describe(SimpleNamespace(prefix_layouts=lambda: layouts), self.main, "model")
        info.update(prompt="tail", model="model", hash_block=128)
        families = [(False, g, layout.family) for g, layout, _ in layouts]
        params = dict(
            hisparse_pd=info,
            pool_pd_protocol=POOL_PD_PROTOCOL,
            pool_pd_store_tp=1,
            pool_pd_schema=hashlib.sha256(repr(families).encode()).hexdigest(),
            pool_pd_handoff_id="handoff",
            remote_num_prompt_tokens=135,
        )
        request = SimpleNamespace(
            prompt_token_ids=list(range(135)), kv_transfer_params=json.loads(json.dumps(params)), block_hashes=[b"abc"]
        )
        kwargs = dict(
            model="model",
            expected_layout=layout_id("model", self.main, dest.signature),
            main=self.main,
            index_block=128,
            hash_block=128,
        )
        with patch("vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_handoff.prompt_digest", return_value="tail"):
            source = decode_handoff(request, **kwargs)
            request.kv_transfer_params["pool_pd_schema"] = "wrong"
            with self.assertRaisesRegex(ValueError, "schema"):
                decode_handoff(request, **kwargs)
        self.assertEqual(source.main, (self.layout.key(0, "616263"), self.layout.key(0, "partial_7_tail")))
        plans = indexer.objects(0, 1, "616263") + indexer.partial_objects(128, 2, "tail", 7)
        session = self.io.begin(plans, writing=True)
        self.send(session, name)
        self.io.finish(session)
        self.store.batch_get_into_layers = Mock(
            side_effect=lambda keys, ptrs, sizes, direction: self.store.get(keys, ptrs, sizes)
        )
        job = _Import("req", source, (), (), (2, 1), frozenset({1, 2}))
        dest.load(self.store, job)
        self.store.batch_get_into_layers.assert_called_once()
        for src, dst in zip(parts, target, strict=True):
            torch.testing.assert_close(dst[4:6], src[2:4])
            torch.testing.assert_close(dst[2, :7], src[4, :7])
            self.assertTrue(torch.all(dst[2, 7:] == -1))

    def test_noncompact_tail_and_private_replay(self):
        # A 71-token tail crosses the kernel-page boundary. D imports only 70
        # rows because the last prompt token is recomputed locally.
        plan = self.layout.partial_objects(0, 1, "digest", 71)
        src_key = plan[0].key
        page = self.main.page_bytes
        src, dst = self.store.batch_alloc([src_key, "dst"], [3 * page] * 2, 100)
        self.io.pool_gva = src - 1
        session = self.io.begin(plan, writing=True)
        for name in self.main.layers:
            self.send(session, name)
        self.io.finish(session)
        source = self.store.objects[src_key].raw
        for layer in (0, 1):
            start = page - 1 + layer * page
            self.assertEqual(source[start + 70 * 656], 70 + layer)
            self.assertEqual(source[start + 71 * 656], 0)
        private = SimpleNamespace(borrowed=False, gva=dst, padding=13)
        binding = SimpleNamespace(
            layout=self.main, pool_gva=src - 1, transfer=SimpleNamespace(device="cpu"), _block=lambda i: private
        )
        reads = Mock()
        reads.addresses.return_value = [src]
        worker = SimpleNamespace(binding=binding, store=self.store, reads=reads)
        job = _Import("req", Handoff("handoff", 71, (src_key,), (), 128), (3,), ((0, 70),), (), frozenset())
        HiSparseConnector._import_writable(worker, job)
        target = self.store.objects["dst"].raw
        for i in (0, 1):
            start = 13 + i * page
            self.assertEqual(target[start + 69 * 656], 69 + i)
            self.assertEqual(target[start + 70 * 656], 0)
        reads.release.assert_called_once_with([src_key])
        self.assertEqual(source, self.store.objects[src_key].raw)

    def test_publication_before_pin_and_partial_failure_rollback(self):
        connector = object.__new__(HiSparsePoolProducerConnector)
        request = SimpleNamespace(handoff_ttl_s=60)
        store = self.store
        # The baseline wrapper and the Store must not both add references.
        wrapper = Mock(store=store)
        io = SimpleNamespace(backend=wrapper, batch_is_exist=lambda keys: store.batch_is_readable(keys))
        worker = Mock(transfer=SimpleNamespace(io=io), handoff_requests=[request])
        connector.worker = worker
        worker._plans.return_value = ("main", "index")
        worker.finish.side_effect = lambda: store.readable.update(("main", "index"))
        connector.wait_for_save()
        wrapper.soft_pin_add.assert_not_called()
        self.assertEqual(store.soft_pins, {"main": 1, "index": 1})
        worker.handoff_requests.append(request)
        with patch.object(store, "soft_pin_add", return_value=[0, -1]), patch.object(store, "soft_pin_dec") as dec:
            dec.return_value = [0]
            with self.assertRaisesRegex(RuntimeError, "soft pin failed"):
                connector.wait_for_save()
            dec.assert_called_once_with(["main"])

    def test_failed_indexer_reported_once_and_handoff_released_once(self):
        connector = object.__new__(HiSparseConnector)
        source = Handoff("id", 129, ("main",), ("index",), 128)
        self.store.readable.update(source.keys)
        self.store.soft_pin_add(source.keys, 5000)
        connector.handoff_releases = HandoffReleases(self.store)
        connector._vllm_config = Mock()
        connector.results = KVConnectorTransferResults()
        connector.indexer = Mock()
        connector.indexer.load.side_effect = RuntimeError("index failure")
        connector.connector_worker = Mock()
        job = _Import("req", source, (2,), (), (1,), frozenset({1}))
        connector._connector_metadata = _Metadata(None, (), (), {}, False, {}, (job,), ())
        with (
            patch("vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_consumer.get_memcache_worker"),
            patch.object(torch, "npu", Mock(), create=True),
        ):
            connector.start_load_kv(None)
        self.assertEqual(self.store.soft_pins, {})
        self.store.soft_pin_add(source.keys, 5000)
        connector.handoff_releases.release(source, source.keys)
        self.assertEqual(self.store.soft_pins, {"main": 1, "index": 1})
        results = connector.get_transfer_results(set())
        self.assertEqual(results.finished_recving, {"req"})
        self.assertEqual(results.failed_recving, {"req"})
        self.assertEqual(connector.get_transfer_results(set()).finished_recving, set())
