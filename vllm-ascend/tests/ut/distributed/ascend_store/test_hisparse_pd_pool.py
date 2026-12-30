# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import ctypes
import hashlib
import json
import unittest
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

try:
    from vllm.v1.hisparse.host_pool_provider import HostPageRef
except ModuleNotFoundError as exc:
    if exc.name != "vllm.v1.hisparse.host_pool_provider":
        raise
    raise unittest.SkipTest("Requires the vLLM R2 provider API") from exc

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole, KVConnectorTransferResults
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata, LoadSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import RequestTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import SharedPoolLayout
from vllm_ascend.distributed.kv_transfer.pd_pool.connector import LayerwisePoolConnector
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_consumer import (
    HiSparseConnector,
    IndexerDestination,
    _Import,
    _Metadata,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_handoff import (
    Handoff,
    decode_handoff,
    describe,
    handoff_tail_digest,
    layout_id,
    prefix_hit,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_producer import (
    HiSparsePoolProducerConnector,
    HiSparseProducerIO,
    _main_layout,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_publication import Family, Format, plan_saves, publish
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import POOL_PD_PROTOCOL, PoolPDRequest
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker
from vllm_ascend.hisparse.memcache_pool import MemCacheBinding, MemCacheScheduler, MemCacheWorker
from vllm_ascend.hisparse.memcache_refs import page_ref
from vllm_ascend.hisparse.memcache_transfer import MemCacheTransfer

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

    def test_restore_prefix_and_save_new_full_page(self):
        config = SimpleNamespace(
            instance_id="producer",
            parallel_config=SimpleNamespace(world_size=1, distributed_executor_backend="uni"),
            model_config=SimpleNamespace(enforce_eager=True),
            speculative_config=None,
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_producer", kv_connector_extra_config={"use_layerwise": True}
            ),
        )
        pool = object.__new__(KVPoolScheduler)
        pool.use_layerwise = False
        pool.shared_pool_enabled = True
        pool.layerwise_offload = pool.enable_partial_hash_hits = False
        pool.hash_block_size = pool.cache_transfer_granularity = 128
        pool.original_block_size = [128, 128]
        pool._discard_partial_chunks = True
        pool.num_hash_lookahead_tokens = 0

        def init_scheduler(connector, *args):
            connector.worker = None
            connector.scheduler = SimpleNamespace(pool=pool)

        with patch.object(LayerwisePoolConnector, "__init__", init_scheduler):
            HiSparsePoolProducerConnector(config, KVConnectorRole.SCHEDULER, None)

        # 4096 local + 128 restored + 226 computed, including one new full page and a 98-token tail.
        tokens = list(range(4450))
        request = SimpleNamespace(block_hashes=[bytes([i]) for i in range(34)])
        for load_async in (False, True):
            with self.subTest(load_async=load_async):
                pool.load_async = load_async
                tracker = RequestTracker(
                    "r", len(tokens), allocated_block_ids_by_group=[list(range(1, 36)) for _ in range(2)]
                )
                load = LoadSpec(4096, 4224, True, 4224)
                meta = pool._build_req_meta(tracker, request, load, tokens, skip_save=False)
                self.assertFalse(pool.use_layerwise)
                self.assertTrue(meta.load_spec.can_load)
                self.assertEqual(meta.can_save, not load_async)
                self.assertEqual(meta.shared_pool_prefix_end, 4224)
                self.assertEqual(meta.save_end_token, 4352)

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

    def test_compact_tail_is_private_to_handoff(self):
        connector = object.__new__(HiSparsePoolProducerConnector)
        tails = [SimpleNamespace(prompt_digest="same", handoff_id=k) for k in ("first", "second", "first")]
        meta = SimpleNamespace(tails=tails)
        with patch.object(LayerwisePoolConnector, "build_connector_meta", return_value=meta):
            self.assertIs(connector.build_connector_meta(None), meta)
        self.assertEqual(tails[0].tail_digest, handoff_tail_digest("same", "first"))
        self.assertEqual(tails[0].tail_digest, tails[2].tail_digest)
        self.assertNotEqual(tails[0].tail_digest, tails[1].tail_digest)
        self.assertEqual(tails[0].prompt_digest, "same")
        with self.assertRaisesRegex(ValueError, "Missing"):
            handoff_tail_digest("same", "")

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
        info = describe(SimpleNamespace(prefix_layouts=lambda: layouts), self.main, "model", self.io.pool_gva)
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
            expected_layout=layout_id("model", self.main, dest.signature, self.io.pool_gva),
            main=self.main,
            index_block=128,
            hash_block=128,
        )
        with patch("vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_handoff.prompt_digest", return_value="tail"):
            source = decode_handoff(request, **kwargs)
            request.kv_transfer_params["pool_pd_handoff_id"] = "another"
            other = decode_handoff(request, **kwargs)
            self.assertEqual(source.main[0], other.main[0])
            self.assertEqual(source.indexer[0], other.indexer[0])
            self.assertNotEqual(source.main[1], other.main[1])
            self.assertNotEqual(source.indexer[1], other.indexer[1])
            request.kv_transfer_params["pool_pd_handoff_id"] = "handoff"
            self.assertEqual(decode_handoff(request, **kwargs), source)
            request.kv_transfer_params["hisparse_pd"]["version"] = 1
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                decode_handoff(request, **kwargs)
            request.kv_transfer_params["hisparse_pd"]["version"] = info["version"]
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                decode_handoff(
                    request,
                    **dict(kwargs, expected_layout=layout_id("model", self.main, dest.signature, self.io.pool_gva + 1)),
                )
            request.kv_transfer_params["pool_pd_schema"] = "wrong"
            with self.assertRaisesRegex(ValueError, "schema"):
                decode_handoff(request, **kwargs)
        digest = handoff_tail_digest("tail", "handoff")
        self.assertEqual(source.main, (self.layout.key(0, "616263"), self.layout.key(0, f"partial_7_{digest}")))
        producer = object.__new__(PoolPDWorker)
        producer.transfer = SimpleNamespace(request_state_layouts=lambda: (), prefix_layouts=lambda _: layouts)
        req = PoolPDRequest("first", 135, "tail", [[1, 2], [1, 2]], [b"abc"], store_tp=1, tail_digest=digest)
        # Both real writes and pre-handoff pinning must agree with the D reader.
        writes = producer._plans(req, tail_only=True, writing=True)
        self.assertEqual(tuple(p.key for p in writes), (source.main[-1], source.indexer[-1]))
        keys = producer._plans(req, tail_only=False, writing=True, keys_only=True)
        self.assertEqual(keys, source.keys)
        req.tail_digest = None
        legacy = producer._plans(req, tail_only=True, writing=True)
        self.assertEqual(legacy[0].key, self.layout.key(0, "partial_7_tail"))
        plans = indexer.objects(0, 1, "616263") + indexer.partial_objects(128, 2, digest, 7)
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

    def test_cold_replica_reuses_only_a_complete_public_prefix(self):
        connector = object.__new__(HiSparseConnector)
        connector.enable_lookup = True
        connector.formats = {}
        connector.matches = {}
        connector.public_format = None
        connector.hash_block = 64
        connector.main = self.main
        connector.model = "model"
        connector.index_group = SimpleNamespace(block_size=128)
        groups = {"main": [0, self.layout.family, 128], "indexer": [1, "shared_v1_hnd_kv_index", 64]}
        request = SimpleNamespace(
            request_id="next",
            block_hashes=[bytes([v]) for v in range(6)],
            kv_transfer_params=None,
            skip_reading_external_kv=False,
            get_max_cache_hit_length=lambda: 384,
        )

        # Fail the fourth 64-token Indexer key with every Main chunk readable.
        def lookup(keys):
            if keys is None:
                return json.dumps(groups)
            return [not key.endswith("@03") or "@group:0" in key for key in keys]

        connector._lookup = lookup
        self.assertEqual(connector.get_num_new_matched_tokens(request, 0), (128, True))
        source, _ = connector.matches["next"]
        self.assertEqual(source.main, (self.layout.key(0, "01"),))
        self.assertEqual(len(source.indexer), 2)
        self.assertEqual(source.import_end, 128)
        self.assertFalse(source.handoff_id)
        self.assertEqual(connector.get_kv_load_failure_policy(request, 128), "recompute")
        self.assertEqual(connector.get_num_new_matched_tokens(request, 128), (0, False))
        self.assertNotIn("next", connector.matches)
        connector._lookup = lambda keys: [True] * len(keys)
        self.assertEqual(connector.get_num_new_matched_tokens(request, 128), (256, True))
        request.skip_reading_external_kv = True
        self.assertEqual(connector.get_num_new_matched_tokens(request, 0), (0, False))
        request.kv_transfer_params = {"do_remote_prefill": True}
        self.assertEqual(connector.get_kv_load_failure_policy(request, 128), "fail")

    def test_decode_fills_prompt_tail_and_new_p_reads_it(self):
        request = SimpleNamespace(request_id="r", num_prompt_tokens=71, num_tokens=129, block_hashes=[b"abc"])
        fmt = Format(Family(0, self.layout.family, 128), Family(1, "index", 128))
        state = SimpleNamespace(get_block_ids=lambda rid: ([], [1]))
        coordinator = SimpleNamespace(
            device_managers=[
                SimpleNamespace(get_device_page=lambda rid, page: SimpleNamespace(block_id=1, is_null=False))
            ]
        )

        def schedule(end):
            return plan_saves(request, fmt, 71, end, coordinator, state, 1, 128, "model", 128)

        self.assertFalse(schedule(127))
        plans = schedule(128)
        self.assertEqual(
            [p.key for p in plans],
            [self.layout.key(0, "616263"), fmt.indexer.key("model", request.block_hashes, 128, 128)],
        )
        views = {n: (0, t.contiguous().view(3, 128, 656)) for n, (t,) in self.caches.items()}
        parts = [torch.arange(6 * 64 * w, dtype=torch.float32).view(6, 64, 1, w) for w in (8, 1)]
        indexer = IndexerDestination(
            SimpleNamespace(block_size=128, kv_cache_specs={"idx": self.spec}), {"idx": parts}, {}
        )
        store = self.store
        # Use the native Store's call signatures around the CPU memory backend.
        sdk = Mock(wraps=store)
        sdk.batch_get_key_info.side_effect = lambda keys: [
            store.batch_get_key_info([k])[0] if k in store.readable else None for k in keys
        ]
        sdk.batch_alloc.side_effect = lambda keys, sizes, media, leaseTtlMs: store.batch_alloc(keys, sizes, leaseTtlMs)
        self.io.pool_gva = 1
        worker = SimpleNamespace(binding=SimpleNamespace(layout=self.main, pool_gva=1, check_live=Mock()), store=sdk)
        store.fail_copy = True
        with self.assertRaisesRegex(RuntimeError, "DMA failed"):
            publish(worker, plans, views, indexer)
        self.assertFalse(store.readable)
        store.fail_copy = False
        publish(worker, plans, views, indexer)
        publish(worker, plans, views, indexer)
        self.assertEqual(sdk.batch_write_finish.call_count, 1)
        load = self.io.begin(self.layout.objects(0, 2, "616263"), writing=False)
        self.io.copy(load)
        self.io.finish(load)
        for (rows,) in self.caches.values():
            torch.testing.assert_close(rows[4:6], rows[2:4], atol=0, rtol=0)
        # A second D with no request state rediscovers the same keys.
        # Validate the Indexer import separately from the Main page view.
        source = prefix_hit(fmt, "model", request.block_hashes, 128, 128, 0, store.batch_is_readable)
        self.assertEqual(source.keys, tuple(p.key for p in plans))
        receive = _Import("next", source, (4,), (), (2,), frozenset({2}))
        sdk.batch_get_into_layers = Mock(side_effect=lambda keys, ptrs, sizes, flag: store.get(keys, ptrs, sizes))
        indexer.load(sdk, receive)
        sdk.batch_get_into_layers.assert_called_once()
        self.assertEqual(sdk.batch_get_into_layers.call_args.args[0], [plans[1].key])
        for part in parts:
            torch.testing.assert_close(part[4:6], part[2:4])

    def test_partial_publication_never_counts_as_a_cross_request_hit(self):
        fmt = Format(Family(0, self.layout.family, 128), Family(1, "index", 64))
        hashes = [b"one", b"two"]
        keys = [fmt.main.key("model", hashes, 64, 128)]
        keys.extend(fmt.indexer.key("model", hashes, 64, end) for end in (64, 128))
        for missing in keys:
            visible = set(keys) - {missing}
            self.assertIsNone(
                prefix_hit(fmt, "model", hashes, 64, 128, 0, lambda lookup, hits=visible: [k in hits for k in lookup])
            )

    def test_tp_follower_never_unpins_or_publishes(self):
        connector = object.__new__(HiSparseConnector)
        connector.leader = False
        connector.connector_worker = Mock()
        connector.handoff_releases = Mock()
        connector._release_handoff(Handoff("wire", 129, ("main",), ("index",), 128))
        connector.handoff_releases.release.assert_not_called()
        connector._connector_metadata = _Metadata(None, (), (), {}, False, {}, (), (), (Mock(),))
        with patch("vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_consumer.publish") as writer:
            connector.finish_forward()
        writer.assert_not_called()
        connector.connector_worker.finish_forward.assert_called_once()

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

    def test_cancel_before_dispatch_releases_only_mandatory_handoff(self):
        for handoff_id in ("wire", ""):
            connector = object.__new__(HiSparseConnector)
            source = Handoff(handoff_id, 129, ("main",), ("index",), 128)
            req = SimpleNamespace(request_id="r")
            connector.connector_scheduler = SimpleNamespace(requests={"r": req})
            connector.formats = {"r": None}
            connector.matches = {}
            connector.cursors = {"r": 128}
            connector.pending = {"r": _Import("r", source, (1,), (), (1,), frozenset())}
            connector.releases = []
            for _ in range(2):
                connector.request_finished_all_groups(req, ())
            self.assertFalse(connector.pending or connector.formats or connector.cursors)
            self.assertEqual(connector.releases, [source] if handoff_id else [])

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

    def test_producer_to_borrowed_page_and_native_row_address(self):
        session = self.io.begin(self.plans, writing=True)
        for name in self.main.layers:
            self.send(session, name)
        self.io.finish(session)
        key = session.plans[0].key
        handoff = Handoff("wire", 129, (key,), (), 128)
        self.assertEqual(self.store.soft_pin_add([key], 5000), [0])
        # A real host address backs the mock Store. Device VA is deliberately
        # distinct. Check the address equation without dereferencing the DVA.
        (info,) = self.store.batch_get_key_info([key])
        info.type_list = lambda: [1]
        self.store.batch_get_key_info = Mock(return_value=[info])
        self.store.close = Mock()
        origin = self.io.pool_gva
        binding = MemCacheBinding(
            MemCacheTransfer(self.store, torch.device("cpu")),
            8,
            128,
            dict.fromkeys(self.main.layers, 656),
            dram_pool_gva=origin,
            mapper=lambda gva, size: 0x100000 + gva - origin,
        )
        worker = MemCacheWorker("local", binding, 1, Mock())
        self.addCleanup(worker.close)
        # The pre-existing null block is intentionally beyond the imported page.
        off = self.main.object_bytes * 3
        binding.install(binding.place({0: ("null", 0, origin + off, binding.base + off)}))
        binding.deadline = monotonic() + 30
        provider = MemCacheScheduler(worker)
        candidates: dict[int, HostPageRef] = {5: page_ref(key)}
        with patch.object(self.store, "batch_alloc", side_effect=AssertionError("unexpected private copy")):
            self.assertEqual(
                provider.reserve_blocks_with_views((5,), 1, binding.deadline, candidates=candidates), candidates
            )
        HandoffReleases(self.store).release(handoff, handoff.keys)
        self.assertFalse(self.store.soft_pins)
        self.assertIn(key, self.store.leases)
        with self.assertRaisesRegex(RuntimeError, "borrowed"):
            binding.validate_write(np.array([5]))
        (page,) = binding.page_ids([5])
        for index, (name, (rows,)) in enumerate(self.caches.items()):
            for row in (0, 63, 64, 127):
                gva = int(binding.resolve_rows(name, np.array([5 * 128 + row]), 1)[0])
                dva = binding.layers[name].device_ptr + (page * 128 + row) * 656
                self.assertEqual(dva, binding.mapper(gva, 656))
                self.assertEqual(gva, session.gvas[0] + index * 128 * 656 + row * 656)
                self.assertEqual(ctypes.string_at(gva, 656), rows[2 + row // 64, row % 64].numpy().tobytes())
        provider.release_blocks(((5, 1),), deadline=binding.deadline)
        self.assertNotIn(key, self.store.leases)
        self.assertIn(key, self.store.readable)

    def test_indexer_registration_unwinds_and_deduplicates(self):
        group = SimpleNamespace(block_size=128, kv_cache_specs={"idx": self.spec})
        k = torch.empty((4, 128, 8))
        scale = torch.empty((4, 128, 1))
        target = IndexerDestination(group, {"idx": [k, k.view_as(k), scale]}, {})
        store = Mock()
        store.register_buffer.side_effect = [0, -1]
        store.unregister_buffer.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "registration"):
            target.register(store)
        self.assertEqual(store.register_buffer.call_count, 2)
        store.unregister_buffer.assert_called_once_with(k.data_ptr(), k.nbytes)
        self.assertFalse(target.regions)

    def test_local_host_prefix_is_not_overwritten(self):
        connector = object.__new__(HiSparseConnector)
        source = Handoff("id", 257, ("main", "next"), ("index",), 128)
        connector.matches = {"r": (source, 0)}
        connector.connector_scheduler = Mock(requests={})
        coordinator = connector.connector_scheduler.coordinator
        coordinator.host_manager.block_size = 128
        coordinator.get_host_copy_ranges.return_value = ()
        connector.host_gid, connector.index_gid = 0, 1
        connector.pending = {}
        blocks = Mock()
        blocks.get_block_ids.return_value = ([2, 3], [4, 5])
        blocks.get_num_hashed_blocks_per_group.return_value = (1, 0)
        blocks.get_unhashed_block_ids_all_groups.return_value = ([3], [4, 5])
        connector.update_state_after_alloc(SimpleNamespace(request_id="r", kv_transfer_params={}), blocks, 256)
        coordinator.get_host_copy_ranges.assert_called_once_with("r", 128, 256)
        self.assertEqual(connector.pending["r"].index_destinations, {4, 5})
