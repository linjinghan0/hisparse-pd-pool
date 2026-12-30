# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Three-token MTP with R2 hashes and a combined, addressable HiSparse Host page."""

import ctypes
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.utils.hashing import sha256_cbor
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata, ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer
from vllm_ascend.distributed.kv_transfer.pd_pool import hisparse_consumer as consumer
from vllm_ascend.distributed.kv_transfer.pd_pool.connector import LayerwisePoolConnector
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_handoff import (
    HISPARSE_MTP_PROTOCOL,
    decode_handoff,
    describe,
    layout_id,
    mtp_tokens,
    pool_prefix,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_producer import (
    HiSparsePoolProducerConnector,
    HiSparseProducerIO,
    _main_layout,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_publication import Family, Format
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import (
    POOL_PD_PROTOCOL,
    PoolPDMetadata,
    PoolPDRequest,
    prompt_digest,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_pd_pool import request
from .test_shared_io import MemoryBackend


class Arena(MemoryBackend):
    """The CPU addresses are within one stable, deliberately unaligned pool window."""

    def __init__(self):
        super().__init__()
        self.buffer = ctypes.create_string_buffer(2 << 20)
        self.base = ctypes.addressof(self.buffer)
        self.cursor = 13

    def batch_alloc(self, keys, sizes, ttl):
        for key, size in zip(keys, sizes, strict=True):
            self.objects[key] = (ctypes.c_char * size).from_buffer(self.buffer, self.cursor)
            self.cursor += size
        self.leases.update(keys)
        return [ctypes.addressof(self.objects[k]) for k in keys]


def hashed(tokens):
    req = request(tokens, num_tokens=len(tokens), _all_token_ids=tokens, block_hashes=[])
    with patch.object(kv_cache_utils, "NONE_HASH", b"empty", create=True):
        req.block_hashes = kv_cache_utils.get_request_block_hasher(128, sha256_cbor, 1)(req)
    return req


def setup_pair(layerwise=False):
    main = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=656, dtype=torch.uint8)
    index = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.int8)
    groups = [
        NS(
            block_size=128,
            manager_cls=FullAttentionManager,
            kv_cache_specs={f"layers.{i}.{suffix}": spec for i in (0, 78)},
        )
        for suffix, spec in (("attn", main), ("indexer.k_cache", index))
    ]
    modules = {name: NS(is_draft_layer=name == "layers.78.attn") for g in groups for name in g.kv_cache_specs}
    prefix = pool_prefix("model", 3)
    store = Arena()
    cfg = NS(
        model_config=NS(enforce_eager=True),
        speculative_config=NS(method="mtp"),
        compilation_config=NS(static_forward_context=modules),
        num_hash_lookahead_tokens=1,
        kv_transfer_config=NS(
            kv_connector="HiSparsePoolProducerConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"use_layerwise": layerwise, "store_tp_size": 16, "cache_prefix": prefix},
        ),
    )
    pool = NS(
        vllm_config=cfg,
        m_store=store,
        kv_cache_config=NS(num_blocks=4, kv_cache_groups=groups),
        model_name="glm",
        tp_rank=0,
        tp_size=16,
        hash_block_size=128,
        _as_cache_tuple=tuple,
        can_put=True,
    )
    caches = {}
    for name in groups[0].kv_cache_specs:
        caches[name] = (torch.zeros((4, 128, 1, 656), dtype=torch.uint8),)
    for name in groups[1].kv_cache_specs:
        caches[name] = (
            torch.zeros((4, 128, 1, 128), dtype=torch.int8),
            torch.zeros((4, 128, 1, 1), dtype=torch.float16),
        )
    common = pool.shared_pool = SharedPoolTransfer(pool)
    common.register(caches)
    assert not common.draft_layouts
    assert all(tuple(common.layouts[i].specs) == tuple(g.kv_cache_specs) for i, g in enumerate(groups))
    layout = _main_layout(groups)
    deferred = {n for n in caches if n.startswith("layers.78.")} if layerwise else set()
    common.io = HiSparseProducerIO(common.io, layout, store.base, draft_owners=deferred)
    target = {n: tuple(torch.full_like(t, -1) for t in caches[n]) for n in groups[1].kv_cache_specs}
    dest = consumer.IndexerDestination(groups[1], target, {})
    return store, pool, layout, caches, target, dest


@pytest.mark.parametrize("n", [1, 2, 64, 127, 128, 129, 130, 191, 255, 256, 257, 258, 383, 384])
@pytest.mark.parametrize("layerwise", [False, True])
def test_mtp_handoff_boundary(n, monkeypatch, layerwise):
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    store, pool, layout, caches, target, dest = setup_pair(layerwise)
    common = pool.shared_pool
    req = hashed(list(range(n)))
    prefix = pool_prefix("model", 3)
    info = describe(common, layout, prefix, store.base)
    info.update(prompt=prompt_digest(req), model="glm", hash_block=128)
    req.kv_transfer_params = dict(
        hisparse_pd=info,
        pool_pd_protocol=HISPARSE_MTP_PROTOCOL,
        pool_pd_store_tp=1,
        pool_pd_mtp_tokens=3,
        pool_pd_schema=common.describe_groups()["handoff_schema"],
        pool_pd_handoff_id="wire",
        remote_num_prompt_tokens=n,
    )
    kwargs = dict(
        model="glm",
        expected_layout=layout_id(prefix, layout, dest.signature, store.base),
        main=layout,
        index_block=128,
        hash_block=128,
        mtp=3,
    )
    source = decode_handoff(req, **kwargs)
    assert source.stored_end == source.import_end == n - 1
    assert len(source.main) == len(source.indexer) == (n - 1 + 127) // 128
    for key, bad in [
        ("pool_pd_protocol", POOL_PD_PROTOCOL),
        ("pool_pd_mtp_tokens", 0),
        ("pool_pd_mtp_tokens", True),
        ("pool_pd_mtp_tokens", 1),
        ("pool_pd_mtp_tokens", 2),
    ]:
        with patch.dict(req.kv_transfer_params, {key: bad}), pytest.raises(ValueError):
            decode_handoff(req, **kwargs)
    with pytest.raises(ValueError):
        decode_handoff(req, **dict(kwargs, mtp=0))
    blocks = [[1, 2, 3], [1, 2, 3]]
    tail = PoolPDRequest(
        "r",
        n,
        info["prompt"],
        blocks,
        req.block_hashes,
        cache_tokens=n,
        handoff_id="wire",
        handoff_ttl_s=60,
        store_tp=16,
    )
    metadata = PoolPDMetadata(AscendConnectorMetadata(set()), tails=[tail])
    if req.block_hashes:
        metadata.pool.add_request(
            ReqMeta(
                "r",
                block_ids_by_group=blocks,
                block_hashes=req.block_hashes,
                can_save=True,
                save_end_token=128 * len(req.block_hashes),
            )
        )
    producer = object.__new__(HiSparsePoolProducerConnector)
    producer.worker = PoolPDWorker(pool)
    producer.tp, producer.mtp = 16, 3
    with patch.object(LayerwisePoolConnector, "build_connector_meta", return_value=metadata):
        producer.build_connector_meta(None)
    assert tail.cache_tokens == n - 1
    producer.worker.prepare(metadata)
    # Draft data is only written after target forward.
    assert not store.readable
    for i, (name, parts) in enumerate(caches.items()):
        if name in common.io.draft_owners:
            continue
        for j, part in enumerate(parts):
            part.fill_(10 * i + j + 1)
    if layerwise:
        sessions = [s for _, s in common.saves] + producer.worker.tails
        # Even an early callback naming the draft may only copy target data.
        common.io.copy_save_layer(sessions, frozenset(caches), lambda a, b, c: store.batch_copy(a, b, c, 0))
        assert not store.readable
        for i, (name, parts) in enumerate(caches.items()):
            if name in common.io.draft_owners:
                for j, part in enumerate(parts):
                    part.fill_(10 * i + j + 1)
    producer.wait_for_save()
    assert set(source.keys) == store.readable
    assert store.soft_pins == dict.fromkeys(source.keys, 1)
    store.batch_get_into_layers = lambda keys, addrs, sizes, direction: store.get(keys, addrs, sizes)
    dest.load(store, consumer._Import("r", source, (), (), (1, 2, 3), frozenset((1, 2, 3))))
    for name, parts in target.items():
        for src, dst in zip(caches[name], parts, strict=True):
            src, dst = (x[1:].flatten(0, 1) for x in (src, dst))
            torch.testing.assert_close(src[: n - 1], dst[: n - 1], atol=0, rtol=0)
            assert (dst[n - 1 :] == -1).all()
    for page, key in enumerate(source.main):
        base = ctypes.addressof(store.objects[key])
        start = layout.payload_gva(base, store.base)
        count = min(n - 1 - 128 * page, 128)
        for layer, name in enumerate(layout.layers):
            valid = count * 656
            data = ctypes.string_at(start + layer * layout.page_bytes, layout.page_bytes)
            assert data[:valid] == caches[name][0][page + 1, :count].numpy().tobytes()
            assert data[valid:] == bytes(layout.page_bytes - valid)
    if layerwise and req.block_hashes:
        # A draft load has no dependency on the target's layer callbacks.
        for parts in caches.values():
            for part in parts:
                part.zero_()
        plans = tuple(plan for g in common.layouts.values() for plan in g.objects(0, 1, req.block_hashes[0].hex()))
        session = common.io.begin(plans, writing=False)
        for i, (name, parts) in enumerate(caches.items()):
            for j, part in enumerate(parts):
                expected = 10 * i + j + 1 if name in common.io.draft_owners else 0
                assert (part[1] == expected).all()
        common.io.copy(session, frozenset(caches))
        common.io.finish(session)
        assert not store.leases


def test_rejected_proposals_do_not_publish_and_replay_row_can_seal():
    obj = object.__new__(consumer.HiSparseConnector)
    obj.mtp = 3
    obj.model, obj.hash_block, obj.index_gid, obj.index_group = "glm", 128, 1, NS(block_size=128)
    obj.publish_decode, obj.cursors = True, {}
    obj.formats = {"r": Format(Family(0, "main", 128), Family(1, "indexer", 128))}
    req = hashed(list(range(128)))
    req.num_prompt_tokens = 128
    manager = NS(get_device_page=lambda rid, i: NS(is_null=False, block_id=2))
    obj.connector_scheduler = NS(requests={"r": req}, coordinator=NS(device_managers=[manager]))
    out = NS(
        num_scheduled_tokens={"r": 4},
        scheduled_new_reqs=[NS(req_id="r", num_computed_tokens=127)],
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        kv_connector_block_state=NS(get_block_ids=lambda rid: ([], [3])),
    )
    assert not obj._plan_publications(out)
    # A rejected candidate must not become the lookahead of the accepted page.
    wrong = hashed(list(range(128)) + [42]).block_hashes
    req.block_hashes = wrong
    assert not obj._plan_publications(out)
    req.num_tokens = 129
    req.block_hashes = hashed(list(range(128)) + [43]).block_hashes
    assert req.block_hashes != wrong
    plans = obj._plan_publications(out)
    assert len(plans) == 2
    assert plans[0].key == obj.formats["r"].main.key("glm", req.block_hashes, 128, 128)
    assert not obj._plan_publications(out)


def test_mtp_publication_follows_draft_completion():
    obj = object.__new__(consumer.HiSparseConnector)
    obj.mtp, obj.connector_worker = 3, Mock()
    order = []
    obj.connector_worker.finish_forward.side_effect = lambda: order.append("target")
    obj.connector_worker.finish_draft_host_mirror.side_effect = lambda: order.append("draft")
    obj._publish_completed_pages = lambda: order.append("publish")
    obj.finish_forward()
    assert order == ["target"]
    obj.wait_for_save()
    assert order == ["target", "draft", "publish"]


def test_three_proposals_require_one_token_lookahead():
    cfg = NS(
        speculative_config=NS(method="mtp", num_speculative_tokens=3),
        num_prefill_lookahead_tokens=1,
        num_hash_lookahead_tokens=1,
    )
    assert mtp_tokens(cfg) == 3
    assert pool_prefix("model", 3) not in {pool_prefix("model", 1), pool_prefix("model", 0)}
    assert pool_prefix("model", 1) != pool_prefix("model", 0)
    for obj, key, value in [
        (cfg, "num_hash_lookahead_tokens", 0),
        (cfg, "num_hash_lookahead_tokens", 3),
        (cfg, "num_prefill_lookahead_tokens", 3),
        (cfg, "num_prefill_lookahead_tokens", 2),
        (cfg.speculative_config, "num_speculative_tokens", 2),
        (cfg.speculative_config, "method", "eagle"),
    ]:
        with patch.object(obj, key, value), pytest.raises(ValueError):
            mtp_tokens(cfg)


def test_deferred_draft_failure_does_not_publish(monkeypatch):
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    store, pool, _, caches, _, _ = setup_pair(True)
    common = pool.shared_pool
    plans = common.layouts[0].objects(0, 1, "full")
    session = common.io.begin(plans, writing=True)
    common.io.copy_save_layer([session], frozenset(caches), lambda a, b, c: store.batch_copy(a, b, c, 0))
    store.fail_copy = True
    with pytest.raises(RuntimeError, match="copy failed"):
        common.io.finish(session)
    assert not store.readable and session.closed


def test_producer_protocol_and_consumer_admission():
    from vllm_ascend.distributed.kv_transfer.pd_pool.scheduler import PoolPDScheduler

    store, pool, layout, _, _, dest = setup_pair(True)
    common = pool.shared_pool
    prefix = pool_prefix("model", 3)
    cfg = pool.vllm_config
    cfg.model_config.model = "/mnt/glm"
    cfg.num_prefill_lookahead_tokens = 1
    cfg.speculative_config.num_speculative_tokens = 3
    cfg.parallel_config = NS(distributed_executor_backend="uni", world_size=1)
    cfg.instance_id = "producer-test"
    cfg.kv_transfer_config.kv_connector_extra_config["store_tp_size"] = 1
    cfg.kv_transfer_config.kv_connector_extra_config["cache_prefix"] = "model"
    scheduler = PoolPDScheduler(
        Mock(),
        mtp_tokens=3,
        handoff_schema=common.describe_groups()["handoff_schema"],
        request_hash_block_size=128,
        hash_lookahead=1,
    )

    def init(obj, config, *args):
        obj._vllm_config = config
        obj.worker = None
        obj.scheduler = scheduler

    with patch.object(LayerwisePoolConnector, "__init__", init):
        producer = HiSparsePoolProducerConnector(cfg, None, None)
    assert producer.prefix == prefix and producer.mtp == 3
    assert cfg.kv_transfer_config.kv_connector_extra_config["use_layerwise"]
    producer.remote = True
    producer.registration = describe(common, layout, prefix, store.base)
    req = hashed(list(range(256)))
    scheduler.tail_scheduled.add("r")
    scheduler.handoff_ids["r"] = "wire"
    _, params = producer.request_finished_all_groups(req, ([1, 2], [1, 2]))
    assert params["pool_pd_mtp_tokens"] == 3 and params["pool_pd_protocol"] == HISPARSE_MTP_PROTOCOL
    req.kv_transfer_params = params
    obj = object.__new__(consumer.HiSparseConnector)
    obj.mtp, obj.model, obj.hash_block, obj.main, obj.index_group = 3, "glm", 128, layout, NS(block_size=128)
    obj.expected_layout = layout_id(prefix, layout, dest.signature, store.base)
    obj.formats, obj.matches = {}, {}
    assert obj.get_num_new_matched_tokens(req, 128) == (127, True)
    assert obj.get_max_recompute_tokens(req) == 1
    obj.mtp = 0
    assert obj.get_num_new_matched_tokens(req, 128) == (0, False)
    assert obj.get_max_recompute_tokens(req) == 0
