# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP1 P/D wire format. Never export a DVA, Host pointer or local block ID."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import KeyMetadata, PoolKey, block_hash_to_str
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import SharedPoolLayout
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import POOL_PD_PROTOCOL, prompt_digest
from vllm_ascend.hisparse.memcache_layout import MainKVLayout


def format_prefix(prefix, pool_gva):
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("HiSparse PD requires a cache_prefix identifying the model and weights")
    # An epoch must never reuse objects padded for another pool origin.
    origin = hashlib.sha256(str(pool_gva).encode()).hexdigest()[:16]
    return f"hisparse-pd-v1/{origin}/{prefix}"


def layout_id(prefix, main, indexer, pool_gva):
    return hashlib.sha256(repr((format_prefix(prefix, pool_gva), main, indexer)).encode()).hexdigest()


def describe(transfer, main, prefix, pool_gva):
    """Serialize the immutable layout once, after device tensor registration."""
    groups = {}
    indexer = ()
    for gid, layout, _ in transfer.prefix_layouts():
        is_main = tuple(layout.specs) == main.layers
        role = "main" if is_main else "indexer"
        if role in groups or layout.state or not layout.mla or layout.store_tp != 1:
            raise ValueError("HiSparse PD needs one replicated layout for each role")
        if any(spec.tokens_per_state != 1 for spec in layout.specs.values()):
            raise ValueError("HiSparse PD requires uncompressed token indexing")
        if not is_main:
            indexer = tuple(
                (name, tuple((view.shape[-1], str(view.dtype)) for _, view in parts))
                for name, parts in layout.component_views.items()
            )
        groups[role] = [gid, layout.family, layout.chunk_size]
    if set(groups) != {"main", "indexer"}:
        raise ValueError("HiSparse PD needs Main KV and Indexer")
    return dict(version=1, layout=layout_id(prefix, main, indexer, pool_gva), groups=groups)


@dataclass(frozen=True)
class Handoff:
    handoff_id: str
    tokens: int
    main: tuple[str, ...]
    indexer: tuple[str, ...]
    index_block: int

    @property
    def keys(self):
        return self.main + self.indexer


def decode_handoff(request, *, model, expected_layout, main: MainKVLayout, index_block, hash_block):
    params = request.kv_transfer_params
    info = params.get("hisparse_pd") or {}
    n = len(request.prompt_token_ids)
    identity = params.get("pool_pd_handoff_id")
    if (
        not isinstance(identity, str)
        or not identity
        or not n
        or params.get("pool_pd_protocol") != POOL_PD_PROTOCOL
        or params.get("pool_pd_store_tp") != 1
        or params.get("remote_num_prompt_tokens") != n
        or params.get("pool_pd_mtp_tokens", 0)
        or info.get("version") != 1
        or info.get("layout") != expected_layout
        or info.get("hash_block") != hash_block
        or info.get("model") != model
        or info.get("prompt") != prompt_digest(request)
    ):
        raise ValueError("Incompatible HiSparse PD handoff")
    groups = info["groups"]
    if set(groups) != {"main", "indexer"} or {g[0] for g in groups.values()} != {0, 1}:
        raise ValueError("Invalid HiSparse PD groups")
    families = sorted((False, group[0], group[1]) for group in groups.values())
    if hashlib.sha256(repr(families).encode()).hexdigest() != params.get("pool_pd_schema"):
        raise ValueError("Mismatched Store schema")

    def keys(role):
        gid, family, block = groups[role]
        if type(block) is not int or block <= 0 or block % hash_block or not family.startswith("shared_v1_hnd_kv_"):
            raise ValueError("Invalid HiSparse Store chunk")
        if (role == "main" and block != main.block_size) or (role == "indexer" and index_block % block):
            raise ValueError("Incompatible P/D page sizes")
        meta = KeyMetadata(model, 0, 0, 0, gid, cache_family=family)
        full, tail = divmod(n, block)
        result = [
            PoolKey(meta, block_hash_to_str(request.block_hashes[end // hash_block - 1])).to_string()
            for end in range(block, full * block + 1, block)
        ]
        if tail:
            result.append(PoolKey(meta, SharedPoolLayout.partial_digest(info["prompt"], tail)).to_string())
        return tuple(result)

    return Handoff(identity, n, keys("main"), keys("indexer"), groups["indexer"][2])
