# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Replicated MLA P/D wire format. Never export a DVA, Host pointer or local block ID."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import lcm

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import KeyMetadata, PoolKey, block_hash_to_str
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import SharedPoolLayout
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_publication import Format
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import POOL_PD_PROTOCOL, prompt_digest
from vllm_ascend.hisparse.memcache_layout import MainKVLayout

# V2 keeps public full pages compatible and makes private tails handoff-specific.
HISPARSE_HANDOFF_VERSION = 2
# MTP sends exactly n-1 rows, including for an aligned prompt. The final
# draft row depends on the first sampled token, which D chooses independently.
HISPARSE_MTP_PROTOCOL = "hisparse_combined_mtp_v1"


def mtp_tokens(config):
    spec = config.speculative_config
    if spec is None:
        return 0
    if (
        spec.method != "mtp"
        or type(spec.num_speculative_tokens) is not int
        or spec.num_speculative_tokens not in (1, 3)
        or config.num_prefill_lookahead_tokens != 1
        or config.num_hash_lookahead_tokens != 1
    ):
        raise ValueError("HiSparse PD supports MTP widths 1 and 3 only with one-token prefill and hash lookahead")
    return spec.num_speculative_tokens


def pool_prefix(prefix, mtp):
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("HiSparse PD requires a cache_prefix identifying the model and weights")
    if mtp == 3:
        return f"{HISPARSE_MTP_PROTOCOL}/width3/{prefix}"
    return f"{HISPARSE_MTP_PROTOCOL}/{prefix}" if mtp else prefix


def handoff_tail_digest(prompt: str, handoff_id: str) -> str:
    """Distinguish new P computations of one prompt without changing full-page keys."""
    if not isinstance(handoff_id, str) or not handoff_id:
        raise ValueError("Missing HiSparse tail handoff ID")
    return hashlib.sha256(f"hisparse-tail-v2:{prompt}:{handoff_id}".encode()).hexdigest()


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
    return dict(version=HISPARSE_HANDOFF_VERSION, layout=layout_id(prefix, main, indexer, pool_gva), groups=groups)


@dataclass(frozen=True)
class Handoff:
    handoff_id: str
    tokens: int
    main: tuple[str, ...]
    indexer: tuple[str, ...]
    index_block: int
    omit_replay: bool = False

    @property
    def stored_end(self):
        return self.import_end if self.omit_replay else self.tokens

    @property
    def import_end(self):
        # Only a mandatory PD handoff includes the replay token.
        return self.tokens - 1 if self.handoff_id else self.tokens

    @property
    def keys(self):
        return self.main + self.indexer


def validate_groups(groups, main_block, index_block, hash_block):
    if set(groups) != {"main", "indexer"} or {g[0] for g in groups.values()} != {0, 1}:
        raise ValueError("Invalid HiSparse PD groups")
    for role, (gid, family, block) in groups.items():
        if type(gid) is not int or not isinstance(family, str):
            raise ValueError("Invalid HiSparse family")
        if type(block) is not int or block <= 0 or block % hash_block or not family.startswith("shared_v1_hnd_kv_"):
            raise ValueError("Invalid HiSparse Store chunk")
        if (role == "main" and block != main_block) or (role == "indexer" and index_block % block):
            raise ValueError("Incompatible P/D page sizes")


def schema_key(model, layout, hash_block):
    # Group IDs and family fingerprints come from P's registered views.
    return "hisparse-schema-v1-" + hashlib.sha256(repr((model, layout, hash_block)).encode()).hexdigest()


def prefix_hit(fmt: Format, model, hashes, hash_block, limit, local, lookup):
    """Return the longest prefix with no holes in either group."""
    unit = lcm(fmt.main.chunk, fmt.indexer.chunk)
    stop = min(limit, len(hashes) * hash_block) // unit * unit
    if stop <= local:
        return None

    def keys(group):
        return tuple(group.key(model, hashes, hash_block, end) for end in range(group.chunk, stop + 1, group.chunk))

    main, indexer = keys(fmt.main), keys(fmt.indexer)
    # Local tokens already accounted for by R2 need no external objects.
    m0 = local // fmt.main.chunk
    i0 = local // fmt.indexer.chunk
    required = main[m0:] + indexer[i0:]
    flags = lookup(required)
    if len(flags) != len(required) or any(type(hit) is not bool for hit in flags):
        raise ValueError("Incomplete public prefix lookup")
    split = len(main) - m0
    for base, group, found in ((m0, fmt.main, flags[:split]), (i0, fmt.indexer, flags[split:])):
        if False in found:
            stop = min(stop, (base + found.index(False)) * group.chunk)
    stop = stop // unit * unit
    if stop <= local:
        return None
    return Handoff("", stop, main[: stop // fmt.main.chunk], indexer[: stop // fmt.indexer.chunk], fmt.indexer.chunk)


def discover_format(raw, main_block, index_block, hash_block):
    if not raw:
        return None
    if len(raw) > 4096:
        raise ValueError("Oversized Store schema")
    groups = json.loads(raw)
    validate_groups(groups, main_block, index_block, hash_block)
    return Format.from_groups(groups)


def decode_handoff(request, *, model, expected_layout, main: MainKVLayout, index_block, hash_block, mtp=0):
    params = request.kv_transfer_params
    info = params.get("hisparse_pd") or {}
    n = len(request.prompt_token_ids)
    identity = params.get("pool_pd_handoff_id")
    protocol = HISPARSE_MTP_PROTOCOL if mtp else POOL_PD_PROTOCOL
    remote_mtp = params.get("pool_pd_mtp_tokens", 0)
    stored = n - 1 if mtp else n
    if (
        not isinstance(identity, str)
        or not identity
        or not n
        or params.get("pool_pd_protocol") != protocol
        or params.get("pool_pd_store_tp") != 1
        or params.get("remote_num_prompt_tokens") != n
        or type(remote_mtp) is not int
        or remote_mtp != mtp
        or info.get("version") != HISPARSE_HANDOFF_VERSION
        or info.get("layout") != expected_layout
        or info.get("hash_block") != hash_block
        or info.get("model") != model
        or info.get("prompt") != prompt_digest(request)
    ):
        raise ValueError("Incompatible HiSparse PD handoff")
    groups = info["groups"]
    validate_groups(groups, main.block_size, index_block, hash_block)
    families = sorted((False, group[0], group[1]) for group in groups.values())
    if hashlib.sha256(repr(families).encode()).hexdigest() != params.get("pool_pd_schema"):
        raise ValueError("Mismatched Store schema")

    def keys(role):
        gid, family, block = groups[role]
        meta = KeyMetadata(model, 0, 0, 0, gid, cache_family=family)
        full, tail = divmod(stored, block)
        if full * block > len(request.block_hashes) * hash_block:
            raise ValueError("Incomplete HiSparse prompt hashes")
        result = [
            PoolKey(meta, block_hash_to_str(request.block_hashes[end // hash_block - 1])).to_string()
            for end in range(block, full * block + 1, block)
        ]
        if tail:
            digest = handoff_tail_digest(info["prompt"], identity)
            result.append(PoolKey(meta, SharedPoolLayout.partial_digest(digest, tail)).to_string())
        return tuple(result)

    return Handoff(identity, n, keys("main"), keys("indexer"), groups["indexer"][2], omit_replay=bool(mtp))
