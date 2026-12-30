# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Snapshot newly completed decode pages before R2 can recycle their HBM sources."""

from __future__ import annotations

from dataclasses import dataclass

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import KeyMetadata, PoolKey, block_hash_to_str

_WRITE_TTL_MS = 60_000


@dataclass(frozen=True)
class Family:
    group: int
    name: str
    chunk: int

    def key(self, model, hashes, hash_block, end):
        if end <= 0 or end % self.chunk or self.chunk % hash_block:
            raise ValueError("Invalid full Store chunk")
        digest = block_hash_to_str(hashes[end // hash_block - 1])
        return PoolKey(KeyMetadata(model, 0, 0, 0, self.group, cache_family=self.name), digest).to_string()


@dataclass(frozen=True)
class Format:
    main: Family
    indexer: Family

    @classmethod
    def from_groups(cls, groups):
        return cls(Family(*groups["main"]), Family(*groups["indexer"]))


@dataclass(frozen=True)
class Save:
    key: str
    main_ids: tuple[int, ...] = ()
    index_id: int = 0
    offset: int = 0
    rows: int = 0


def plan_saves(
    request, fmt, start, stop, coordinator, state, index_gid, index_block, model, hash_block, *, lookahead=0
):
    """Publish complete chunks after the imported prefix, including the replay row."""
    stop = min(stop, request.num_tokens - lookahead, len(request.block_hashes) * hash_block)
    start = max(request.num_prompt_tokens - lookahead, start)
    plans = []
    for family in (fmt.main, fmt.indexer):
        chunk = family.chunk
        for end in range((start // chunk + 1) * chunk, stop + 1, chunk):
            key = family.key(model, request.block_hashes, hash_block, end)
            if family is fmt.main:
                pages = [
                    manager.get_device_page(request.request_id, end // chunk - 1)
                    for manager in coordinator.device_managers
                ]
                if not pages or any(page is None or page.is_null for page in pages):
                    # A request may have moved back to Host before a delayed hash arrived.
                    continue
                plans.append(Save(key, tuple(page.block_id for page in pages)))
            else:
                table = state.get_block_ids(request.request_id)
                page, offset = divmod(end - chunk, index_block)
                if table is None or page >= len(table[index_gid]) or table[index_gid][page] <= 0:
                    continue
                plans.append(Save(key, index_id=table[index_gid][page], offset=offset, rows=chunk))
    return plans


def readable(store, keys):
    if not keys:
        return []
    infos = store.batch_get_key_info(keys)
    if infos is None or len(infos) != len(keys):
        raise RuntimeError("Incomplete Store lookup")
    return [
        info is not None and info.size() > 0 and any(0 < int(g) < 2**64 - 1 for g in info.gva_list()) for info in infos
    ]


def _descriptors(plan, layout, main_views, indexer):
    if not plan.main_ids:
        ptrs, sizes = indexer.descriptors(plan.index_id, plan.offset, plan.rows)
        return sum(sizes), ptrs, sizes
    ptrs = []
    for name in layout.layers:
        group, view = main_views[name]
        block = plan.main_ids[group]
        if not 0 < block < len(view) or not view[block].is_contiguous() or view[block].nbytes != layout.page_bytes:
            raise ValueError("Invalid resident page for decode publication")
        ptrs.append(view[block].data_ptr())
    return layout.object_bytes, ptrs, [layout.page_bytes] * len(ptrs)


def publish(worker, plans, main_views, indexer):
    """Copy immutable full chunks, leaving private R2 pages and their lifetimes alone."""
    binding = worker.binding
    binding.check_live()
    store = worker.store
    unique = {p.key: p for p in plans}
    # A losing writer never deletes a public key. Shared Store TTL owns any
    # unfinished allocation after an ambiguous failure, as on the P path.
    keys = [k for k, hit in zip(unique, readable(store, list(unique)), strict=True) if not hit]
    if not keys:
        return
    batches = [_descriptors(unique[k], binding.layout, main_views, indexer) for k in keys]
    origins = store.batch_alloc(keys, [d[0] for d in batches], media=1, leaseTtlMs=_WRITE_TTL_MS)
    if origins is None or len(origins) != len(keys) or any(not 0 < int(g) < 2**64 - 1 for g in origins):
        raise RuntimeError("Incomplete decode publication allocation")
    dst, src, sizes = [], [], []
    for key, gva, (size, ptrs, lengths) in zip(keys, origins, batches, strict=True):
        base = int(gva)
        cursor = binding.layout.payload_gva(base, binding.pool_gva) if unique[key].main_ids else base
        if cursor + sum(lengths) > base + size or base + size > 2**64:
            raise ValueError("Decode payload exceeds Store allocation")
        for ptr, length in zip(ptrs, lengths, strict=True):
            dst.append(cursor)
            src.append(ptr)
            sizes.append(length)
            cursor += length
    limit = 1024
    for i in range(0, len(dst), limit):
        if store.batch_copy(dst[i : i + limit], src[i : i + limit], sizes[i : i + limit], 0) != 0:
            raise RuntimeError("Decode publication DMA failed")
    result = store.batch_write_finish(keys, [0] * len(keys))
    if result is None or len(result) != len(keys) or any(result):
        raise RuntimeError("Incomplete decode publication")
