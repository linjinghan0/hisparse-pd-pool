# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Opt-in #21000 producer for A3 HiSparse, loaded via kv_connector_module_path."""

from __future__ import annotations

import json
from copy import copy
from dataclasses import replace
from time import monotonic

import torch
from vllm.logger import logger
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import (
    MemCacheAllocationError,
    MemcacheStoreLayoutIO,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import shared_draft_names
from vllm_ascend.distributed.kv_transfer.pd_pool.connector import LayerwisePoolConnector
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import pin, unpin
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_handoff import (
    HISPARSE_MTP_PROTOCOL,
    describe,
    format_prefix,
    handoff_tail_digest,
    mtp_tokens,
    pool_prefix,
    schema_key,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import prompt_digest
from vllm_ascend.hisparse.memcache_ipc import RankClient, RankServer, endpoint, replica_id, topology
from vllm_ascend.hisparse.memcache_layout import MainKVLayout
from vllm_ascend.hisparse.memcache_transfer import resolve_dram_pool_gva

# UniProc scheduler and worker share only registration metadata, never addresses.
_PRODUCER_FORMATS: dict[str, dict] = {}


def _main_layout(groups) -> MainKVLayout:
    main = []
    for group in groups:
        specs = group.kv_cache_specs
        if all(isinstance(s, AscendSFAIndexerCacheSpec) for s in specs.values()):
            continue
        if not all(type(s) in (MLAAttentionSpec, AscendMLAAttentionSpec) for s in specs.values()):
            raise ValueError("HiSparse PD requires separate Main KV and Indexer groups")
        main.append(group)
    if len(main) != 1:
        raise ValueError("HiSparse PD requires one Main KV group")
    group = main[0]
    block = group.block_size
    widths = set()
    for spec in group.kv_cache_specs.values():
        width, remainder = divmod(spec.unpadded_page_size_bytes, block)
        if remainder or spec.tokens_per_state != 1 or spec.block_size != block:
            raise ValueError("HiSparse PD requires one dense row per token")
        widths.add(width)
    if len(widths) != 1:
        raise ValueError("HiSparse PD requires uniform Main KV rows")
    return MainKVLayout(block, widths.pop(), tuple(group.kv_cache_specs))


class HiSparseProducerIO(MemcacheStoreLayoutIO):
    """Preserve #21000's descriptors, send queue, range accounting and publication."""

    def __init__(self, original, layout: MainKVLayout, pool_gva: int, *, draft_owners=()):
        super().__init__(original.backend, original.lease_ttl_ms, original.max_segments)
        self.layout = layout
        self.pool_gva = pool_gva
        self.owners = frozenset(layout.layers)
        self.draft_owners = frozenset(draft_owners)

    def copy_save_layer(self, sessions, owners, send):
        # Only target components may overlap the target forward. Some draft
        # implementations omit layer callbacks or reuse target layer indices.
        return super().copy_save_layer(sessions, owners - self.draft_owners, send)

    def finish(self, session):
        # Called after the sender drains and MRV2 finishes the draft forward.
        # A full page and its tail are both invisible until every owner copied.
        if self.draft_owners and session.writing and session.plans and not session.closed:
            try:
                torch.npu.current_stream().synchronize()
                self.copy(session, self.draft_owners)
            except Exception:
                self.abort(session)
                raise
        super().finish(session)

    def _prepare(self, plan):
        if not plan.segments or plan.segments[0].owner not in self.owners:
            return plan
        # PD-only partial plans describe just the valid rows in compact order.
        # Keep each layer at its full-page offset, even across kernel boundaries.
        if plan.range_index is None:
            width, extra = divmod(plan.size, len(self.owners))
            page = self.layout.page_bytes
            if extra or not 0 < width < page or width % self.layout.row_bytes:
                raise ValueError("Invalid packed Main KV tail")
            ranges = []
            cursor = 0
            for part in plan.segments:
                layer, offset = divmod(cursor, width)
                if (
                    part.offset != cursor
                    or part.size <= 0
                    or offset + part.size > width
                    or self.layout.layers[layer] != part.owner
                ):
                    raise ValueError("Inconsistent Main KV tail range")
                ranges.append(replace(part, offset=layer * page + offset))
                cursor += part.size
            if cursor != plan.size:
                raise ValueError("Incomplete Main KV tail")
            return replace(plan, size=self.layout.object_bytes, segments=tuple(ranges))
        if plan.size != self.layout.page_bytes * len(self.owners):
            raise ValueError("Main KV byte count disagrees with the registered layout")
        return replace(plan, size=self.layout.object_bytes)

    def begin(self, plans, *, writing):
        prepared = tuple(self._prepare(plan) for plan in plans)
        try:
            session = super().begin(prepared, writing=writing)
        except MemCacheAllocationError as exc:
            # The ordinary PD path may skip allocation failures. Required
            # Main KV must never be reported as a successful handoff.
            raise RuntimeError("HiSparse PD allocation failed") from exc
        try:
            # batch_alloc and warm-hit filtering can change the object list.
            # Shift only the per-session DMA bases, once, including prefix reads.
            session.gvas = tuple(
                self.layout.payload_gva(gva, self.pool_gva)
                if plan.segments and plan.segments[0].owner in self.owners
                else gva
                for plan, gva in zip(session.plans, session.gvas, strict=True)
            )
            if self.draft_owners and not writing:
                # Restore draft history before any draft prefill. A later
                # layer callback skips these already completed ranges.
                self.copy(session, self.draft_owners)
        except Exception:
            self.abort(session)
            raise
        return session


class HiSparsePoolProducerConnector(LayerwisePoolConnector):
    """Use a separate Store namespace without changing ordinary PD or 1A."""

    mtp = 0

    def __init__(self, vllm_config, role, kv_cache_config):
        transfer = vllm_config.kv_transfer_config
        extra = transfer.kv_connector_extra_config
        parallel = vllm_config.parallel_config
        self.mtp = mtp_tokens(vllm_config)
        self.tp = topology(vllm_config)
        self.remote = parallel.distributed_executor_backend == "mp"
        self.server = None
        if (
            transfer.kv_role != "kv_producer"
            or extra.get("store_tp_size", self.tp) != self.tp
            or (not self.mtp and extra.get("use_layerwise") is not True)
            or not vllm_config.model_config.enforce_eager
        ):
            raise ValueError("HiSparse PD requires eager P, store_tp_size equal to TP and layerwise saves without MTP")
        # Scheduler groups may contain only representative specs.
        self.main = None
        prefix = extra.get("cache_prefix")
        if self.mtp:
            prefix = pool_prefix(prefix, self.mtp)
        self.prefix = prefix
        self.instance = replica_id(vllm_config)
        # BM is joined inside KVPoolWorker. Only the worker constructs the
        # Store families, and registration happens after this constructor.
        config = copy(vllm_config)
        config.kv_transfer_config = copy(transfer)
        config.kv_transfer_config.kv_connector_extra_config = dict(extra)
        super().__init__(config, role, kv_cache_config)
        if self.scheduler is not None:
            # Publish new full pages before handoff even when restoring a prefix.
            # Keep the PD scheduler's bulk block-table handling unchanged.
            self.scheduler.pool.allow_pd_save_with_load = True
            if self.mtp:
                self.scheduler.handoff_protocol = HISPARSE_MTP_PROTOCOL
        if self.worker is not None:
            try:
                self.main = _main_layout(kv_cache_config.kv_cache_groups)
                # Packed C8 may defer the actual Store init until the first IO.
                self.worker.transfer.io.backend.ensure_initialized()
                self.pool_gva = resolve_dram_pool_gva(
                    self.worker.transfer.io.backend.store, extra.get("host_pool_provider", {}).get("dram_pool_gva")
                )
                config.kv_transfer_config.kv_connector_extra_config["cache_prefix"] = format_prefix(
                    prefix, self.pool_gva
                )
            except BaseException:
                self.shutdown()
                raise

        elif self.remote:
            specs = [RankClient(endpoint(config, i)).call("describe", deadline=monotonic() + 5) for i in range(self.tp)]
            if any(spec != specs[0] for spec in specs):
                raise ValueError("Different producer KV formats across ranks")
            self.registration = specs[0]

    def register_kv_caches(self, caches):
        worker = self._get_worker()
        # Some runners omit the singleton KV-head dimension. This is a view,
        # including when adjacent kernel pages have an allocator gap.
        caches = {
            name: tuple(t.unsqueeze(2) if t.ndim == 3 else t for t in worker.pool._as_cache_tuple(value))
            for name, value in caches.items()
        }
        for name in self.main.layers:
            parts = caches[name]
            if (
                len(parts) != 1
                or parts[0].ndim != 4
                or parts[0].shape[2] != 1
                or parts[0].shape[-1] * parts[0].element_size() != self.main.row_bytes
            ):
                raise ValueError("HiSparse PD requires one packed Main KV tensor per layer")
        transfer = worker.transfer
        if transfer.layouts:
            raise RuntimeError("HiSparse PD caches are already registered")
        deferred = ()
        if self.mtp:
            modules = self._vllm_config.compilation_config.static_forward_context
            draft = shared_draft_names(worker.pool.kv_cache_config, modules)
            if not draft.intersection(self.main.layers):
                raise ValueError("HiSparse PD MTP requires an explicitly registered draft Main KV layer")
            if transfer.layerwise:
                deferred = draft
        transfer.io = HiSparseProducerIO(transfer.io, self.main, self.pool_gva, draft_owners=deferred)
        super().register_kv_caches(caches)
        info = describe(transfer, self.main, self.prefix, self.pool_gva)
        if worker.pool.tp_rank == 0:
            key = schema_key(worker.pool.model_name, info["layout"], worker.pool.hash_block_size)
            # A cold D replica has no local P registration. Advertise just
            # the group schema. No request, content key or VA is persisted.
            try:
                store = transfer.io.backend.store
                encoded = json.dumps(info["groups"], sort_keys=True).encode()
                current = store.get(key)
                if not current:
                    if store.put(key, encoded) != 0 and store.get(key) != encoded:
                        logger.warning("HiSparse schema unavailable for cold prefix lookup")
                elif current != encoded:
                    raise ValueError("Conflicting group schema, use a new cache_prefix")
            except RuntimeError:
                logger.exception("HiSparse schema unavailable for cold prefix lookup")
        if self.remote:
            self.server = RankServer(
                endpoint(self._vllm_config, worker.pool.tp_rank), {"describe": lambda *, deadline: info}
            )
        else:
            _PRODUCER_FORMATS[self.instance] = info

    def build_connector_meta(self, scheduler_output):
        metadata = super().build_connector_meta(scheduler_output)
        for request in metadata.tails:
            request.tail_digest = handoff_tail_digest(request.prompt_digest, request.handoff_id)
            if self.mtp:
                request.cache_tokens = request.prompt_tokens - 1
                if not request.cache_tokens:
                    # A one-token prompt has nothing to transfer or pin.
                    request.handoff_ttl_s = 0
        return metadata

    def wait_for_save(self):
        worker = self._get_worker()
        # Consume the handoffs here so the baseline backend's mock add never
        # overlaps the real Store call, even when the backend later gains pinning.
        requests = tuple(worker.handoff_requests)
        worker.handoff_requests.clear()
        super().wait_for_save()
        if not requests or (getattr(self, "tp", 1) > 1 and worker.pool.tp_rank != 0):
            return
        io = worker.transfer.io
        store = io.backend.store
        protected = []
        try:
            for request in requests:
                keys = worker._plans(request, tail_only=False, writing=True, keys_only=True)
                # #21000 repeats a key once per logical receiver. Here TP0
                # releases a single handoff hold after all ranks report.
                keys = list(dict.fromkeys(keys))
                if not keys or not all(io.batch_is_exist(list(keys))):
                    raise RuntimeError("Cannot hand off an unpublished PD object")
                pin(store, keys, int(request.handoff_ttl_s * 1000))
                protected.extend(keys)
        except Exception:
            unpin(store, protected)
            raise

    def request_finished_all_groups(self, request, block_ids):
        delay, params = super().request_finished_all_groups(request, block_ids)
        if params is not None:
            # Both Main and Indexer are replicated MLA, with one logical shard.
            params["pool_pd_store_tp"] = 1
            params["hisparse_pd"] = dict(
                self.registration if self.remote else _PRODUCER_FORMATS[self.instance],
                model=self._vllm_config.model_config.model.split("/")[-1],
                prompt=prompt_digest(request),
                hash_block=self._get_scheduler().request_hash_block_size,
            )
        return delay, params

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def shutdown(self):
        try:
            if self.server is not None:
                self.server.close()
            super().shutdown()
        finally:
            if self.worker is not None:
                _PRODUCER_FORMATS.pop(self.instance, None)
