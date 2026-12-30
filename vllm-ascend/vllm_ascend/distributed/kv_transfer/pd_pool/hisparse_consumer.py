# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Replicated MLA HiSparse PD loader with synchronous bulk Indexer import."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorMetadata,
)
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.hisparse.host_pool_provider import HostPageSource

from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_handoff import (
    Handoff,
    decode_handoff,
    discover_format,
    layout_id,
    mtp_tokens,
    pool_prefix,
    prefix_hit,
    schema_key,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_publication import Format, Save, plan_saves, publish, readable
from vllm_ascend.hisparse.connector import HiSparseConnector as AscendHiSparseConnector
from vllm_ascend.hisparse.memcache_ipc import ReplicatedScheduler, topology
from vllm_ascend.hisparse.memcache_layout import MainKVLayout
from vllm_ascend.hisparse.memcache_pool import get_memcache_worker
from vllm_ascend.hisparse.memcache_refs import page_ref


@dataclass(frozen=True)
class _Import:
    request_id: str
    handoff: Handoff
    host_ids: tuple[int, ...]
    writable: tuple[tuple[int, int], ...]
    index_ids: tuple[int, ...]
    index_destinations: frozenset[int]


@dataclass
class _Metadata(HiSparseConnectorMetadata):
    imports: tuple[_Import, ...]
    releases: tuple[Handoff, ...]
    saves: tuple[Save, ...] = ()


class IndexerDestination:
    """Match #21000's layer/component/token order, respecting physical page gaps."""

    def __init__(self, group, caches, context):
        self.block = group.block_size
        self.parts = []
        signature = []
        for name in group.kv_cache_specs:
            value = caches[name]
            parts = (value,) if isinstance(value, torch.Tensor) else value
            stride = getattr(context.get(name), "hisparse_block_stride", 1)
            components = []
            for tensor in parts:
                if not tensor.numel():
                    continue
                if tensor.ndim == 3:
                    tensor = tensor.unsqueeze(2)
                if tensor.ndim != 4 or tensor.shape[2] != 1 or not tensor[0].is_contiguous():
                    raise ValueError("Expected packed Indexer K/scale rows")
                if stride < 1 or self.block % tensor.shape[1]:
                    raise ValueError("Invalid Indexer page geometry")
                self.parts.append(tensor[::stride])
                components.append((tensor.shape[-1], str(tensor.dtype)))
            if not components:
                raise ValueError("Missing Indexer components")
            signature.append((name, tuple(components)))
        self.signature = tuple(signature)
        self.regions = {}

    def register(self, store, resident=()):
        """Register each backing storage once, including aliased K/scale views."""
        try:
            for part in (*self.parts, *resident):
                storage = part.untyped_storage()
                address, size = storage.data_ptr(), storage.nbytes()
                if address in self.regions:
                    continue
                if store.register_buffer(address, size) != 0:
                    raise RuntimeError("Indexer registration failed")
                self.regions[address] = size
        except Exception:
            self.unregister(store)
            raise

    def unregister(self, store):
        while self.regions:
            address, size = self.regions.popitem()
            try:
                if store.unregister_buffer(address, size) != 0:
                    logger.error("Indexer buffer release failed")
            except Exception:
                logger.exception("Indexer buffer release failed")

    def descriptors(self, block_id, offset, rows):
        if block_id <= 0 or offset < 0 or rows <= 0 or offset + rows > self.block:
            raise ValueError("Invalid Indexer chunk")
        ptrs, lengths = [], []
        for tensor in self.parts:
            pos = block_id * self.block + offset
            remaining = rows
            while remaining:
                kernel, row = divmod(pos, tensor.shape[1])
                count = min(remaining, tensor.shape[1] - row)
                ptrs.append(tensor[kernel, row].data_ptr())
                lengths.append(count * tensor.shape[-1] * tensor.element_size())
                pos += count
                remaining -= count
        return ptrs, lengths

    def load(self, store, job: _Import):
        keys, addresses, sizes = [], [], []
        source = job.handoff
        for i, key in enumerate(source.indexer):
            start = i * source.index_block
            if start >= source.import_end:
                break
            page, offset = divmod(start, self.block)
            block_id = job.index_ids[page]
            if block_id not in job.index_destinations:
                continue
            if block_id <= 0:
                raise ValueError("Null Indexer destination")
            rows = min(source.index_block, source.stored_end - start)
            ptrs, lengths = self.descriptors(block_id, offset, rows)
            keys.append(key)
            addresses.append(ptrs)
            sizes.append(lengths)
        if keys:
            status = store.batch_get_into_layers(keys, addresses, sizes, 1)
            if status is None or len(status) != len(keys) or any(status):
                raise RuntimeError("Incomplete Indexer import")


class HiSparseConnector(AscendHiSparseConnector, HostPageSource):
    """Keep R2's connector name so its Host provider and transfer engine stay active."""

    mtp = 0

    def __init__(self, vllm_config, role, kv_cache_config):
        transfer = vllm_config.kv_transfer_config
        extra = transfer.kv_connector_extra_config
        if (
            transfer.kv_role != "kv_consumer"
            or extra.get("host_pool_provider", {}).get("provider") != "ascend_memcache"
        ):
            raise ValueError("HiSparse PD requires the MemCache consumer")
        self.mtp = mtp_tokens(vllm_config)
        (self.host_gid,) = kv_cache_config.host_group_ids
        (self.index_gid,) = [i for i, g in enumerate(kv_cache_config.kv_cache_groups) if g.role == "hisparse_indexer"]
        self.index_group = kv_cache_config.kv_cache_groups[self.index_gid]
        self.prefix = pool_prefix(extra["cache_prefix"], self.mtp)
        self.tp = topology(vllm_config)
        self.model = vllm_config.model_config.model.split("/")[-1]
        _, self.hash_block = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        self.publish_decode = extra.get("save_decode_cache", True)
        self.enable_lookup = extra.get("enable_lookup", False)
        if type(self.publish_decode) is not bool or type(self.enable_lookup) is not bool:
            raise ValueError("save_decode_cache and enable_lookup must be booleans")
        self.public_format = None
        self.formats = {}
        self.cursors = {}
        self.pending = {}
        self.releases = []
        self.matches = {}
        self.results = KVConnectorTransferResults()
        super().__init__(vllm_config, role, kv_cache_config)

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        provider = self.connector_scheduler.coordinator.provider_block_pool.provider
        self.provider = provider
        if isinstance(provider, ReplicatedScheduler):
            spec = provider.description
            self.expected_layout = spec["pd_layout"]
            self.main = MainKVLayout(spec["block"], spec["width"], tuple(spec["layers"]))
        else:
            self.expected_layout = provider.worker.pd_layout
            self.main = provider.worker.binding.layout
        if not self.expected_layout:
            raise RuntimeError("Missing registered HiSparse layouts")
        # A standalone connector has no MultiConnector to select the source.
        kv_cache_manager.get_load_connector = lambda request: self

    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        worker = get_memcache_worker(self._vllm_config)
        self.handoff_releases = HandoffReleases(worker.store)
        self.leader = worker.rank == 0
        self.indexer = IndexerDestination(
            self.index_group, kv_caches, self._vllm_config.compilation_config.static_forward_context
        )
        worker.pd_layout = layout_id(
            self.prefix, worker.binding.layout, self.indexer.signature, worker.binding.pool_gva
        )
        self.main_views = {}
        if self.leader and self.publish_decode:
            core = self.connector_worker
            self.main_views = {
                name: (handle.runtime.device_group_index, view)
                for name, handle, view in zip(
                    core.cache_layer_names, core.cache_handles, core.device_caches, strict=True
                )
            }
            if tuple(self.main_views) != worker.binding.layout.layers:
                raise ValueError("Unexpected resident layer order")
        self.indexer.register(worker.store, [view for _, view in self.main_views.values()])
        self.index_store = worker.store
        if self.leader and self.enable_lookup:
            key = schema_key(self.model, worker.pd_layout, self.hash_block)

            def lookup(keys):
                if keys is None:
                    return worker.store.get(key).decode()
                return readable(worker.store, keys)

            worker.prefix_lookup = lookup

    def shutdown(self):
        store = getattr(self, "index_store", None)
        try:
            if store is not None:
                get_memcache_worker(self._vllm_config).drain()
                self.index_store = None
                self.indexer.unregister(store)
        finally:
            super().shutdown()

    def get_loaded_kv_cache_group_ids(self, request):
        return self.host_gid, self.index_gid

    def get_kv_load_failure_policy(self, request, end_token):
        return "fail" if (request.kv_transfer_params or {}).get("do_remote_prefill") else "recompute"

    def get_max_recompute_tokens(self, request):
        params = request.kv_transfer_params or {}
        if params.get("do_remote_prefill") and request.request_id not in self.matches:
            return 0
        return 1 if params.get("hisparse_pd") else None

    def _lookup(self, keys):
        deadline = monotonic() + 1.0
        if isinstance(self.provider, ReplicatedScheduler):
            return self.provider.clients[0].call("lookup", keys, deadline=deadline)
        return self.provider.worker.lookup(keys, deadline=deadline)

    def _match_public(self, request, local):
        rid = request.request_id
        self.matches.pop(rid, None)
        if not self.enable_lookup or request.skip_reading_external_kv or not request.block_hashes:
            return 0, False
        try:
            if self.public_format is None:
                self.public_format = discover_format(
                    self._lookup(None), self.main.block_size, self.index_group.block_size, self.hash_block
                )
            fmt = self.public_format
            if fmt is None:
                return 0, False
            self.formats[rid] = fmt
            source = prefix_hit(
                fmt,
                self.model,
                request.block_hashes,
                self.hash_block,
                request.get_max_cache_hit_length(),
                local,
                self._lookup,
            )
        except (RuntimeError, OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            logger.warning("HiSparse public lookup failed, falling back to local prefill")
            return 0, False
        if source is None:
            return 0, False
        self.matches[rid] = (source, local)
        return source.import_end - local, True

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
            return self._match_public(request, num_computed_tokens)
        try:
            source = decode_handoff(
                request,
                model=self.model,
                expected_layout=self.expected_layout,
                main=self.main,
                index_block=self.index_group.block_size,
                hash_block=self.hash_block,
                mtp=self.mtp,
            )
        except (KeyError, ValueError, TypeError, AttributeError, IndexError):
            # R2 rejects this request via its recompute limit. Do not let a
            # malformed handoff take down unrelated requests on the scheduler.
            self.matches.pop(request.request_id, None)
            logger.warning("Rejected incompatible HiSparse PD handoff for %s", request.request_id)
            return 0, False
        self.formats[request.request_id] = Format.from_groups(request.kv_transfer_params["hisparse_pd"]["groups"])
        self.matches[request.request_id] = (source, num_computed_tokens)
        # R2's pending-import path accepts a partial last page and restores Resident
        # on completion. The worker itself performs one synchronous receive.
        count = max(0, source.import_end - num_computed_tokens)
        return count, bool(count)

    def get_host_page_refs(self, request, start_page, end_page):
        source, _ = self.matches[request.request_id]
        return {i: page_ref(source.main[i]) for i in range(start_page, end_page)}

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        rid = request.request_id
        match = self.matches.pop(rid, None)
        if match is None:
            return
        source, local = match
        if source.handoff_id:
            request.kv_transfer_params["do_remote_prefill"] = False
        if not num_external_tokens:
            if source.handoff_id:
                self.releases.append(source)
            return
        if local + num_external_tokens != source.import_end:
            raise ValueError("Incomplete mandatory PD prefix")
        ids = blocks.get_block_ids()
        coordinator = self.connector_scheduler.coordinator
        # The Host group may have more local hits than the common prefix.
        hits = blocks.get_num_hashed_blocks_per_group()[self.host_gid]
        end = source.import_end
        start = min(end, max(local, hits * coordinator.host_manager.block_size))
        writable = coordinator.get_host_copy_ranges(rid, start, end)
        self.pending[rid] = _Import(
            rid,
            source,
            tuple(ids[self.host_gid]),
            writable,
            tuple(ids[self.index_gid]),
            frozenset(blocks.get_unhashed_block_ids_all_groups()[self.index_gid]),
        )

    def has_pending_push_work(self):
        return bool(self.pending or self.releases) or super().has_pending_push_work()

    def _plan_publications(self, output):
        if not self.publish_decode or not output.num_scheduled_tokens:
            return ()
        starts = {req.req_id: req.num_computed_tokens for req in output.scheduled_new_reqs}
        cached = output.scheduled_cached_reqs
        starts.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        scheduler = self.connector_scheduler
        plans = []
        for rid, count in output.num_scheduled_tokens.items():
            fmt = self.formats.get(rid)
            if fmt is None:
                continue
            req = scheduler.requests[rid]
            # Async scheduling can run ahead of the hashes confirmed by the
            # engine. Retry those boundaries on the next scheduled step.
            # Draft row i consumes token i+1. A proposal or an async placeholder
            # cannot seal it. D owns the replay row even for an aligned prompt.
            # A reused MTP module reads one future token even with three proposals.
            lookahead = int(bool(self.mtp))  # validated by mtp_tokens at both endpoints
            end = min(starts[rid] + count, req.num_tokens - lookahead, len(req.block_hashes) * self.hash_block)
            cursor = self.cursors.get(rid, req.num_prompt_tokens - lookahead)
            if end <= cursor:
                continue
            plans.extend(
                plan_saves(
                    req,
                    fmt,
                    cursor,
                    end,
                    scheduler.coordinator,
                    output.kv_connector_block_state,
                    self.index_gid,
                    self.index_group.block_size,
                    self.model,
                    self.hash_block,
                    lookahead=lookahead,
                )
            )
            self.cursors[rid] = end
        return tuple(plans)

    def build_connector_meta(self, scheduler_output):
        base = super().build_connector_meta(scheduler_output)
        imports = tuple(self.pending.values())
        self.pending.clear()
        releases = tuple(self.releases)
        self.releases.clear()
        saves = self._plan_publications(scheduler_output)
        for rid in scheduler_output.finished_req_ids:
            self.formats.pop(rid, None)
            self.cursors.pop(rid, None)
        return _Metadata(**vars(base), imports=imports, releases=releases, saves=saves)

    tp = 1
    leader = True

    def _release_handoff(self, source):
        if self.leader and source.handoff_id:
            self.handoff_releases.release(source, tuple(dict.fromkeys(source.keys)))

    def bind_connector_metadata(self, connector_metadata):
        # MRV2 calls this before replay even for a decode with no new pages.
        # Captured Gather bypasses Python property access on MemCacheLayer.
        if not self._vllm_config.model_config.enforce_eager:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("HiSparse PD metadata must be bound outside graph capture")
            get_memcache_worker(self._vllm_config).binding.check_live()
        super().bind_connector_metadata(connector_metadata)

    def start_load_kv(self, forward_context, **kwargs):
        worker = get_memcache_worker(self._vllm_config)
        metadata = self._get_connector_metadata()
        for source in metadata.releases:
            self._release_handoff(source)
        for job in metadata.imports:
            failed = False
            try:
                worker.binding.check_live()
                torch.npu.current_stream(worker.binding.transfer.device).synchronize()
                self.indexer.load(worker.store, job)
                if self.leader:
                    self._import_writable(worker, job)
            except Exception:
                logger.exception("HiSparse PD import failed for %s", job.request_id)
                failed = True
            if self.tp > 1:
                from vllm.distributed import get_tp_group

                # All Indexer destinations and the owner-only tail must be ready.
                errors = torch.tensor([int(failed)], dtype=torch.int32, device="cpu")
                get_tp_group().cpu_all_reduce_(errors)
                failed = bool(errors[0])
            if failed:
                self.results.failed_recving.add(job.request_id)
            self._release_handoff(job.handoff)
            self.results.finished_recving.add(job.request_id)
        super().start_load_kv(forward_context, **kwargs)

    def finish_forward(self):
        super().finish_forward()
        if not self.mtp:
            self._publish_completed_pages()

    def wait_for_save(self):
        super().wait_for_save()
        if self.mtp:
            # MRV2 invokes this from finalize_step after draft KV writes.
            self._publish_completed_pages()

    def _publish_completed_pages(self):
        saves = self._get_connector_metadata().saves
        if not saves or not self.leader:
            return
        worker = get_memcache_worker(self._vllm_config)
        # The resident source and Indexer buffers belong to the current
        # step. Wait for their final writes before issuing synchronous SDMA.
        torch.npu.current_stream(worker.binding.transfer.device).synchronize()
        try:
            publish(worker, saves, self.main_views, self.indexer)
        except RuntimeError:
            # Publishing is optional. A later prefix lookup must see every
            # required component before it may credit a single token.
            logger.exception("HiSparse decode prefix publication failed")

    @staticmethod
    def _import_writable(worker, job):
        """Copy only writable replay/tail rows. Leave immutable pages in the pool."""
        binding = worker.binding
        layout = binding.layout
        runs = []
        for start, end in job.writable:
            if not 0 <= start < end <= job.handoff.import_end:
                raise ValueError("Invalid writable Main KV interval")
            while start < end:
                page, row = divmod(start, layout.block_size)
                count = min(end - start, layout.block_size - row)
                target = binding._block(job.host_ids[page])
                if target.borrowed or not job.host_ids[page]:
                    raise ValueError("PD writable range targets a protected page")
                runs.append((job.handoff.main[page], target, row * layout.row_bytes, count * layout.row_bytes))
                start += count
        if not runs:
            return
        keys = [run[0] for run in runs]
        worker.reads.acquire(keys)
        try:
            bases = worker.reads.addresses(keys, [layout.object_bytes] * len(keys))
            # MemCache G2L and L2G use a bounded HBM staging buffer. No full
            # prompt mirror is allocated. Both native calls are synchronous.
            scratch = torch.empty(
                (len(layout.layers), max(r[-1] for r in runs)), dtype=torch.uint8, device=binding.transfer.device
            )
            staging = [t.data_ptr() for t in scratch]
            offsets = range(0, layout.page_bytes * len(layout.layers), layout.page_bytes)
            for base, (_, target, row, size) in zip(bases, runs, strict=True):
                src = layout.payload_gva(base, binding.pool_gva) + row
                dst = target.gva + target.padding + row
                sizes = [size] * len(staging)
                if worker.store.batch_copy([src + i for i in offsets], staging, sizes, 1) != 0:
                    raise RuntimeError("Published Main KV read failed")
                if worker.store.batch_copy([dst + i for i in offsets], staging, sizes, 0) != 0:
                    raise RuntimeError("Private Main KV write failed")
        finally:
            worker.reads.release(keys)

    def get_transfer_results(self, finished_req_ids):
        results, self.results = self.results, KVConnectorTransferResults()
        return results

    def request_finished_all_groups(self, request, block_ids):
        self.formats.pop(request.request_id, None)
        self.cursors.pop(request.request_id, None)
        # Cancellation can arrive after allocation but before metadata
        # dispatch. Never import into a block whose generation can now retire.
        job = self.pending.pop(request.request_id, None)
        if job is not None and job.handoff.handoff_id:
            self.releases.append(job.handoff)
        match = self.matches.pop(request.request_id, None)
        if match and match[0].handoff_id:
            self.releases.append(match[0])
        return super().request_finished_all_groups(request, block_ids)
