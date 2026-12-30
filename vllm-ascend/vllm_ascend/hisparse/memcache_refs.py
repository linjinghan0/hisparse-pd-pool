# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Worker-local read protection for immutable MemCache DRAM objects."""

from collections import Counter
from hashlib import sha256
from threading import Lock

from vllm.v1.hisparse.host_pool_provider import HostPageRef


def page_ref(key: str) -> HostPageRef:
    # The version names immutable content, not a physical address. The SDK has
    # no slot generation. Resolve the current DRAM replica only under a read hold.
    encoded = key.encode()
    return HostPageRef(encoded, sha256(b"hisparse-pd-v1/" + encoded).digest())


class PublishedPageUnavailable(RuntimeError):
    """At least one published page could not be protected for a direct read."""


class PublishedPages:
    """MemCache read holds are per client/key. Share one across local borrowers."""

    def __init__(self, store, ttl_ms):
        self.store = store
        self.ttl_ms = ttl_ms
        self.counts: Counter[str] = Counter()
        self.lock = Lock()

    def acquire(self, keys):
        with self.lock:
            new = list(dict.fromkeys(k for k in keys if not self.counts[k]))
            if new:
                statuses = self.store.batch_add_lease(new, self.ttl_ms)
                if statuses is None or len(statuses) != len(new) or any(statuses):
                    self._release([k for k, code in zip(new, statuses or (), strict=False) if code == 0])
                    raise PublishedPageUnavailable("Failed to protect all published KV objects")
            self.counts.update(keys)

    def _release(self, keys):
        if keys and self.store.batch_remove_lease(keys) != 0:
            raise RuntimeError("Failed to release published KV objects")

    def release(self, keys):
        with self.lock:
            removed = Counter(keys)
            if not removed <= self.counts:
                raise RuntimeError("Unbalanced published KV release")
            self._release([k for k, count in removed.items() if count == self.counts[k]])
            self.counts -= removed

    def addresses(self, keys, sizes):
        if not keys:
            return []
        infos = self.store.batch_get_key_info(keys)
        if infos is None or len(infos) != len(keys):
            raise RuntimeError("Incomplete published KV metadata")
        result = []
        for info, size in zip(infos, sizes, strict=True):
            if info is None or info.size() != size or list(info.type_list()) != [1]:
                raise RuntimeError("Expected a single published DRAM replica of the exact size")
            (gva,) = info.gva_list()
            if not 0 < gva <= 2**64 - size:
                raise RuntimeError("Invalid published KV address")
            result.append(int(gva))
        return result
