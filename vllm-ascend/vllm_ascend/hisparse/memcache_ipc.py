# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Local, generation-scoped control plane for a replicated MLA TP group."""

from __future__ import annotations

import json
import os
import socket
import stat
import struct
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from vllm.v1.hisparse.host_pool_provider import HostPoolReservation, HostViewProvider

from vllm_ascend.hisparse.memcache_refs import page_ref

_MAX_MESSAGE = 32 << 20
_HEADER = struct.Struct("!I")


def topology(config):
    p = config.parallel_config
    if p.world_size == 1 and p.distributed_executor_backend == "uni":
        if config.model_config.enforce_eager:
            return 1
        from vllm.config import CUDAGraphMode

        transfer = config.kv_transfer_config
        if (
            transfer.kv_role == "kv_consumer"
            and transfer.kv_connector == "HiSparseConnector"
            and transfer.kv_connector_module_path == "vllm_ascend.distributed.kv_transfer.pd_pool.hisparse_consumer"
            and config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and not config.attention_config.hisparse_config.eager_host_mirror
            and p.tensor_parallel_size == p.local_world_size == 1
            and p.decode_context_parallel_size == p.prefill_context_parallel_size == p.pipeline_parallel_size == 1
        ):
            return 1
        raise ValueError("HiSparse PD graphs require a TP1 uni consumer, FULL_DECODE_ONLY and eager_host_mirror=false")
    tp = p.tensor_parallel_size
    if (
        not config.model_config.enforce_eager
        or p.world_size != tp
        or p.local_world_size != tp
        or p.decode_context_parallel_size != 1
        or p.prefill_context_parallel_size != 1
        or p.pipeline_parallel_size != 1
        or p.distributed_executor_backend not in (("uni", "mp") if tp == 1 else ("mp",))
    ):
        raise ValueError("Replicated HiSparse requires eager execution and one local TP group per engine (uni/mp)")
    return tp


def replica_id(config):
    """Keep the serving DP index even when vLLM collapses dense compute DP."""
    p = config.parallel_config
    index = getattr(p, "data_parallel_index", None)
    if index is None:
        if getattr(p, "data_parallel_size", 1) != 1:
            raise ValueError("A serving DP index is required for a multi-replica pool")
        index = 0
    if type(index) is not int or index < 0 or not config.instance_id:
        raise ValueError("Invalid HiSparse replica identity")
    # This scopes private bindings only. Prefix keys deliberately exclude DP.
    return f"{config.instance_id}/dp-{index}"


def endpoint(config, rank):
    # Use a short private directory: AF_UNIX paths are limited to 108 bytes on Linux.
    identity = (replica_id(config), config.kv_transfer_config.kv_role)
    root = Path("/tmp") / f"vllm-hsp-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise PermissionError("Unsafe HiSparse control directory")
    return str(root / f"{sha256(repr(identity).encode()).hexdigest()[:32]}-{rank}.sock")


def _remaining(deadline):
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError("HiSparse rank round trip expired")
    return left


def _read(sock, deadline):
    def exact(n):
        data = bytearray()
        while len(data) < n:
            sock.settimeout(_remaining(deadline))
            part = sock.recv(n - len(data))
            if not part:
                raise ConnectionError("HiSparse rank disconnected")
            data.extend(part)
        return data

    (size,) = _HEADER.unpack(exact(_HEADER.size))
    if size > _MAX_MESSAGE:
        raise ValueError("Oversized HiSparse RPC")
    return json.loads(exact(size))


def _write(sock, value, deadline):
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > _MAX_MESSAGE:
        raise ValueError("Oversized HiSparse RPC")
    sock.settimeout(_remaining(deadline))
    sock.sendall(_HEADER.pack(len(data)) + data)


class RankServer:
    """Serialize grants and their aborts even when the requesting scheduler times out."""

    def __init__(self, path, handlers):
        self.incarnation = uuid4().hex
        self.handlers = handlers
        self.stop = Event()
        self.sock = socket.socket(socket.AF_UNIX)
        self.path = path
        try:
            self.sock.bind(path)
            self.sock.listen()
            self.sock.settimeout(0.1)
            self.thread = Thread(target=self._serve, name="HiSparseRank", daemon=True)
            self.thread.start()
        except BaseException:
            self.sock.close()
            raise

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except TimeoutError:
                continue
            with conn:
                try:
                    epoch, method, args, deadline = _read(conn, monotonic() + 5)
                    _remaining(deadline)
                    if method == "hello":
                        result = self.incarnation
                    elif epoch != self.incarnation:
                        raise RuntimeError("Stale HiSparse worker session")
                    else:
                        result = self.handlers[method](*args, deadline=deadline)
                    reply = (True, result)
                except TimeoutError as exc:
                    # R2 retries and reconciles an uncertain result by generation.
                    reply = (None, str(exc))
                except Exception as exc:
                    reply = (False, str(exc))
                # A late reservation is reconciled by generation on abort.
                with suppress(OSError):
                    _write(conn, reply, monotonic() + 2)

    def close(self):
        if not self.stop.is_set():
            self.stop.set()
            self.thread.join()
            self.sock.close()
            Path(self.path).unlink(missing_ok=True)


class RankClient:
    def __init__(self, path, *, epoch=None):
        self.path = path
        self.epoch = epoch
        if epoch is None:
            self.epoch = self.call("hello", deadline=monotonic() + 5)

    def call(self, method, *args, deadline):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(_remaining(deadline))
            sock.connect(self.path)
            _write(sock, (self.epoch, method, args, deadline), deadline)
            ok, value = _read(sock, deadline)
        if ok is None:
            raise TimeoutError(value)
        if not ok:
            raise RuntimeError(f"HiSparse {method} failed: {value}")
        return value


class ReplicatedScheduler(HostViewProvider):
    """Only rank zero allocates, borrows and owns Store references."""

    call_timeout_s = 1.0

    def __init__(self, clients):
        self.clients = clients
        self.closed = False
        self.attempt = None
        specs = [c.call("describe", deadline=monotonic() + 5) for c in clients]
        if not specs or any(spec != specs[0] for spec in specs):
            raise ValueError("Different Host windows or layouts across HiSparse ranks")
        self.description = specs[0]

    def reserve_blocks(self, block_ids, generation, deadline):
        result = self.reserve_blocks_with_views(block_ids, generation, deadline, candidates={})
        return HostPoolReservation.MAPPED if isinstance(result, dict) else result

    def reserve_blocks_with_views(self, block_ids, generation, deadline, *, candidates):
        if self.closed:
            raise RuntimeError("HiSparse rank group unavailable")
        keys = []
        for i, ref in candidates.items():
            key = ref.key.decode()
            if page_ref(key) != ref:
                raise ValueError("Stale Host page reference")
            keys.append((i, key))
        self.attempt = (generation, block_ids)
        state, rows = self.clients[0].call("reserve", block_ids, generation, keys, deadline=deadline)
        if state != HostPoolReservation.MAPPED.name:
            return HostPoolReservation[state]
        for peer in self.clients[1:]:
            peer.call("attach", rows, generation, self.clients[0].epoch, deadline=deadline)
        return {row[0]: candidates[row[0]] for row in rows if row[-1]}

    def abort_reservation(self, generation, *, may_be_live, deadline):
        if not self.attempt or generation != self.attempt[0]:
            return
        if may_be_live:
            self.closed = True
            return
        self.release_blocks(tuple((i, generation) for i in self.attempt[1]), deadline=deadline)
        self.attempt = None

    def release_blocks(self, block_bindings, *, deadline):
        if self.closed:
            raise RuntimeError("Cannot release a quarantined rank group")
        # Followers must forget the generation before its owner can release it.
        for peer in reversed(self.clients):
            peer.call("release", block_bindings, deadline=deadline)

    def close(self):
        self.closed = True
