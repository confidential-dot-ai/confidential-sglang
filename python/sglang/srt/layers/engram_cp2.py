"""2-bit CP Engram tables kept in the GPU memory of host workers, read over NVLink.

Hosts (SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD="k/n", e.g. the prefill workers of a PD
pair) copy row shard k of n of every CP2 table into exportable device memory and
export it as a POSIX fd on a unix socket. Readers (SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS=n,
e.g. the decode TP ranks) map every host's shard and decode rows in place
(engram_cp2_gather_peer), so one copy of the tables serves every worker on the host and
the readers spend none of their own memory on them. A POSIX fd reaches a reader whose
CUDA_VISIBLE_DEVICES excludes the host's GPU.

The tables come from SGLANG_DSV41_ENGRAM_CP2_DIR: cp2_index.json lists each layer's
row shards (safetensors with `layers.{L}.engram.embed.cp2_codes` uint16 [rows, dim // 8]
and `...cp2_scale` bf16 [rows]), and cp2_tlut.safetensors holds the [512, 2] lookup
table. A host shard in device memory is the codes of its rows followed by their scales.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import stat
import struct
import threading
import time
from pathlib import Path
from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.embeddings.engram_cp2 import (
    CP2_TLUT_ROWS,
    cp2_code_bytes,
    engram_cp2_gather_peer,
)
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

CP2_FORMAT = "cp2-hyb-L16-K2-V2-Q9-tailbiting"
# Rows copied to the GPU per step while a host loads its shard.
_LOAD_CHUNK_ROWS = 1 << 20


class Cp2ShardInfo(msgspec.Struct, frozen=True):
    layer_id: int
    row_start: int
    rows: int
    size: int


class _Cp2Header(msgspec.Struct, frozen=True):
    format: str
    shard: int
    num_shards: int
    dim: int
    layers: list[Cp2ShardInfo]


def cp2_read_shards() -> int:
    return envs.SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS.get()


def cp2_host_shard() -> Optional[tuple[int, int]]:
    """(k, n) when this worker hosts CP2 shard k of n, else None."""
    raw = envs.SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD.get()
    if not raw:
        return None
    k, n = (int(x) for x in raw.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD={raw!r}: need 0 <= k < n")
    return k, n


def cp2_shard_range(num_rows: int, shard: int, num_shards: int) -> tuple[int, int]:
    return num_rows * shard // num_shards, num_rows * (shard + 1) // num_shards


def _table_dir() -> Path:
    raw = envs.SGLANG_DSV41_ENGRAM_CP2_DIR.get()
    if not raw:
        raise ValueError("CP2 Engram tables need SGLANG_DSV41_ENGRAM_CP2_DIR")
    return Path(raw)


def _socket_dir() -> Path:
    return Path(envs.SGLANG_DSV41_ENGRAM_CP2_SOCKET_DIR.get())


def _socket_path(shard: int) -> Path:
    return _socket_dir() / f"host{shard}.sock"


def _check_private(path: Path, is_kind, kind: str) -> None:
    """Refuse a socket path another user could have planted or can reach: the fds
    sent over it map this host's GPU memory read-write."""
    st = os.lstat(path)
    if not is_kind(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(
            f"engram cp2: {path} must be a {kind} owned by uid {os.getuid()} with no "
            f"group or other access (uid {st.st_uid}, mode {oct(st.st_mode)})"
        )


def _peer_uid(conn: socket.socket) -> int:
    # struct ucred {pid_t pid; uid_t uid; gid_t gid;} (Linux).
    creds = conn.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
    )
    return struct.unpack("3i", creds)[1]


def load_cp2_index(directory: Path) -> dict:
    index = json.loads((directory / "cp2_index.json").read_text())
    if index.get("format") != CP2_FORMAT:
        raise ValueError(
            f"{directory}/cp2_index.json: format {index.get('format')!r}, "
            f"expected {CP2_FORMAT!r}"
        )
    return index


def load_cp2_tlut(directory: Path, device) -> torch.Tensor:
    from safetensors.torch import load_file

    tlut = load_file(str(directory / "cp2_tlut.safetensors"))["cp2_tlut"]
    if tlut.shape != (CP2_TLUT_ROWS, 2):
        raise ValueError(f"cp2_tlut: shape {tuple(tlut.shape)}, expected (512, 2)")
    return tlut.to(device=device, dtype=torch.float32).contiguous()


def _layer_entry(index: dict, layer_id: int, num_rows: int, dim: int) -> dict:
    entry = index["layers"].get(str(layer_id))
    if entry is None:
        raise ValueError(f"cp2_index.json has no layer {layer_id}")
    if entry["rows"] != num_rows or entry["dim"] != dim:
        raise ValueError(
            f"CP2 layer {layer_id} is {entry['rows']} x {entry['dim']}, "
            f"the model's table {num_rows} x {dim}"
        )
    return entry


def _copy_rows(
    directory: Path,
    entry: dict,
    start: int,
    end: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Copy global rows [start, end) of a layer from its shard files into the device
    views `codes` ([end - start, words] uint16) and `scales` ([end - start] bf16)."""
    from safetensors import safe_open

    prefix = entry["tensor_prefix"]
    for shard in entry["shards"]:
        lo, hi = max(start, shard["row_start"]), min(end, shard["row_end"])
        if lo >= hi:
            continue
        with safe_open(str(directory / shard["file"]), framework="pt") as f:
            code_slice = f.get_slice(prefix + "cp2_codes")
            scale_slice = f.get_slice(prefix + "cp2_scale")
            for a in range(lo, hi, _LOAD_CHUNK_ROWS):
                b = min(hi, a + _LOAD_CHUNK_ROWS)
                src = slice(a - shard["row_start"], b - shard["row_start"])
                codes[a - start : b - start].copy_(code_slice[src])
                scales[a - start : b - start].copy_(scale_slice[src])


class _HostShard:
    """One layer's CP2 row shard in exportable device memory (CUDA VMM, POSIX fd)."""

    def __init__(
        self, directory: Path, entry: dict, layer_id: int, dim: int, k: int, n: int
    ):
        from sglang.srt.utils.cuda_vmm_utils import (
            VmmReservation,
            _get_cuda_driver,
            align_up,
            get_allocation_granularity,
            make_device_allocation_prop,
            tensor_from_pointer,
        )

        drv = _get_cuda_driver()
        self.layer_id = layer_id
        self.row_start, row_end = cp2_shard_range(entry["rows"], k, n)
        self.rows = row_end - self.row_start
        device_id = torch.cuda.current_device()
        code_bytes = cp2_code_bytes(dim)
        nbytes = self.rows * (code_bytes + 2)
        posix_fd = (
            drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        prop = make_device_allocation_prop(device_id, handle_types=int(posix_fd))
        gran = get_allocation_granularity(prop)
        self.size = align_up(max(1, nbytes), gran)
        self._reservation = VmmReservation(self.size, prop, device_id, alignment=gran)
        self.handle = self._reservation.map(0, self.size, retain_handle=True)
        raw = tensor_from_pointer(
            self._reservation.base, self.size, device_id=device_id
        )
        codes = (
            raw[: self.rows * code_bytes].view(torch.uint16).view(self.rows, dim // 8)
        )
        scales = raw[self.rows * code_bytes : nbytes].view(torch.bfloat16)
        _copy_rows(directory, entry, self.row_start, row_end, codes, scales)
        torch.cuda.synchronize()

    def info(self) -> Cp2ShardInfo:
        return Cp2ShardInfo(
            layer_id=self.layer_id,
            row_start=self.row_start,
            rows=self.rows,
            size=self.size,
        )

    def export_fd(self) -> int:
        from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver, check_drv

        drv = _get_cuda_driver()
        posix_fd = (
            drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        return int(
            check_drv(
                drv.cuMemExportToShareableHandle(self.handle, posix_fd, 0),
                f"cuMemExportToShareableHandle(cp2 layer {self.layer_id})",
            )
        )


class Cp2Host:
    """This process's CP2 host shards; serves them once every Engram layer is in."""

    def __init__(self, k: int, n: int, dim: int, expected_layers: int):
        self.k, self.n, self.dim = k, n, dim
        self.expected_layers = expected_layers
        self.directory = _table_dir()
        self.index = load_cp2_index(self.directory)
        self.shards: dict[int, _HostShard] = {}
        self._server: Optional[socket.socket] = None

    def add_layer(self, layer_id: int, num_rows: int) -> None:
        if layer_id in self.shards:
            return
        t0 = time.perf_counter()
        entry = _layer_entry(self.index, layer_id, num_rows, self.dim)
        shard = _HostShard(self.directory, entry, layer_id, self.dim, self.k, self.n)
        self.shards[layer_id] = shard
        logger.info(
            "engram cp2 host: layer %d rows [%d, %d), %.2f GiB in %.1f s",
            layer_id,
            shard.row_start,
            shard.row_start + shard.rows,
            shard.size / 2**30,
            time.perf_counter() - t0,
        )
        if len(self.shards) == self.expected_layers:
            self._serve()

    def _serve(self) -> None:
        header = _Cp2Header(
            format=CP2_FORMAT,
            shard=self.k,
            num_shards=self.n,
            dim=self.dim,
            layers=[s.info() for _, s in sorted(self.shards.items())],
        )
        payload = msgspec.json.encode(header)
        fds = [s.export_fd() for _, s in sorted(self.shards.items())]
        path = _socket_path(self.k)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _check_private(path.parent, stat.S_ISDIR, "directory")
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.unlink(missing_ok=True)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(tmp))
        os.chmod(tmp, 0o600)
        server.listen(16)
        # Readers poll for the final name, so they only connect once it listens.
        os.replace(tmp, path)
        self._server = server
        message = len(payload).to_bytes(8, "little") + payload

        def accept_loop() -> None:
            while True:
                try:
                    conn, _ = server.accept()
                    with conn:
                        if (uid := _peer_uid(conn)) != os.getuid():
                            logger.warning("engram cp2 host: refused uid %d", uid)
                            continue
                        socket.send_fds(conn, [message], fds)
                except OSError as e:
                    if server.fileno() == -1:
                        return
                    # One broken reader must not stop the export for the rest.
                    logger.warning("engram cp2 host: reader handshake failed: %s", e)

        threading.Thread(
            target=accept_loop, name="engram-cp2-host", daemon=True
        ).start()
        logger.info("engram cp2 host: shard %d/%d serving on %s", self.k, self.n, path)


_host: Optional[Cp2Host] = None


def cp2_host_add_layer(
    layer_id: int, num_rows: int, dim: int, expected_layers: int
) -> None:
    """Load this worker's shard of one layer; the last layer starts the export."""
    global _host
    k, n = cp2_host_shard()
    if _host is None:
        _host = Cp2Host(k, n, dim, expected_layers)
    _host.add_layer(layer_id, num_rows)


def _read_header(conn: socket.socket, path: Path) -> tuple[_Cp2Header, list[int]]:
    data, fds = b"", []
    try:
        while len(data) < 8 or len(data) < 8 + int.from_bytes(data[:8], "little"):
            chunk, got, _, _ = socket.recv_fds(conn, 1 << 20, 64)
            fds += got
            if not chunk:
                raise ConnectionError(f"engram cp2: {path} closed mid-header")
            data += chunk
        n = int.from_bytes(data[:8], "little")
        return msgspec.json.decode(data[8 : 8 + n], type=_Cp2Header), fds
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


def _recv_header(shard: int, timeout_s: float) -> tuple[_Cp2Header, list[int]]:
    path = _socket_path(shard)
    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while True:
        try:
            _check_private(path.parent, stat.S_ISDIR, "directory")
            _check_private(path, stat.S_ISSOCK, "socket")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(max(10.0, deadline - time.monotonic()))
                conn.connect(str(path))
                if (uid := _peer_uid(conn)) != os.getuid():
                    raise PermissionError(f"engram cp2: {path} is served by uid {uid}")
                return _read_header(conn, path)
        except (FileNotFoundError, ConnectionRefusedError):
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError(
                    f"engram cp2: host shard {shard} did not publish {path} "
                    f"within {timeout_s:.0f} s"
                ) from None
            if now - last_log > 60:
                logger.info(
                    "engram cp2 reader: waiting for host shard %d at %s", shard, path
                )
                last_log = now
            time.sleep(1.0)


class _Reader:
    """Every host shard mapped into this process (one connection per host)."""

    def __init__(self, num_shards: int, dim: int):
        from sglang.srt.utils.cuda_vmm_utils import import_and_map_alloc

        timeout = envs.SGLANG_DSV41_ENGRAM_CP2_CONNECT_TIMEOUT_S.get()
        device_id = torch.cuda.current_device()
        self.layers: dict[int, list[tuple[Cp2ShardInfo, int]]] = {}
        for k in range(num_shards):
            header, fds = _recv_header(k, timeout)
            try:
                if (header.format, header.shard, header.num_shards, header.dim) != (
                    CP2_FORMAT,
                    k,
                    num_shards,
                    dim,
                ):
                    raise ValueError(f"engram cp2: host shard {k} sent {header}")
                if len(fds) != len(header.layers):
                    raise ValueError(f"engram cp2: host shard {k} sent {len(fds)} fds")
                row_bytes = cp2_code_bytes(dim) + 2
                for info in header.layers:
                    if info.size < info.rows * row_bytes:
                        raise ValueError(f"engram cp2: host shard {k} sent {info}")
                for info, fd in zip(header.layers, fds):
                    base = import_and_map_alloc(
                        None, fd, info.size, device_id, use_fabric=False, peer_rank=k
                    )
                    self.layers.setdefault(info.layer_id, []).append((info, base))
            finally:
                for fd in fds:
                    os.close(fd)
        logger.info(
            "engram cp2 reader: mapped %d host shards, layers %s",
            num_shards,
            sorted(self.layers),
        )


_reader: Optional[_Reader] = None


class Cp2PeerTable:
    """A reader's view of one layer: every host shard of it, decoded in place."""

    def __init__(self, layer_id: int, num_rows: int, dim: int):
        self.layer_id = layer_id
        self.num_rows = num_rows
        self.dim = dim
        self.num_shards = cp2_read_shards()
        directory = _table_dir()
        _layer_entry(load_cp2_index(directory), layer_id, num_rows, dim)
        self.tlut = load_cp2_tlut(
            directory, torch.device("cuda", torch.cuda.current_device())
        )
        self.code_bias: Optional[torch.Tensor] = None
        self.scale_bias: Optional[torch.Tensor] = None
        self.starts: Optional[torch.Tensor] = None

    @property
    def ready(self) -> bool:
        return self.starts is not None

    def connect(self, label: str) -> None:
        """Map every host's shard of this layer; waits until the hosts publish."""
        global _reader
        if self.ready:
            return
        if _reader is None:
            _reader = _Reader(self.num_shards, self.dim)
        shards = sorted(
            _reader.layers.get(self.layer_id, []), key=lambda s: s[0].row_start
        )
        expect = 0
        for info, _ in shards:
            if info.row_start != expect:
                raise ValueError(
                    f"engram cp2 {label}: host shards leave rows [{expect}, "
                    f"{info.row_start}) uncovered"
                )
            expect = info.row_start + info.rows
        if expect != self.num_rows:
            raise ValueError(
                f"engram cp2 {label}: host shards cover {expect} of {self.num_rows} rows"
            )
        padded = 1 << max(0, (len(shards) - 1).bit_length())
        code_bytes = cp2_code_bytes(self.dim)
        int64_max = torch.iinfo(torch.int64).max
        starts, code_bias, scale_bias = [], [], []
        for info, base in shards:
            starts.append(info.row_start)
            code_bias.append(base - info.row_start * code_bytes)
            scale_bias.append(base + info.rows * code_bytes - info.row_start * 2)
        starts += [int64_max] * (padded - len(shards))
        code_bias += [0] * (padded - len(shards))
        scale_bias += [0] * (padded - len(shards))
        device = self.tlut.device
        self.code_bias = torch.tensor(code_bias, dtype=torch.int64, device=device)
        self.scale_bias = torch.tensor(scale_bias, dtype=torch.int64, device=device)
        self.starts = torch.tensor(starts, dtype=torch.int64, device=device)
        logger.info("engram cp2 reader %s: %d shards over NVLink", label, len(shards))

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1, indices.shape[-1])
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        out = torch.empty(
            *flat.shape, self.dim, dtype=torch.bfloat16, device=indices.device
        )
        engram_cp2_gather_peer(
            flat,
            out,
            self.code_bias,
            self.scale_bias,
            self.starts,
            self.tlut,
            self.dim,
        )
        return out.view(*indices.shape, self.dim)
