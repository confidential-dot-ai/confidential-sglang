"""2-bit CP Engram tables kept in the GPU memory of host workers, read over NVLink.

Hosts (SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD="k/n", e.g. the prefill workers of a PD
pair) copy row shard k of n of every CP2 table into exportable device memory and
export it as a POSIX fd on a unix socket. Readers (SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS=n,
e.g. the decode TP ranks) map every host's shard and decode rows in place
(engram_cp2_gather_peer), so one copy of the tables serves every worker on the host and
the readers spend none of their own memory on them. A POSIX fd reaches a reader whose
CUDA_VISIBLE_DEVICES excludes the host's GPU.

cp2_index.json lists each layer's row shards (safetensors with
`layers.{L}.engram.embed.cp2_codes` uint16 [rows, dim // 8] and `...cp2_scale` bf16
[rows]), and cp2_tlut.safetensors holds the [512, 2] lookup table. A host shard in
device memory is the codes of its rows followed by their scales.

Two sources of tables:
- A CP2 checkpoint (quantization_config.engram_embed_quant = "cp2") ships them in the
  model directory in place of the fp8 `engram.embed` tensors. Every worker looks its
  rows up in CP2: a host also reads the other hosts' shards (its own in place), and a
  worker with neither role keeps the whole table in its own GPU memory.
- With an fp8 checkpoint, SGLANG_DSV41_ENGRAM_CP2_DIR names them; hosts keep looking up
  in their fp8 tables and only readers use CP2.
SGLANG_DSV41_ENGRAM_CP2_DIR, when set, overrides the model directory in both cases.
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


def cp2_hosts_tp_shards() -> bool:
    """SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD=tp: each TP rank of this worker hosts
    shard tp_rank of tp_size and reads the other ranks' shards in place (the
    upstream TP peer-shard layout, #46180, with CP2 rows)."""
    return envs.SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD.get() == "tp"


def cp2_host_shard() -> Optional[tuple[int, int]]:
    """(k, n) when this worker hosts CP2 shard k of n, else None."""
    raw = envs.SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD.get()
    if not raw:
        return None
    if raw == "tp":
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().tp_rank, get_parallel().tp_size
    k, n = (int(x) for x in raw.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD={raw!r}: need 0 <= k < n")
    return k, n


def cp2_shard_range(num_rows: int, shard: int, num_shards: int) -> tuple[int, int]:
    return num_rows * shard // num_shards, num_rows * (shard + 1) // num_shards


def cp2_table_dir(checkpoint_dir: Optional[str] = None) -> Path:
    """SGLANG_DSV41_ENGRAM_CP2_DIR, else the CP2 checkpoint's own directory."""
    raw = envs.SGLANG_DSV41_ENGRAM_CP2_DIR.get() or checkpoint_dir
    if not raw:
        raise ValueError("CP2 Engram tables need SGLANG_DSV41_ENGRAM_CP2_DIR")
    path = Path(raw)
    if not (path / "cp2_index.json").is_file():
        raise ValueError(f"engram cp2: {path} has no cp2_index.json")
    return path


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


def _load_device_rows(
    raw: torch.Tensor, directory: Path, entry: dict, start: int, end: int, dim: int
) -> None:
    """Fill the device byte buffer `raw` with global rows [start, end) of a layer:
    their codes, then their bf16 scales (the layout engram_cp2_gather_peer reads)."""
    rows = end - start
    code_bytes = cp2_code_bytes(dim)
    codes = raw[: rows * code_bytes].view(torch.uint16).view(rows, dim // 8)
    scales = raw[rows * code_bytes : rows * (code_bytes + 2)].view(torch.bfloat16)
    _copy_rows(directory, entry, start, end, codes, scales)
    torch.cuda.synchronize()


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
        self.base = self._reservation.base
        raw = tensor_from_pointer(self.base, self.size, device_id=device_id)
        _load_device_rows(raw, directory, entry, self.row_start, row_end, dim)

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

    def __init__(self, k: int, n: int, dim: int, expected_layers: int, directory: Path):
        self.k, self.n, self.dim = k, n, dim
        self.expected_layers = expected_layers
        self.directory = directory
        self.index = load_cp2_index(self.directory)
        self.shards: dict[int, _HostShard] = {}
        self._server: Optional[socket.socket] = None
        # This host's own CP2 tables: mapped only once it serves, since mapping waits
        # for every host and a host serves only after all its layers are loaded.
        self.pending: list[tuple["Cp2Table", str]] = []

    @property
    def serving(self) -> bool:
        return self._server is not None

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
    layer_id: int, num_rows: int, dim: int, expected_layers: int, directory: Path
) -> Cp2Host:
    """Load this worker's shard of one layer; the last layer starts the export."""
    global _host
    k, n = cp2_host_shard()
    if _host is None:
        _host = Cp2Host(k, n, dim, expected_layers, directory)
    _host.add_layer(layer_id, num_rows)
    return _host


def cp2_finish_layer(
    *,
    table: Optional["Cp2Table"],
    layer_id: int,
    num_rows: int,
    dim: int,
    expected_layers: int,
    directory: Optional[Path],
    label: str,
) -> None:
    """After one Engram layer loads: host its shard (when this worker is a host) and
    make its CP2 table, if it has one, ready to look up."""
    if cp2_host_shard() is not None:
        host = cp2_host_add_layer(layer_id, num_rows, dim, expected_layers, directory)
        if table is not None:
            host.pending.append((table, label))
        if host.serving:
            for pending, pending_label in host.pending:
                pending.connect(pending_label, own=host.shards[pending.layer_id])
            host.pending.clear()
    elif table is not None:
        table.load(label)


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
    """Every host shard mapped into this process (one connection per host), but
    `own_shard`, which this process hosts and reads in place."""

    def __init__(self, num_shards: int, dim: int, own_shard: Optional[int] = None):
        from sglang.srt.utils.cuda_vmm_utils import import_and_map_alloc

        timeout = envs.SGLANG_DSV41_ENGRAM_CP2_CONNECT_TIMEOUT_S.get()
        device_id = torch.cuda.current_device()
        self.layers: dict[int, list[tuple[Cp2ShardInfo, int]]] = {}
        for k in range(num_shards):
            if k == own_shard:
                continue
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


class Cp2Table:
    """One layer's CP2 table as this worker looks it up: every host shard of it, read
    in place over NVLink (`num_shards` > 0), or the whole table in this worker's own
    GPU memory (`num_shards` 0)."""

    def __init__(
        self, layer_id: int, num_rows: int, dim: int, directory: Path, num_shards: int
    ):
        self.layer_id = layer_id
        self.num_rows = num_rows
        self.dim = dim
        self.num_shards = num_shards
        self.directory = directory
        self._entry = _layer_entry(load_cp2_index(directory), layer_id, num_rows, dim)
        self.tlut = load_cp2_tlut(
            directory, torch.device("cuda", torch.cuda.current_device())
        )
        self._local: Optional[torch.Tensor] = None
        self.code_bias: Optional[torch.Tensor] = None
        self.scale_bias: Optional[torch.Tensor] = None
        self.starts: Optional[torch.Tensor] = None

    @property
    def ready(self) -> bool:
        return self.starts is not None

    def load(self, label: str) -> None:
        """Read the hosts' shards, or with no hosts load the whole table here."""
        if self.num_shards:
            self.connect(label)
            return
        t0 = time.perf_counter()
        nbytes = self.num_rows * (cp2_code_bytes(self.dim) + 2)
        self._local = torch.empty(nbytes, dtype=torch.uint8, device=self.tlut.device)
        _load_device_rows(
            self._local, self.directory, self._entry, 0, self.num_rows, self.dim
        )
        self._bind(label, [(0, self.num_rows, self._local.data_ptr())])
        logger.info(
            "engram cp2 %s: whole table on this GPU, %.2f GiB in %.1f s",
            label,
            nbytes / 2**30,
            time.perf_counter() - t0,
        )

    def connect(self, label: str, own: Optional[_HostShard] = None) -> None:
        """Map every host's shard of this layer; waits until the hosts publish.
        `own` is this worker's hosted shard, read in place."""
        global _reader
        if self.ready:
            return
        own_shard = cp2_host_shard()[0] if own is not None else None
        if _reader is None:
            _reader = _Reader(self.num_shards, self.dim, own_shard=own_shard)
        sources = [
            (info.row_start, info.rows, base)
            for info, base in _reader.layers.get(self.layer_id, [])
        ]
        if own is not None:
            sources.append((own.row_start, own.rows, own.base))
        self._bind(label, sources)
        logger.info("engram cp2 %s: %d shards over NVLink", label, len(sources))

    def _bind(self, label: str, sources: list[tuple[int, int, int]]) -> None:
        """Address rows through `sources`: (first global row, rows, base address of
        that shard's codes-then-scales buffer), which must tile [0, num_rows)."""
        sources = sorted(sources)
        expect = 0
        for row_start, rows, _ in sources:
            if row_start != expect:
                raise ValueError(
                    f"engram cp2 {label}: shards leave rows [{expect}, "
                    f"{row_start}) uncovered"
                )
            expect = row_start + rows
        if expect != self.num_rows:
            raise ValueError(
                f"engram cp2 {label}: shards cover {expect} of {self.num_rows} rows"
            )
        padded = 1 << max(0, (len(sources) - 1).bit_length())
        code_bytes = cp2_code_bytes(self.dim)
        int64_max = torch.iinfo(torch.int64).max
        starts, code_bias, scale_bias = [], [], []
        for row_start, rows, base in sources:
            starts.append(row_start)
            code_bias.append(base - row_start * code_bytes)
            scale_bias.append(base + rows * code_bytes - row_start * 2)
        starts += [int64_max] * (padded - len(sources))
        code_bias += [0] * (padded - len(sources))
        scale_bias += [0] * (padded - len(sources))
        device = self.tlut.device
        self.code_bias = torch.tensor(code_bias, dtype=torch.int64, device=device)
        self.scale_bias = torch.tensor(scale_bias, dtype=torch.int64, device=device)
        self.starts = torch.tensor(starts, dtype=torch.int64, device=device)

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
