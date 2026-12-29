"""CP2 Engram tables: the unix-socket export of host shards (the fds sent over it map
the host's GPU memory read-write, so only same-uid peers on a private path get them),
and how a CP2 checkpoint's workers find their rows."""

import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import engram, engram_cp2
from sglang.srt.layers.engram_cp2 import (
    Cp2Host,
    Cp2ShardInfo,
    Cp2Table,
    _recv_header,
    cp2_finish_layer,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_host(backing: Path) -> Cp2Host:
    host = Cp2Host.__new__(Cp2Host)
    host.k, host.n, host.dim = 0, 1, 256
    host._server = None
    info = Cp2ShardInfo(layer_id=1, row_start=0, rows=4, size=4 * (64 + 2))
    host.shards = {
        1: SimpleNamespace(
            info=lambda: info, export_fd=lambda: os.open(backing, os.O_RDONLY)
        )
    }
    return host


class TestEngramCp2Export(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.backing = self.root / "shard.bin"
        self.backing.write_bytes(b"\0" * 264)
        self.sock_dir = self.root / "sock"
        override = envs.SGLANG_DSV41_ENGRAM_CP2_SOCKET_DIR.override(str(self.sock_dir))
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)

    def _serve(self) -> Cp2Host:
        host = _fake_host(self.backing)
        host._serve()
        self.addCleanup(host._server.close)
        return host

    def test_a_directory_others_can_write_fails_closed(self):
        """A pre-created socket directory with group/other access must make the host
        and the reader refuse, not wait or hand over the fds."""
        self.sock_dir.mkdir()
        os.chmod(self.sock_dir, 0o777)
        with self.assertRaises(PermissionError):
            _fake_host(self.backing)._serve()
        with self.assertRaises(PermissionError):
            _recv_header(0, timeout_s=5)

    def test_host_keeps_serving_after_a_broken_reader(self):
        """A reader that fails mid-handshake must not stop the host from serving the
        readers after it (they would otherwise hang until the connect timeout)."""
        real_peer_uid = engram_cp2._peer_uid
        failed = threading.Event()

        def peer_uid(conn):
            if (
                threading.current_thread().name == "engram-cp2-host"
                and not failed.is_set()
            ):
                failed.set()
                raise ConnectionResetError("reader went away")
            return real_peer_uid(conn)

        with patch.object(engram_cp2, "_peer_uid", side_effect=peer_uid):
            self._serve()
            path = self.sock_dir / "host0.sock"
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as broken:
                broken.connect(str(path))
            header, fds = _recv_header(0, timeout_s=10)

        self.assertTrue(failed.is_set())
        self.assertEqual([info.layer_id for info in header.layers], [1])
        self.assertEqual(len(fds), 1)
        self.assertEqual(os.fstat(fds[0]).st_ino, os.stat(self.backing).st_ino)
        for fd in fds:
            os.close(fd)


class _FakeTable:
    def __init__(self, layer_id):
        self.layer_id = layer_id
        self.calls = []

    def connect(self, label, own=None):
        self.calls.append(("connect", label, own))

    def load(self, label):
        self.calls.append(("load", label))


class TestEngramCp2Checkpoint(unittest.TestCase):
    def test_a_host_maps_its_tables_only_once_it_serves(self):
        """Mapping waits for every host and a host serves only after its last layer:
        a host that maps a table before then deadlocks with the other hosts."""
        host = SimpleNamespace(pending=[], shards={}, serving=False)

        def add_layer(layer_id, num_rows, dim, expected_layers, directory):
            host.shards[layer_id] = f"shard-{layer_id}"
            host.serving = len(host.shards) == expected_layers
            return host

        tables = {1: _FakeTable(1), 14: _FakeTable(14)}
        with (
            patch.object(engram_cp2, "cp2_host_shard", return_value=(0, 2)),
            patch.object(engram_cp2, "cp2_host_add_layer", side_effect=add_layer),
        ):
            for layer_id in (1, 14):
                if layer_id == 14:
                    self.assertEqual(tables[1].calls, [])
                cp2_finish_layer(
                    table=tables[layer_id],
                    layer_id=layer_id,
                    num_rows=8,
                    dim=256,
                    expected_layers=2,
                    directory=Path("/t"),
                    label=f"layer {layer_id}",
                )
        for layer_id, table in tables.items():
            self.assertEqual(
                table.calls, [("connect", f"layer {layer_id}", f"shard-{layer_id}")]
            )
        self.assertEqual(host.pending, [])
        # A worker with no host role reads (or loads) as soon as the layer is in.
        reader = _FakeTable(1)
        with patch.object(engram_cp2, "cp2_host_shard", return_value=None):
            cp2_finish_layer(
                table=reader,
                layer_id=1,
                num_rows=8,
                dim=256,
                expected_layers=2,
                directory=Path("/t"),
                label="layer 1",
            )
        self.assertEqual(reader.calls, [("load", "layer 1")])

    def test_shard_addresses_resolve_global_rows_to_each_shards_own_bytes(self):
        """The gather kernel adds global_row * row bytes to a shard's bias: the bias must
        land global row r on byte (r - row_start) of that shard's codes and scales."""
        table = Cp2Table.__new__(Cp2Table)
        table.num_rows, table.dim = 10, 256
        table.tlut = torch.zeros(512, 2)
        code_bytes = 256 // 4
        own, peer = (6, 4, 1 << 40), (0, 6, 1 << 41)
        table._bind("layer 1", [own, peer])
        self.assertEqual(table.starts.tolist(), [0, 6])
        for (row_start, rows, base), code_bias, scale_bias in zip(
            (peer, own), table.code_bias.tolist(), table.scale_bias.tolist()
        ):
            for r in (row_start, row_start + rows - 1):
                self.assertEqual(
                    code_bias + r * code_bytes, base + (r - row_start) * code_bytes
                )
                self.assertEqual(
                    scale_bias + r * 2, base + rows * code_bytes + (r - row_start) * 2
                )
        with self.assertRaisesRegex(ValueError, "uncovered"):
            table._bind("layer 1", [own])

    def _table(self, num_shards):
        table = Cp2Table.__new__(Cp2Table)
        table.layer_id, table.num_rows, table.dim = 1, 10, 256
        table.num_shards, table.directory, table._entry = num_shards, Path("/t"), {}
        table.tlut, table.starts, table._local = torch.zeros(512, 2), None, None
        return table

    def test_a_worker_with_no_hosts_looks_up_in_its_own_copy(self):
        """num_shards 0: the whole table, codes then scales, is loaded here and bound."""
        table, loaded = self._table(num_shards=0), []
        with patch.object(
            engram_cp2, "_load_device_rows", side_effect=lambda *a: loaded.append(a)
        ):
            table.load("layer 1")
        ((raw, directory, _, start, end, dim),) = loaded
        self.assertEqual((directory, start, end, dim), (Path("/t"), 0, 10, 256))
        self.assertEqual(raw.numel(), 10 * (256 // 4 + 2))
        self.assertEqual(table.starts.tolist(), [0])
        self.assertEqual(table.code_bias.tolist(), [raw.data_ptr()])
        self.assertEqual(table.scale_bias.tolist(), [raw.data_ptr() + 10 * 64])

    def test_a_host_reads_its_own_shard_in_place_and_only_the_peers_sockets(self):
        """Waiting on its own socket would work but map its shard twice."""
        table, asked, peer_base = self._table(num_shards=2), [], 1 << 41

        def recv_header(k, timeout_s):
            asked.append(k)
            info = Cp2ShardInfo(layer_id=1, row_start=0, rows=5, size=5 * 66)
            header = engram_cp2._Cp2Header(
                format=engram_cp2.CP2_FORMAT,
                shard=k,
                num_shards=2,
                dim=256,
                layers=[info],
            )
            return header, [os.open(os.devnull, os.O_RDONLY)]

        own = SimpleNamespace(row_start=5, rows=5, base=1 << 40)
        with (
            patch.object(engram_cp2, "_reader", None),
            patch.object(engram_cp2, "cp2_host_shard", return_value=(1, 2)),
            patch.object(engram_cp2, "_recv_header", side_effect=recv_header),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch(
                "sglang.srt.utils.cuda_vmm_utils.import_and_map_alloc",
                return_value=peer_base,
            ),
        ):
            table.connect("layer 1", own=own)
        self.assertEqual(asked, [0])
        self.assertEqual(table.starts.tolist(), [0, 5])
        self.assertEqual(table.code_bias.tolist(), [peer_base, own.base - 5 * 64])

    def test_a_cp2_checkpoint_never_builds_fp8_tables(self):
        """Without fp8 tables in the checkpoint, every role must look up in CP2 and own
        no weight/scale parameters (the loader would expect fp8 tensors for them)."""
        made = []

        def table(layer_id, num_rows, dim, *, directory, num_shards):
            made.append(num_shards)
            return SimpleNamespace()

        def build():
            return engram.EngramEmbedding(
                12,
                256,
                1,
                column_bounds=(0, 12),
                cp2_checkpoint=True,
                num_engram_layers=2,
            )

        parallel = SimpleNamespace(tp_size=1, tp_rank=0)
        with (
            patch.object(engram, "get_parallel", return_value=parallel),
            patch.object(
                engram, "get_model", return_value=SimpleNamespace(model_path="/ckpt")
            ),
            patch.object(engram, "Cp2Table", side_effect=table),
            patch.object(
                engram, "cp2_table_dir", side_effect=lambda d: Path(d or "/env")
            ),
            envs.SGLANG_DSV41_ENGRAM_CPU_STAGING.override(False),
        ):
            for host, readers, shards in ((None, 0, 0), ("1/2", 0, 2), (None, 2, 2)):
                with (
                    self.subTest(host=host, readers=readers),
                    envs.SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD.override(host),
                    envs.SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS.override(readers),
                ):
                    embed = build()
                    self.assertEqual(made[-1], shards)
                    self.assertEqual(embed.cp2_dir, Path("/ckpt"))
                    self.assertEqual(list(embed.parameters()), [])
            with (
                envs.SGLANG_DSV41_ENGRAM_CPU_STAGING.override(True),
                self.assertRaisesRegex(ValueError, "SGLANG_DSV41_ENGRAM_CPU_STAGING"),
            ):
                build()


    def test_tp_hosted_shards_on_an_fp8_checkpoint(self):
        """SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD=tp on a TP2 worker of an fp8 checkpoint:
        rank r hosts shard r of 2 and looks every row up in CP2 (no fp8 tables);
        a fixed k/n host still needs TP1."""
        made = []

        def table(layer_id, num_rows, dim, *, directory, num_shards):
            made.append(num_shards)
            return SimpleNamespace()

        def build():
            return engram.EngramEmbedding(
                12, 256, 1, column_bounds=(0, 12), num_engram_layers=2
            )

        parallel = SimpleNamespace(tp_size=2, tp_rank=1)
        with (
            patch.object(engram, "get_parallel", return_value=parallel),
            patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ),
            patch.object(engram, "Cp2Table", side_effect=table),
            patch.object(
                engram, "cp2_table_dir", side_effect=lambda d: Path(d or "/env")
            ),
            envs.SGLANG_DSV41_ENGRAM_CPU_STAGING.override(False),
            envs.SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD.override("tp"),
        ):
            self.assertEqual(engram_cp2.cp2_host_shard(), (1, 2))
            embed = build()
            self.assertEqual(made, [2])
            self.assertEqual(embed.cp2_dir, Path("/env"))
            self.assertEqual(list(embed.parameters()), [])
            with (
                envs.SGLANG_DSV41_ENGRAM_CPU_STAGING.override(True),
                self.assertRaisesRegex(ValueError, "SGLANG_DSV41_ENGRAM_CPU_STAGING"),
            ):
                build()
            with (
                envs.SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD.override("1/2"),
                self.assertRaisesRegex(ValueError, "HOST_SHARD=tp"),
            ):
                build()


if __name__ == "__main__":
    unittest.main()
