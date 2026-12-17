"""The unix-socket export of CP2 Engram host shards: the fds sent over it map the
host's GPU memory read-write, so only same-uid peers on a private path get them."""

import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.layers import engram_cp2
from sglang.srt.layers.engram_cp2 import Cp2Host, Cp2ShardInfo, _recv_header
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


if __name__ == "__main__":
    unittest.main()
