from __future__ import annotations

import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import types
import time
import tracemalloc
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
FETCH = ROOT / "confidential/helpers/fetch_model.py"
GATE = ROOT / "confidential/helpers/wait_for_model.py"
REPOSITORY = "example/tiny"
REVISION = "9fb191250dd56d0ba7ec9785a025ed29c03d5998"
METADATA = ".model-lock-local-manifest.json"
FILES = {
    "config.json": b'{"model_type":"llama"}\n',
    "tokenizer_config.json": b'{"tokenizer_class":"LlamaTokenizer"}\n',
    "model.safetensors": b"weights" * 1000,
    "sub/extra.txt": b"nested\n",
}
LFS = {"model.safetensors"}


class FakeHub(http.server.BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    requests: list[str] = []
    # The HTTP statuses the next downloads of a file get, before it is served.
    failures: dict[str, list[int]] = {}
    ranged: list[tuple[str, int, int]] = []
    ranges = True
    # The next range of a file ends after this many bytes, before its Content-Length.
    cut: dict[str, int] = {}

    def do_GET(self) -> None:  # noqa: N802
        self.requests.append(self.path)
        name = self.path.rsplit("/resolve/" + REVISION + "/", 1)[-1]
        if self.failures.get(name):
            status = self.failures[name].pop(0)
            if status == 0:
                # A response that ends before its Content-Length (IncompleteRead).
                self.send_response(200)
                self.send_header("Content-Length", "1000000")
                self.end_headers()
                self.wfile.write(b"partial")
                self.close_connection = True
                return
            self.send_error(status)
            return
        tree = f"/api/models/{REPOSITORY}/tree/{REVISION}?recursive=true"
        prefix = f"/{REPOSITORY}/resolve/{REVISION}/"
        if self.path == tree:
            entries = [{"type": "directory", "path": "sub"}]
            for name, body in self.files.items():
                entry = {"type": "file", "path": name, "size": len(body), "oid": "0" * 40}
                if name in LFS:
                    entry["lfs"] = {"oid": hashlib.sha256(body).hexdigest(), "size": len(body)}
                entries.append(entry)
            body = json.dumps(entries).encode()
        elif self.path.startswith(prefix) and self.path[len(prefix):] in self.files:
            body = self.files[self.path[len(prefix):]]
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            if match and self.ranges:
                start, end = int(match.group(1)), int(match.group(2))
                self.ranged.append((self.path[len(prefix):], start, end))
                part = body[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{start + len(part) - 1}/{len(body)}")
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                cut = self.cut.pop(self.path[len(prefix):], None)
                self.close_connection = cut is not None
                self.wfile.write(part[:cut])
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


class FetchModelTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeHub.files = dict(FILES)
        FakeHub.requests = []
        FakeHub.failures = {}
        FakeHub.ranged = []
        FakeHub.ranges = True
        FakeHub.cut = {}
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.cache = self.base / "cache"
        self.cache.mkdir()
        self.manifest = self.base / "manifest.json"
        result = self.fetch_model("manifest", "--repository", REPOSITORY, "--revision", REVISION)
        self.assertEqual(0, result.returncode, result.stderr)
        self.manifest.write_bytes(result.stdout)
        self.digest = hashlib.sha256(result.stdout).hexdigest()
        FakeHub.requests = []

    def fetch_model(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(["python3", str(FETCH), "--endpoint", self.endpoint, *args],
                              capture_output=True, timeout=30)

    def fetch(self, digest: str | None = None) -> subprocess.CompletedProcess[bytes]:
        return self.fetch_model("fetch", "--path", str(self.cache), "--manifest", str(self.manifest),
                                "--manifest-sha256", digest or self.digest, "--revision-metadata", METADATA)

    def downloads(self) -> list[str]:
        return [path for path in FakeHub.requests if "/resolve/" in path]

    def test_manifest_lists_every_file_with_its_sha256(self) -> None:
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(f"{REPOSITORY}@{REVISION}", manifest["immutable_ref"])
        self.assertEqual(
            {name: (hashlib.sha256(body).hexdigest(), len(body)) for name, body in FILES.items()},
            {item["path"]: (item["content_sha256"], item["size"]) for item in manifest["files"]},
        )

    def test_fetch_fills_the_cache_and_the_gate_accepts_it(self) -> None:
        result = self.fetch()
        self.assertEqual(0, result.returncode, result.stderr)
        for name, body in FILES.items():
            self.assertEqual(body, (self.cache / name).read_bytes())
        self.assertEqual(self.manifest.read_bytes(), (self.cache / METADATA).read_bytes())
        for path in self.cache.rglob("*"):
            if path.is_dir():
                path.chmod(0o555)
        self.cache.chmod(0o555)
        self.addCleanup(lambda: [p.chmod(0o755) for p in [self.cache, *self.cache.rglob("*")] if p.is_dir()])
        mountinfo = self.base / "mountinfo"
        mountinfo.write_text(f"44 33 252:16 / {self.cache.resolve()} ro,nosuid,nodev,noexec - ext4 /dev/vdc ro\n")
        digests = {METADATA: self.digest, **{name: hashlib.sha256(body).hexdigest() for name, body in FILES.items()
                                             if name != "sub/extra.txt"}}
        gate = ["python3", str(GATE), "--path", str(self.cache), "--timeout-seconds", "1", "--poll-seconds", "0.05",
                "--expected-repository", REPOSITORY, "--expected-revision", REVISION,
                "--revision-metadata", METADATA, "--mountinfo", str(mountinfo),
                *[f"--expected-file={name}={digest}" for name, digest in sorted(digests.items())]]
        command = ["--", "python3", "-c", "print('server-started')"]
        refused = subprocess.run(gate + command, text=True, capture_output=True, timeout=5)
        self.assertNotEqual(0, refused.returncode)
        self.assertIn("dm-verity mapping is not attached", refused.stderr)
        accepted = subprocess.run(gate + ["--plain-cache"] + command, text=True, capture_output=True, timeout=5)
        self.assertEqual(0, accepted.returncode, accepted.stderr)
        # Server output is private: only the fixed check and exit events reach stdout.
        verified, exit_line = accepted.stdout.splitlines()
        self.assertEqual(("model_verified", len(FILES), sum(map(len, FILES.values()))),
                         tuple(json.loads(verified)[key] for key in ("event", "files", "size_bytes")))
        self.assertEqual('{"event":"worker_exit","exit_code":0,"signal":null}', exit_line)

    def test_second_fetch_keeps_good_files_and_repairs_the_rest(self) -> None:
        self.assertEqual(0, self.fetch().returncode)
        (self.cache / "config.json").chmod(0o644)
        (self.cache / "config.json").write_bytes(b'{"model_type":"evil"}\n')
        (self.cache / "planted.py").write_bytes(b"print('x')\n")
        (self.cache / "junk").mkdir()
        FakeHub.requests = []
        result = self.fetch()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual([f"/{REPOSITORY}/resolve/{REVISION}/config.json"], self.downloads())
        self.assertEqual(FILES["config.json"], (self.cache / "config.json").read_bytes())
        self.assertFalse((self.cache / "planted.py").exists())
        self.assertFalse((self.cache / "junk").exists())

    def test_fetch_of_more_files_than_the_open_file_limit(self) -> None:
        # A kernel cache seed has thousands of files. fetch-model opened every one
        # before downloading any and failed with "Too many open files" at 1024.
        FakeHub.files = {f"cache/{index:04d}.bin": b"%d\n" % index for index in range(1100)}
        result = self.fetch_model("manifest", "--repository", REPOSITORY, "--revision", REVISION)
        self.assertEqual(0, result.returncode, result.stderr)
        self.manifest.write_bytes(result.stdout)
        # The limit is set in the child before exec: preexec_fn is unsafe with FakeHub's threads.
        limited = ["python3", "-c", "import os, resource, sys; resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256)); "
                   "os.execvp(sys.argv[1], sys.argv[1:])"]
        command = [*limited, "python3", str(FETCH), "--endpoint", self.endpoint, "fetch", "--path", str(self.cache),
                   "--manifest", str(self.manifest), "--manifest-sha256", hashlib.sha256(result.stdout).hexdigest(),
                   "--revision-metadata", METADATA]
        result = subprocess.run(command, capture_output=True, timeout=60)
        self.assertEqual(0, result.returncode, result.stderr)
        for name, body in FakeHub.files.items():
            self.assertEqual(body, (self.cache / name).read_bytes())

    def test_unpinned_manifest_is_refused(self) -> None:
        result = self.fetch("0" * 64)
        self.assertNotEqual(0, result.returncode)
        self.assertIn(b"pinned SHA-256", result.stderr)
        self.assertEqual([], self.downloads())

    def test_plain_http_model_server_cannot_change_a_byte(self) -> None:
        # The chart allows a plain HTTP model server (inference.model.download.scheme: http):
        # the pinned byte manifest, not TLS, is what pins the model bytes. A server or a
        # network attacker that changes bytes, even at the same size, is refused, and
        # no changed file is left for the server to read.
        self.assertTrue(self.endpoint.startswith("http://"))
        body = FILES["model.safetensors"]
        FakeHub.files["model.safetensors"] = b"W" + body[1:]
        result = self.fetch()
        self.assertNotEqual(0, result.returncode)
        self.assertIn(b"model.safetensors: the download does not match the manifest", result.stderr)
        self.assertFalse((self.cache / "model.safetensors").exists())
        self.assertFalse((self.cache / "model.safetensors.partial").exists())
        self.assertFalse((self.cache / METADATA).exists())
        FakeHub.files["model.safetensors"] = body
        self.assertEqual(0, self.fetch().returncode)
        self.assertEqual(body, (self.cache / "model.safetensors").read_bytes())

    def test_a_small_file_is_written_only_once_it_matches(self) -> None:
        FakeHub.files["config.json"] = b"X" + FILES["config.json"][1:]
        # Print every path that fetch-model opens.
        traced = ("import runpy, sys; sys.argv = sys.argv[1:]; "
                  "sys.addaudithook(lambda event, args: event == 'open' and print('open', args[0], file=sys.stderr)); "
                  "runpy.run_path(sys.argv[0], run_name='__main__')")
        result = subprocess.run(["python3", "-c", traced, str(FETCH), "--endpoint", self.endpoint, "fetch",
                                 "--path", str(self.cache), "--manifest", str(self.manifest),
                                 "--manifest-sha256", self.digest, "--revision-metadata", METADATA],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(1, result.returncode)
        self.assertIn("config.json: the download does not match the manifest", result.stderr)
        self.assertIn(f"open {self.cache}/tokenizer_config.json.partial", result.stderr)
        self.assertNotIn(f"open {self.cache}/config.json", result.stderr)

    def test_small_files_share_a_bounded_amount_of_memory(self) -> None:
        # No file matches: a failed file must not stay in memory either.
        size, count = 1 << 20, 40
        body = bytes(size)
        FakeHub.files = {f"cache/{index}.bin": body for index in range(count)}
        module = self.module(chunk=size)
        module.MEMORY = 4 * size
        jobs = [(name, f"/{REPOSITORY}/resolve/{REVISION}/{name}", self.cache / f"{index}.bin", "0" * 64, size)
                for index, name in enumerate(FakeHub.files)]
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        with self.assertRaises(module.FetchError) as caught:
            module.download_all(module.Endpoints([self.endpoint]), jobs)
        self.assertEqual("digest_mismatch", caught.exception.error_class)
        self.assertEqual(count, len(self.downloads()))
        self.assertLess(tracemalloc.get_traced_memory()[1], count * size // 2)
        self.assertEqual([], list(self.cache.iterdir()))

    def events(self, result: subprocess.CompletedProcess[bytes]) -> list[dict]:
        """fetch's stdout: one fixed event per line, with no URL, path or response text in it."""
        lines = result.stdout.decode().splitlines()
        for line in lines:
            self.assertNotIn("://", line)
            self.assertNotIn(self.endpoint, line)
            self.assertNotIn("/resolve/", line)
            self.assertNotIn(str(self.base), line)
        return [json.loads(line) for line in lines]

    def test_fetch_reports_its_start_and_its_end(self) -> None:
        result = self.fetch()
        self.assertEqual(0, result.returncode, result.stderr)
        started, complete = self.events(result)
        self.assertEqual({"event": "model_fetch_started", "host": "127.0.0.1", "files": len(FILES),
                          "size_bytes": sum(map(len, FILES.values()))}, started)
        self.assertEqual(("model_fetch_complete", "127.0.0.1", len(FILES), 0, sum(map(len, FILES.values()))),
                         tuple(complete[key] for key in ("event", "host", "downloaded", "kept", "size_bytes")))
        self.assertIsInstance(complete["duration_ms"], int)
        # A second fetch keeps every file.
        again = self.events(self.fetch())[-1]
        self.assertEqual((0, len(FILES), 0), (again["downloaded"], again["kept"], again["size_bytes"]))

    def test_a_failed_download_is_retried_and_reported(self) -> None:
        FakeHub.failures = {"config.json": [503]}
        result = self.fetch()
        self.assertEqual(0, result.returncode, result.stderr)
        events = self.events(result)
        self.assertEqual({"event": "model_fetch_retry", "host": "127.0.0.1", "file": "config.json", "attempt": 1,
                          "error_class": "http_error", "http_status": 503},
                         next(event for event in events if event["event"] == "model_fetch_retry"))
        self.assertEqual("model_fetch_complete", events[-1]["event"])

    def test_an_interrupted_response_is_retried(self) -> None:
        FakeHub.failures = {"config.json": [0]}
        result = self.fetch()
        self.assertEqual(0, result.returncode, result.stderr)
        retry = next(event for event in self.events(result) if event["event"] == "model_fetch_retry")
        # A short body reads as a size mismatch; a read that raises is a connection error.
        self.assertEqual("config.json", retry["file"])
        self.assertIn(retry["error_class"], {"connection", "size_mismatch"})

    def module(self, chunk: int = 1000):
        spec = importlib.util.spec_from_file_location("fetch_model_under_test", FETCH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.CHUNK, module.ATTEMPTS = chunk, 2
        # The module's own copy of time, with sleep a no-op. Patching
        # module.time.sleep patched the process-wide time module: every later
        # test in the run had no time.sleep, and test_pair_diagnostics' snapshot
        # tests failed after this file (CI python tests, main since #32).
        module.time = types.ModuleType("time")
        module.time.__dict__.update(time.__dict__)
        module.time.sleep = lambda _seconds: None
        return module

    def fetch_in_process(self, *endpoints: str, chunk: int = 1000) -> tuple[int, list[dict]]:
        # Small chunks make the test files span several byte ranges.
        module = self.module(chunk)
        argv = ["fetch-model", *[f"--endpoint={endpoint}" for endpoint in endpoints], "fetch",
                "--path", str(self.cache), "--manifest", str(self.manifest),
                "--manifest-sha256", self.digest, "--revision-metadata", METADATA]
        saved, sys.argv = sys.argv, argv
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                code = module.main()
        finally:
            sys.argv = saved
        return code, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_a_read_that_raises_incomplete_read_is_a_connection_error(self) -> None:
        import http.client
        from unittest import mock

        module = self.module()

        class Broken:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def readinto(self, _buffer):
                raise http.client.IncompleteRead(b"partial", 10)
        endpoints = module.Endpoints(["http://unused"])
        output = io.StringIO()
        with mock.patch.object(module.urllib.request, "urlopen", return_value=Broken()), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(module.FetchError) as caught:
                module.fetch_range(endpoints, "config.json", "/x", memoryview(bytearray(10)), 0, 9)
        self.assertEqual("connection", caught.exception.error_class)
        self.assertEqual(["model_fetch_retry"], [json.loads(line)["event"] for line in output.getvalue().splitlines()])

    def test_large_files_download_as_byte_ranges(self) -> None:
        code, events = self.fetch_in_process(self.endpoint)
        self.assertEqual(0, code)
        body = FILES["model.safetensors"]
        self.assertEqual(body, (self.cache / "model.safetensors").read_bytes())
        spans = sorted((start, end) for name, start, end in FakeHub.ranged if name == "model.safetensors")
        self.assertEqual([(start, min(len(body), start + 1000) - 1) for start in range(0, len(body), 1000)], spans)
        self.assertEqual(["model_fetch_started", "model_fetch_complete"], [event["event"] for event in events])

    def test_a_retry_of_a_range_asks_only_for_the_missing_bytes(self) -> None:
        FakeHub.cut = {"model.safetensors": 400}
        code, events = self.fetch_in_process(self.endpoint)
        self.assertEqual(0, code)
        self.assertEqual(FILES["model.safetensors"], (self.cache / "model.safetensors").read_bytes())
        self.assertEqual(["model_fetch_started", "model_fetch_retry", "model_fetch_complete"],
                         [event["event"] for event in events])
        (_name, start, end), = [span for span in FakeHub.ranged if span[1] % 1000]
        self.assertEqual((400, 999), (start % 1000, end % 1000))
        # Every range starts once.
        starts = [start for _name, start, _end in FakeHub.ranged]
        self.assertEqual(sorted(set(starts)), sorted(starts))

    def test_a_dead_first_endpoint_falls_back_to_the_next(self) -> None:
        with socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))
            dead = f"http://127.0.0.1:{closed.getsockname()[1]}"
        code, events = self.fetch_in_process(dead, self.endpoint)
        self.assertEqual(0, code)
        for name, body in FILES.items():
            self.assertEqual(body, (self.cache / name).read_bytes())
        retries = [event for event in events if event["event"] == "model_fetch_retry"]
        self.assertTrue(retries)
        self.assertTrue(all(event["error_class"] == "connection" and event["host"] == "127.0.0.1"
                            for event in retries))
        self.assertEqual("model_fetch_complete", events[-1]["event"])

    def test_a_file_the_mirror_does_not_have_comes_from_the_next_server(self) -> None:
        mirror = http.server.ThreadingHTTPServer(("127.0.0.1", 0), type("Empty", (FakeHub,), {"files": {}}))
        threading.Thread(target=mirror.serve_forever, daemon=True).start()
        self.addCleanup(mirror.server_close)
        self.addCleanup(mirror.shutdown)
        code, events = self.fetch_in_process(f"http://127.0.0.1:{mirror.server_address[1]}", self.endpoint)
        self.assertEqual(0, code)
        self.assertTrue(all(event["http_status"] == 404 for event in events if event["event"] == "model_fetch_retry"))
        for name, body in FILES.items():
            self.assertEqual(body, (self.cache / name).read_bytes())

    def test_a_server_that_ignores_ranges_is_refused(self) -> None:
        FakeHub.ranges = False
        code, events = self.fetch_in_process(self.endpoint)
        self.assertEqual(1, code)
        self.assertEqual(("model_fetch_failed", "range_unsupported", "model.safetensors"),
                         tuple(events[-1][key] for key in ("event", "error_class", "file")))
        self.assertFalse((self.cache / "model.safetensors").exists())
        self.assertFalse((self.cache / "model.safetensors.partial").exists())
        self.assertFalse((self.cache / METADATA).exists())

    def test_a_changed_byte_is_reported_with_both_sizes_and_digests(self) -> None:
        body = FILES["model.safetensors"]
        FakeHub.files["model.safetensors"] = b"W" + body[1:] + b"!"
        result = self.fetch()
        self.assertNotEqual(0, result.returncode)
        events = self.events(result)
        # The whole file is checked once all its bytes are written: a changed byte is not retried.
        self.assertEqual(["model_fetch_started", "model_fetch_failed"], [event["event"] for event in events])
        # fetch-model reads exactly the manifest's size, so the extra byte is not read.
        self.assertEqual({"event": "model_fetch_failed", "host": "127.0.0.1", "file": "model.safetensors",
                          "attempt": None, "error_class": "digest_mismatch", "http_status": None,
                          "expected_size": len(body), "got_size": len(body),
                          "expected_sha256": hashlib.sha256(body).hexdigest(),
                          "got_sha256": hashlib.sha256(b"W" + body[1:]).hexdigest()}, events[-1])

    def test_a_missing_file_is_not_retried(self) -> None:
        FakeHub.failures = {"config.json": [404]}
        result = self.fetch()
        self.assertNotEqual(0, result.returncode)
        failed = self.events(result)[-1]
        self.assertEqual(("model_fetch_failed", "config.json", 1, "http_error", 404),
                         tuple(failed[key] for key in ("event", "file", "attempt", "error_class", "http_status")))
        self.assertEqual(1, sum(path.endswith("/config.json") for path in self.downloads()))

    def test_an_unpinned_manifest_is_reported(self) -> None:
        failed, = self.events(self.fetch("0" * 64))
        self.assertEqual(("model_fetch_failed", "manifest_digest", None),
                         (failed["event"], failed["error_class"], failed["file"]))


if __name__ == "__main__":
    unittest.main()
