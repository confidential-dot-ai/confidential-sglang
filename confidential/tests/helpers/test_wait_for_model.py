from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "confidential/helpers/wait_for_model.py"
SPEC = importlib.util.spec_from_file_location("wait_for_model_prefetch", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
wfm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wfm)
REVISION = "9e165c30e2704aec5d9d593cce3eebd58bbef1cb"
REPOSITORY = "deepseek-ai/DeepSeek-V4-Flash-0731"
ROOT_HASH = "a" * 64


class ModelMountGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.model = self.base / "model"
        self.mountinfo = self.base / "mountinfo"
        self.mountinfo.write_text("")
        self.sysfs = self.base / "sys"

    def create_model(
        self,
        *,
        writable: bool = False,
        revision: str = REVISION,
        target: Path | None = None,
        extra_files: dict[str, bytes] | None = None,
        sharded: bool = True,
    ) -> dict[str, str]:
        model = self.model if target is None else target
        model.mkdir()
        files = {
            "config.json": b'{"model_type":"deepseek_v4"}\n',
            "tokenizer_config.json": b'{"tokenizer_class":"DeepseekTokenizer"}\n',
        }
        weight = "model-00001-of-00001.safetensors" if sharded else "model.safetensors"
        if sharded:
            files["model.safetensors.index.json"] = json.dumps(
                {"weight_map": {"layer.weight": weight}},
                sort_keys=True,
            ).encode() + b"\n"
        files.update(extra_files or {})
        for name, content in files.items():
            (model / name).parent.mkdir(parents=True, exist_ok=True)
            (model / name).write_bytes(content)
        (model / weight).write_bytes(b"weights")
        inventory = [
            {
                "content_sha256": hashlib.sha256((model / name).read_bytes()).hexdigest(),
                "path": name,
                "size": (model / name).stat().st_size,
            }
            for name in sorted([*files, weight])
        ]
        manifest = {
            "canonical_local_manifest_sha256": "1" * 64,
            "classification": "verified_local_snapshot_bytes",
            "files": inventory,
            "immutable_ref": f"{REPOSITORY}@{revision}",
            "immutable_revision": revision,
            "repository": REPOSITORY,
            "schema": "confidential-benchmark/local-model-byte-manifest/v1",
            "source_remote_inventory_sha256": "2" * 64,
        }
        manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode()
        (model / ".model-lock-local-manifest.json").write_bytes(manifest_bytes)
        files[".model-lock-local-manifest.json"] = manifest_bytes
        for path in model.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)
        model.chmod(0o755 if writable else 0o555)
        return {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}

    def set_mount(
        self,
        *,
        read_only: bool = True,
        c8s: bool = True,
        bind_read_only: bool = True,
        filesystem: str = "erofs",
    ) -> None:
        mount_options = "ro" if bind_read_only else "rw"
        super_options = "ro" if read_only else "rw"
        source = "/dev/mapper/c8s-verity-pod-dsv4" if c8s else "/dev/sda"
        self.mountinfo.write_text(
            f"44 33 0:77 / {self.model.resolve()} {mount_options},relatime - {filesystem} {source} {super_options}\n"
        )

    def run_gate(self, digests: dict[str, str], timeout: int = 1,
                 private: bool = False, child_code: str = "print('server-started')",
                 extra_args: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
        command = [
            "python3", str(SCRIPT), "--path", str(self.model),
            "--timeout-seconds", str(timeout), "--poll-seconds", "0.05",
            "--expected-repository", REPOSITORY,
            "--expected-revision", REVISION,
            "--revision-metadata", ".model-lock-local-manifest.json",
            "--mountinfo", str(self.mountinfo),
            "--sysfs", str(self.sysfs),
            *extra_args,
        ]
        for name in sorted(digests):
            command.extend(["--expected-file", f"{name}={digests[name]}"])
        if private:
            command.append("--private-server-output")
        command.extend(["--", "python3", "-c", child_code])
        return subprocess.run(command, text=True, capture_output=True, timeout=timeout + 2)

    def test_private_output_discards_child_stdout_stderr_and_exception_text(self) -> None:
        digests = self.create_model()
        self.set_mount()
        marker = "PRIVATE_PROMPT_RESPONSE_CREDENTIAL_CANARY"
        code = f"import sys; print('{marker}'); print('{marker}', file=sys.stderr); raise RuntimeError('{marker}')"
        result = self.run_gate(digests, private=True, child_code=code)
        self.assertEqual(1, result.returncode)
        self.assertNotIn(marker, result.stdout + result.stderr)
        self.assertEqual({"event": "worker_exit", "exit_code": 1, "signal": None},
                         json.loads(result.stdout.splitlines()[-1]))

    def test_rejected_mount_reports_a_worker_exit(self) -> None:
        digests = self.create_model()
        result = self.run_gate(digests)
        self.assertEqual(1, result.returncode)
        # The mount never appeared: the check reports a timeout, then the exit.
        self.assertEqual([{"event": "model_check_failed", "error_class": "timeout", "file": None,
                           "expected_size": None, "got_size": None, "expected_sha256": None, "got_sha256": None},
                          {"event": "worker_exit", "exit_code": 1, "signal": None}],
                         [json.loads(line) for line in result.stdout.splitlines()])

    def replace_weight(self, content: bytes) -> str:
        """Change the weight file after its manifest entry was written. Return its manifest digest."""
        weight = self.model / "model-00001-of-00001.safetensors"
        expected = hashlib.sha256(weight.read_bytes()).hexdigest()
        self.model.chmod(0o755)
        weight.chmod(0o644)
        weight.write_bytes(content)
        weight.chmod(0o444)
        self.model.chmod(0o555)
        return expected

    def events(self, result: subprocess.CompletedProcess[str]) -> list[dict]:
        events = [json.loads(line) for line in result.stdout.splitlines()]
        # Only fixed fields: never a path of the volume or a message.
        self.assertNotIn(str(self.base), result.stdout)
        return events

    def test_a_verified_mount_reports_its_files(self) -> None:
        digests = self.create_model()
        self.set_mount()
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)
        verified = self.events(result)[0]
        manifest = json.loads((self.model / ".model-lock-local-manifest.json").read_text())
        self.assertEqual(("model_verified", len(manifest["files"]), sum(item["size"] for item in manifest["files"])),
                         (verified["event"], verified["files"], verified["size_bytes"]))
        self.assertIsInstance(verified["duration_ms"], int)

    def test_a_changed_weight_reports_the_file_and_both_digests(self) -> None:
        digests = self.create_model()
        self.set_mount()
        expected = self.replace_weight(b"WEIGHTS")
        result = self.run_gate(digests)
        self.assertEqual(1, result.returncode)
        self.assertEqual([{"event": "model_check_failed", "error_class": "digest_mismatch",
                           "file": "model-00001-of-00001.safetensors", "expected_size": 7, "got_size": 7,
                           "expected_sha256": expected, "got_sha256": hashlib.sha256(b"WEIGHTS").hexdigest()},
                          {"event": "worker_exit", "exit_code": 1, "signal": None}], self.events(result))

    def test_a_truncated_weight_reports_both_sizes(self) -> None:
        digests = self.create_model()
        self.set_mount()
        expected = self.replace_weight(b"weig")
        failed = self.events(self.run_gate(digests))[0]
        self.assertEqual(("size_mismatch", "model-00001-of-00001.safetensors", 7, 4, expected, None),
                         tuple(failed[key] for key in ("error_class", "file", "expected_size", "got_size",
                                                       "expected_sha256", "got_sha256")))

    def test_a_shard_name_outside_the_manifest_is_not_reported(self) -> None:
        # The index is not pinned on the argv here: its shard names are not the release's.
        digests = self.create_model()
        self.set_mount()
        index = self.model / "model.safetensors.index.json"
        self.model.chmod(0o755)
        index.chmod(0o644)
        index.write_text(json.dumps({"weight_map": {"x": "PRIVATE-planted-shard.safetensors"}}))
        index.chmod(0o444)
        self.model.chmod(0o555)
        digests.pop("model.safetensors.index.json")
        digests["model-00001-of-00001.safetensors"] = hashlib.sha256(b"weights").hexdigest()
        result = self.run_gate(digests)
        self.assertNotIn("PRIVATE", result.stdout)
        failed = self.events(result)[0]
        self.assertEqual(("model_check_failed", "index_invalid", None),
                         (failed["event"], failed["error_class"], failed["file"]))

    def test_an_extra_file_is_reported_without_its_name(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.model.chmod(0o755)
        (self.model / "planted-PRIVATE.py").write_bytes(b"x")
        self.model.chmod(0o555)
        result = self.run_gate(digests)
        self.assertNotIn("planted", result.stdout)
        self.assertEqual(("model_check_failed", "extra", None),
                         tuple(self.events(result)[0][key] for key in ("event", "error_class", "file")))

    def test_verified_mount_starts_the_server_command(self) -> None:
        digests = self.create_model()
        self.set_mount()
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertNotIn("server-started", result.stdout)
        self.assertEqual({"event": "worker_exit", "exit_code": 0, "signal": None},
                         json.loads(result.stdout.splitlines()[-1]))
        self.assertIn("model-mount: verified", result.stderr)

    def test_read_only_filesystem_behind_rw_bind_starts_the_server(self) -> None:
        digests = self.create_model()
        self.set_mount(bind_read_only=False)
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_erofs_with_rw_kernel_flags_starts_the_server(self) -> None:
        digests = self.create_model()
        self.set_mount(read_only=False, bind_read_only=False)
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_c8s_mapping_behind_a_bind_filesystem_starts_the_server(self) -> None:
        digests = self.create_model()
        self.set_mount(filesystem="ext4")
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_missing_mount_fails_closed(self) -> None:
        digests = self.create_model()
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("not a mount point", result.stderr)
        self.assertNotIn("server-started", result.stdout)

    def test_late_mount_starts_before_the_timeout(self) -> None:
        staged = self.base / "staged"
        expected = self.create_model(target=staged)

        def make_available() -> None:
            time.sleep(0.2)
            staged.rename(self.model)
            self.set_mount()

        thread = threading.Thread(target=make_available)
        thread.start()
        result = self.run_gate(expected, timeout=2)
        thread.join()
        self.assertEqual(0, result.returncode, result.stderr)

    def test_overlay_placeholder_waits_for_c8s_mapping(self) -> None:
        digests = self.create_model()
        self.set_mount(c8s=False, filesystem="overlay", read_only=False, bind_read_only=False)

        def attach_c8s_volume() -> None:
            time.sleep(0.2)
            self.set_mount()

        thread = threading.Thread(target=attach_c8s_volume)
        thread.start()
        result = self.run_gate(digests, timeout=2)
        thread.join()
        self.assertEqual(0, result.returncode, result.stderr)

    def test_c8s_mount_over_the_placeholder_starts_the_server(self) -> None:
        digests = self.create_model()
        target = self.model.resolve()
        self.mountinfo.write_text(
            f"44 33 0:77 / {target} ro,relatime - overlay overlay rw\n"
            f"45 44 252:3 / {target} ro,nosuid,nodev,noexec - erofs "
            "/dev/mapper/c8s-verity-pod-dsv4 ro\n"
        )
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_wrong_revision_fails_closed(self) -> None:
        digests = self.create_model(revision="0" * 40)
        self.set_mount()
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("revision manifest", result.stderr)

    def test_writable_mount_fails_closed(self) -> None:
        digests = self.create_model(writable=True)
        self.set_mount(read_only=False)
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("permits writes", result.stderr)

    def test_non_c8s_mount_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount(c8s=False)
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("c8s dm-verity mapping is not attached", result.stderr)

    def test_corrupt_metadata_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        (self.model / "config.json").chmod(0o644)
        (self.model / "config.json").write_text('{"corrupt":true}\n')
        (self.model / "config.json").chmod(0o444)
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("wrong digest: config.json", result.stderr)

    def test_missing_weight_shard_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        shard = self.model / "model-00001-of-00001.safetensors"
        self.model.chmod(0o755)
        shard.unlink()
        self.model.chmod(0o555)
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("missing shard", result.stderr)

    def test_single_unsharded_weight_file_starts_the_server(self) -> None:
        digests = self.create_model(sharded=False)
        self.set_mount()
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertNotIn("server-started", result.stdout)
        self.assertEqual({"event": "worker_exit", "exit_code": 0, "signal": None},
                         json.loads(result.stdout.splitlines()[-1]))

    def test_no_index_and_no_single_weight_file_fails_closed(self) -> None:
        digests = self.create_model(sharded=False)
        self.set_mount()
        self.model.chmod(0o755)
        (self.model / "model.safetensors").unlink()
        self.model.chmod(0o555)
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("no index and no single model.safetensors file", result.stderr)
        self.assertNotIn("server-started", result.stdout)

    def test_invalid_index_fails_closed(self) -> None:
        digests = self.create_model()
        digests.pop("model.safetensors.index.json")
        self.set_mount()
        self.replace_file("model.safetensors.index.json", b"{}\n")
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("the model index is invalid", result.stderr)
        self.assertNotIn("server-started", result.stdout)

    def replace_file(self, name: str, content: bytes) -> None:
        target = self.model / name
        target.parent.chmod(0o755)
        if target.exists():
            target.chmod(0o644)
        target.write_bytes(content)
        target.chmod(0o444)
        target.parent.chmod(0o555)

    def test_every_file_is_hashed_and_nested_files_pass(self) -> None:
        digests = self.create_model(extra_files={
            "encoding/README.md": b"nested\n",
            "model-00002-of-00002.bin": os.urandom(3 * 1024 * 1024),
        })
        self.set_mount()
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("every model file matches the manifest", result.stderr)

    def test_corrupt_weight_of_the_same_size_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.replace_file("model-00001-of-00001.safetensors", b"WEIGHTS")
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("wrong digest: model-00001-of-00001.safetensors", result.stderr)
        self.assertNotIn("server-started", result.stdout)

    def test_weight_of_the_wrong_size_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.replace_file("model-00001-of-00001.safetensors", b"weights-and-more")
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("wrong size: model-00001-of-00001.safetensors", result.stderr)

    def test_extra_file_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.replace_file("unexpected.py", b"print('x')\n")
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("does not list: unexpected.py", result.stderr)

    def test_missing_listed_file_fails_closed(self) -> None:
        digests = self.create_model(extra_files={"generation_config.json": b"{}\n"})
        digests.pop("generation_config.json")
        self.set_mount()
        self.model.chmod(0o755)
        (self.model / "generation_config.json").unlink()
        self.model.chmod(0o555)
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("missing a manifest file: generation_config.json", result.stderr)

    def test_symbolic_link_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.model.chmod(0o755)
        (self.model / "link.json").symlink_to("config.json")
        self.model.chmod(0o555)
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("non-regular file: link.json", result.stderr)

    def test_unpinned_manifest_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        digests.pop(".model-lock-local-manifest.json")
        digests["model-00001-of-00001.safetensors"] = hashlib.sha256(b"weights").hexdigest()
        result = self.run_gate(digests)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("does not pin the model byte manifest digest", result.stderr)

    def set_mapping(self, name: str = "c8s-verity-pod-dsv4", uuid: str = f"C8S-VERITY-{ROOT_HASH}-pod") -> None:
        """The kernel's device-mapper record of the mount's device (0:77, see set_mount)."""
        dm = self.sysfs / "dev/block/0:77/dm"
        dm.mkdir(parents=True, exist_ok=True)
        (dm / "name").write_text(f"{name}\n")
        (dm / "uuid").write_text(f"{uuid}\n")

    def test_pinned_verity_root_checks_the_files_without_hashing_them(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.set_mapping()
        # Same size, other bytes: only a per-byte hash would notice. dm-verity checks the reads instead.
        self.replace_file("model-00001-of-00001.safetensors", b"WEIGHTS")
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH))
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertNotIn("hashing", result.stderr)
        verified, prefetched = self.events(result)[:2]
        self.assertEqual(("model_verified", 4), (verified["event"], verified["files"]))
        self.assertIsInstance(verified["duration_ms"], int)
        # Then every manifest file is read once (16 threads), before the server starts.
        self.assertEqual(("model_prefetched", 4, verified["size_bytes"]),
                         (prefetched["event"], prefetched["files"], prefetched["size_bytes"]))
        self.assertIsInstance(prefetched["duration_ms"], int)
        self.assertIn("with 16 threads", result.stderr)

    def test_prefetch_reads_every_manifest_file_before_the_server_starts(self) -> None:
        digests = self.create_model(extra_files={"nested/tokenizer.model": b"t" * (9 * 1024 * 1024)})
        self.set_mount()
        self.set_mapping()
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH, "--prefetch-threads", "2"))
        self.assertEqual(0, result.returncode, result.stderr)
        events = self.events(result)
        self.assertEqual(["model_verified", "model_prefetched"], [event["event"] for event in events[:2]])
        self.assertEqual(events[0]["size_bytes"], events[1]["size_bytes"])
        self.assertIn("reading 5 files", result.stderr)
        self.assertIn("with 2 threads", result.stderr)

    def test_prefetch_threads_zero_skips_the_read(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.set_mapping()
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH, "--prefetch-threads", "0"))
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertNotIn("model_prefetched", [event["event"] for event in self.events(result)])
        self.assertNotIn("reading", result.stderr)

    def test_byte_mode_does_not_prefetch(self) -> None:
        digests = self.create_model()
        self.set_mount()
        result = self.run_gate(digests)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertNotIn("model_prefetched", [event["event"] for event in self.events(result)])

    def test_a_read_error_during_prefetch_fails_closed_with_the_file(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.set_mapping()
        # An unreadable file stands in for a block dm-verity refuses (EIO).
        self.model.chmod(0o755)
        (self.model / "model-00001-of-00001.safetensors").chmod(0o000)
        self.model.chmod(0o555)
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH))
        self.assertEqual(1, result.returncode)
        events = self.events(result)
        self.assertEqual("model_verified", events[0]["event"])
        self.assertEqual(("model_check_failed", "io", "model-00001-of-00001.safetensors"),
                         (events[1]["event"], events[1]["error_class"], events[1]["file"]))
        self.assertEqual({"event": "worker_exit", "exit_code": 1, "signal": None}, events[-1])

    def test_negative_prefetch_threads_are_refused(self) -> None:
        digests = self.create_model()
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH, "--prefetch-threads", "-1"))
        self.assertEqual(2, result.returncode)

    def test_pinned_verity_root_accepts_a_uuid_without_suffix(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.set_mapping(uuid=f"C8S-VERITY-{ROOT_HASH}")
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH))
        self.assertEqual(0, result.returncode, result.stderr)

    def test_pinned_verity_root_still_checks_sizes_and_the_file_set(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.set_mapping()
        self.replace_file("model-00001-of-00001.safetensors", b"weights-and-more")
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH))
        self.assertEqual("size_mismatch", self.events(result)[0]["error_class"])

    def test_another_verity_root_fails_closed(self) -> None:
        digests = self.create_model()
        self.set_mount()
        for name, uuid in (
            ("c8s-verity-pod-dsv4", f"C8S-VERITY-{'b' * 64}-pod"),
            ("c8s-verity-pod-dsv4", f"C8S-VERITY-{ROOT_HASH}0"),
            ("c8s-verity-pod-dsv4", f"C8S-VERITY-{ROOT_HASH.upper()}-pod"),
            ("c8s-verity-pod-dsv4", f"CRYPT-VERITY-{ROOT_HASH}-pod"),
            ("other-pod-dsv4", f"C8S-VERITY-{ROOT_HASH}-pod"),
        ):
            with self.subTest(name=name, uuid=uuid):
                self.set_mapping(name, uuid)
                result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH))
                self.assertEqual(1, result.returncode)
                self.assertEqual([{"event": "model_check_failed", "error_class": "root_mismatch", "file": None,
                                   "expected_size": None, "got_size": None, "expected_sha256": None,
                                   "got_sha256": None},
                                  {"event": "worker_exit", "exit_code": 1, "signal": None}], self.events(result))

    def test_pinned_verity_root_refuses_a_device_that_is_not_device_mapper(self) -> None:
        digests = self.create_model()
        self.set_mount()
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH))
        self.assertEqual(1, result.returncode)
        self.assertIn("not on a device-mapper device", result.stderr)
        self.assertEqual("root_mismatch", self.events(result)[0]["error_class"])

    def test_pinned_verity_root_is_refused_with_a_plain_cache(self) -> None:
        digests = self.create_model()
        self.set_mount()
        self.set_mapping()
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH, "--plain-cache"))
        self.assertEqual(2, result.returncode)
        self.assertIn("not --plain-cache", result.stderr)

    def test_an_invalid_verity_root_is_refused(self) -> None:
        digests = self.create_model()
        result = self.run_gate(digests, extra_args=("--expected-verity-root", ROOT_HASH.upper()))
        self.assertEqual(2, result.returncode)


class PrefetchTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.addCleanup(setattr, wfm, "PREFETCH_RANGE_BYTES", wfm.PREFETCH_RANGE_BYTES)
        wfm.PREFETCH_RANGE_BYTES = 1024

    def model(self, sizes: dict[str, int]) -> dict[str, tuple[str, int]]:
        for name, size in sizes.items():
            (self.path / name).write_bytes(b"w" * size)
        return {name: ("0" * 64, size) for name, size in sizes.items()}

    def test_a_large_file_is_read_in_ranges_by_every_thread(self) -> None:
        inventory = self.model({"big.safetensors": 8 * 1024 + 100, "small.json": 10})
        calls = []
        # Every thread must take a range before any finishes: one thread cannot read the whole file.
        barrier = threading.Barrier(4, timeout=5)
        read = wfm.prefetch_range

        def recording(path, name, offset, length):
            calls.append((name, offset, length, threading.get_ident()))
            if len(calls) <= 4:
                barrier.wait()
            read(path, name, offset, length)

        with mock.patch.object(wfm, "prefetch_range", recording):
            result = wfm.prefetch_files(self.path, inventory, 4)
        self.assertEqual({"files": 2, "size_bytes": 8 * 1024 + 110}, {k: result[k] for k in ("files", "size_bytes")})
        big = sorted((offset, length) for name, offset, length, _thread in calls if name == "big.safetensors")
        self.assertEqual([(offset, 1024) for offset in range(0, 8 * 1024, 1024)] + [(8 * 1024, 100)], big)
        self.assertEqual([("small.json", 0, 10)], [call[:3] for call in calls if call[0] == "small.json"])
        self.assertEqual(4, len({thread for name, _o, _l, thread in calls if name == "big.safetensors"}))

    def test_a_range_reads_exactly_its_bytes(self) -> None:
        self.model({"weights": 5000})
        offsets = []
        real = os.preadv

        def preadv(descriptor, buffers, offset):
            offsets.append((offset, len(buffers[0])))
            return real(descriptor, buffers, offset)

        with mock.patch.object(wfm, "HASH_BLOCK_BYTES", 600), mock.patch.object(wfm.os, "preadv", preadv):
            wfm.prefetch_range(self.path, "weights", 1024, 1024)
        self.assertEqual([(1024, 600), (1624, 424)], offsets)

    def test_a_read_error_inside_a_file_fails_closed_with_its_name(self) -> None:
        inventory = self.model({"big.safetensors": 4 * 1024, "small.json": 10})
        real = os.preadv

        def preadv(descriptor, buffers, offset):
            if offset == 2 * 1024:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real(descriptor, buffers, offset)

        with mock.patch.object(wfm.os, "preadv", preadv):
            with self.assertRaises(wfm.ModelMountError) as raised:
                wfm.prefetch_files(self.path, inventory, 2)
        self.assertEqual(("io", "big.safetensors"), (raised.exception.error_class, raised.exception.details["file"]))


if __name__ == "__main__":
    unittest.main()
