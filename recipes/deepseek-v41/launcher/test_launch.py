"""CPU-only checks: python3 -m unittest discover -s recipes/deepseek-v41/launcher."""

import argparse
import importlib.util
import json
import urllib.error
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch = load("launch")
ROUTER_ARGS = (
    Path(__file__).resolve().parents[3]
    / "sgl-model-gateway/bindings/python/src/sglang_router/router_args.py"
)
probe = load("probe_engram")
car_probe = load("probe_custom_all_reduce")


class TestLaunch(unittest.TestCase):
    def test_split_graphs_use_phase_specific_backends(self):
        plan = launch.build_plan(
            self.args("--cpu-engram-staging", "--no-dspark", "--split-cuda-graphs")
        )
        for role, worker in zip(("prefill", "decode"), plan["workers"]):
            command = worker["command"]
            config = json.loads(command[command.index("--cuda-graph-config") + 1])
            self.assertEqual(config[role]["backend"], "breakable")
            self.assertEqual(
                config["decode" if role == "prefill" else "prefill"]["backend"],
                "disabled",
            )
            self.assertNotIn("--disable-decode-cuda-graph", command)
            self.assertNotIn("--disable-prefill-cuda-graph", command)
            self.assertEqual(
                "--enable-decoder-swa-bounded-replay" in command, role == "decode"
            )
            self.assertEqual(
                "--no-enable-decoder-swa-bounded-replay" in command, role == "prefill"
            )

    def test_bounded_prefill_graph_plan(self):
        plan = launch.build_plan(
            self.args(
                "--cpu-engram-staging",
                "--split-cuda-graphs",
                "--prefill-bounded-replay",
            )
        )
        for worker in plan["workers"]:
            self.assertIn("--enable-decoder-swa-bounded-replay", worker["command"])
        with self.assertRaisesRegex(ValueError, "requires --split-cuda-graphs"):
            launch.build_plan(self.args("--prefill-bounded-replay"))

    def test_prefill_tail_pp_plan_preserves_normal_decode_handoff(self):
        args = self.args(
            "--cpu-engram-staging",
            "--split-cuda-graphs",
            "--prefill-bounded-replay",
            "--prefill-pp",
            "2",
        )
        plan = launch.build_plan(args)
        self.assertEqual(
            plan["workers"][0]["env"]["SGLANG_PP_LAYER_PARTITION"], "14,26"
        )
        for worker in plan["workers"]:
            self.assertNotIn("SGLANG_OPT_DSV41_CED_SPLIT", worker["env"])
            self.assertEqual(worker["env"]["SGLANG_OPT_DSV41_PREFILL_TAIL"], "1")
            self.assertIn("--speculative-algorithm", worker["command"])
        args.ced_split = True
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            launch.build_plan(args)

    def test_cleanup_only_selects_owned_gpu_pids_and_direct_children(self):
        parent = Mock(pid=11)
        parent.poll.return_value = None
        with (
            patch.object(
                launch.subprocess,
                "check_output",
                side_effect=[
                    "0, GPU-a\n4, GPU-b\n",
                    "21, GPU-a\n22, GPU-b\n23, GPU-a\n10436, GPU-a\n",
                ],
            ),
            patch.object(
                launch.os, "getsid", side_effect=lambda pid: 11 if pid == 21 else 99
            ),
        ):
            self.assertEqual(
                launch.owned_cleanup_pids([("prefill", parent)], [0], 10436),
                {11, 21},
            )

    def test_split_graphs_cover_larger_decode_limits(self):
        for limit in (32, 48, 64):
            plan = launch.build_plan(
                self.args(
                    "--cpu-engram-staging",
                    "--no-dspark",
                    "--split-cuda-graphs",
                    "--decode-requests",
                    str(limit),
                )
            )
            command = plan["workers"][1]["command"]
            config = json.loads(command[command.index("--cuda-graph-config") + 1])
            buckets = config["decode"]["bs"]
            self.assertEqual(max(buckets), limit)
            self.assertEqual(buckets[:5], [1, 2, 4, 8, 16])
            self.assertEqual(buckets, sorted(set(buckets)))

    def test_split_graphs_reject_unqualified_modes(self):
        with self.assertRaisesRegex(ValueError, "require CPU staging"):
            launch.build_plan(self.args("--split-cuda-graphs"))

    def test_split_graphs_enable_bundled_dspark_on_both_roles(self):
        plan = launch.build_plan(
            self.args(
                "--cpu-engram-staging", "--split-cuda-graphs", "--decode-requests", "64"
            )
        )
        for worker in plan["workers"]:
            command = worker["command"]
            self.assertEqual(
                command[command.index("--speculative-algorithm") + 1], "DSPARK"
            )
            self.assertEqual(
                command[command.index("--speculative-dspark-block-size") + 1], "5"
            )
            self.assertNotIn("--speculative-draft-model-path", command)
            self.assertEqual(worker["env"]["MC_INTRANODE_NVLINK"], "true")
        command = plan["workers"][1]["command"]
        config = json.loads(command[command.index("--cuda-graph-config") + 1])
        self.assertEqual(config["decode"]["backend"], "breakable")
        self.assertEqual(config["decode"]["bs"][-1], 64)

    def test_router_readiness_retries_until_workers_registered(self):
        from urllib.error import HTTPError

        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.status = 200
        with (
            patch.object(
                launch.urllib.request,
                "urlopen",
                side_effect=[
                    HTTPError("http://router/readiness", 503, "not ready", {}, None),
                    response,
                ],
            ) as get,
            patch.object(launch.time, "sleep"),
        ):
            launch.wait_ready("http://router", [], 10, path="/readiness")
        self.assertEqual(get.call_count, 2)
        get.assert_called_with("http://router/readiness", timeout=3)

    def test_removed_indexer_flags_fail_with_their_replacement(self):
        for flag, reason in (
            ("--prefill-hoist-per-batch", "not ported to cc-main"),
            ("--prefill-graph-eager-indexer", "--prefill-graph-max-seq-len"),
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, reason):
                launch.validate(self.args(flag))

    def test_prefill_graph_max_seq_len_lifts_the_cap_on_prefill_only(self):
        eager_env = "SGLANG_OPT_DSV41_PREFILL_GRAPH_EAGER_INDEXER"
        base = ("--cpu-engram-staging", "--split-cuda-graphs")

        def graph_configs(*extra):
            prefill, decode = launch.build_plan(self.args(*base, *extra))["workers"]
            graphs = []
            for worker in (prefill, decode):
                command = worker["command"]
                graphs.append(
                    json.loads(command[command.index("--cuda-graph-config") + 1])
                )
            return prefill, decode, graphs

        prefill, decode, (prefill_graphs, _) = graph_configs()
        self.assertNotIn("max_seq_len", prefill_graphs["prefill"])
        self.assertNotIn(eager_env, prefill["env"])

        prefill, decode, (prefill_graphs, decode_graphs) = graph_configs(
            "--prefill-graph-max-seq-len", "131072"
        )
        self.assertEqual(prefill_graphs["prefill"]["max_seq_len"], 131072)
        self.assertEqual(prefill["env"][eager_env], "1")
        self.assertEqual(decode_graphs["prefill"], {"backend": "disabled"})
        self.assertNotIn(eager_env, decode["env"])

        # Within the captured indexer's window the cap needs no eager indexer.
        prefill, _, (prefill_graphs, _) = graph_configs(
            "--prefill-graph-max-seq-len", "8192"
        )
        self.assertEqual(prefill_graphs["prefill"]["max_seq_len"], 8192)
        self.assertNotIn(eager_env, prefill["env"])

    def test_prefill_graph_max_seq_len_defaults_to_the_context_length(self):
        eager_env = "SGLANG_OPT_DSV41_PREFILL_GRAPH_EAGER_INDEXER"

        def prefill_graph(*extra):
            prefill, _ = launch.build_plan(
                self.args("--cpu-engram-staging", "--split-cuda-graphs", *extra)
            )["workers"]
            command = prefill["command"]
            config = json.loads(command[command.index("--cuda-graph-config") + 1])
            return config["prefill"], prefill["env"]

        long_context = ("--context-length", "1048576", "--max-total-tokens", "1572864")
        graph, env = prefill_graph(*long_context)
        self.assertEqual(graph["max_seq_len"], 1048576)
        self.assertEqual(env[eager_env], "1")

        # An explicit cap still wins, including the server's own.
        graph, env = prefill_graph(*long_context, "--prefill-graph-max-seq-len", "16384")
        self.assertEqual(graph["max_seq_len"], 16384)
        self.assertNotIn(eager_env, env)

        # Bounded replay is not validated past the captured indexer's window.
        graph, env = prefill_graph(*long_context, "--prefill-bounded-replay")
        self.assertNotIn("max_seq_len", graph)
        self.assertNotIn(eager_env, env)

    def test_prefill_graph_max_seq_len_rejects_unsupported_plans(self):
        for extra, reason in (
            (("--prefill-graph-max-seq-len", "32768"), "requires --split-cuda-graphs"),
            (
                (
                    "--split-cuda-graphs",
                    "--prefill-graph-max-seq-len",
                    "32768",
                    "--prefill-bounded-replay",
                ),
                "not validated with --prefill-bounded-replay",
            ),
            (
                ("--split-cuda-graphs", "--prefill-graph-max-seq-len", "0"),
                "must be positive",
            ),
        ):
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(ValueError, reason),
            ):
                launch.validate(self.args("--cpu-engram-staging", *extra))

    def args(self, *extra):
        return launch.parser().parse_args(["--model", "/missing/checkpoint", *extra])

    def test_engram_cp2_hosts_one_shard_per_prefill_and_decode_reads_all(self):
        """A CP2 checkpoint has no fp8 tables: the layout build's staging and holder
        flags must not reach the workers, and the shards must tile the prefills."""
        plan = launch.build_plan(
            self.args(
                "--engram-cp2", "--cpu-engram-staging", "--split-cuda-graphs",
                "--resident-engram-pid", "1", "--num-prefill", "2", "--ced-split",
                "--prefill-tp", "1", "--decode-tp", "2", "--gpus", "0,1,2,3",
            )
        )
        prefills = [w for w in plan["workers"] if "prefill" in w["name"]]
        decodes = [w for w in plan["workers"] if "decode" in w["name"]]
        self.assertEqual(
            [w["env"].get("SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD") for w in prefills],
            ["0/2", "1/2"],
        )
        for worker in plan["workers"]:
            self.assertEqual(worker["env"]["SGLANG_DSV41_ENGRAM_CPU_STAGING"], "0")
            self.assertEqual(worker["env"]["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"], "0")
        for worker in decodes:
            self.assertEqual(worker["env"]["SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS"], "2")
            self.assertNotIn("SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD", worker["env"])
        with self.assertRaisesRegex(ValueError, "TP1 PP1"):
            launch.validate(self.args("--engram-cp2", "--prefill-tp", "2"))

    def test_engram_cp2_starts_several_prefills_together(self):
        """Each CP2 prefill waits for the other prefills' shards before it is ready,
        so starting them one at a time never finishes."""
        flags = ("--engram-cp2", "--cpu-engram-staging", "--ced-split", "--prefill-tp", "1")
        for num_prefill, parallel in (("2", True), ("1", False)):
            args = self.args(*flags, "--num-prefill", num_prefill)
            launch.validate(args)
            self.assertIs(args.parallel_load, parallel, num_prefill)

    def test_engram_cp2_shard_counts_in_the_prefill_budget(self):
        """The hosted shard leaves the KV pool less room; decode only maps it."""
        flags = (
            "--memory-profile", "B300", "--ced-split", "--num-prefill", "2", "--prefill-tp", "1",
            "--max-total-tokens", "auto", "--cpu-engram-staging", "--split-cuda-graphs",
        )
        fp8 = self.args(*flags)
        base = launch.pool_estimate(fp8, "prefill", 1)
        for extra in (("--engram-cp2",), ("--engram-cp2-dir", "/cp2")):
            args = self.args(*flags, *extra)
            pool = launch.pool_estimate(args, "prefill", 1)
            lost = (base["max_pool_tokens"] - pool["max_pool_tokens"]) * pool["kv_bytes_per_token"]
            self.assertAlmostEqual(lost / launch.GIB, launch.ENGRAM_CP2_GIB / 2, delta=0.2)
            self.assertEqual(
                launch.pool_estimate(args, "decode", 2), launch.pool_estimate(fp8, "decode", 2)
            )

    def test_engram_cp2_auto_hicache_does_not_read_the_checkpoint(self):
        """CP2 tables take no host RAM, so a layout build needs no local --model."""
        args = self.args(
            "--engram-cp2", "--ced-split", "--prefill-tp", "1", "--num-prefill", "2",
            "--prefill-hicache-ratio", "auto", "--host-available-gib", "1000",
        )
        launch.validate(args)
        launch.resolve_hicache_ratio(args)
        self.assertEqual(args.prefill_hicache_auto["engram_gib"], 0)

    def test_engram_cp2_dir_is_absolute_for_the_workers(self):
        args = launch.parser().parse_args(["--model", "ckpt", "--engram-cp2-dir", "cp2"])
        self.assertEqual(
            launch.cp2_dir_env(args, "prefill", 0)["SGLANG_DSV41_ENGRAM_CP2_DIR"],
            str(Path.cwd() / "ckpt" / "cp2"),
        )

    def test_missing_cp2_tables_fail_before_a_worker_starts(self):
        """The weight index does not list the CP2 files, so nothing else checks them."""
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text(json.dumps(dict(
                engram_layer_ids=[1], engram_num_embeddings=[8], engram_head_dim=256)))
            (model / "cp2_index.json").write_text(json.dumps(dict(
                format="cp2-hyb-L16-K2-V2-Q9-tailbiting",
                layers={"1": dict(rows=8, dim=256, shards=[
                    dict(file="s0.safetensors", row_start=0, row_end=8)])})))
            args = launch.parser().parse_args(["--model", tmp, "--engram-cp2"])
            for name in ("cp2_tlut.safetensors", "s0.safetensors"):
                with self.assertRaisesRegex(ValueError, f"has no {name}"):
                    launch.check_cp2_tables(args)
                header = json.dumps({"t": dict(dtype="U8", shape=[4], data_offsets=[0, 4])}).encode()
                (model / name).write_bytes(len(header).to_bytes(8, "little") + header + b"data")
            self.assertEqual(launch.check_cp2_tables(args)["files"], 3)

    def test_engram_cp2_dir_keeps_fp8_prefills_and_decode_reads_cp2(self):
        """With an fp8 checkpoint, prefills keep fp8 lookups and staging and host a
        CP2 shard each; decode reads only CP2, so its staging must be off."""
        flags = (
            "--engram-cp2-dir", "engram-cp2", "--cpu-engram-staging",
            "--split-cuda-graphs", "--resident-engram-pid", "1", "--num-prefill", "2",
            "--ced-split", "--prefill-tp", "1", "--decode-tp", "2", "--gpus", "0,1,2,3",
        )
        plan = launch.build_plan(self.args(*flags))
        prefills = [w for w in plan["workers"] if "prefill" in w["name"]]
        decodes = [w for w in plan["workers"] if "decode" in w["name"]]
        self.assertEqual(
            [w["env"]["SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD"] for w in prefills],
            ["0/2", "1/2"],
        )
        for worker in plan["workers"]:
            self.assertEqual(
                worker["env"]["SGLANG_DSV41_ENGRAM_CP2_DIR"],
                "/missing/checkpoint/engram-cp2",
            )
        for worker in prefills:
            self.assertEqual(worker["env"]["SGLANG_DSV41_ENGRAM_CPU_STAGING"], "1")
            self.assertEqual(worker["env"]["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"], "1")
            self.assertNotIn("SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS", worker["env"])
        (decode,) = decodes
        self.assertEqual(decode["env"]["SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS"], "2")
        self.assertEqual(decode["env"]["SGLANG_DSV41_ENGRAM_CPU_STAGING"], "0")
        self.assertEqual(decode["env"]["SGLANG_OPT_DSV41_ENGRAM_STAGING_PREFETCH"], "0")
        self.assertEqual(decode["env"]["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"], "0")
        self.assertNotIn("SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD", decode["env"])
        absolute = launch.build_plan(self.args(*flags[2:], "--engram-cp2-dir", "/cp2"))
        self.assertEqual(absolute["workers"][0]["env"]["SGLANG_DSV41_ENGRAM_CP2_DIR"], "/cp2")
        prefetch = ("--decode-env", "SGLANG_OPT_DSV41_ENGRAM_STAGING_PREFETCH=1")
        with self.assertRaisesRegex(ValueError, "drop"):
            launch.build_plan(self.args(*flags, *prefetch))
        launch.build_plan(self.args(*flags, "--prefill-env", prefetch[1]))
        with self.assertRaisesRegex(ValueError, "exclusive"):
            launch.validate(self.args("--engram-cp2", "--engram-cp2-dir", "x"))
        with self.assertRaisesRegex(ValueError, "TP1 PP1"):
            launch.validate(self.args("--engram-cp2-dir", "x", "--prefill-tp", "2"))

    def test_engram_cp2_on_decode_hosts_on_the_decode_tp_ranks(self):
        """--engram-cp2-on-decode: decode hosts and reads CP2 over its TP ranks, the
        prefills get no CP2 env at all and may be any TP; the shard moves from the
        prefill budget to the decode budget."""
        flags = (
            "--engram-cp2-dir", "/cp2", "--engram-cp2-on-decode", "--cpu-engram-staging",
            "--split-cuda-graphs", "--resident-engram-pid", "1", "--num-prefill", "2",
            "--ced-split", "--prefill-tp", "1", "--decode-tp", "2", "--gpus", "0,1,2,3",
        )
        plan = launch.build_plan(self.args(*flags))
        prefills = [w for w in plan["workers"] if "prefill" in w["name"]]
        (decode,) = [w for w in plan["workers"] if "decode" in w["name"]]
        for worker in prefills:
            self.assertFalse(
                [key for key in worker["env"] if "ENGRAM_CP2" in key], worker["env"]
            )
            self.assertEqual(worker["env"]["SGLANG_DSV41_ENGRAM_CPU_STAGING"], "1")
        self.assertEqual(decode["env"]["SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD"], "tp")
        self.assertEqual(decode["env"]["SGLANG_DSV41_ENGRAM_CP2_DIR"], "/cp2")
        self.assertNotIn("SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS", decode["env"])
        self.assertEqual(decode["env"]["SGLANG_DSV41_ENGRAM_CPU_STAGING"], "0")
        with self.assertRaisesRegex(ValueError, "needs --engram-cp2-dir"):
            launch.validate(self.args("--engram-cp2-on-decode"))
        launch.validate(
            self.args("--engram-cp2-dir", "x", "--engram-cp2-on-decode", "--prefill-tp", "2")
        )
        budget = (
            "--memory-profile", "B300", "--ced-split", "--num-prefill", "2",
            "--prefill-tp", "1", "--decode-tp", "2", "--max-total-tokens", "auto",
            "--cpu-engram-staging", "--split-cuda-graphs",
        )
        fp8, moved = self.args(*budget), self.args(*budget, *flags[:3])
        self.assertEqual(
            launch.pool_estimate(fp8, "prefill", 1)["max_pool_tokens"],
            launch.pool_estimate(moved, "prefill", 1)["max_pool_tokens"],
        )
        decode_budget = launch.pool_estimate(moved, "decode", 2)
        self.assertEqual(decode_budget["engram_cp2_gib"], round(launch.ENGRAM_CP2_GIB / 2, 2))
        self.assertLess(
            decode_budget["max_pool_tokens"],
            launch.pool_estimate(fp8, "decode", 2)["max_pool_tokens"],
        )

    def test_staging_disables_graphs_in_both_workers(self):
        plan = launch.build_plan(self.args("--cpu-engram-staging"))
        for worker in plan["workers"]:
            self.assertEqual(worker["env"]["SGLANG_DSV41_ENGRAM_CPU_STAGING"], "1")
            self.assertIn("--disable-decode-cuda-graph", worker["command"])
            self.assertIn("--disable-prefill-cuda-graph", worker["command"])
            self.assertNotIn("--cuda-graph-max-bs-decode", worker["command"])

    def test_residency_credit_requires_readonly_locked_matching_inode(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            shard = model / "table.safetensors"
            shard.write_bytes(bytes(64))
            stat = shard.stat()
            index = json.dumps(
                {"weight_map": {"layers.1.engram.embed.weight": shard.name}}
            )
            device = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}"
            for permissions, flags, inode, valid in (
                ("r--s", "rd lo", stat.st_ino, True),
                ("rw-p", "rd wr lo", stat.st_ino, False),
                ("r--s", "rd", stat.st_ino, False),
                ("r--s", "rd lo", stat.st_ino + 1, False),
            ):
                smaps = (
                    f"1000-2000 {permissions} 00000000 {device} {inode} {shard}\n"
                    f"Size: 4 kB\nRss: 4 kB\nVmFlags: {flags}\n"
                )
                with patch.object(Path, "read_text", side_effect=[index, smaps]):
                    if valid:
                        self.assertEqual(launch.resident_engram_bytes(model, 123), 64)
                    else:
                        with self.assertRaises(ValueError):
                            launch.resident_engram_bytes(model, 123)

    def test_parallel_loading_requires_shared_staging(self):
        with self.assertRaisesRegex(ValueError, "Parallel loading"):
            launch.validate(self.args("--parallel-load"))
        with self.assertRaisesRegex(ValueError, "Resident-page credit"):
            launch.validate(self.args("--resident-engram-pid", "1"))
        launch.validate(self.args("--parallel-load", "--cpu-engram-staging"))

    def test_dry_run_needs_no_model_cuda_or_serving_dependencies(self):
        completed = subprocess.run(
            [
                os.sys.executable,
                str(Path(launch.__file__)),
                "--model",
                "/missing/checkpoint",
                "--dry-run",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        plan = json.loads(completed.stdout)
        self.assertEqual(plan["status"], "unqualified")
        self.assertEqual(plan["physical_gpus"], [0, 1, 2, 3])

    def test_install_root_and_source_revision_plan_another_filesystem(self):
        plan = launch.build_plan(
            self.args(
                "--install-root",
                "/opt/sglang",
                "--source-revision",
                "0" * 40,
                "--python",
                "/opt/dsv41/bin/python",
            )
        )
        self.assertEqual(plan["revision"], "0" * 40)
        for item in (*plan["workers"], plan["router"]):
            self.assertEqual(item["env"]["PYTHONPATH"], "/opt/sglang/python")
            self.assertEqual(item["command"][0], "/opt/dsv41/bin/python")
        default = launch.build_plan(self.args())
        self.assertEqual(
            default["workers"][0]["env"]["PYTHONPATH"], str(launch.ROOT / "python")
        )

    def test_symmetric_transfer_layout_and_disjoint_devices(self):
        plan = launch.build_plan(self.args("--gpus", "4,5,6,7"))
        prefill, decode = plan["workers"]
        self.assertEqual(prefill["env"]["CUDA_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(decode["env"]["CUDA_VISIBLE_DEVICES"], "6,7")
        for flag in (
            "--tp-size",
            "--ep-size",
            "--dp-size",
            "--page-size",
            "--kv-cache-dtype",
            "--speculative-dspark-block-size",
            "--disaggregation-transfer-backend",
        ):
            values = [
                w["command"][w["command"].index(flag) + 1] for w in plan["workers"]
            ]
            self.assertEqual(values[0], values[1], flag)
        self.assertNotEqual(
            prefill["env"]["TRITON_CACHE_DIR"], decode["env"]["TRITON_CACHE_DIR"]
        )
        for w in plan["workers"]:
            self.assertIn("--disable-prefill-cuda-graph", w["command"])
            self.assertNotIn("--enable-encoder-swa-bounded-replay", w["command"])
            self.assertNotIn("--enable-dp-attention", w["command"])

    def test_decode_swa_prefix_tails_reach_decode_only(self):
        """Decode's SWA prefix tails cost about 2 GiB per 256 on a 1M CED decode;
        the flag reaches the decode server alone, 0 included (no radix tails),
        and decode's ring budget counts them."""
        for tails in ("0", "128"):
            with self.subTest(tails=tails):
                args = self.args("--decode-swa-prefix-tails", tails)
                prefill, decode = launch.build_plan(args)["workers"]
                command = decode["command"]
                self.assertEqual(
                    command[command.index("--swa-prefix-tails") + 1], tails
                )
                self.assertNotIn("--swa-prefix-tails", prefill["command"])
                self.assertEqual(
                    launch.swa_rings(args, "decode"), args.decode_requests + int(tails)
                )
        args = self.args()
        _, decode = launch.build_plan(args)["workers"]
        self.assertNotIn("--swa-prefix-tails", decode["command"])
        self.assertEqual(launch.swa_rings(args, "decode"), args.decode_requests)

    def test_three_prefill_one_decode_plan(self):
        plan = launch.build_plan(
            self.args(
                "--num-prefill",
                "3",
                "--gpus",
                "7,6,5,4,3,2,1,0",
                "--prefill-swa-prefix-tails",
                "8",
                "--decode-max-total-tokens",
                "131072",
            )
        )
        workers = plan["workers"]
        self.assertEqual(
            [w["name"] for w in workers], ["prefill0", "prefill1", "prefill2", "decode"]
        )
        self.assertEqual(
            [w["env"]["CUDA_VISIBLE_DEVICES"] for w in workers],
            ["7,6", "5,4", "3,2", "1,0"],
        )

        def flag(worker, name):
            command = worker["command"]
            return command[command.index(name) + 1] if name in command else None

        http = [int(w["url"].rsplit(":", 1)[1]) for w in workers]
        nccl = [int(flag(w, "--nccl-port")) for w in workers]
        bootstrap = [int(flag(w, "--disaggregation-bootstrap-port")) for w in workers]
        self.assertEqual([int(flag(w, "--port")) for w in workers], http)
        self.assertEqual([w.get("bootstrap_port") for w in workers[:3]], bootstrap[:3])
        ports = [8030, 29000, *http, *nccl, *bootstrap[:3]]
        self.assertEqual(len(set(ports)), len(ports), ports)
        # Decode only uses the flag as a default prefill target; it binds nothing.
        self.assertIn(bootstrap[3], bootstrap[:3])
        for worker in workers[:3]:
            self.assertEqual(flag(worker, "--swa-prefix-tails"), "8")
            self.assertEqual(flag(worker, "--max-total-tokens"), "65536")
        self.assertIsNone(flag(workers[3], "--swa-prefix-tails"))
        self.assertEqual(flag(workers[3], "--max-total-tokens"), "131072")
        router = plan["router"]["command"]
        prefill_pairs = [
            (router[i + 1], int(router[i + 2]))
            for i, arg in enumerate(router)
            if arg == "--prefill"
        ]
        self.assertEqual(
            prefill_pairs,
            [(w["url"], p) for w, p in zip(workers[:3], bootstrap[:3])],
        )
        self.assertEqual(router[router.index("--decode") + 1], workers[3]["url"])
        self.assertEqual(router[router.index("--prefill-policy") + 1], "manual")

    def test_n_prefill_m_decode_plan_with_per_role_tp(self):
        plan = launch.build_plan(
            self.args(
                "--num-prefill",
                "1",
                "--prefill-tp",
                "4",
                "--num-decode",
                "2",
                "--gpus",
                "7,6,5,4,3,2,1,0",
            )
        )
        workers = plan["workers"]
        self.assertEqual(
            [w["name"] for w in workers], ["prefill", "decode0", "decode1"]
        )
        self.assertEqual(
            [w["env"]["CUDA_VISIBLE_DEVICES"] for w in workers],
            ["7,6,5,4", "3,2", "1,0"],
        )

        def flag(worker, name):
            return worker["command"][worker["command"].index(name) + 1]

        self.assertEqual([flag(w, "--tp-size") for w in workers], ["4", "2", "2"])
        self.assertEqual([flag(w, "--ep-size") for w in workers], ["4", "2", "2"])
        self.assertEqual(
            [flag(w, "--disaggregation-mode") for w in workers],
            ["prefill", "decode", "decode"],
        )
        ports = [int(flag(w, "--port")) for w in workers]
        nccl = [int(flag(w, "--nccl-port")) for w in workers]
        self.assertEqual(len(set(ports + nccl)), 6)
        self.assertTrue(plan["topology"].startswith("1x(TP4 prefill) + 2x(TP2 decode)"))
        router = plan["router"]["command"]
        decodes = [router[i + 1] for i, a in enumerate(router) if a == "--decode"]
        self.assertEqual(decodes, [w["url"] for w in workers[1:]])
        # One prefill needs no prefill policy; several decodes stay sticky per key.
        self.assertNotIn("--prefill-policy", router)
        self.assertEqual(router[router.index("--decode-policy") + 1], "manual")
        self.assertEqual(router[router.index("--assignment-mode") + 1], "min_group")
        for extra in (
            ("--num-decode", "0"),
            ("--gpus", "0,1,2,3,4,5,6"),
            ("--prefill-pp", "2"),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                launch.validate(
                    self.args("--prefill-tp", "4", "--num-decode", "2", *extra)
                )

    def test_memory_profile_sizes_pools_and_reports_the_estimate(self):
        def args(*extra):
            return self.args(
                "--cpu-engram-staging",
                "--split-cuda-graphs",
                "--chunk-size",
                "12288",
                "--prefill-requests",
                "16",
                "--prefill-swa-prefix-tails",
                "256",
                "--decode-requests",
                "64",
                "--context-length",
                "131072",
                "--mem-fraction",
                "0.92",
                "--max-total-tokens",
                "auto",
                "--decode-max-total-tokens",
                "auto",
                *extra,
            )

        # The B200 profile reproduces the measured pair: ~10 GiB free on prefill
        # (9.67 measured at a 1.57M pool) and the decode cap set by --mem-fraction.
        plan = launch.build_plan(args("--memory-profile", "B200"))
        memory = plan["memory"]["per_rank"]
        self.assertEqual(memory["prefill"]["pool_tokens"], 1638400)
        self.assertEqual(memory["decode"]["pool_tokens"], 9568256)
        command = plan["workers"][0]["command"]
        self.assertEqual(command[command.index("--max-total-tokens") + 1], "1638400")
        b300 = launch.build_plan(
            args("--memory-profile", "B300", "--context-length", "1048576")
        )["memory"]["per_rank"]
        self.assertGreater(b300["decode"]["contexts_resident"], 32)
        with self.assertRaisesRegex(ValueError, "needs --memory-profile"):
            launch.build_plan(args())
        # Without a profile the plan carries no estimate (today's plans unchanged).
        self.assertNotIn("memory", launch.build_plan(self.args()))

    def test_pp_async_batch_depth_reaches_prefill_stages_only(self):
        base = ("--cpu-engram-staging", "--split-cuda-graphs", "--ced-split",
                "--prefill-pp", "2")
        for extra, depth in (((), None), (("--prefill-pp-async-batch-depth", "1"), "1")):
            prefill, decode = launch.build_plan(self.args(*base, *extra))["workers"]
            with self.subTest(depth=depth):
                command = prefill["command"]
                if depth is None:
                    self.assertNotIn("--pp-async-batch-depth", command)
                else:
                    flag = command.index("--pp-async-batch-depth")
                    self.assertEqual(command[flag + 1], depth)
                self.assertNotIn("--pp-async-batch-depth", decode["command"])

    def test_two_ced_tp1_prefills_one_tp2_decode(self):
        args = self.args(
            "--cpu-engram-staging",
            "--split-cuda-graphs",
            "--ced-split",
            "--num-prefill",
            "2",
            "--prefill-tp",
            "1",
            "--context-length",
            "1048576",
            "--memory-profile",
            "B300",
            "--max-total-tokens",
            "auto",
            "--custom-all-reduce",
            "on",
        )
        plan = launch.build_plan(args)
        workers = plan["workers"]
        self.assertEqual(
            [w["env"]["CUDA_VISIBLE_DEVICES"] for w in workers], ["0", "1", "2,3"]
        )
        self.assertTrue(
            plan["topology"].startswith("2x(TP1 CED prefill) + 1x(TP2 decode)")
        )

        def flag(worker, name):
            command = worker["command"]
            return command[command.index(name) + 1] if name in command else None

        for prefill in workers[:2]:
            self.assertEqual(flag(prefill, "--tp-size"), "1")
            self.assertEqual(flag(prefill, "--ep-size"), "1")
            self.assertIsNone(flag(prefill, "--pp-size"))
            self.assertNotIn("SGLANG_PP_LAYER_PARTITION", prefill["env"])
            self.assertIsNone(flag(prefill, "--speculative-algorithm"))
            self.assertEqual(prefill["env"]["SGLANG_OPT_DSV41_CED_SPLIT"], "1")
        self.assertEqual(flag(workers[2], "--speculative-algorithm"), "DSPARK")
        # One GPU holds the whole encoder: both stages' weights and KV slots.
        prefill = plan["memory"]["per_rank"]["prefill"]
        self.assertEqual(prefill["layers"], "0-20")
        self.assertEqual(
            prefill["weights_gib"],
            round(sum(s["weights_gib"] for s in launch.CED_PP2_STAGES), 2),
        )
        self.assertEqual(prefill["kv_bytes_per_token"], 326 + 1304)
        self.assertEqual(
            flag(workers[0], "--max-total-tokens"), str(prefill["max_pool_tokens"])
        )
        # A single-GPU prefill has no TP all-reduce to probe or require.
        self.assertEqual(launch.custom_all_reduce_probe_gpus(plan), ["2,3"])
        self.assertFalse(launch.has_tp_group(workers[0]))
        self.assertTrue(launch.has_tp_group(workers[2]))
        with self.assertRaisesRegex(ValueError, "needs --ced-split"):
            launch.build_plan(self.args("--prefill-tp", "1"))
        with self.assertRaisesRegex(ValueError, "needs --prefill-tp 2"):
            launch.build_plan(
                self.args("--ced-split", "--prefill-tp", "1", "--prefill-pp", "2")
            )

    def test_two_ced_pp2_prefills_two_tp2_decodes_with_stage_memory(self):
        args = self.args(
            "--cpu-engram-staging",
            "--split-cuda-graphs",
            "--ced-split",
            "--prefill-pp",
            "2",
            "--num-prefill",
            "2",
            "--num-decode",
            "2",
            "--chunk-size",
            "12288",
            "--prefill-requests",
            "16",
            "--prefill-swa-prefix-tails",
            "256",
            "--decode-requests",
            "64",
            "--context-length",
            "1048576",
            "--mem-fraction",
            "0.92",
            "--memory-profile",
            "B300",
            "--max-total-tokens",
            "auto",
            "--decode-max-total-tokens",
            "auto",
            "--prefill-hicache-size-gib",
            "32",
        )
        plan = launch.build_plan(args)
        workers = plan["workers"]
        self.assertEqual(
            [w["env"]["CUDA_VISIBLE_DEVICES"] for w in workers],
            ["0,1", "2,3", "4,5", "6,7"],
        )
        self.assertTrue(
            plan["topology"].startswith("2x(PP2xTP1 CED prefill) + 2x(TP2 decode)")
        )

        def flag(worker, name):
            command = worker["command"]
            return command[command.index(name) + 1] if name in command else None

        for prefill in workers[:2]:
            self.assertEqual(flag(prefill, "--pp-size"), "2")
            self.assertEqual(flag(prefill, "--tp-size"), "1")
            self.assertEqual(prefill["env"]["SGLANG_PP_LAYER_PARTITION"], "8,13")
            self.assertIsNone(flag(prefill, "--speculative-algorithm"))
        for decode in workers[2:]:
            self.assertEqual(flag(decode, "--tp-size"), "2")
            self.assertEqual(flag(decode, "--speculative-algorithm"), "DSPARK")
        for worker in workers:
            self.assertEqual(worker["env"]["SGLANG_OPT_DSV41_CED_SPLIT"], "1")
        router = plan["router"]["command"]
        self.assertEqual(router[router.index("--prefill-policy") + 1], "manual")
        self.assertEqual(router[router.index("--decode-policy") + 1], "manual")
        # Both encoder stages share one pool; the heavier 8-20 stage sets it.
        prefill = plan["memory"]["per_rank"]["prefill"]
        stages = prefill["stages"]
        self.assertEqual([s["layers"] for s in stages], ["0-7", "8-20"])
        self.assertEqual(prefill["max_pool_tokens"], stages[1]["max_pool_tokens"])
        self.assertLess(stages[1]["free_gib"], stages[0]["free_gib"])
        self.assertEqual(
            flag(workers[0], "--max-total-tokens"), str(prefill["max_pool_tokens"])
        )
        # 32 GiB per stage rank, two stages, two workers.
        self.assertEqual(plan["memory"]["hicache_host_gib_all_prefill"], 128.0)
        args.prefill_pp_partition = "14,7"
        with self.assertRaisesRegex(ValueError, "default 8,13 partition"):
            launch.pool_estimate(args, "prefill", 2)

    def test_hicache_size_replaces_the_ratio_and_counts_against_host_ram(self):
        plan = launch.build_plan(self.args("--prefill-hicache-size-gib", "96"))
        command = plan["workers"][0]["command"]
        self.assertEqual(command[command.index("--hicache-size") + 1], "96")
        self.assertNotIn("--hicache-ratio", command)
        self.assertNotIn("--hicache-size", plan["workers"][1]["command"])
        args = self.args("--num-prefill", "3", "--prefill-hicache-size-gib", "96")
        self.assertEqual(
            3 * launch.hicache_host_bytes(args, 2, args.max_total_tokens),
            3 * 96 * launch.GIB * 2,
        )
        with self.assertRaisesRegex(ValueError, "exclusive"):
            launch.validate(
                self.args(
                    "--prefill-hicache-size-gib", "96", "--prefill-hicache-ratio", "4"
                )
            )

    def test_multi_prefill_rejects_colliding_ports_and_short_gpu_lists(self):
        cases = [
            ("--gpus", "0,1,2,3"),
            ("--bootstrap-port", "8033"),
            ("--router-metrics-port", "29503"),
            ("--port", "8996"),
            ("--num-prefill", "0"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                launch.validate(self.args("--num-prefill", "3", *args))

    @unittest.skipUnless(ROUTER_ARGS.exists(), "needs the sgl-model-gateway checkout")
    def test_router_caps_parse_in_the_router_cli(self):
        """The router's own parser must accept every flag the launcher passes: a
        misspelt one makes the router exit only after the workers have loaded."""
        spec = importlib.util.spec_from_file_location("router_args", ROUTER_ARGS)
        router_args = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router_args)
        parser = argparse.ArgumentParser()
        router_args.RouterArgs.add_cli_args(parser)

        def parsed(*extra):
            command = launch.build_plan(self.args(*extra))["router"]["command"]
            start = command.index("sglang_router.launch_router") + 1
            return router_args.RouterArgs.from_cli_args(
                parser.parse_args(command[start:])
            )

        capped = parsed(
            "--router-max-concurrent-requests", "96",
            "--router-queue-size", "32",
            "--router-queue-timeout-secs", "20",
            "--router-request-timeout-secs", "3620",
            "--router-max-images-per-request", "8",
            "--router-max-inflight-images", "64",
            "--router-max-inflight-megapixels", "500",
        )  # fmt: skip
        self.assertEqual(
            (
                capped.reject_video,
                capped.max_concurrent_requests,
                capped.queue_size,
                capped.queue_timeout_secs,
                capped.request_timeout_secs,
                capped.max_images_per_request,
                capped.max_inflight_images,
                capped.max_inflight_megapixels,
            ),
            (True, 96, 32, 20, 3620, 8, 64, 500),
        )
        # V4.1 has no video encoder, so video is refused unless opted out; every
        # cap stays at the router default until set.
        default = parsed()
        self.assertTrue(default.reject_video)
        self.assertEqual(default.max_concurrent_requests, -1)
        self.assertEqual(default.max_inflight_images, 0)
        self.assertFalse(parsed("--no-router-reject-video").reject_video)
        # One prefill per pair: an open circuit is an outage, so it is off, and
        # an overloaded pair is retried twice, not five times.
        self.assertTrue(default.disable_circuit_breaker)
        self.assertEqual(default.retry_max_retries, 2)
        self.assertFalse(parsed("--router-circuit-breaker").disable_circuit_breaker)
        self.assertEqual(
            parsed("--router-retry-max-retries", "5").retry_max_retries, 5
        )
        # The router refuses a request timeout of 0, so the launcher does first.
        with self.assertRaisesRegex(ValueError, "router-request-timeout-secs must be positive"):
            launch.validate(self.args("--router-request-timeout-secs", "0"))

    def test_open_file_soft_limit_is_raised_to_the_hard_limit(self):
        with patch.object(
            launch.resource, "getrlimit", side_effect=[(1024, 524288), (524288, 524288)]
        ), patch.object(launch.resource, "setrlimit") as setrlimit:
            self.assertEqual(launch.raise_open_file_limit(), 524288)
        setrlimit.assert_called_once_with(
            launch.resource.RLIMIT_NOFILE, (524288, 524288)
        )

    def test_target_only_control_disables_speculation_on_both_sides(self):
        plan = launch.build_plan(self.args("--no-dspark"))
        for worker in plan["workers"]:
            self.assertNotIn("--speculative-algorithm", worker["command"])

    def test_custom_all_reduce_is_opt_in_and_changes_only_the_nccl_pin(self):
        default = launch.build_plan(self.args("--num-prefill", "2"))
        enabled = launch.build_plan(
            self.args("--num-prefill", "2", "--custom-all-reduce", "on")
        )
        self.assertEqual(default["collectives"]["custom_all_reduce"], "off")
        self.assertEqual(enabled["collectives"]["custom_all_reduce"], "on")
        self.assertEqual(len(enabled["workers"]), 3)
        for off, on in zip(default["workers"], enabled["workers"]):
            self.assertIn("--disable-custom-all-reduce", off["command"])
            self.assertNotIn("--disable-custom-all-reduce", on["command"])
            self.assertEqual(
                [x for x in off["command"] if x != "--disable-custom-all-reduce"],
                on["command"],
            )
            self.assertIn(
                "--enforce-disable-flashinfer-allreduce-fusion", on["command"]
            )
            self.assertEqual(off["env"], on["env"])

    def test_dry_run_prints_the_resolved_collective_plan(self):
        for mode in ("off", "on"):
            completed = subprocess.run(
                [
                    os.sys.executable,
                    str(Path(launch.__file__)),
                    "--model",
                    "/missing/checkpoint",
                    "--dry-run",
                    "--custom-all-reduce",
                    mode,
                ],
                text=True,
                capture_output=True,
                check=True,
            )
            plan = json.loads(completed.stdout)
            self.assertEqual(plan["collectives"]["custom_all_reduce"], mode)
            for worker in plan["workers"]:
                self.assertEqual(
                    "--disable-custom-all-reduce" in worker["command"], mode == "off"
                )

    def test_custom_all_reduce_probe_skips_workers_without_a_tp_group(self):
        plan = launch.build_plan(
            self.args("--custom-all-reduce", "on", "--num-prefill", "2")
        )
        self.assertEqual(
            launch.custom_all_reduce_probe_gpus(plan), ["0,1", "2,3", "4,5"]
        )
        # A PP2 prefill worker runs TP1 per stage, so it has no TP all-reduce.
        plan = launch.build_plan(
            self.args("--custom-all-reduce", "on", "--prefill-pp", "2")
        )
        self.assertEqual(launch.custom_all_reduce_probe_gpus(plan), ["2,3"])

    def test_custom_all_reduce_probe_failure_fails_preflight_with_its_verdict(self):
        args = self.args("--custom-all-reduce", "on", "--output-dir", "/tmp/unused")
        plan = launch.build_plan(args)
        silent_fallback = Mock(
            returncode=2,
            stdout='{"reports": {}}\nNOT INITIALIZED: ca_comm is None\n',
            stderr="",
        )
        with patch.object(launch.subprocess, "run", return_value=silent_fallback):
            with self.assertRaisesRegex(RuntimeError, "NOT INITIALIZED"):
                launch.probe_custom_all_reduce(args, plan, "0,1")

    def test_probe_verdict_tells_silent_fallback_from_mismatch_and_hang(self):
        up = dict(initialized=True, warnings=[], summary="")
        down = dict(initialized=False, warnings=["Setup failed"], summary="NCCL")
        ok = dict(stage="done", custom_all_reduce=up, correctness=dict(all_match=True))
        fallback = dict(stage="group_ready", custom_all_reduce=down)
        mismatch = dict(ok, correctness=dict(all_match=False))
        cases = [
            ({0: ok, 1: ok}, False, car_probe.PASS),
            ({0: ok, 1: fallback}, False, car_probe.NOT_INITIALIZED),
            ({0: ok, 1: mismatch}, False, car_probe.FAIL),
            ({0: ok}, False, car_probe.FAIL),
            ({0: dict(stage="group_init"), 1: ok}, True, car_probe.HANG),
        ]
        for reports, timed_out, expected in cases:
            with self.subTest(expected=expected):
                code, _ = car_probe.verdict(reports, timed_out=timed_out, world_size=2)
                self.assertEqual(code, expected)

    def test_silent_nccl_fallback_in_a_worker_log_fails_the_launch(self):
        # The launcher reads server log lines, so a reworded line must fail here.
        distributed = launch.ROOT / "python/sglang/srt/distributed"
        self.assertIn(
            launch.CUSTOM_AR_READY_LINE,
            (distributed / "device_communicators/custom_all_reduce_v2.py").read_text(),
        )
        self.assertIn(
            launch.CUSTOM_AR_FAILED_LINE,
            (distributed / "parallel_state.py").read_text(),
        )
        ready = "INFO All Reduce config: symmetric_memory = 80.02 MB\n"
        failed = "WARNING Setup Custom allreduce failed with boom\n"
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "decode.log"
            log.write_text(ready)
            launch.require_custom_all_reduce(log)
            for text, pattern in (
                (failed, "setup failed"),
                (ready + failed, "setup failed"),
                ("INFO unrelated\n", "never initialized"),
            ):
                log.write_text(text)
                with (
                    self.subTest(text=text),
                    self.assertRaisesRegex(RuntimeError, pattern),
                ):
                    launch.require_custom_all_reduce(log)

    def test_invalid_topologies_and_memory_limits(self):
        cases = [
            ("--gpus", "0,1,1,2"),
            ("--gpus", "0,1"),
            ("--gpus", "0,1,2,-1"),
            ("--port", "8998"),
            ("--port", "65535"),
            ("--mem-fraction", "1"),
            ("--chunk-size", "0"),
            ("--context-length", "100000"),
            ("--dspark-block-size", "0"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                launch.validate(self.args(*args))

    def test_transports_do_not_inherit_previous_experiment(self):
        with patch.dict(
            os.environ,
            {
                "MC_FORCE_MNNVL": "True",
                "NCCL_ALGO": "NVLS",
                "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "0",
                "CUDA_VISIBLE_DEVICES": "7",
                "PYTHONPATH": "/wrong",
            },
        ):
            for transport in ("tcp", "rdma", "intra-node-nvlink"):
                plan = launch.build_plan(self.args("--transport", transport))
                env = launch.clean_environment(plan["workers"][0]["env"])
                self.assertNotIn("MC_FORCE_MNNVL", env)
                self.assertNotIn("NCCL_ALGO", env)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
                self.assertEqual(env["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"], "1")
                self.assertEqual(
                    env.get("MC_FORCE_TCP"), "1" if transport == "tcp" else None
                )
                self.assertEqual(
                    env.get("MC_INTRANODE_NVLINK"),
                    "true" if transport == "intra-node-nvlink" else None,
                )
                command = plan["workers"][0]["command"]
                backend = command[
                    command.index("--disaggregation-transfer-backend") + 1
                ]
                self.assertEqual(backend, "mooncake")

    def test_schedule_policy_is_prefill_only(self):
        plan = launch.build_plan(self.args("--prefill-schedule-policy", "hrrn"))
        for worker in plan["workers"]:
            command = worker["command"]
            role = command[command.index("--disaggregation-mode") + 1]
            if role == "prefill":
                self.assertEqual(
                    command[command.index("--schedule-policy") + 1], "hrrn"
                )
            else:
                self.assertNotIn("--schedule-policy", command)

    def test_request_time_stats_apply_to_both_roles(self):
        for flag, expected in ((), False), (("--request-time-stats",), True):
            for worker in launch.build_plan(self.args(*flag))["workers"]:
                self.assertEqual(
                    "--enable-request-time-stats-logging" in worker["command"],
                    expected,
                )

    def test_warmups_are_off_by_default_and_reach_both_roles(self):
        for worker in launch.build_plan(self.args())["workers"]:
            self.assertNotIn("--warmups", worker["command"])
        plan = launch.build_plan(self.args("--warmups", "confidential_cold_path"))
        self.assertEqual(len(plan["workers"]), 2)
        for worker in plan["workers"]:
            command = worker["command"]
            self.assertEqual(command[command.index("--warmups") + 1], "confidential_cold_path")

    def test_loader_threads_reach_both_roles(self):
        for worker in launch.build_plan(self.args())["workers"]:
            self.assertNotIn("--model-loader-extra-config", worker["command"])
        for worker in launch.build_plan(self.args("--loader-threads", "2"))["workers"]:
            command = worker["command"]
            value = command[command.index("--model-loader-extra-config") + 1]
            self.assertEqual(json.loads(value), {"num_threads": 2})
        with self.assertRaises(ValueError):
            launch.validate(self.args("--loader-threads", "0"))

    def test_oracle_decode_is_off_by_default_and_reaches_both_roles(self):
        for worker in launch.build_plan(self.args())["workers"]:
            self.assertNotIn("SGLANG_ENABLE_ORACLE_DECODE", worker["env"])
        plan = launch.build_plan(self.args("--oracle-decode", "--oracle-commit-len", "4"))
        for worker in plan["workers"]:
            self.assertEqual(worker["env"]["SGLANG_ENABLE_ORACLE_DECODE"], "1")
            self.assertEqual(worker["env"]["SGLANG_ORACLE_COMMIT_LEN"], "4")
        for bad in (("--oracle-commit-len", "4"), ("--oracle-decode", "--oracle-commit-len", "99")):
            with self.assertRaises(ValueError):
                launch.validate(self.args(*bad))

    def test_grammar_backend_applies_to_every_worker_only_when_set(self):
        for flag, expected in ((), None), (("--grammar-backend", "device_fsm"), "device_fsm"):
            workers = launch.build_plan(self.args("--ced-split", "--num-prefill", "2", *flag))["workers"]
            self.assertEqual(len(workers), 3)
            for worker in workers:
                command = worker["command"]
                self.assertEqual(
                    command[command.index("--grammar-backend") + 1]
                    if "--grammar-backend" in command else None,
                    expected,
                )

    def test_worker_metrics_are_on_by_default_for_both_roles(self):
        for flag, expected in ((), True), (("--no-worker-metrics",), False):
            for worker in launch.build_plan(self.args(*flag))["workers"]:
                self.assertEqual("--enable-metrics" in worker["command"], expected)

    def test_every_worker_reports_cached_tokens(self):
        # Decode answers the client under PD, so it must report too.
        for flags in (
            (),
            ("--cpu-engram-staging", "--split-cuda-graphs", "--ced-split",
             "--prefill-pp", "2"),
            ("--num-prefill", "3", "--gpus", "7,6,5,4,3,2,1,0"),
        ):
            workers = launch.build_plan(self.args(*flags))["workers"]
            self.assertIn("decode", [w["name"] for w in workers])
            for worker in workers:
                self.assertIn("--enable-cache-report", worker["command"], worker["name"])

    def test_both_roles_parse_v41_tool_calls_and_reasoning(self):
        for worker in launch.build_plan(self.args())["workers"]:
            command = worker["command"]
            self.assertEqual(
                command[command.index("--tool-call-parser") + 1], "deepseekv41"
            )
            self.assertEqual(
                command[command.index("--reasoning-parser") + 1], "deepseek-v41"
            )

    def test_router_drops_idle_connections_before_servers_close_them(self):
        plan = launch.build_plan(self.args())
        for worker in plan["workers"]:
            self.assertGreater(
                int(worker["env"]["SGLANG_TIMEOUT_KEEP_ALIVE"]),
                launch.ROUTER_POOL_IDLE_S,
            )

    def test_role_env_accepts_nccl_keys_for_that_role_only(self):
        plan = launch.build_plan(
            self.args("--prefill-env", "NCCL_PROTO=LL128", "--decode-env", "SGLANG_X=1")
        )
        prefill, decode = plan["workers"]
        self.assertEqual(prefill["env"]["NCCL_PROTO"], "LL128")
        self.assertNotIn("NCCL_PROTO", decode["env"])
        self.assertEqual(decode["env"]["SGLANG_X"], "1")
        for bad in ("PATH=/x", "NCCL_PROTO", "MC_FORCE_TCP=1"):
            with self.assertRaises(ValueError):
                launch.build_plan(self.args("--prefill-env", bad))

    def test_container_worker_knobs_reach_both_workers(self):
        """The launcher drops SGLANG_* from the worker environment, so the
        container's knobs go as --prefill-env/--decode-env flags
        (container/worker_env_args.sh): with CUDA_LOAD_SHIM=1 the module-load
        watch, and any forwarded knob set in the container, reach both
        workers; an unset knob is not passed at all."""
        script = (
            Path(launch.__file__).resolve().parent.parent
            / "container"
            / "worker_env_args.sh"
        )
        with tempfile.TemporaryDirectory() as directory:
            shim = Path(directory) / "shim.so"
            shim.write_bytes(b"")
            env = {
                "PATH": os.environ["PATH"],
                "CUDA_LOAD_SHIM": "1",
                "CUDA_LOAD_SHIM_PATH": str(shim),
                "OUTPUT_DIR": "/data/out/container-pd-x",
                "SGLANG_LOG_DISAGG_KV_INDICES": "1",
                "SGLANG_TEST_DECODE_FAIL_DIR": "/data/out/fail",
                "SGLANG_OPT_DSV41_WARM_MOE_TILES": "0",
            }
            flags = subprocess.run(
                ["bash", str(script)], env=env, check=True, capture_output=True, text=True
            ).stdout.splitlines()
        plan = launch.build_plan(self.args(*flags))
        want = {
            "SGLANG_MODULE_LOAD_WATCH": "1",
            "SGLANG_CUDA_LOAD_SHIM_PRELOAD": str(shim),
            "SGLANG_CUDA_LOAD_SHIM_LOG": "/data/out/container-pd-x.cuda-loads",
            "SGLANG_LOG_DISAGG_KV_INDICES": "1",
            "SGLANG_TEST_DECODE_FAIL_DIR": "/data/out/fail",
            "SGLANG_OPT_DSV41_WARM_MOE_TILES": "0",
            # The launcher marks serving after its pair warmup.
            "SGLANG_MODULE_LOAD_WATCH_MARK": "external",
            "SGLANG_MODULE_LOAD_WATCH_DIR": "/dev/shm",
        }
        for worker in plan["workers"]:
            for key, value in want.items():
                self.assertEqual(worker["env"].get(key), value, key)
            self.assertNotIn("SGLANG_KILL_TREE_GPU_WAIT_S", worker["env"])

    def _fake_pair(self, script):
        procs = [
            ("router", subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])),
            ("prefill-0", subprocess.Popen([sys.executable, "-c", script])),
        ]
        self.addCleanup(lambda: [p.kill() for _, p in procs])
        return procs

    def test_the_pair_comes_down_on_the_first_worker_exit_of_any_role(self):
        """Lane boot: both prefill stages exited, and the launcher tore the
        pair down only 30 s later, on decode's exit: any process of the pair
        exiting ends the watch at once, naming it."""
        procs = self._fake_pair("import time; time.sleep(1); raise SystemExit(3)")
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "prefill-0 exited with 3"):
            launch.watch_pair(procs, interval=0.1)
        self.assertLess(time.monotonic() - start, 10)

    def test_a_worker_whose_scheduler_dies_comes_down_too(self):
        """A server process can outlive its scheduler for a while (it waits
        for the tree it kills to be reaped): a watched child exiting is a
        worker exit."""
        script = (
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2)'])\n"
            "time.sleep(60)\n"
        )
        procs = self._fake_pair(script)
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "prefill-0: its process .* exited"):
            # Every child counts here; the launcher keeps multiprocessing ones.
            launch.watch_pair(procs, interval=0.1, rescan_s=0.5, keep=lambda pid: True)
        self.assertLess(time.monotonic() - start, 15)

    def test_the_pair_reads_ready_only_after_its_warmup_and_until_it_comes_down(self):
        """Lane 10: the compose healthcheck went healthy during the pair warmup,
        about 80 s before the serving marks. ready.json, which the healthcheck
        requires, appears only after the smoke, the warmup and the marks, and
        is gone when the pair comes down; one left by an earlier run is removed
        before any worker starts, along with dead servers' pair-lost markers."""
        import contextlib
        import io

        events = []
        with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as shm:
            out, shm = Path(out), Path(shm)
            ready = out / launch.READY_FILE
            ready.write_text("{}\n")
            dead = subprocess.Popen([sys.executable, "-c", "pass"])
            dead.wait()
            stale = shm / f"sglang-ced-pair-lost-{dead.pid}"
            stale_orderly = shm / f"sglang-orderly-stop-{dead.pid}"
            live = shm / f"sglang-ced-pair-lost-{os.getpid()}"
            orderly = shm / f"sglang-orderly-stop-{os.getpid()}"
            stale.write_text("old\n")
            stale_orderly.write_text("old\n")
            live.write_text("another pair\n")

            def popen(command, **kwargs):
                events.append(
                    ("start", ready.exists(), stale.exists() or stale_orderly.exists())
                )
                return Mock(pid=os.getpid(), poll=Mock(return_value=None))

            def urlopen(request, timeout):
                body = b'{"choices": [{"text": "Paris"}]}'
                return contextlib.nullcontext(io.BytesIO(body))

            def record(name):
                return lambda *args, **kwargs: events.append((name, ready.exists()))

            def record_teardown(*args, **kwargs):
                # The workers' schedulers see an orderly stop before any signal.
                events.append(("teardown", ready.exists(), orderly.exists()))

            args = self.args(
                "--output-dir", str(out), "--serving-mark-dir", str(out / "marks"),
                "--pair-warmup", "on",
            )
            plan = launch.build_plan(args)
            self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
            with (
                patch.object(launch.subprocess, "Popen", side_effect=popen),
                patch.object(launch, "wait_ready"),
                patch.object(launch.urllib.request, "urlopen", side_effect=urlopen),
                patch.object(launch, "pair_warmup", side_effect=record("warmup")),
                patch.object(launch, "watch_pair", side_effect=record("watch")),
                patch.object(launch, "teardown", side_effect=record_teardown),
                patch.object(launch, "validate", return_value=("0,1,2,3", None)),
                patch.object(
                    launch, "pair_lost_marker",
                    side_effect=lambda pid: str(shm / f"sglang-ced-pair-lost-{pid}"),
                ),
            ):
                launch.serve(args, plan)
            self.assertFalse(stale.exists())
            self.assertFalse(stale_orderly.exists())
            self.assertTrue(live.exists())
            self.assertFalse(ready.exists())
            self.assertTrue((out / "marks").is_dir())
        starts = [event for event in events if event[0] == "start"]
        self.assertEqual(len(starts), len(plan["workers"]) + 1)
        self.assertEqual(set(starts), {("start", False, False)})
        self.assertEqual(
            events[len(starts):],
            [("warmup", False), ("watch", True), ("teardown", False, True)],
        )

    def test_a_worker_reporting_its_pair_lost_ends_the_watch(self):
        """Lane 9: the workers reported the lost pair 13 s before any process
        exited. The watch ends on a worker's pair-lost marker, but never on its
        /health answering 503, which also happens when the health check's
        generation does not finish in time under load: here a worker answering
        503 on every /health for many rounds does not end it."""
        import http.server
        import threading

        # By path: the CI test venv has no SGLang install (the module is stdlib only).
        spec = importlib.util.spec_from_file_location(
            "ced_pair_stop",
            Path(__file__).resolve().parents[3]
            / "python/sglang/srt/disaggregation/ced_pair_stop.py",
        )
        ced_pair_stop = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ced_pair_stop)

        class Unhealthy(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(503)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Unhealthy)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        procs = self._fake_pair("import time; time.sleep(60)")
        worker = procs[1][1]
        marker = launch.pair_lost_marker(worker.pid)
        self.assertEqual(marker, ced_pair_stop.marker_path(worker.pid))
        self.addCleanup(lambda: os.path.exists(marker) and os.unlink(marker))
        # A generic 503: the worker's /health keeps failing; the watch goes on.
        launch.watch_pair(procs, interval=0.01, marker_names=["prefill-0"], rounds=50)
        with open(marker, "w") as f:
            f.write("side link rank 0: rank 2 exited\n")
        with self.assertRaisesRegex(RuntimeError, "prefill-0 reports its CED pair lost"):
            launch.watch_pair(procs, interval=0.01, marker_names=["prefill-0"], rounds=5)

    def test_teardown_stops_the_router_first_and_never_kills_a_gpu_process(self):
        """The router goes first, so it stops answering for a dead pair; every
        owned process gets SIGTERM; one still holding a GPU is waited for and
        never SIGKILLed (SIGKILL of a GPU process has left the driver in
        NV_ERR_NO_MEMORY); one without a GPU is SIGKILLed after its grace."""
        router = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        # Ignores SIGTERM: a GPU holder that is slow to go, and a stuck helper.
        stubborn = (
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "time.sleep(60)"
        )
        gpu = subprocess.Popen([sys.executable, "-c", stubborn])
        helper = subprocess.Popen([sys.executable, "-c", stubborn])
        procs = [("router", router), ("prefill-0", gpu), ("decode-0", helper)]
        self.addCleanup(lambda: [p.kill() for _, p in procs])
        time.sleep(0.5)
        sent = []

        def kill(pid, sig):
            sent.append((pid, signal.Signals(sig).name))
            if pid != gpu.pid or sig != signal.SIGKILL:
                os.kill(pid, sig)

        launch.teardown(
            procs,
            owned_pids=lambda: {gpu.pid, helper.pid},
            gpu_pids=lambda: {gpu.pid},
            other_wait_s=0.3,
            gpu_wait_s=1.0,
            poll_s=0.05,
            kill=kill,
        )
        self.assertEqual(sent[0], (router.pid, "SIGTERM"))
        self.assertIn((gpu.pid, "SIGTERM"), sent)
        self.assertNotIn((gpu.pid, "SIGKILL"), sent)
        self.assertIn((helper.pid, "SIGKILL"), sent)
        self.assertIsNotNone(router.poll())
        self.assertIsNone(gpu.poll())  # left running, not killed

    def test_teardown_logs_each_exit_code_once_and_a_lost_pair_is_logged_once(self):
        """Lane 11: the decode-death teardown logged "reports its CED pair lost"
        twice (the watch, then main reprinting the error) and no child's exit
        code, so exit code 3 could not be confirmed. Teardown logs each child's
        exit code once however often it polls; the watch's error is a PairDown,
        which main does not print again."""
        import contextlib
        import io

        server = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
        router = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        procs = [("router", router), ("prefill-0", server)]
        self.addCleanup(lambda: [p.kill() for _, p in procs])
        server.wait()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.teardown(
                procs,
                owned_pids=lambda: set(),
                gpu_pids=lambda: set(),
                other_wait_s=0.2,
                poll_s=0.05,
            )
            launch.teardown(
                procs, owned_pids=lambda: set(), gpu_pids=lambda: set(), poll_s=0.05
            )
        text = out.getvalue()
        self.assertEqual(text.count(f"prefill-0 (pid {server.pid}) exited with 3"), 1)
        self.assertEqual(text.count(f"router (pid {router.pid}) exited with"), 1)
        self.assertTrue(issubclass(launch.PairDown, RuntimeError))
        with (
            patch.object(launch, "build_plan", side_effect=launch.PairDown("lost")),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            self.assertEqual(launch.main(["--model", "/missing/checkpoint"]), 1)
        self.assertEqual(err.getvalue(), "")

    def test_teardown_waits_for_a_prefill_scheduler_that_outlives_its_server(self):
        """decode-fail.tp0 on 4160d32b69: the launcher (the container's main
        process) returned while prefill's PP0 scheduler still held its GPU, and
        no "prefill exited with" line was logged; ending the container then
        SIGKILLs what still runs. nvidia-smi listed none of the schedulers, so
        teardown waited only for the servers. A GPU holder left in a worker
        server's session is now waited for (bounded), and the server's exit code
        is logged."""
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "scheduler.pid")
            scheduler = (
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "time.sleep(2)"
            )
            server_code = (
                "import os, signal, subprocess, sys, time\n"
                f"child = subprocess.Popen([sys.executable, '-c', {scheduler!r}])\n"
                f"open({pid_file!r}, 'w').write(str(child.pid))\n"
                "signal.signal(signal.SIGTERM, lambda *a: os._exit(3))\n"
                "time.sleep(60)\n"
            )
            decode = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
            prefill = subprocess.Popen(
                [sys.executable, "-c", server_code], start_new_session=True
            )
            procs = [("decode-0", decode), ("prefill-0", prefill)]
            self.addCleanup(lambda: [p.kill() for _, p in procs])
            decode.wait()
            deadline = time.monotonic() + 10
            while not os.path.exists(pid_file) and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.1)
            scheduler_pid = int(open(pid_file).read())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                launch.teardown(
                    procs,
                    owned_pids=lambda: {prefill.pid},
                    gpu_pids=lambda: set(),
                    other_wait_s=0.2,
                    gpu_wait_s=10.0,
                    poll_s=0.05,
                    gpu_holder=lambda pid: pid == scheduler_pid,
                )
            self.assertIsNone(launch._process_start(scheduler_pid))
            text = out.getvalue()
            self.assertIn(f"prefill-0 (pid {prefill.pid}) exited with 3", text)
            self.assertIn(f"decode-0 (pid {decode.pid}) exited with 3", text)

    def test_teardown_gives_a_server_its_grace_after_its_schedulers_exit(self):
        """decode SIGTERM test on 3c03521948: no "decode exited with" line. A
        server exits only after its schedulers, and the wait ended the moment
        the last GPU holder was gone (other_wait_s counted from SIGTERM had long
        passed), so the server was SIGKILLed just before it would have exited.
        It now gets other_wait_s from the last GPU holder's exit."""
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "scheduler.pid")
            scheduler = "import time; time.sleep(1.5)"
            server_code = (
                "import signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"child = subprocess.Popen([sys.executable, '-c', {scheduler!r}])\n"
                f"open({pid_file!r}, 'w').write(str(child.pid))\n"
                "child.wait()\n"
                "time.sleep(0.5)\n"
                "sys.exit(3)\n"
            )
            decode = subprocess.Popen(
                [sys.executable, "-c", server_code], start_new_session=True
            )
            procs = [("decode", decode)]
            self.addCleanup(lambda: [p.kill() for _, p in procs])
            deadline = time.monotonic() + 10
            while not os.path.exists(pid_file) and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.1)
            scheduler_pid = int(open(pid_file).read())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                launch.teardown(
                    procs,
                    owned_pids=lambda: {decode.pid},
                    gpu_pids=lambda: set(),
                    other_wait_s=1.0,
                    gpu_wait_s=10.0,
                    poll_s=0.05,
                    gpu_holder=lambda pid: pid == scheduler_pid,
                )
            text = out.getvalue()
            self.assertIn(f"decode (pid {decode.pid}) exited with 3", text)
            self.assertIn("every worker process is gone", text)

    def test_boot_requests_wait_out_a_429(self):
        """A 429 from the pair at boot (prefill admission refusing a warmup
        request while others are queued) once failed the whole boot. Boot
        requests now retry it after Retry-After; other errors still fail."""
        import http.server
        import threading

        calls = [0]

        class Router(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                calls[0] += 1
                if calls[0] <= 2:
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.end_headers()
                    return
                if calls[0] == 4:
                    self.send_response(500)
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"choices": [{"text": "x"}]}')

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Router)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        launch._complete(url, "p", 8, timeout=30)  # two 429s, then 200
        self.assertEqual(calls[0], 3)
        with self.assertRaises(urllib.error.HTTPError):
            launch._complete(url, "p", 8, timeout=30)  # a 500 is not retried

    def test_pair_warmup_runs_every_batch_size_then_marks_the_workers(self):
        """Per-server warmups never run decode at its live batch sizes, nor a
        CED decode's tail replays for real prompts (CED v2 lane boot 8: ~45-65
        kernel loads after the mark). The launcher warms the pair through the
        router at every decode batch size up to --decode-requests, with prefix
        extends, and only then writes the workers' serving marks, which the
        workers wait for (MARK=external)."""
        import http.server
        import threading

        live, peak, bodies = [0], [0], []
        lock = threading.Lock()

        class Router(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    live[0] += 1
                    peak[0] = max(peak[0], live[0])
                    bodies.append(body)
                time.sleep(0.3)  # long enough that a level's requests overlap
                with lock:
                    live[0] -= 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"choices": [{"text": "x"}]}')

            def log_message(self, *args):
                pass

        class Server(http.server.ThreadingHTTPServer):
            request_queue_size = 64

        server = Server(("127.0.0.1", 0), Router)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        launch.pair_warmup(url, decode_requests=16, context_length=1 << 20, timeout=30)
        self.assertEqual(peak[0], 16)
        sizes = [n for n in launch.PAIR_WARMUP_CONCURRENCY if n <= 16]
        prefix = 1 + len(launch.PAIR_WARMUP_SUFFIX_WORDS)
        self.assertEqual(len(bodies), sum(sizes) + prefix)
        self.assertTrue(all(b["ignore_eos"] and b["max_tokens"] == 32 for b in bodies))
        with tempfile.TemporaryDirectory() as directory:
            args = self.args("--serving-mark-dir", directory)
            plan = launch.build_plan(args)
            for worker in plan["workers"]:
                self.assertEqual(worker["env"]["SGLANG_MODULE_LOAD_WATCH_MARK"], "external")
                self.assertEqual(worker["env"]["SGLANG_MODULE_LOAD_WATCH_DIR"], directory)
            launch.write_serving_marks(plan["workers"], Path(directory))
            self.assertEqual(
                sorted(os.listdir(directory)),
                sorted(f"sglang-serving-{w['port']}" for w in plan["workers"]),
            )
        self.assertFalse(launch.pair_warmup_enabled(self.args()))
        self.assertTrue(launch.pair_warmup_enabled(self.args("--pair-warmup", "on")))
        ced = ("--cpu-engram-staging", "--split-cuda-graphs", "--ced-split")
        self.assertTrue(launch.pair_warmup_enabled(self.args(*ced)))
        self.assertFalse(
            launch.pair_warmup_enabled(self.args(*ced, "--pair-warmup", "off"))
        )

    def test_decode_radix_cache_is_decode_only(self):
        flag = "--disaggregation-decode-enable-radix-cache"
        prefill, decode = launch.build_plan(self.args())["workers"]
        self.assertNotIn(flag, decode["command"])
        prefill, decode = launch.build_plan(self.args("--decode-radix-cache"))[
            "workers"
        ]
        self.assertIn(flag, decode["command"])
        self.assertNotIn(flag, prefill["command"])

    def test_decode_graph_extra_bs_and_polling_interval_are_decode_only(self):
        plan = launch.build_plan(
            self.args(
                "--cpu-engram-staging",
                "--split-cuda-graphs",
                "--decode-requests",
                "64",
                "--decode-graph-extra-bs",
                "10,12,14,100",
                "--decode-polling-interval",
                "2",
            )
        )
        prefill, decode = plan["workers"]
        graphs = json.loads(
            decode["command"][decode["command"].index("--cuda-graph-config") + 1]
        )
        self.assertEqual(graphs["decode"]["bs"], [1, 2, 4, 8, 10, 12, 14, 16, 32, 64])
        flag = "--disaggregation-decode-polling-interval"
        self.assertEqual(decode["command"][decode["command"].index(flag) + 1], "2")
        self.assertNotIn(flag, prefill["command"])
        for bad in (
            ("--decode-polling-interval", "0"),
            ("--decode-graph-extra-bs", "0"),
            ("--decode-graph-extra-bs", "12"),  # needs split graphs
        ):
            with self.assertRaises(ValueError):
                launch.validate(self.args(*bad))

    def test_graph_bs_replace_default_tiers(self):
        plan = launch.build_plan(
            self.args(
                "--cpu-engram-staging",
                "--split-cuda-graphs",
                "--chunk-size",
                "12288",
                "--prefill-graph-bs",
                "1024,4096,65536",
                "--decode-requests",
                "64",
                "--decode-graph-bs",
                "1,4,16,128",
            )
        )
        prefill, decode = plan["workers"]

        def graphs(worker):
            command = worker["command"]
            return json.loads(command[command.index("--cuda-graph-config") + 1])

        self.assertEqual(graphs(prefill)["prefill"]["bs"], [1024, 4096, 12288])
        self.assertEqual(graphs(decode)["decode"]["bs"], [1, 4, 16, 64])
        for bad in (
            ("--split-cuda-graphs", "--decode-graph-bs", "0"),
            ("--split-cuda-graphs", "--prefill-graph-bs", ","),
            ("--decode-graph-bs", "4"),  # needs split graphs
            ("--prefill-graph-bs", "4096"),  # needs split graphs
        ):
            with self.assertRaises(ValueError):
                launch.validate(self.args(*bad))

    def test_tokenizer_workers_apply_to_both_roles(self):
        flag = "--tokenizer-worker-num"
        for worker in launch.build_plan(self.args())["workers"]:
            self.assertNotIn(flag, worker["command"])
        plan = launch.build_plan(self.args("--tokenizer-workers", "4"))
        for worker in plan["workers"]:
            command = worker["command"]
            self.assertEqual(command[command.index(flag) + 1], "4")
        with self.assertRaises(ValueError):
            launch.build_plan(self.args("--tokenizer-workers", "0"))

    def test_container_env_files_plan(self):
        # Every shipped profile must parse and plan as tp2-pd.sh launches it, on a
        # 1 TiB host with the Engram holder running.
        container = Path(launch.__file__).resolve().parent.parent / "container"
        envs = sorted(container.glob("*.env"))
        self.assertIn("dsv41-b200-1m.env", [env.name for env in envs])
        for env in envs:
            values = dict(
                line.split("=", 1)
                for line in env.read_text().splitlines()
                if "=" in line and not line.startswith("#")
            )
            with self.subTest(env=env.name):
                args = self.args(
                    "--cpu-engram-staging", "--split-cuda-graphs",
                    "--resident-engram-pid", "1", "--gpus", values["GPUS"],
                    "--host-available-gib", "800",
                    *values["DSV41_LAUNCH_ARGS"].split(),
                )
                plan = launch.build_plan(args)
                if env.name == "dsv41-b200-1m.env":
                    self.assertEqual(args.context_length, 1048576)
                    self.assertEqual(plan["hicache_auto"]["ratio"], 8.0)
                    prefill = [w for w in plan["workers"] if "--hicache-ratio" in w["command"]]
                    self.assertEqual(len(prefill), 2)
                if env.name == "dsv41-1m-ced.env":
                    # One CED pair on a 4x B200: a two-stage encoder prefill
                    # without DSpark on GPUs 0-1 whose shared pool holds dozens
                    # of 1M prompts, a TP2 DSpark decode on GPUs 2-3.
                    self.assertEqual(plan["physical_gpus"], [0, 1, 2, 3])
                    prefill, decode = plan["workers"]
                    self.assertEqual(prefill["env"]["CUDA_VISIBLE_DEVICES"], "0,1")
                    self.assertEqual(prefill["env"]["SGLANG_PP_LAYER_PARTITION"], "8,13")
                    self.assertEqual(prefill["env"]["SGLANG_OPT_DSV41_CED_SPLIT"], "1")
                    self.assertNotIn("--speculative-algorithm", prefill["command"])
                    self.assertIn("--speculative-algorithm", decode["command"])
                    self.assertEqual(
                        decode["env"]["SGLANG_OPT_DSV41_CED_BOUNDARY_HANDOFF"], "1"
                    )
                    memory = plan["memory"]["per_rank"]
                    self.assertGreater(memory["prefill"]["pool_tokens"], 32 * 1048576)
                    for stage in memory["prefill"]["stages"]:
                        self.assertGreaterEqual(
                            stage["free_gib"], stage["transient_reserve_gib"]
                        )
                    self.assertEqual(memory["decode"]["contexts_resident"], 6)
                if env.name == "dsv41-b300-4x-ced.env":
                    # A 4x B300: two single-GPU encoder prefills on GPUs 0 and 1
                    # and a TP2 DSpark decode for 256 requests on GPUs 2-3.
                    self.assertEqual(plan["physical_gpus"], [0, 1, 2, 3])
                    p0, p1, decode = plan["workers"]
                    self.assertEqual(
                        [w["env"]["CUDA_VISIBLE_DEVICES"] for w in plan["workers"]],
                        ["0", "1", "2,3"],
                    )
                    for prefill in (p0, p1):
                        command = prefill["command"]
                        self.assertEqual(command[command.index("--tp-size") + 1], "1")
                        self.assertNotIn("--pp-size", command)
                        self.assertNotIn("--speculative-algorithm", command)
                    command = decode["command"]
                    self.assertEqual(
                        command[command.index("--max-running-requests") + 1], "256"
                    )
                    memory = plan["memory"]["per_rank"]
                    self.assertEqual(memory["prefill"]["layers"], "0-20")
                    self.assertGreater(memory["prefill"]["pool_tokens"], 32 * 1048576)
                    self.assertGreaterEqual(
                        memory["prefill"]["free_gib"],
                        memory["prefill"]["transient_reserve_gib"],
                    )
                    self.assertEqual(memory["decode"]["contexts_resident"], 32)
                if env.name == "dsv41-1m.env":
                    # One pair on a 4x B200: a full 1M prompt fits the prefill
                    # pool with room left, decode holds six 1M contexts, and
                    # both roles give up on a KV handoff after 3 min.
                    self.assertEqual(args.context_length, 1048576)
                    self.assertEqual(plan["physical_gpus"], [0, 1, 2, 3])
                    self.assertEqual(plan["hicache_auto"]["ratio"], 8.0)
                    memory = plan["memory"]["per_rank"]
                    self.assertGreater(memory["prefill"]["pool_tokens"], 1048576)
                    self.assertEqual(memory["decode"]["contexts_resident"], 6)
                    for role in ("prefill", "decode"):
                        self.assertGreaterEqual(
                            memory[role]["free_gib"], memory[role]["transient_reserve_gib"]
                        )
                    for worker in plan["workers"]:
                        self.assertEqual(
                            worker["env"]["SGLANG_DISAGGREGATION_WAITING_TIMEOUT"], "180"
                        )

    def test_hicache_auto_ratio_fits_host_ram(self):
        resident = ("--cpu-engram-staging", "--resident-engram-pid", "1")

        def auto(host_gib, *extra):
            return self.args(
                "--max-total-tokens", "1572864", "--prefill-hicache-ratio", "auto",
                "--host-available-gib", str(host_gib), *resident, *extra,
            )

        # 8x B200 with 1 TiB: Engram pinned once by the holder (~198 GiB), so
        # ~800 GiB is available and the ratio hits the cap.
        args = auto(800)
        plan = launch.build_plan(args)
        command = plan["workers"][0]["command"]
        self.assertEqual(command[command.index("--hicache-ratio") + 1], "8.0")
        self.assertEqual(plan["hicache_auto"]["ratio"], 8.0)
        self.assertEqual(
            plan["workers"][0]["env"]["SGLANG_ENABLE_HICACHE_SWA_TOMBSTONE_BACKUP"], "0"
        )
        # Validating again (serve's cleanup does) keeps the resolved ratio.
        launch.validate(args)
        self.assertEqual(args.prefill_hicache_ratio, 8.0)

        # Below the cap: half-step multiple that fits after the reserve.
        one = launch.hicache_host_bytes(args, 2, 1572864, ratio=1) / launch.GIB
        args = auto(32 + 3.7 * one)
        launch.validate(args)
        self.assertEqual(args.prefill_hicache_ratio, 3.5)
        # Two prefill workers split the room.
        args = auto(32 + 7.4 * one, "--num-prefill", "2")
        launch.validate(args)
        self.assertEqual(args.prefill_hicache_ratio, 3.5)

        # 4x B200 test VM: ~9 GiB free with Engram pinned -> HiCache off.
        plan = launch.build_plan(auto(9))
        self.assertNotIn("--enable-hierarchical-cache", plan["workers"][0]["command"])
        self.assertIsNone(plan["hicache_auto"]["ratio"])
        self.assertNotIn("SGLANG_ENABLE_HICACHE_SWA_TOMBSTONE_BACKUP", plan["workers"][0]["env"])

        # Without a resident holder the workers' tables come out of the budget.
        with patch.object(
            launch, "checkpoint_budget",
            return_value={"engram_bytes_per_instance": 200 * launch.GIB},
        ):
            args = self.args(
                "--max-total-tokens", "1572864", "--prefill-hicache-ratio", "auto",
                "--host-available-gib", str(32 + 200 + 3.7 * one), "--cpu-engram-staging",
            )
            launch.validate(args)
        self.assertEqual(args.prefill_hicache_ratio, 3.5)
        self.assertEqual(args.prefill_hicache_auto["engram_gib"], 200.0)
        with self.assertRaisesRegex(ValueError, "resident-engram-pid or a readable"):
            launch.validate(
                self.args("--prefill-hicache-ratio", "auto", "--host-available-gib", "800")
            )
        with self.assertRaisesRegex(ValueError, "max-ratio must exceed 1"):
            launch.validate(auto(800, "--prefill-hicache-max-ratio", "1"))
        with self.assertRaisesRegex(ValueError, "exclusive"):
            launch.validate(auto(800, "--prefill-hicache-size-gib", "96"))

    def test_hicache_is_prefill_only(self):
        plan = launch.build_plan(self.args("--prefill-hicache-ratio", "2"))
        for worker in plan["workers"]:
            command = worker["command"]
            role = command[command.index("--disaggregation-mode") + 1]
            enabled = "--enable-hierarchical-cache" in command
            self.assertEqual(enabled, role == "prefill")
            self.assertEqual(
                worker["env"].get("SGLANG_ENABLE_HICACHE_SWA_TOMBSTONE_BACKUP"),
                "0" if enabled else None,
            )
            if enabled:
                self.assertEqual(command[command.index("--hicache-ratio") + 1], "2.0")
                self.assertEqual(
                    command[command.index("--hicache-io-backend") + 1], "direct"
                )
                self.assertEqual(
                    command[command.index("--hicache-write-policy") + 1], "write_back"
                )
        with self.assertRaises(ValueError):
            launch.validate(self.args("--prefill-hicache-ratio", "1"))

    def test_branch_pins_and_candidate_indexer_are_explicit(self):
        self.assertEqual(
            set(launch.required_versions()),
            {"torch", "transformers", "flashinfer-python", "sglang-kernel"},
        )
        plan = launch.build_plan(self.args("--candidate-indexer", "deepgemm"))
        for worker in plan["workers"]:
            self.assertEqual(
                worker["env"]["SGLANG_DSV41_DEEP_GEMM_CANDIDATE_INDEXER"], "1"
            )

    def test_checkpoint_budget_counts_two_copies_not_four(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            config = dict(
                model_type="deepseek_v41",
                text_config=dict(
                    engram_num_embeddings=[100, 200],
                    engram_layer_ids=[0, 14],
                    engram_head_dim=256,
                    num_attention_heads=64,
                    o_groups=8,
                    n_routed_experts=256,
                ),
            )
            (path / "config.json").write_text(json.dumps(config))
            (path / "model-00001.safetensors").write_bytes(b"test")
            result = launch.checkpoint_budget(path)
            self.assertEqual(result["engram_bytes_per_instance"], 300 * (256 + 8))
            self.assertEqual(result["engram_bytes_pd_pair"], 2 * 300 * (256 + 8))
            # nvidia/DeepSeek-V4.1-Flash-NVFP4 packs two e2m1 values per byte.
            fp4_config = dict(
                config, quantization_config=dict(engram_embed_quant="mxfp4")
            )
            (path / "config.json").write_text(json.dumps(fp4_config))
            result = launch.checkpoint_budget(path)
            self.assertEqual(result["engram_bytes_per_instance"], 300 * (128 + 8))
            # CP2: 2 bits per value and one bf16 scale per row.
            cp2_config = dict(config, quantization_config=dict(engram_embed_quant="cp2"))
            (path / "config.json").write_text(json.dumps(cp2_config))
            result = launch.checkpoint_budget(path)
            self.assertEqual(result["engram_quant"], "cp2")
            self.assertEqual(result["engram_bytes_per_instance"], 300 * (64 + 2))
            (path / "config.json").write_text(json.dumps(config))
            index = dict(
                metadata={"total_size": 100},
                weight_map={
                    "a": "model-00001.safetensors",
                    "b": "model-00002.safetensors",
                },
            )
            (path / "model.safetensors.index.json").write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                launch.checkpoint_budget(path)
            (path / "model-00002.safetensors").write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "truncated"):
                launch.checkpoint_budget(path)
            config["text_config"]["o_groups"] = 1
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "TP2/EP2"):
                launch.checkpoint_budget(path)
            # 6 splits two ways but not four; TP4 is checked before the shards.
            config["text_config"]["o_groups"] = 6
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "truncated"):
                launch.checkpoint_budget(path)
            with self.assertRaisesRegex(ValueError, "TP4/EP4"):
                launch.checkpoint_budget(path, (2, 4))

    def test_host_registration_failure_cannot_be_bypassed_with_unpinned_memory(self):
        self.assertIn(
            "unsupported",
            probe.host_access_error(
                dict(
                    host_register_supported=0,
                    can_map_host_memory=1,
                    pageable_memory_access=0,
                )
            ),
        )
        self.assertIsNone(
            probe.host_access_error(
                dict(
                    host_register_supported=1,
                    can_map_host_memory=1,
                    pageable_memory_access=0,
                )
            )
        )

    def test_compaction_counts_only_normal_zone_2mib_blocks(self):
        # /proc/buddyinfo when CC cuInit failed, and after the workers exited.
        failed = (
            "Node 0, zone      DMA      1      2      1      0      1      1      1      1      2      2      1\n"
            "Node 0, zone    DMA32      9     12     17     10     12     11     10      7      8      2    245\n"
            "Node 0, zone   Normal  31325  11837   9059  13325  22573    530    133     75     33      0      0\n"
        )
        recovered = failed.replace("33      0      0", "33    872    225")
        self.assertEqual(launch.free_contiguous_blocks(failed), 0)
        self.assertEqual(launch.free_contiguous_blocks(recovered), 872 + 2 * 225)
        with (
            patch.object(launch.subprocess, "run") as run,
            patch.object(launch.Path, "read_text", return_value=failed),
            patch.object(launch.os, "geteuid", return_value=1000),
        ):
            with self.assertRaisesRegex(RuntimeError, "only 0 free 2 MiB"):
                launch.compact_host_memory()
            self.assertEqual(run.call_args.args[0][:2], ["sudo", "-n"])
        # The container runs as root and has no sudo binary.
        with (
            patch.object(launch.subprocess, "run") as run,
            patch.object(launch.Path, "read_text", return_value=recovered),
            patch.object(launch.os, "geteuid", return_value=0),
        ):
            launch.compact_host_memory()
            self.assertEqual(run.call_args.args[0][:2], ["sh", "-c"])

    def test_readiness_checks_all_owned_processes_before_http(self):
        process = Mock()
        process.poll.return_value = 1
        process.returncode = 1
        with patch.object(launch.urllib.request, "urlopen") as get:
            with self.assertRaisesRegex(RuntimeError, "prefill exited"):
                launch.wait_ready("http://localhost:8032", [("prefill", process)], 5)
            get.assert_not_called()

    def test_failed_preflight_never_starts_workers(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            with (
                patch.object(
                    launch,
                    "preflight",
                    return_value={
                        "passed": False,
                        "errors": ["unsupported host access"],
                    },
                ),
                patch.object(launch, "serve") as serve,
            ):
                self.assertEqual(
                    launch.main(["--model", "/missing", "--output-dir", str(out)]), 1
                )
                serve.assert_not_called()
            self.assertFalse(json.loads((out / "preflight.json").read_text())["passed"])

    def test_existing_artifacts_are_not_overwritten(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(launch, "preflight") as preflight,
        ):
            self.assertEqual(launch.main(["--model", "/missing", "--output-dir", d]), 1)
            preflight.assert_not_called()


if __name__ == "__main__":
    unittest.main()
