"""Reproducible single-node DeepSeek V4.1 N prefill + M decode PD bring-up.

Standard-library only: --dry-run never imports SGLang or touches CUDA. This is
a qualification candidate, not a measured performance profile. See README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import resource
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# A container image has no .git; confidential/engine/Dockerfile writes this.
SOURCE_RECORD = ROOT / "SOURCE_RECORD.json"
GIB = 1024**3
# The prefill graph cap the server applies when none is given (deepseek_v4_hook.py).
CAPTURED_INDEXER_MAX_SEQ_LEN = 16384
# Worker TP sizes. TP1 cannot hold the ~294 GiB of weights on one B200 or B300,
# but a CED-split prefill builds only the encoder (layers 0-20, ~148 GiB), which
# fits one B300 (or one B200 with a small pool).
TP_SIZES = (2, 4, 8)
PREFILL_TP_SIZES = (1, *TP_SIZES)

# Per-rank memory of a DSV4.1 FP8 worker, measured on the B200 CC VM from the
# release-21eacbd216 TP2 pair's logs (2026-10-19). Pool sizing (--memory-profile)
# derives KV pools from these; HBM fit still needs a real boot.
#   memory.total 183359 MiB; avail at weight-load start 175.25 GiB.
#   Weights: target 142.88 + DSpark draft 3.88 GiB per rank at TP2.
#   Decode pool: 4,194,304 tokens and 64 SWA rings took 8.10 + 0.13 GiB.
#   Prefill pool: 1,572,864 tokens and 16 + 256 SWA rings took 5.56 + 0.24 GiB.
#   Graphs: prefill 12.68 GiB at chunk 12288 (15.28 at 16384), decode 1.75 GiB.
GPU_PROFILES = {
    "B200": dict(hbm_gib=183359 / 1024, measured=True),
    # 288 GB nominal; confirm memory.total on the first B300 boot.
    "B300": dict(hbm_gib=288e9 / GIB, measured=False),
}
CONTEXT_OVERHEAD_GIB = 3.81
WEIGHTS_GIB_TP2 = 146.76
KV_BYTES_PER_TOKEN = 1938
SWA_RING_BYTES = int(10.5 * 2**20)
DECODE_GRAPH_GIB = 1.75
POOL_ROUND_TOKENS = 65536
# A CED-split PP2 prefill stage holds only its encoder layers, every expert at
# TP1/EP1, and no DSpark draft. Weights are checkpoint tensor bytes (6.88-7.04
# GiB per layer; the B200 TP2 rank measures 0.998x half the checkpoint), plus
# embedding and vision tower on stage 0 and the LM head on stage 1. KV per token
# counts each stage's compressed owners: a 584 B latent slot (448 fp8 + 64x2
# bf16 rope + 8) and a 68 B FP4 index slot, one per two tokens at ratio 2.
# Layers 0-7 own kv/index source 2; layers 8-20 own sources 8, 14 (ratio 2)
# and 20 (ratio 1). All 40 layers give 1902 B, 1938 B with the DSpark draft
# (measured). Estimates; only the default 8,13 partition is modelled.
CED_PP2_STAGES = (
    dict(layers="0-7", weights_gib=57.33, kv_bytes=326, ring_share=8 / 40),
    dict(layers="8-20", weights_gib=90.69, kv_bytes=1304, ring_share=13 / 40),
)
# A TP1 CED-split prefill holds both stages on one GPU: their weights, KV slots
# and SWA rings add up (no embedding or LM head is counted twice: stage 0 has the
# embedding and vision tower, stage 1 the LM head).
CED_TP1_ENCODER = dict(
    layers="0-20",
    weights_gib=round(sum(s["weights_gib"] for s in CED_PP2_STAGES), 2),
    kv_bytes=sum(s["kv_bytes"] for s in CED_PP2_STAGES),
    ring_share=sum(s["ring_share"] for s in CED_PP2_STAGES),
)
# The 1017/1214 Engram tables at 2 bits: 768,022,850 rows of 66 bytes. Each CP2
# prefill keeps 1/--num-prefill of them in its GPU memory.
ENGRAM_CP2_GIB = 768022850 * 66 / GIB


def ced_tp1_prefill(args):
    return args.ced_split and args.prefill_tp == 1 and args.prefill_pp == 1


def pool_size(text):
    return text if text == "auto" else int(text)


def hicache_ratio(text):
    return text if text == "auto" else float(text)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Local V4.1 checkpoint")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--num-prefill", type=int, default=1, help="Prefill workers")
    p.add_argument("--num-decode", type=int, default=1, help="Decode workers")
    for role, sizes in (("prefill", PREFILL_TP_SIZES), ("decode", TP_SIZES)):
        p.add_argument(
            f"--{role}-tp",
            type=int,
            choices=sizes,
            default=2,
            help=f"TP (= EP) size of each {role} worker"
            + ("; 1 only with --ced-split (encoder layers only)" if role == "prefill" else ""),
        )
    p.add_argument(
        "--gpus",
        help="N*prefill-tp + M*decode-tp GPUs, prefill workers first, in worker "
        "order; default 0..count-1",
    )
    p.add_argument(
        "--port",
        type=int,
        default=8030,
        help="Router port; prefill i uses +1+i, decode j +1+N+j",
    )
    p.add_argument(
        "--bootstrap-port", type=int, default=8998, help="Prefill i uses this +i"
    )
    p.add_argument(
        "--router-metrics-port",
        type=int,
        default=29000,
        help="Router Prometheus port; distinct per replica on one host",
    )
    p.add_argument(
        "--router-reject-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refuse chat requests carrying video with 400; V4.1 has no video encoder",
    )
    p.add_argument(
        "--router-circuit-breaker",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Router per-worker circuit breaker. Off by default: a pair has one "
        "prefill, so an open circuit refuses every request (503) until it "
        "half-opens, with no other worker to fail over to",
    )
    p.add_argument(
        "--router-retry-max-retries",
        type=int,
        default=2,
        help="Router attempts per request (router default 5); retries of an "
        "overloaded pair add load rather than finding a free worker, except "
        "that a prefill's 429 is retried on another prefill of the pair, one "
        "try each, within this count (1 turns that off)",
    )
    p.add_argument(
        "--router-max-concurrent-requests",
        type=int,
        default=-1,
        help="Router admission ceiling on concurrent requests (-1 = unlimited); "
        "retune live with POST /admission",
    )
    p.add_argument(
        "--router-queue-size",
        type=int,
        help="Requests the router queues at its admission ceiling (router default 100)",
    )
    p.add_argument(
        "--router-queue-timeout-secs",
        type=int,
        help="Longest a queued request waits for admission (router default 60)",
    )
    p.add_argument(
        "--router-request-timeout-secs",
        type=int,
        help="Longest one request may take, its stream included (router default "
        "1800); keep it above the cluster router's and the gateway's limits",
    )
    p.add_argument(
        "--router-max-images-per-request",
        type=int,
        default=0,
        help="Router refuses (400) chat requests carrying more images (0 = no cap)",
    )
    p.add_argument(
        "--router-max-inflight-images",
        type=int,
        default=0,
        help="Router refuses (429) images past this many in flight (0 = no cap)",
    )
    p.add_argument(
        "--router-max-inflight-megapixels",
        type=int,
        default=0,
        help="Router refuses (429) image area past this many megapixels in flight "
        "(0 = no cap); calibrate per deployment",
    )
    p.add_argument(
        "--nccl-port",
        type=int,
        default=29500,
        help="Prefill i uses +i, decode j +N+j",
    )
    p.add_argument("--context-length", type=int, default=16384)
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--prefill-requests", type=int, default=8)
    p.add_argument("--decode-requests", type=int, default=16)
    p.add_argument(
        "--decode-graph-extra-bs",
        type=lambda text: [int(x) for x in text.split(",") if x],
        default=[],
        metavar="BS[,BS...]",
        help="Decode graph batch sizes added to the powers of two, so common "
        "batches do not pad up to the next power",
    )
    p.add_argument(
        "--decode-graph-bs",
        type=lambda text: [int(x) for x in text.split(",") if x],
        default=None,
        metavar="BS[,BS...]",
        help="Decode graph batch sizes replacing the powers of two; "
        "--decode-requests is always added. Fewer sizes mean fewer startup captures",
    )
    p.add_argument(
        "--prefill-graph-bs",
        type=lambda text: [int(x) for x in text.split(",") if x],
        default=None,
        metavar="TOKENS[,TOKENS...]",
        help="Prefill graph token sizes replacing the powers of two from 256; "
        "--chunk-size is always added. Fewer sizes mean fewer startup captures",
    )
    p.add_argument(
        "--decode-polling-interval",
        type=int,
        default=1,
        help="Decode polls KV-transfer state every this many scheduler steps",
    )
    p.add_argument(
        "--decode-radix-cache",
        action="store_true",
        help="Decode keeps each conversation's KV in its own prefix cache, so "
        "prefill sends only the pages past the prefix decode already holds",
    )
    p.add_argument(
        "--warmups",
        metavar="NAME[,NAME...]",
        help="SGLang custom warmups (entrypoints/warmup.py) for every worker, "
        "e.g. confidential_cold_path. They run before the server listens, so a "
        "worker answers /health (and sglang-pair calls it ready) only once warm",
    )
    p.add_argument(
        "--loader-threads",
        type=int,
        help="Shard-reading threads per worker rank (--model-loader-extra-config "
        "num_threads; SGLang's default is 8). In a TDX guest, mmap reads of the "
        "checkpoint collapse with many threads in one process: 4 ranks x 8 threads "
        "read ~5 GB/s each, 4 x 2 threads ~22 GB/s (4x B200, 2026-11-23)",
    )
    p.add_argument(
        "--tokenizer-workers",
        type=int,
        default=1,
        help="Tokenizer processes per worker; each one tokenizes a ~38K-token "
        "chat prompt in about 0.18 s, which caps a single process near 5.7 req/s",
    )
    p.add_argument(
        "--prefill-schedule-policy",
        choices=("fcfs", "hrrn", "lpm", "shortest-prefill-first"),
        default="fcfs",
        help="Prefill waiting-queue order; hrrn favours short uncached prompts "
        "but ages long ones by the prefill tokens processed while they wait",
    )
    p.add_argument(
        "--worker-metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prometheus /metrics on each worker's HTTP port (--enable-metrics): "
        "token rates, prefix-cache hits, KV use, evictions, HiCache traffic, "
        "retractions, queues and latency histograms; loadtest/live_metrics.py "
        "reads them",
    )
    p.add_argument(
        "--grammar-backend",
        choices=("xgrammar", "device_fsm"),
        help="Every worker's --grammar-backend; unset leaves SGLang's default "
        "(xgrammar). device_fsm keeps regex, JSON schema and regular grammars "
        "on the GPU, with xgrammar as its host fallback",
    )
    p.add_argument(
        "--oracle-decode",
        action="store_true",
        help="Benchmark only: accept forced_text (Oracle decoding, "
        "loadtest/oracle_scorecard.py). Requests may then dictate their output; "
        "never enable on a serving deployment",
    )
    p.add_argument(
        "--oracle-commit-len",
        type=int,
        default=0,
        help="With --oracle-decode: tokens DSpark commits per decode step for "
        "forced requests (set to the production accept length); 0 = the "
        "target's own acceptance of the forced tokens",
    )
    p.add_argument(
        "--request-time-stats",
        action="store_true",
        help="Log per-request phase durations (bootstrap, queue, forward, transfer) "
        "on both roles; diagnostic",
    )
    for role in ("prefill", "decode"):
        p.add_argument(
            f"--{role}-env",
            action="append",
            default=[],
            metavar="SGLANG_KEY=VALUE",
            help="Worker environment override; SGLANG_* or NCCL_* keys only",
        )
    p.add_argument(
        "--ced-split",
        action="store_true",
        help="CED split: prefill runs only the encoder layers (no DSpark); decode "
        "replays each prompt tail through every layer",
    )
    p.add_argument(
        "--prefill-pp",
        type=int,
        default=1,
        help="Pipeline stages for each prefill worker on its two GPUs (TP1 per stage)",
    )
    p.add_argument(
        "--prefill-pp-async-batch-depth",
        type=int,
        default=0,
        help="Extra in-flight microbatches per prefill pipeline (--pp-async-batch-depth); "
        "exchanges stage outputs before the next launch instead of after it",
    )
    p.add_argument(
        "--prefill-pp-partition",
        default=None,
        help="Layers per prefill pipeline stage (SGLANG_PP_LAYER_PARTITION); stages "
        "must split at kv_source layers. With --ced-split the default is 8,13.",
    )
    p.add_argument(
        "--prefill-hoist-per-batch",
        action="store_true",
        help="Not available on cc-main (its rewritten low-ratio indexer has its own "
        "hoisting); kept so old commands fail clearly",
    )
    p.add_argument(
        "--prefill-graph-eager-indexer",
        action="store_true",
        help="Replaced by --prefill-graph-max-seq-len; kept so old commands fail "
        "clearly",
    )
    p.add_argument(
        "--prefill-graph-max-seq-len",
        type=int,
        metavar="N",
        help="Longest context (cached prefix plus new tokens) the split prefill graphs "
        "replay; longer contexts prefill the whole step eagerly. Default: "
        f"--context-length when it exceeds the server's {CAPTURED_INDEXER_MAX_SEQ_LEN} "
        "cap (without --prefill-bounded-replay), so every allowed context replays; "
        "otherwise the server's cap. Above that cap the prefill ratio-1/2 index "
        "layers run as eager breaks (SGLANG_OPT_DSV41_PREFILL_GRAPH_EAGER_INDEXER). "
        "Needs --split-cuda-graphs; not validated with --prefill-bounded-replay",
    )
    p.add_argument(
        "--prefill-swa-prefix-tails",
        type=int,
        help="Prefill-only --swa-prefix-tails; default keeps the server's 4x request cap",
    )
    p.add_argument(
        "--decode-swa-prefix-tails",
        type=int,
        help="Decode-only --swa-prefix-tails: radix-cached prefixes whose SWA tail "
        "decode keeps resumable (one window plus one page each, on every layer and "
        "the draft's); default keeps the server's 4x request cap",
    )
    p.add_argument(
        "--prefill-hicache-ratio",
        type=hicache_ratio,
        help="Enable HiCache on prefill with a host pool this many times its GPU KV "
        "pool; decode has no radix cache to extend. auto sizes it from host RAM at "
        "launch: MemAvailable, less Engram tables no resident holder already pins, "
        "less --host-reserve-gib, split across prefill workers, rounded down to a "
        "multiple of 0.5 and capped at --prefill-hicache-max-ratio; HiCache stays "
        "off when that is not above 1",
    )
    p.add_argument(
        "--prefill-hicache-max-ratio",
        type=float,
        default=8,
        help="Cap for --prefill-hicache-ratio auto. 8 on dsv41.env's 1.5M-token pool "
        "is ~90 GiB of pinned host RAM per prefill worker (estimate; ratio 4 measured "
        "~56 GB)",
    )
    p.add_argument(
        "--host-available-gib",
        type=float,
        help="Host RAM --prefill-hicache-ratio auto may use, instead of MemAvailable "
        "at launch (to plan another machine with --dry-run)",
    )
    p.add_argument(
        "--prefill-hicache-size-gib",
        type=int,
        help="HiCache host pool per prefill rank in GiB (--hicache-size) instead of "
        "--prefill-hicache-ratio; at B300 pool sizes a ratio would exceed host RAM",
    )
    p.add_argument(
        "--prefill-hicache-io-backend",
        choices=("direct", "kernel"),
        default="direct",
        help="HiCache host<->GPU copies: direct uses the copy engines; under CC the "
        "kernel backend took 72 ms per transfer and 48%% of prefill GPU time",
    )
    p.add_argument(
        "--prefill-hicache-write-policy",
        choices=("write_back", "write_through", "write_through_selective"),
        default="write_back",
        help="write_back copies KV to host only when the GPU pool evicts it",
    )
    p.add_argument(
        "--max-total-tokens",
        type=pool_size,
        default=65536,
        help="Per worker KV cap; auto derives it from --memory-profile",
    )
    p.add_argument(
        "--decode-max-total-tokens",
        type=pool_size,
        help="Decode KV cap; defaults to --max-total-tokens; auto as above",
    )
    p.add_argument(
        "--memory-profile",
        choices=tuple(GPU_PROFILES),
        help="GPU memory model for auto pool sizes and the launch plan's memory "
        "estimate; preflight checks the GPUs' memory.total against it",
    )
    for role, gib in (("prefill", 10.0), ("decode", 6.0)):
        p.add_argument(
            f"--{role}-transient-reserve-gib",
            type=float,
            default=gib,
            help=f"HBM {role} keeps free of KV pools for activations and kernel "
            "workspaces (the eager indexer's logits tiles, up to 2 GiB each); "
            "used only by --memory-profile sizing",
        )
    p.add_argument("--mem-fraction", type=float, default=0.80)
    p.add_argument("--dspark-block-size", type=int, default=5)
    p.add_argument(
        "--no-dspark", action="store_true", help="Matched target-only control"
    )
    p.add_argument(
        "--candidate-indexer",
        choices=("torch", "deepgemm"),
        default="torch",
        help="DeepGEMM is an unqualified A/B candidate; requires sparse MQA kernels",
    )
    p.add_argument(
        "--host-layout", choices=("auto", "shared", "private"), default="auto"
    )
    p.add_argument(
        "--transport",
        choices=("rdma", "intra-node-nvlink", "tcp"),
        default="intra-node-nvlink",
    )
    p.add_argument("--ib-device")
    p.add_argument(
        "--devtools-mode",
        choices=("off", "on"),
        default="off",
        help="Required existing GPU DevTools mode; checks the mode without changing it",
    )
    p.add_argument(
        "--gpu-models",
        default="B300,GB300",
        help="Comma-separated GPU name substrings accepted by preflight",
    )
    p.add_argument("--parallel-load", action="store_true")
    p.add_argument(
        "--custom-all-reduce",
        choices=("off", "on"),
        default="off",
        help="on: TP groups use CustomAllReduceV2 (CUDA IPC push/pull) instead of the "
        "NCCL control, and preflight probes it with probe_custom_all_reduce.py; "
        "off passes --disable-custom-all-reduce. FlashInfer fusion stays off",
    )
    p.add_argument(
        "--prefill-bounded-replay",
        action="store_true",
        help="Run graph prefill layers 21-39 over padded SWA tail buckets",
    )
    p.add_argument(
        "--split-cuda-graphs",
        action="store_true",
        help="Breakable prefill/decode graphs with eager CPU Engram staging",
    )
    p.add_argument(
        "--kernel-cache-dir",
        type=Path,
        help="Reuse a shared kernel cache from a compatible prior run",
    )
    p.add_argument("--smoke-timeout", type=int, default=600)
    p.add_argument(
        "--pair-warmup",
        choices=("auto", "on", "off"),
        default="auto",
        help="After the smoke test, run requests through the router at every "
        "decode batch size and at assorted prompt and prefix lengths, so both "
        "workers (and a CED decode's tail replays) load their kernels before the "
        "pair serves; auto: on with --ced-split",
    )
    p.add_argument(
        "--serving-mark-dir",
        type=Path,
        help="Module-load watch: the workers wait for this launcher's serving mark "
        "(written here after the pair warmup) instead of marking at the end of "
        "their own warmups, which never ran the pair's live shapes",
    )
    p.add_argument(
        "--resident-engram-pid",
        type=int,
        help="PID holding complete read-only mlocked Engram shards",
    )
    p.add_argument(
        "--cpu-engram-staging",
        action="store_true",
        help="Experimental eager CPU gather from shared checkpoint mappings",
    )
    p.add_argument(
        "--engram-cp2",
        action="store_true",
        help="The checkpoint stores 2-bit CP Engram tables (engram_embed_quant "
        "cp2): prefill i keeps row shard i of --num-prefill on its GPU and every "
        "worker reads the tables over NVLink. Overrides --cpu-engram-staging and "
        "--resident-engram-pid, which need fp8 tables; needs TP1 prefills. With "
        "several prefills the workers start together (--parallel-load): each "
        "prefill waits for the others' shards before it is ready",
    )
    p.add_argument(
        "--engram-cp2-dir",
        help="Directory with 2-bit CP Engram tables (cp2_index.json) for an fp8 "
        "checkpoint, relative to --model unless absolute. Prefills keep their fp8 "
        "lookups and staging and also host row shard i of --num-prefill on their GPU; "
        "decode reads only the CP2 tables, over NVLink. Needs TP1 prefills",
    )
    p.add_argument(
        "--engram-cp2-on-decode",
        action="store_true",
        help="With --engram-cp2-dir: the decode TP ranks host the CP2 shards (rank r "
        "keeps shard r of the decode TP size and reads the others over NVLink), and "
        "the prefills keep only their fp8 lookups and staging. Any prefill TP",
    )
    p.add_argument(
        "--compact-host-memory",
        action="store_true",
        help="Before each worker starts, drop the page cache and compact host memory "
        "(sudo -n), then require free 2 MiB blocks for the CC driver's CUDA init",
    )
    p.add_argument("--host-reserve-gib", type=float, default=32)
    p.add_argument("--startup-timeout", type=int, default=18000)
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/dsv41-pd"))
    p.add_argument(
        "--install-root",
        type=Path,
        help="Checkout root the plan's workers import SGLang from (PYTHONPATH "
        "<root>/python); default this launcher's own checkout. Set it to plan for "
        "another filesystem, e.g. /opt/sglang inside the engine image",
    )
    p.add_argument(
        "--source-revision",
        help="Commit recorded as the plan's revision instead of SOURCE_RECORD.json "
        "or git HEAD (a build without .git)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--preflight-only", action="store_true")
    return p


def worker_specs(args):
    """Per-worker role, name, TP size and ports; prefill workers first."""
    n, m = args.num_prefill, args.num_decode
    specs = [
        dict(
            role="prefill",
            name="prefill" if n == 1 else f"prefill{i}",
            tp=args.prefill_tp,
            port=args.port + 1 + i,
            nccl_port=args.nccl_port + i,
            bootstrap_port=args.bootstrap_port + i,
        )
        for i in range(n)
    ]
    # Decode serves no bootstrap registry; its flag is only the default prefill
    # target for requests that omit bootstrap_port.
    specs += [
        dict(
            role="decode",
            name="decode" if m == 1 else f"decode{j}",
            tp=args.decode_tp,
            port=args.port + 1 + n + j,
            nccl_port=args.nccl_port + n + j,
            bootstrap_port=args.bootstrap_port,
        )
        for j in range(m)
    ]
    return specs


def weights_gib(tp):
    """Per-rank weights; only TP2 is measured, others assume even sharding + 5%."""
    return WEIGHTS_GIB_TP2 if tp == 2 else WEIGHTS_GIB_TP2 * 2 / tp * 1.05


def swa_rings(args, role):
    """Requests plus prefix tails: each holds one sliding-window ring per rank."""
    if role == "decode":
        return args.decode_requests + (args.decode_swa_prefix_tails or 0)
    tails = args.prefill_swa_prefix_tails
    return args.prefill_requests * (5 if tails is None else 1) + (tails or 0)


def rank_budget(args, role, *, weights, kv_bytes, ring_share=1.0, tokens=None):
    """One rank's HBM budget in GiB; pool_tokens is the largest KV pool (rounded
    down) that leaves the role's transient reserve free and keeps weights plus
    pools within --mem-fraction of HBM. With `tokens`, it reports that pool."""
    hbm = GPU_PROFILES[args.memory_profile]["hbm_gib"]
    graphs = 0.0
    if args.split_cuda_graphs:
        # Linear in the largest prefill bucket: 12.68 GiB at 12288, 15.28 at 16384.
        graphs = (
            12.68 + (args.chunk_size - 12288) * (15.28 - 12.34) / 4096
            if role == "prefill"
            else DECODE_GRAPH_GIB
        )
    transient = getattr(args, f"{role}_transient_reserve_gib")
    rings_gib = swa_rings(args, role) * SWA_RING_BYTES * ring_share / GIB
    room = min(
        hbm - CONTEXT_OVERHEAD_GIB - weights - graphs - transient,
        hbm * args.mem_fraction - weights,
    )
    max_tokens = (
        max(0, int((room - rings_gib) * GIB // kv_bytes))
        // POOL_ROUND_TOKENS
        * POOL_ROUND_TOKENS
    )
    tokens = max_tokens if tokens is None else tokens
    pool_gib = tokens * kv_bytes / GIB + rings_gib
    return dict(
        hbm_gib=round(hbm, 2),
        weights_gib=round(weights, 2),
        graphs_gib=round(graphs, 2),
        transient_reserve_gib=transient,
        kv_bytes_per_token=kv_bytes,
        pool_tokens=tokens,
        pool_gib=round(pool_gib, 2),
        max_pool_tokens=max_tokens,
        free_gib=round(hbm - CONTEXT_OVERHEAD_GIB - weights - graphs - pool_gib, 2),
        contexts_resident=tokens // args.context_length,
    )


def pool_estimate(args, role, tp, tokens=None):
    """Per-rank HBM budget of one worker under --memory-profile.

    A PP2 CED prefill is budgeted per stage; both stages share one token pool,
    so the tighter stage sets max_pool_tokens.
    """
    if role == "prefill" and args.prefill_pp > 1:
        if not args.ced_split or args.prefill_pp_partition not in (None, "8,13"):
            raise ValueError(
                "--memory-profile models PP prefill only as a CED split with the "
                "default 8,13 partition"
            )

        def stage_budget(stage, stage_tokens):
            return dict(
                layers=stage["layers"],
                **rank_budget(
                    args,
                    role,
                    weights=stage["weights_gib"],
                    kv_bytes=stage["kv_bytes"],
                    ring_share=stage["ring_share"],
                    tokens=stage_tokens,
                ),
            )

        max_tokens = min(
            stage_budget(stage, None)["max_pool_tokens"] for stage in CED_PP2_STAGES
        )
        stages = [
            stage_budget(stage, max_tokens if tokens is None else tokens)
            for stage in CED_PP2_STAGES
        ]
        return dict(
            pool_tokens=stages[0]["pool_tokens"],
            max_pool_tokens=max_tokens,
            contexts_resident=stages[0]["contexts_resident"],
            stages=stages,
            estimated="per-stage weights, KV bytes, graphs and SWA share",
        )
    if role == "prefill" and ced_tp1_prefill(args):
        # validate() allows CP2 tables only with these TP1 prefills.
        hosts_cp2 = args.engram_cp2 or (
            args.engram_cp2_dir and not args.engram_cp2_on_decode
        )
        cp2_gib = ENGRAM_CP2_GIB / args.num_prefill if hosts_cp2 else 0.0
        return dict(
            layers=CED_TP1_ENCODER["layers"],
            **(dict(engram_cp2_gib=round(cp2_gib, 2)) if hosts_cp2 else {}),
            **rank_budget(
                args,
                role,
                weights=CED_TP1_ENCODER["weights_gib"] + cp2_gib,
                kv_bytes=CED_TP1_ENCODER["kv_bytes"],
                ring_share=CED_TP1_ENCODER["ring_share"],
                tokens=tokens,
            ),
            estimated="sum of the two CED PP2 stages' weights, KV bytes and SWA share",
        )
    if role == "decode" and args.engram_cp2_dir and args.engram_cp2_on_decode:
        # Each decode TP rank hosts 1/tp of the CP2 tables.
        cp2_gib = ENGRAM_CP2_GIB / tp
        return dict(
            engram_cp2_gib=round(cp2_gib, 2),
            **rank_budget(
                args,
                role,
                weights=weights_gib(tp) + cp2_gib,
                kv_bytes=KV_BYTES_PER_TOKEN,
                tokens=tokens,
            ),
        )
    return rank_budget(
        args, role, weights=weights_gib(tp), kv_bytes=KV_BYTES_PER_TOKEN, tokens=tokens
    )


def hicache_host_bytes(args, tp, tokens, ratio=None):
    """Host RAM of one prefill worker's HiCache pools (all ranks); 0 if off."""
    ranks = args.prefill_pp if args.prefill_pp > 1 else tp
    if args.prefill_hicache_size_gib is not None:
        return args.prefill_hicache_size_gib * GIB * ranks
    ratio = args.prefill_hicache_ratio if ratio is None else ratio
    if ratio is None:
        return 0
    rings = swa_rings(args, "prefill") * SWA_RING_BYTES
    if args.prefill_pp > 1 and args.ced_split:
        # Each stage mirrors only its own layers' device pool.
        return sum(
            int(ratio * (tokens * stage["kv_bytes"] + rings * stage["ring_share"]))
            for stage in CED_PP2_STAGES
        )
    if ced_tp1_prefill(args):
        return int(
            ratio
            * (
                tokens * CED_TP1_ENCODER["kv_bytes"]
                + rings * CED_TP1_ENCODER["ring_share"]
            )
        )
    device = tokens * KV_BYTES_PER_TOKEN + rings
    return int(ratio * device) * ranks


def engram_host_bytes(args, budget):
    """Host RAM the workers' Engram tables need, given checkpoint_budget()."""
    if args.engram_cp2:
        # The prefills keep the CP2 tables in GPU memory.
        return 0
    if args.cpu_engram_staging:
        # Staging shares the checkpoint's page cache across every worker.
        return budget["engram_bytes_per_instance"]
    return (args.num_prefill + args.num_decode) * budget["engram_bytes_per_instance"]


def host_available_bytes():
    return next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )


def resolve_hicache_ratio(args):
    """Replace --prefill-hicache-ratio auto with a ratio that fits host RAM, once.

    With a resident Engram holder (dsv41-engram-cache.service, passed as
    --resident-engram-pid) the one shared copy of the tables is already pinned and
    out of MemAvailable, and staged workers map those pages, so the tables are not
    counted again; preflight still checks the measured credit. Without one, the
    tables the workers will load come out of the budget."""
    if args.prefill_hicache_ratio != "auto":
        return
    if args.host_available_gib is not None:
        available = int(args.host_available_gib * GIB)
    else:
        available = host_available_bytes()
    engram = 0
    if not args.resident_engram_pid and not args.engram_cp2:
        try:
            budget = checkpoint_budget(args.model, (args.prefill_tp, args.decode_tp))
        except (OSError, ValueError) as exc:
            raise ValueError(
                "--prefill-hicache-ratio auto needs --resident-engram-pid or a "
                f"readable checkpoint to count Engram host RAM: {exc}"
            ) from exc
        engram = engram_host_bytes(args, budget)
    room = available - engram - int(args.host_reserve_gib * GIB)
    per_ratio = hicache_host_bytes(args, args.prefill_tp, args.max_total_tokens, ratio=1)
    fit = max(0.0, room / args.num_prefill / per_ratio)
    ratio = float(min(args.prefill_hicache_max_ratio, int(fit * 2) / 2))
    args.prefill_hicache_auto = dict(
        host_available_gib=round(available / GIB, 1),
        engram_gib=round(engram / GIB, 1),
        host_reserve_gib=args.host_reserve_gib,
        fits_ratio=round(fit, 2),
        ratio=ratio if ratio > 1 else None,
    )
    args.prefill_hicache_ratio = ratio if ratio > 1 else None
    if args.prefill_hicache_ratio is None:
        print(
            f"HiCache off: {room / GIB:.1f} GiB of host RAM left after Engram and the "
            f"reserve fits ratio {fit:.2f} per prefill worker (needs > 1)",
            file=sys.stderr,
            flush=True,
        )


def resolve_pool_sizes(args):
    """Replace "auto" pool sizes with the --memory-profile estimate, once."""
    for name, role, tp in (
        ("max_total_tokens", "prefill", args.prefill_tp),
        ("decode_max_total_tokens", "decode", args.decode_tp),
    ):
        if getattr(args, name) != "auto":
            continue
        if args.memory_profile is None:
            raise ValueError(f"--{name.replace('_', '-')} auto needs --memory-profile")
        setattr(args, name, pool_estimate(args, role, tp)["max_pool_tokens"])


def validate(args):
    if args.engram_cp2 and args.engram_cp2_dir:
        raise ValueError("--engram-cp2 and --engram-cp2-dir are exclusive")
    if args.engram_cp2_on_decode and not args.engram_cp2_dir:
        raise ValueError("--engram-cp2-on-decode needs --engram-cp2-dir")
    if (args.engram_cp2 or (args.engram_cp2_dir and not args.engram_cp2_on_decode)) and (
        args.prefill_tp != 1 or args.prefill_pp != 1
    ):
        raise ValueError("CP2 tables keep one shard per prefill: needs TP1 PP1 prefills")
    if args.engram_cp2:
        # Layout builds pass the fp8 flags for every plan; CP2 tables replace them.
        args.cpu_engram_staging = False
        args.resident_engram_pid = None
        # A CP2 prefill is ready only after it maps every other prefill's shard.
        args.parallel_load = args.num_prefill > 1
    if args.oracle_commit_len and not args.oracle_decode:
        raise ValueError("--oracle-commit-len needs --oracle-decode")
    if args.oracle_commit_len < 0 or (
        args.oracle_commit_len and not args.no_dspark
        and args.oracle_commit_len > args.dspark_block_size + 1
    ):
        raise ValueError(
            "--oracle-commit-len must be 0..dspark-block-size+1 "
            f"({args.dspark_block_size + 1})"
        )
    if args.router_retry_max_retries < 1:
        raise ValueError("--router-retry-max-retries must be at least 1")
    if args.router_max_concurrent_requests == 0 or args.router_max_concurrent_requests < -1:
        raise ValueError("--router-max-concurrent-requests must be positive, or -1")
    for flag, value in (
        ("--router-queue-size", args.router_queue_size),
        ("--router-queue-timeout-secs", args.router_queue_timeout_secs),
        ("--router-max-images-per-request", args.router_max_images_per_request),
        ("--router-max-inflight-images", args.router_max_inflight_images),
        ("--router-max-inflight-megapixels", args.router_max_inflight_megapixels),
    ):
        if value is not None and value < 0:
            raise ValueError(f"{flag} must not be negative")
    # The router refuses 0 only after the workers have loaded.
    if args.router_request_timeout_secs is not None and args.router_request_timeout_secs < 1:
        raise ValueError("--router-request-timeout-secs must be positive")
    if args.prefill_hoist_per_batch:
        raise ValueError(
            "--prefill-hoist-per-batch is not ported to cc-main: upstream rewrote "
            "the DeepSeek-V4.1 low-ratio prefill indexer it optimized"
        )
    if args.prefill_graph_eager_indexer:
        raise ValueError(
            "--prefill-graph-eager-indexer is replaced by --prefill-graph-max-seq-len N"
        )
    if args.decode_polling_interval < 1:
        raise ValueError("--decode-polling-interval must be at least 1")
    if args.loader_threads is not None and args.loader_threads < 1:
        raise ValueError("--loader-threads must be positive")
    if args.tokenizer_workers < 1:
        raise ValueError("--tokenizer-workers must be at least 1")
    if any(bs < 1 for bs in args.decode_graph_extra_bs):
        raise ValueError("--decode-graph-extra-bs sizes must be positive")
    if args.decode_graph_extra_bs and not args.split_cuda_graphs:
        raise ValueError("--decode-graph-extra-bs requires --split-cuda-graphs")
    for flag, sizes in (
        ("--decode-graph-bs", args.decode_graph_bs),
        ("--prefill-graph-bs", args.prefill_graph_bs),
    ):
        if sizes is None:
            continue
        if not sizes or any(bs < 1 for bs in sizes):
            raise ValueError(f"{flag} sizes must be positive")
        if not args.split_cuda_graphs:
            raise ValueError(f"{flag} requires --split-cuda-graphs")
    if args.prefill_graph_max_seq_len is not None:
        if args.prefill_graph_max_seq_len <= 0:
            raise ValueError("prefill_graph_max_seq_len must be positive")
        if not args.split_cuda_graphs:
            raise ValueError("--prefill-graph-max-seq-len requires --split-cuda-graphs")
        if (
            args.prefill_graph_max_seq_len > CAPTURED_INDEXER_MAX_SEQ_LEN
            and args.prefill_bounded_replay
        ):
            raise ValueError(
                "--prefill-graph-max-seq-len above "
                f"{CAPTURED_INDEXER_MAX_SEQ_LEN} is not validated with "
                "--prefill-bounded-replay"
            )
    if args.prefill_hicache_ratio not in (None, "auto") and args.prefill_hicache_ratio <= 1:
        raise ValueError("--prefill-hicache-ratio must exceed 1")
    if args.prefill_hicache_max_ratio <= 1:
        raise ValueError("--prefill-hicache-max-ratio must exceed 1")
    if args.prefill_hicache_size_gib is not None:
        if args.prefill_hicache_ratio is not None:
            raise ValueError(
                "--prefill-hicache-size-gib and --prefill-hicache-ratio are exclusive"
            )
        if args.prefill_hicache_size_gib <= 0:
            raise ValueError("--prefill-hicache-size-gib must be positive")
    if args.ced_split and args.prefill_bounded_replay:
        raise ValueError(
            "--ced-split and --prefill-bounded-replay are mutually exclusive"
        )
    if args.prefill_bounded_replay and not args.split_cuda_graphs:
        raise ValueError("--prefill-bounded-replay requires --split-cuda-graphs")
    if args.split_cuda_graphs and not (args.cpu_engram_staging or args.engram_cp2):
        raise ValueError("Split graphs require CPU staging or --engram-cp2")
    if args.resident_engram_pid is not None and args.resident_engram_pid <= 0:
        raise ValueError("Resident Engram PID must be positive")
    if args.parallel_load and not (args.cpu_engram_staging or args.engram_cp2):
        raise ValueError("Parallel loading requires CPU staging or --engram-cp2")
    if args.resident_engram_pid and not args.cpu_engram_staging:
        raise ValueError("Resident-page credit requires CPU staging")
    if args.num_prefill <= 0 or args.num_decode <= 0:
        raise ValueError("num_prefill and num_decode must be positive")
    if args.prefill_pp > 1 and args.prefill_tp != 2:
        raise ValueError("--prefill-pp splits a two-GPU worker; needs --prefill-tp 2")
    if args.prefill_tp == 1 and not args.ced_split:
        raise ValueError(
            "--prefill-tp 1 needs --ced-split: only the encoder layers fit one GPU"
        )
    resolve_pool_sizes(args)
    resolve_hicache_ratio(args)
    num_gpus = args.num_prefill * args.prefill_tp + args.num_decode * args.decode_tp
    gpu_error = f"--gpus must contain {num_gpus} distinct nonnegative indices"
    try:
        gpus = (
            [int(x) for x in args.gpus.split(",")]
            if args.gpus is not None
            else list(range(num_gpus))
        )
    except ValueError as exc:
        raise ValueError(gpu_error) from exc
    if len(gpus) != num_gpus or len(set(gpus)) != num_gpus or min(gpus) < 0:
        raise ValueError(gpu_error)
    specs = worker_specs(args)
    ports = [
        args.port,
        *(spec["port"] for spec in specs),
        *(spec["bootstrap_port"] for spec in specs if spec["role"] == "prefill"),
        *(spec["nccl_port"] for spec in specs),
        args.router_metrics_port,
    ]
    if len(set(ports)) != len(ports) or any(not 1024 <= x <= 65535 for x in ports):
        raise ValueError(
            "Router, worker, bootstrap, NCCL and router metrics ports must be distinct and in 1024..65535"
        )
    for name in (
        "context_length",
        "chunk_size",
        "prefill_requests",
        "decode_requests",
        "max_total_tokens",
        "dspark_block_size",
        "startup_timeout",
        "smoke_timeout",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.decode_max_total_tokens is not None and args.decode_max_total_tokens <= 0:
        raise ValueError("decode_max_total_tokens must be positive")
    if not 0 < args.mem_fraction < 1 or args.host_reserve_gib < 0:
        raise ValueError("Require 0 < mem-fraction < 1 and host-reserve-gib >= 0")
    if (
        args.chunk_size > args.context_length
        or args.context_length > args.max_total_tokens
    ):
        raise ValueError("Require chunk-size <= context-length <= max-total-tokens")
    return gpus, ports


def prefill_graph_max_seq_len(args):
    """The prefill graph cap: the explicit one, else the whole context once it is
    past the captured indexer's window. A capped step past the cap runs every layer
    eagerly, and under CC that host time dwarfs the GPU work, while the eager index
    layers make a longer cap cost no static graph memory (their scoring is sized by
    the live rows, and the page table is rebuilt per replay)."""
    if args.prefill_graph_max_seq_len is not None:
        return args.prefill_graph_max_seq_len
    if (
        args.split_cuda_graphs
        and not args.prefill_bounded_replay
        and args.context_length > CAPTURED_INDEXER_MAX_SEQ_LEN
    ):
        return args.context_length
    return None


def prefill_parallelism(command, *, pp, async_batch_depth=0):
    if pp == 1:
        return command
    if pp != 2:
        raise ValueError("--prefill-pp supports 1 or 2 stages on a two-GPU worker")
    command = list(command)
    command[command.index("--tp-size") + 1] = "1"
    command[command.index("--ep-size") + 1] = "1"
    command += ["--pp-size", str(pp)]
    if async_batch_depth:
        command += ["--pp-async-batch-depth", str(async_batch_depth)]
    return command


def without_speculative_args(command):
    out = []
    skip = False
    for item in command:
        if skip:
            skip = False
            continue
        if item.startswith("--speculative-"):
            skip = True
            continue
        out.append(item)
    return out


def install_root(args):
    """The checkout root the workers run from: --install-root or this one."""
    return getattr(args, "install_root", None) or ROOT


def source_record():
    """HEAD and `git status --porcelain` of the tree this launcher runs from."""
    if SOURCE_RECORD.exists():
        return json.loads(SOURCE_RECORD.read_text())
    git = ["git", "-C", str(ROOT)]
    return {
        "revision": subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip(),
        "status": subprocess.check_output([*git, "status", "--porcelain"], text=True),
    }


# The client must drop an idle pooled connection before the server closes it. With
# uvicorn's 5 s default, a router POST on a connection uvicorn was closing failed with
# "error sending request" and was not retried; decode then waited 300 s for KV that
# prefill never got (2026-10-17, about once per router run). The image's router has no
# pool-idle flag; its HTTP client keeps idle connections up to reqwest's 90 s default.
ROUTER_POOL_IDLE_S = 90
SERVER_KEEP_ALIVE_S = 300


def engram_cp2_dir(args):
    path = Path(args.engram_cp2_dir)
    # Absolute: the workers do not start in the launcher's working directory.
    return path if path.is_absolute() else Path(args.model).resolve() / path


def check_cp2_tables(args):
    """Every CP2 file is there and fits the checkpoint, before a worker loads weights."""
    path = Path(__file__).with_name("pack_engram_cp2.py")
    spec = importlib.util.spec_from_file_location("pack_engram_cp2", path)
    packer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packer)
    directory = engram_cp2_dir(args) if args.engram_cp2_dir else args.model
    config = json.loads((args.model / "config.json").read_text())
    index = packer.check_cp2_dir(config, directory)
    return dict(directory=str(directory), files=len(packer.cp2_files(index, directory)))


def cp2_dir_env(args, role, prefill_index):
    """--engram-cp2-dir: prefills host a CP2 shard beside their fp8 tables, decode reads CP2 only;
    with --engram-cp2-on-decode the decode TP ranks host the shards and prefills keep fp8."""
    env = {"SGLANG_DSV41_ENGRAM_CP2_DIR": str(engram_cp2_dir(args))}
    if role == "prefill" and args.engram_cp2_on_decode:
        # The decode ranks hold the tables; prefills keep their fp8 lookups only.
        return {}
    if role == "prefill":
        env["SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD"] = f"{prefill_index}/{args.num_prefill}"
        return env
    if args.engram_cp2_on_decode:
        # Each decode TP rank hosts shard tp_rank of tp_size and reads the others.
        env["SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD"] = "tp"
    else:
        env["SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS"] = str(args.num_prefill)
    # The engine refuses CPU staging on a worker that looks up in CP2.
    return dict(
        env,
        SGLANG_DSV41_ENGRAM_CPU_STAGING="0",
        SGLANG_OPT_DSV41_ENGRAM_STAGING_PREFETCH="0",
        SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE="0",
    )


def build_plan(args):
    gpus, _ = validate(args)
    revision = getattr(args, "source_revision", None) or source_record()["revision"]
    common_env = {
        "PYTHONPATH": str(install_root(args) / "python"),
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
        "SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN": "1",
        "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": args.host_layout,
        # Avoid one instance evicting the other's checkpoint page cache.
        "SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE": "0",
        "SGLANG_RAGGED_VERIFY_MODE": "static",
        "SGLANG_ENABLE_DSV41_ENGRAM_KV_PREFETCH": "0",
        "SGLANG_DSV41_DEEP_GEMM_CANDIDATE_INDEXER": (
            "1" if args.candidate_indexer == "deepgemm" else "0"
        ),
        "SGLANG_RUST_SERVER": "0",
        "SGLANG_TIMEOUT_KEEP_ALIVE": str(SERVER_KEEP_ALIVE_S),
        "SGLANG_DSV41_ENGRAM_CPU_STAGING": "1" if args.cpu_engram_staging else "0",
    }
    if args.engram_cp2:
        common_env["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"] = "0"
    if args.oracle_decode:
        common_env.update(
            SGLANG_ENABLE_ORACLE_DECODE="1",
            SGLANG_ORACLE_COMMIT_LEN=str(args.oracle_commit_len),
        )
    if args.transport == "intra-node-nvlink":
        # Mooncake checks MC_FORCE_TCP's presence; even "0" forces TCP.
        common_env.update(
            SGLANG_MOONCAKE_CUSTOM_MEM_POOL="INTRA_NODE_NVLINK",
            MC_INTRANODE_NVLINK="true",
            MOONCAKE_PROTOCOL="rdma",
        )
    elif args.transport == "tcp":
        common_env.update(MC_FORCE_TCP="1", MOONCAKE_PROTOCOL="tcp")
    elif args.transport == "rdma":
        common_env.update(MOONCAKE_PROTOCOL="rdma")
    common = [
        args.python,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(args.model.resolve()),
        "--served-model-name",
        "dsv41",
        "--trust-remote-code",
        # V4.1 puts a space before its DSML tag names (" calls"); V4 parsers miss them.
        "--tool-call-parser",
        "deepseekv41",
        "--reasoning-parser",
        "deepseek-v41",
        # usage.prompt_tokens_details.cached_tokens. Under PD the client gets
        # decode's usage, with the prefill's prefix-cache hit carried over in the
        # KV transfer metadata; prefill sets it too so both answer the same.
        "--enable-cache-report",
        "--host",
        "127.0.0.1",
        "--tp-size",
        "2",
        "--ep-size",
        "2",
        "--dp-size",
        "1",
        "--attention-backend",
        "dsv4",
        "--moe-a2a-backend",
        "none",
        "--moe-runner-backend",
        "auto",
        "--disaggregation-transfer-backend",
        "mooncake",
        "--disaggregation-bootstrap-port",
        str(args.bootstrap_port),
        "--context-length",
        str(args.context_length),
        "--chunked-prefill-size",
        str(args.chunk_size),
        "--mem-fraction-static",
        str(args.mem_fraction),
        "--page-size",
        "256",
        "--kv-cache-dtype",
        "fp8_e4m3",
        *(["--disable-custom-all-reduce"] if args.custom_all_reduce == "off" else []),
        "--enforce-disable-flashinfer-allreduce-fusion",
        "--random-seed",
        "0",
    ]
    if args.ib_device:
        common += ["--disaggregation-ib-device", args.ib_device]
    if not args.no_dspark:
        common += [
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-dspark-block-size",
            str(args.dspark_block_size),
        ]
    bootstrap_index = common.index("--disaggregation-bootstrap-port") + 1
    workers = []
    first_gpu = 0
    prefill_index = 0
    for spec in worker_specs(args):
        role = spec["role"]
        worker_gpus = gpus[first_gpu : first_gpu + spec["tp"]]
        first_gpu += spec["tp"]
        # Prefill workers share one cache: their commands, hence kernels, match.
        cache = (
            args.kernel_cache_dir.resolve()
            if args.kernel_cache_dir
            else args.output_dir.resolve() / "cache" / revision / role
        )
        env = dict(
            common_env,
            CUDA_VISIBLE_DEVICES=",".join(map(str, worker_gpus)),
            TRITON_CACHE_DIR=str(cache / "triton"),
            TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
            FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer"),
            CUDA_CACHE_PATH=str(cache / "nv"),
            SGLANG_CACHE_DIR=str(cache),
            # These three default under HOME, not SGLANG_CACHE_DIR: without them a
            # kernel-cache seed of this tree misses SGLang JIT modules, torch
            # extensions (HiCache's hash) and CuTe DSL kernels.
            SGLANG_JIT_CACHE_DIR=str(cache / "jit"),
            TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions"),
            CUTE_DSL_CACHE_DIR=str(cache / "cute_dsl"),
        )
        if args.prefill_bounded_replay:
            env["SGLANG_OPT_DSV41_PREFILL_TAIL"] = "1"
        if args.engram_cp2 and role == "prefill":
            env["SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD"] = f"{prefill_index}/{args.num_prefill}"
            prefill_index += 1
        elif args.engram_cp2:
            env["SGLANG_DSV41_ENGRAM_CP2_READ_SHARDS"] = str(args.num_prefill)
        if args.engram_cp2_dir:
            env.update(cp2_dir_env(args, role, prefill_index))
            prefill_index += role == "prefill"
        if args.ced_split:
            env["SGLANG_OPT_DSV41_CED_SPLIT"] = "1"
            if role == "prefill":
                # DSpark's verify window on decode (gamma + 1), for the ring sizes.
                env["SGLANG_DSV41_CED_DECODE_DRAFT_TOKENS"] = str(
                    args.dspark_block_size + 1
                )
        if role == "prefill" and args.prefill_hicache_ratio is not None:
            # SWA-only evictions here are mostly superseded conversation tails; the
            # synchronous CC copy that demoted them took 8% of scheduler time for no
            # cache hits (2026-10-18). Leaf demotes still back up evicted tails.
            env["SGLANG_ENABLE_HICACHE_SWA_TOMBSTONE_BACKUP"] = "0"
        if (
            role == "prefill"
            and (prefill_graph_max_seq_len(args) or 0) > CAPTURED_INDEXER_MAX_SEQ_LEN
        ):
            env["SGLANG_OPT_DSV41_PREFILL_GRAPH_EAGER_INDEXER"] = "1"
        if role == "prefill" and args.prefill_pp > 1:
            # Layers 8-13 read layer 8's compressed KV and top-k, so the encoder
            # (layers 0-20) splits at the kv_source layer 8.
            env["SGLANG_PP_LAYER_PARTITION"] = args.prefill_pp_partition or (
                "8,13"
                if args.ced_split
                else ("14,26" if args.prefill_bounded_replay else "")
            )
            if not env["SGLANG_PP_LAYER_PARTITION"]:
                del env["SGLANG_PP_LAYER_PARTITION"]
        for assignment in getattr(args, f"{role}_env", []):
            key, sep, value = assignment.partition("=")
            if (
                not sep
                or not key.startswith(("SGLANG_", "NCCL_"))
                or not key.isidentifier()
            ):
                raise ValueError(f"Invalid worker environment override: {assignment!r}")
            if args.engram_cp2_dir and env.get(key, value) != value and key in cp2_dir_env(
                args, role, 0
            ):
                raise ValueError(f"--engram-cp2-dir sets {key} on {role}: drop {assignment!r}")
            env[key] = value
        requests = args.prefill_requests if role == "prefill" else args.decode_requests
        command = [*common]
        command[bootstrap_index] = str(spec["bootstrap_port"])
        for flag in ("--tp-size", "--ep-size"):
            command[command.index(flag) + 1] = str(spec["tp"])
        if role == "prefill":
            command = prefill_parallelism(
                command,
                pp=args.prefill_pp,
                async_batch_depth=args.prefill_pp_async_batch_depth,
            )
            if args.ced_split:
                command = without_speculative_args(command)
        command += [
            "--disaggregation-mode",
            role,
            "--port",
            str(spec["port"]),
            "--nccl-port",
            str(spec["nccl_port"]),
            "--max-running-requests",
            str(requests),
            "--max-total-tokens",
            str(
                args.decode_max_total_tokens
                if role == "decode" and args.decode_max_total_tokens
                else args.max_total_tokens
            ),
        ]
        if args.tokenizer_workers != 1:
            command += ["--tokenizer-worker-num", str(args.tokenizer_workers)]
        if args.warmups:
            command += ["--warmups", args.warmups]
        if args.loader_threads:
            command += ["--model-loader-extra-config",
                        json.dumps({"num_threads": args.loader_threads})]
        if role == "prefill" and args.prefill_schedule_policy != "fcfs":
            command += ["--schedule-policy", args.prefill_schedule_policy]
        if args.worker_metrics:
            command += ["--enable-metrics"]
        if args.grammar_backend:
            command += ["--grammar-backend", args.grammar_backend]
        if args.request_time_stats:
            command += ["--enable-request-time-stats-logging"]
        if role == "decode" and args.decode_polling_interval != 1:
            command += [
                "--disaggregation-decode-polling-interval",
                str(args.decode_polling_interval),
            ]
        if role == "decode" and args.decode_radix_cache:
            command += ["--disaggregation-decode-enable-radix-cache"]
        if role == "prefill" and args.prefill_swa_prefix_tails is not None:
            command += ["--swa-prefix-tails", str(args.prefill_swa_prefix_tails)]
        if role == "decode" and args.decode_swa_prefix_tails is not None:
            command += ["--swa-prefix-tails", str(args.decode_swa_prefix_tails)]
        if role == "prefill" and (
            args.prefill_hicache_ratio is not None
            or args.prefill_hicache_size_gib is not None
        ):
            # layer_first is the layout M3 qualified under CC; an explicit ratio or
            # size also turns off host-memory auto-sizing, which rejects the DSV4 pool.
            command += [
                "--enable-hierarchical-cache",
                *(
                    ["--hicache-ratio", str(args.prefill_hicache_ratio)]
                    if args.prefill_hicache_size_gib is None
                    else ["--hicache-size", str(args.prefill_hicache_size_gib)]
                ),
                "--hicache-mem-layout",
                "layer_first",
                "--hicache-io-backend",
                args.prefill_hicache_io_backend,
                "--hicache-write-policy",
                args.prefill_hicache_write_policy,
            ]
        if args.split_cuda_graphs:
            # Powers of two up to the chunk, plus the chunk itself so a full chunk
            # never pads to the next bucket.
            prefill_base = (
                {1 << p for p in range(8, 15)}
                if args.prefill_graph_bs is None
                else set(args.prefill_graph_bs)
            )
            prefill_buckets = sorted(
                {bs for bs in prefill_base if bs <= args.chunk_size}
                | ({args.chunk_size} if args.chunk_size >= 256 else set())
            )
            if not prefill_buckets:
                raise ValueError("Split prefill graphs require chunk-size >= 256")
            decode_base = (
                {1 << power for power in range(requests.bit_length())}
                if args.decode_graph_bs is None
                else set(args.decode_graph_bs)
            )
            decode_buckets = sorted(
                {bs for bs in decode_base if bs <= requests}
                | {bs for bs in args.decode_graph_extra_bs if bs <= requests}
                | {requests}
            )
            prefill_graph = {"backend": "breakable", "bs": prefill_buckets}
            max_seq_len = prefill_graph_max_seq_len(args)
            if max_seq_len is not None:
                prefill_graph["max_seq_len"] = max_seq_len
            graph_config = {
                "prefill": (
                    prefill_graph if role == "prefill" else {"backend": "disabled"}
                ),
                "decode": (
                    {"backend": "breakable", "bs": decode_buckets}
                    if role == "decode"
                    else {"backend": "disabled"}
                ),
            }
            command += ["--cuda-graph-config", json.dumps(graph_config)]
            # Explicit both ways: unset, the server turns it on for supported
            # configurations. Prefill runs it only under --prefill-bounded-replay
            # (a CED-split prefill must keep every encoder row).
            if role == "decode" or args.prefill_bounded_replay:
                command += ["--enable-decoder-swa-bounded-replay"]
            else:
                command += ["--no-enable-decoder-swa-bounded-replay"]
        elif role == "decode" and not args.cpu_engram_staging:
            command += ["--cuda-graph-max-bs-decode", str(requests)]
        else:
            command += ["--disable-decode-cuda-graph"]
        if not args.split_cuda_graphs:
            command += [
                "--disable-prefill-cuda-graph",
                "--enable-decoder-swa-bounded-replay",
            ]
        if args.serving_mark_dir is not None:
            env["SGLANG_MODULE_LOAD_WATCH_MARK"] = "external"
            env["SGLANG_MODULE_LOAD_WATCH_DIR"] = str(args.serving_mark_dir)
        worker = dict(
            name=spec["name"],
            command=command,
            env=env,
            url=f"http://127.0.0.1:{spec['port']}",
            port=spec["port"],
        )
        if role == "prefill" and args.num_prefill > 1:
            worker["bootstrap_port"] = spec["bootstrap_port"]
        workers.append(worker)
    router = build_router(args=args, workers=workers)
    n, m, ptp, dtp = args.num_prefill, args.num_decode, args.prefill_tp, args.decode_tp
    prefill = (
        f"PP{args.prefill_pp}xTP1{' CED' if args.ced_split else ''} prefill"
        if args.prefill_pp > 1
        else f"TP{ptp}{' CED' if args.ced_split else ''} prefill"
    )
    if n == m == 1 and ptp == dtp == 2 and args.prefill_pp == 1:
        topology = "1x(TP2 prefill + TP2 decode)"
    else:
        topology = f"{n}x({prefill}) + {m}x(TP{dtp} decode)"
    plan = dict(
        revision=revision,
        status="unqualified",
        physical_gpus=gpus,
        topology=f"{topology}; {'CP2 Engram in prefill GPU memory' if args.engram_cp2 else 'CPU Engram'}; "
        "DP=1 per worker",
        collectives=dict(
            custom_all_reduce=args.custom_all_reduce,
            flashinfer_allreduce_fusion="off",
        ),
        workers=workers,
        router=router,
    )
    if getattr(args, "prefill_hicache_auto", None):
        plan["hicache_auto"] = args.prefill_hicache_auto
    if args.memory_profile is not None:
        plan["memory"] = memory_summary(args)
    return plan


def memory_summary(args):
    """Per-rank HBM and host-RAM estimate per role for the launch plan."""
    profile = GPU_PROFILES[args.memory_profile]
    roles = {}
    for role, tp, tokens in (
        ("prefill", args.prefill_tp, args.max_total_tokens),
        ("decode", args.decode_tp, args.decode_max_total_tokens or args.max_total_tokens),
    ):
        roles[role] = pool_estimate(args, role, tp, tokens)
    host = args.num_prefill * hicache_host_bytes(
        args, args.prefill_tp, args.max_total_tokens
    )
    return dict(
        profile=args.memory_profile,
        profile_measured=profile["measured"],
        per_rank=roles,
        hicache_host_gib_all_prefill=round(host / GIB, 1),
        note="Estimate from B200 TP2 measurements; HBM fit requires a real boot.",
    )


def build_router(args, workers):
    prefill_args = []
    for spec in worker_specs(args)[: args.num_prefill]:
        prefill_args += [
            "--prefill",
            f"http://127.0.0.1:{spec['port']}",
            str(spec["bootstrap_port"]),
        ]
    # The manual policy pins each X-SMG-Routing-Key to one worker per role, keeping
    # a conversation's prefix cache on one prefill (and its decode radix cache, if
    # enabled, on one decode); unkeyed requests fall back to random.
    policy = ["--prefill-policy", "manual"] if args.num_prefill > 1 else []
    if args.num_decode > 1:
        policy += ["--decode-policy", "manual"]
    if policy:
        policy += ["--assignment-mode", "min_group"]
    decode_args = []
    for worker in workers[args.num_prefill :]:
        decode_args += ["--decode", worker["url"]]
    return dict(
        name="router",
        env={"PYTHONPATH": str(install_root(args) / "python")},
        url=f"http://127.0.0.1:{args.port}",
        command=[
            args.python,
            "-m",
            "sglang_router.launch_router",
            "--pd-disaggregation",
            *prefill_args,
            *decode_args,
            *policy,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--prometheus-port",
            str(args.router_metrics_port),
            *router_admission_args(args),
        ],
    )


def router_admission_args(args):
    """The router's admission caps; each is left at the router default unless set."""
    caps = ["--reject-video"] if args.router_reject_video else []
    if not args.router_circuit_breaker:
        caps.append("--disable-circuit-breaker")
    caps += ["--retry-max-retries", str(args.router_retry_max_retries)]
    for flag, value, unset in (
        ("--max-concurrent-requests", args.router_max_concurrent_requests, -1),
        ("--queue-size", args.router_queue_size, None),
        ("--queue-timeout-secs", args.router_queue_timeout_secs, None),
        ("--request-timeout-secs", args.router_request_timeout_secs, None),
        ("--max-images-per-request", args.router_max_images_per_request, 0),
        ("--max-inflight-images", args.router_max_inflight_images, 0),
        ("--max-inflight-megapixels", args.router_max_inflight_megapixels, 0),
    ):
        if value != unset:
            caps += [flag, str(value)]
    return caps


def checkpoint_budget(model, tp_sizes=(2,)):
    """Exact configured Engram payload; NOT a prediction of runtime HBM use."""
    raw = (model / "config.json").read_bytes()
    config = json.loads(raw)
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("Expected a deepseek_v41 checkpoint")
    config = {**config.get("text_config", {}), **config}
    rows = config.get("engram_num_embeddings", [])
    layers = config.get("engram_layer_ids", [])
    dim = config.get("engram_head_dim", 0)
    if (
        not rows
        or len(rows) != len(layers)
        or dim <= 0
        or dim % 32
        or any(x <= 0 for x in rows)
    ):
        raise ValueError("Missing or invalid Engram table dimensions in config.json")
    for tp in sorted(set(tp_sizes)):
        for name in ("num_attention_heads", "o_groups", "n_routed_experts"):
            value = config.get(name)
            if not isinstance(value, int) or value <= 0 or value % tp:
                raise ValueError(
                    f"TP{tp}/EP{tp} requires positive {name} divisible by {tp}, "
                    f"got {value!r}"
                )
    # MXFP4 tables (nvidia/DeepSeek-V4.1-Flash-NVFP4) pack two values per byte;
    # CP2 rows are 2 bits per value plus one bf16 scale.
    quant = config.get("quantization_config", {})
    engram_quant = str(quant.get("engram_embed_quant") or "fp8").lower()
    if engram_quant == "cp2":
        per_instance = sum(rows) * (dim // 4 + 2)
    else:
        fp4 = engram_quant == "mxfp4"
        per_instance = sum(rows) * ((dim // 2 if fp4 else dim) + dim // 32)
    shards = list(model.glob("*.safetensors"))
    if not shards:
        raise ValueError("No local safetensors checkpoint shards found")
    index_path = model / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        expected = set(index["weight_map"].values())
        missing = sorted(expected - {p.name for p in shards})
        if missing:
            raise ValueError(
                f"Checkpoint download is incomplete: {len(missing)} indexed shards missing; "
                f"first missing shard: {missing[0]}"
            )
        shards = [p for p in shards if p.name in expected]
        tensor_bytes = index.get("metadata", {}).get("total_size", 0)
        if sum(p.stat().st_size for p in shards) < tensor_bytes:
            raise ValueError(
                "Checkpoint shards are truncated: smaller than indexed tensor bytes"
            )
    return dict(
        config_sha256=hashlib.sha256(raw).hexdigest(),
        engram_quant=engram_quant,
        engram_bytes_per_instance=per_instance,
        engram_bytes_pd_pair=2 * per_instance,
        checkpoint_files=len(shards),
        checkpoint_file_bytes=sum(p.stat().st_size for p in shards),
        note="Two TP groups allocate two tables. Excludes loader temporaries, OS, KV, graphs, and workspaces; HBM fit requires a real boot.",
    )


def clean_environment(overrides):
    # Do not let an earlier M3/PD experiment silently change the contract.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SGLANG_", "SGL_", "MC_", "MOONCAKE_", "NCCL_"))
    }
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("PYTHONPATH", None)
    env.update(overrides)
    return env


def required_versions():
    requirements = (ROOT / "python/pyproject.toml").read_text()
    versions = {}
    for name in ("torch", "transformers", "flashinfer_python", "sglang-kernel"):
        match = re.search(
            r'"' + re.escape(name) + r'(?:\[[^]]+\])?==([^"; ]+)', requirements
        )
        if match is None:
            raise ValueError(f"Cannot resolve branch dependency pin for {name}")
        versions[name.replace("_", "-")] = match[1]
    return versions


def resident_engram_bytes(model, pid):
    """Credit measured resident bytes in read-only locked checkpoint mappings."""
    index = json.loads((model / "model.safetensors.index.json").read_text())
    files = {
        str((model / v).resolve())
        for k, v in index["weight_map"].items()
        if ".engram.embed." in k
    }
    credited = {}
    for section in re.split(
        r"(?=^[0-9a-f]+-[0-9a-f]+ )", Path(f"/proc/{pid}/smaps").read_text(), flags=re.M
    ):
        lines = section.splitlines()
        if not lines:
            continue
        header = lines[0].split(maxsplit=5)
        if len(header) != 6 or header[5] not in files:
            continue
        path = Path(header[5])
        stat = path.stat()
        fields = {
            line.split(":", 1)[0]: line.split(":", 1)[1].strip()
            for line in lines[1:]
            if ":" in line
        }
        if (
            "w" not in header[1]
            and int(header[2], 16) == 0
            and int(header[4]) == stat.st_ino
            and header[3] == f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}"
            and "lo" in fields.get("VmFlags", "").split()
            and int(fields.get("Size", "0").split()[0]) * 1024 >= stat.st_size
        ):
            credited[str(path)] = min(
                stat.st_size, int(fields.get("Rss", "0").split()[0]) * 1024
            )
    if set(credited) != files:
        raise ValueError(
            "Residency helper does not hold all Engram shards read-only and locked"
        )
    return sum(credited.values())


def has_tp_group(worker):
    command = worker["command"]
    return (
        "--pp-size" not in command
        and command[command.index("--tp-size") + 1] != "1"
    )


def custom_all_reduce_probe_gpus(plan):
    return [
        worker["env"]["CUDA_VISIBLE_DEVICES"]
        for worker in plan["workers"]
        # A PP worker runs TP1 per stage and a TP1 worker has one GPU, so
        # neither has a TP all-reduce to probe.
        if has_tp_group(worker)
    ]


def probe_custom_all_reduce(args, plan, gpus):
    worker = next(
        w for w in plan["workers"] if w["env"]["CUDA_VISIBLE_DEVICES"] == gpus
    )
    out = args.output_dir.resolve() / f"custom-ar-probe-{gpus.replace(',', '-')}"
    result = subprocess.run(
        [
            args.python,
            str(Path(__file__).with_name("probe_custom_all_reduce.py")),
            "--precompile",
            "--output-dir",
            str(out),
        ],
        env=clean_environment(worker["env"]),
        text=True,
        capture_output=True,
        timeout=1200,
        cwd=ROOT,
    )
    lines = (result.stdout or result.stderr).strip().splitlines()
    verdict = lines[-1] if lines else "no output"
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {verdict}; reports in {out}")
    return verdict


def preflight(args, plan):
    results, errors = {}, []

    def check(name, fn):
        print(f"Preflight: {name}", flush=True)
        try:
            results[name] = fn()
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    def run(command, env=None, timeout=60):
        result = subprocess.run(
            command, text=True, capture_output=True, timeout=timeout, env=env, cwd=ROOT
        )
        if result.returncode:
            raise RuntimeError(
                f"exit {result.returncode}: {result.stdout}\n{result.stderr}".strip()
            )
        return result.stdout.strip()

    groups = args.num_prefill + args.num_decode
    check(
        "checkpoint",
        lambda: checkpoint_budget(args.model, (args.prefill_tp, args.decode_tp)),
    )
    if "checkpoint" in results and (
        (results["checkpoint"]["engram_quant"] == "cp2") != args.engram_cp2
    ):
        errors.append(
            f"checkpoint: Engram tables are {results['checkpoint']['engram_quant']}; "
            "--engram-cp2 is for exactly the CP2 checkpoints"
        )
    if args.engram_cp2_dir and "checkpoint" in results:
        if results["checkpoint"]["engram_quant"] == "cp2":
            errors.append("checkpoint: --engram-cp2-dir needs fp8 tables in the checkpoint")
    if args.engram_cp2 or args.engram_cp2_dir:
        check("engram-cp2", lambda: check_cp2_tables(args))
    if args.engram_cp2 and "checkpoint" in results:
        budget = results["checkpoint"]
        budget["engram_bytes_pd_pair"] = 0
        budget["note"] = "CP2 tables live in the prefills' GPU memory, not host RAM."
    elif args.cpu_engram_staging and "checkpoint" in results:
        budget = results["checkpoint"]
        budget["engram_bytes_pd_pair"] = budget["engram_bytes_per_instance"]
        budget["note"] = (
            "Eager staging shares immutable checkpoint page cache across P/D; excludes OS, loader and GPU memory."
        )
    elif groups > 2 and "checkpoint" in results:
        budget = results["checkpoint"]
        budget["engram_bytes_pd_pair"] = groups * budget["engram_bytes_per_instance"]
        budget["note"] = (
            f"{groups} TP groups allocate one table each; excludes OS, loader and GPU memory."
        )
    check(
        "inventory",
        lambda: run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ]
        ),
    )
    idle_gpus = []
    if "inventory" in results:
        devices = {
            int(row.split(",")[0]): [v.strip() for v in row.split(",")]
            for row in results["inventory"].splitlines()
        }
        for gpu in plan["physical_gpus"]:
            row = devices.get(gpu)
            if (
                row is None
                or not any(x in row[1] for x in args.gpu_models.split(","))
                or int(row[-1]) > 256
            ):
                errors.append(
                    f"GPU {gpu}: must be an idle {args.gpu_models} GPU (<=256 MiB used); found {row}"
                )
            else:
                idle_gpus.append(gpu)
            if row is not None and args.memory_profile is not None:
                expected = GPU_PROFILES[args.memory_profile]["hbm_gib"]
                total = int(row[3]) / 1024
                if abs(total - expected) > 0.02 * expected:
                    errors.append(
                        f"GPU {gpu}: memory.total {total:.1f} GiB is not the "
                        f"{args.memory_profile} profile's {expected:.1f} GiB"
                    )
    for name, option, required in (
        ("cc", "-f", "CC status: ON"),
        ("devtools", "-d", f"DevTools Mode: {args.devtools_mode.upper()}"),
        ("multi_gpu_cc", "-mgm", "Multi-GPU Mode: NVLE"),
    ):
        check(name, lambda option=option: run(["nvidia-smi", "conf-compute", option]))
        if name in results:
            prefix = required.split(":")[0] + ":"
            states = [
                line.strip() for line in results[name].splitlines() if prefix in line
            ]
            if not states or any(line != required for line in states):
                errors.append(f"{name}: requires {required!r}; found {results[name]!r}")
    check("topology", lambda: run(["nvidia-smi", "topo", "-m"]))
    available = host_available_bytes()
    results["host_available_bytes"] = available
    locked_credit = 0
    if args.resident_engram_pid:
        check(
            "resident_engram_bytes",
            lambda: resident_engram_bytes(args.model, args.resident_engram_pid),
        )
        locked_credit = results.get("resident_engram_bytes", 0)
    # Every prefill worker pins its own HiCache host pools (one per rank).
    hicache_host = args.num_prefill * hicache_host_bytes(
        args, args.prefill_tp, args.max_total_tokens
    )
    results["hicache_host_bytes"] = hicache_host
    if (
        "checkpoint" in results
        and max(0, results["checkpoint"]["engram_bytes_pd_pair"] - locked_credit)
        + hicache_host
        + args.host_reserve_gib * GIB
        > available
    ):
        errors.append(
            "CPU memory cannot hold required Engram pages, the prefill HiCache host "
            "pools and the configured host reserve"
        )
    for port in validate(args)[1]:

        def port_check(port=port):
            with socket.socket() as s:
                # Like the servers, allow restart while old connections linger
                # in TIME_WAIT; an active listener still fails this bind.
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
            return "free"

        check(f"port_{port}", port_check)
    targets = required_versions()
    results["required_versions"] = targets
    version_code = (
        "import json, importlib.metadata as m\n"
        "versions = {}\n"
        f"for name in {list(targets)!r}:\n"
        "    try: versions[name] = m.version(name)\n"
        "    except m.PackageNotFoundError: versions[name] = None\n"
        "print(json.dumps(versions))\n"
    )
    check(
        "installed_versions", lambda: json.loads(run([args.python, "-c", version_code]))
    )
    if "installed_versions" in results:
        for name, expected in targets.items():
            actual = results["installed_versions"].get(name)
            if actual is None or actual.split("+")[0] != expected:
                errors.append(
                    f"Dependency {name}: branch requires {expected}, installed {actual}"
                )
    dependency_code = (
        "import json, importlib.metadata as m; "
        "import sglang, torch, transformers, flashinfer, mooncake.engine, sglang_router; "
        "print(json.dumps({'sglang':sglang.__file__, 'torch':torch.__version__, "
        "'transformers':transformers.__version__, 'flashinfer':m.version('flashinfer-python')}))"
    )
    if args.candidate_indexer == "deepgemm":
        dependency_code += (
            "; import deep_gemm; "
            "assert callable(deep_gemm.get_paged_sparse_mqa_logits_metadata); "
            "assert callable(deep_gemm.fp8_fp4_paged_sparse_mqa_logits)"
        )
    check(
        "imports",
        lambda: run(
            [args.python, "-c", dependency_code],
            clean_environment(plan["workers"][0]["env"]),
            120,
        ),
    )
    # A small subprocess per GPU tests real host access before allocating tables.
    # An unsupported mapping must never be bypassed by disabling pinning.
    # CP2 tables stay in GPU memory: no host mapping to test.
    for gpu in [] if args.engram_cp2 else idle_gpus:
        env = clean_environment(
            {
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "TRITON_CACHE_DIR": str(args.output_dir.resolve() / "probe-cache"),
            }
        )
        check(
            f"engram_gpu_{gpu}",
            lambda env=env: run(
                [
                    args.python,
                    str(
                        Path(__file__).with_name(
                            "probe_staged_engram.py"
                            if args.cpu_engram_staging
                            else "probe_engram.py"
                        )
                    ),
                ]
                + (["--split-graphs"] if args.split_cuda_graphs else []),
                env,
                120,
            ),
        )
    if args.custom_all_reduce == "on":
        for gpus in custom_all_reduce_probe_gpus(plan):
            if all(int(gpu) in idle_gpus for gpu in gpus.split(",")):
                check(
                    f"custom_all_reduce_gpus_{gpus.replace(',', '_')}",
                    lambda gpus=gpus: probe_custom_all_reduce(args, plan, gpus),
                )
    results["errors"] = errors
    results["passed"] = not errors
    results["attestation"] = (
        "Mode checks only; CPU/GPU cryptographic attestation must be recorded separately."
    )
    return results


# The server falls back to NCCL silently when CustomAllReduceV2 setup fails, so
# the launcher reads two log lines: GroupCoordinator warns with the first when
# setup raises, and CustomAllReduceV2 logs the second on rank 0 once it is up.
CUSTOM_AR_FAILED_LINE = "Setup Custom allreduce failed"
CUSTOM_AR_READY_LINE = "All Reduce config:"


def require_custom_all_reduce(log_path):
    text = log_path.read_text(errors="replace")
    if CUSTOM_AR_FAILED_LINE in text:
        raise RuntimeError(f"{log_path.name}: custom all-reduce setup failed (NCCL)")
    if CUSTOM_AR_READY_LINE not in text:
        raise RuntimeError(f"{log_path.name}: CustomAllReduceV2 never initialized")


# Under CC, cuInit's secure-channel setup (ccslContextInitViaChannel) allocates
# order-9 (2 MiB) contiguous kernel pages. Mlocked Engram shards plus one
# worker's weight load leave the Normal zone without any, and the next worker's
# cuInit then fails as "No accelerator". Measured on the B200 CC VM, 2026-10-15.
CC_CONTIGUOUS_ORDER = 9
# Arbitrary floor; the two failing decode launches had zero such blocks.
MIN_FREE_CONTIGUOUS_BLOCKS = 64


def free_contiguous_blocks(buddyinfo, *, order=CC_CONTIGUOUS_ORDER):
    """Normal-zone free memory in blocks of 2**order pages that need no compaction."""
    blocks = 0
    for line in buddyinfo.splitlines():
        fields = line.split()
        if len(fields) > 4 and fields[3] == "Normal":
            counts = [int(count) for count in fields[4:]]
            blocks += sum(
                count << (size - order)
                for size, count in enumerate(counts)
                if size >= order
            )
    return blocks


def compact_host_memory():
    command = [
        "sh",
        "-c",
        "sync; echo 1 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory",
    ]
    # The container image runs as root (privileged) and ships no sudo.
    subprocess.run(
        command if os.geteuid() == 0 else ["sudo", "-n", *command], check=True
    )
    blocks = free_contiguous_blocks(Path("/proc/buddyinfo").read_text())
    if blocks < MIN_FREE_CONTIGUOUS_BLOCKS:
        raise RuntimeError(
            f"only {blocks} free 2 MiB host blocks after compaction "
            f"(need {MIN_FREE_CONTIGUOUS_BLOCKS}); CC cuInit would fail"
        )
    return blocks


# Decode batch sizes the pair warmup runs (capped at --decode-requests): DSpark's
# graph buckets and some between.
PAIR_WARMUP_CONCURRENCY = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
# Prompt lengths (words, about a token each) its requests cycle through: short
# prompts, chunk tails and a multi-chunk prompt.
PAIR_WARMUP_PROMPT_WORDS = (7, 61, 130, 1000, 4100, 9000)
# Suffixes on one cached prefix: extends at assorted lengths on a prefix hit.
PAIR_WARMUP_PREFIX_WORDS = 9000
PAIR_WARMUP_SUFFIX_WORDS = (1, 13, 100, 1000, 5000)


def pair_warmup_enabled(args):
    if args.pair_warmup == "auto":
        return args.ced_split
    return args.pair_warmup == "on"


def _warmup_prompt(words, seed):
    return " ".join(f"w{(seed * 7919 + i) % 30011}" for i in range(words))


# A 429 from the pair (the prefill admission check or the router's own limit)
# means busy, retry later: boot requests wait it out instead of failing the boot.
BUSY_RETRY_CAP_S = 30


def _post_json(request, timeout):
    """POST `request` and return its JSON body, retrying a 429 after its
    Retry-After (at most BUSY_RETRY_CAP_S) until `timeout` seconds in all."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            left = max(1.0, deadline - time.monotonic())
            with urllib.request.urlopen(request, timeout=left) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code != 429 or time.monotonic() >= deadline:
                raise
            try:
                wait = float(e.headers.get("Retry-After") or 5)
            except ValueError:
                wait = 5.0
            time.sleep(max(0.0, min(wait, BUSY_RETRY_CAP_S, deadline - time.monotonic())))


def _complete(url, prompt, max_tokens, timeout):
    request = urllib.request.Request(
        url + "/v1/completions",
        data=json.dumps(
            dict(
                model="dsv41",
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0,
                ignore_eos=True,
            )
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    _post_json(request, timeout)


def pair_warmup(url, *, decode_requests, context_length, timeout, max_tokens=32):
    """Real requests through the router before the pair serves: every decode
    batch size from 1 to decode_requests, prompts of assorted lengths (a CED
    decode replays their tails in batches), and extends on a cached prefix.
    Raises if a request fails."""
    from concurrent.futures import ThreadPoolExecutor

    start = time.monotonic()
    longest = max(16, context_length - max_tokens - 64)
    lengths = [n for n in PAIR_WARMUP_PROMPT_WORDS if n <= longest]
    sent = 0
    for concurrency in PAIR_WARMUP_CONCURRENCY:
        if concurrency > decode_requests:
            break
        prompts = [
            _warmup_prompt(lengths[i % len(lengths)], seed=concurrency * 1000 + i)
            for i in range(concurrency)
        ]
        with ThreadPoolExecutor(concurrency) as pool:
            list(pool.map(lambda p: _complete(url, p, max_tokens, timeout), prompts))
        sent += concurrency
    if PAIR_WARMUP_PREFIX_WORDS + max(PAIR_WARMUP_SUFFIX_WORDS) <= longest:
        prefix = _warmup_prompt(PAIR_WARMUP_PREFIX_WORDS, seed=7)
        _complete(url, prefix, max_tokens, timeout)
        for words in PAIR_WARMUP_SUFFIX_WORDS:
            _complete(url, prefix + " " + _warmup_prompt(words, seed=words), max_tokens, timeout)
        sent += 1 + len(PAIR_WARMUP_SUFFIX_WORDS)
    print(
        f"Pair warmup: {sent} requests, batch sizes up to "
        f"{min(decode_requests, max(PAIR_WARMUP_CONCURRENCY))}, "
        f"{time.monotonic() - start:.0f} s",
        flush=True,
    )


def write_serving_marks(workers, directory):
    """The module-load watch's serving mark for each worker (its HTTP port)."""
    directory.mkdir(parents=True, exist_ok=True)
    for worker in workers:
        (directory / f"sglang-serving-{worker['port']}").write_text(
            f"launcher {os.getpid()} {time.time():.3f}\n"
        )
    print(f"Serving marks written in {directory}", flush=True)


# What the container healthcheck waits for: present only while the pair serves.
READY_FILE = "ready.json"


def write_ready(output_dir, *, router_url):
    """Mark the pair ready: after the routed smoke, the pair warmup and the
    serving marks, so no request arrives before the warmup is over."""
    path = output_dir / READY_FILE
    temp = path.with_suffix(".tmp")
    ready = dict(router=router_url, launcher_pid=os.getpid(), time=time.time())
    temp.write_text(json.dumps(ready) + "\n")
    temp.replace(path)
    print(f"Ready: {path}", flush=True)


def wait_ready(url, processes, timeout, path="/health"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for name, proc in processes:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with {proc.returncode}; inspect its log"
                )
        try:
            with urllib.request.urlopen(url + path, timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f"{url} did not become ready within {timeout}s")


def _process_start(pid):
    """(state, start time) of a live process, or None (gone or a zombie)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    fields = stat[stat.rindex(")") + 2 :].split()
    if fields[0] in ("Z", "X"):
        return None
    return int(fields[19])


def _spawned_worker(pid):
    """A multiprocessing child of a server (scheduler, detokenizer, DP
    controller): long-lived, unlike compiler or tool subprocesses."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"multiprocessing.spawn" in cmdline and b"resource_tracker" not in cmdline


def process_descendants(pid, keep=_spawned_worker):
    """Every live descendant of ``pid`` that ``keep`` accepts: {pid: start time}
    (the walk goes through the others)."""
    parents = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        parents[int(entry.name)] = int(stat[stat.rindex(")") + 2 :].split()[1])
    found, seen, frontier = {}, set(), [pid]
    while frontier:
        parent = frontier.pop()
        for child, ppid in parents.items():
            if ppid == parent and child not in seen:
                seen.add(child)
                frontier.append(child)
                start = _process_start(child)
                if start is not None and keep(child):
                    found[child] = start
    return found


def pair_lost_marker(server_pid):
    """The file a worker's scheduler leaves when it finds the CED pair lost (it
    must match sglang.srt.disaggregation.ced_pair_stop.marker_path). Unlike a
    503 from /health, which also means a health check that did not finish in
    time under load, it means only that."""
    base = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"
    return os.path.join(base, f"sglang-ced-pair-lost-{server_pid}")


def orderly_stop_marker(server_pid):
    """The file that tells a worker's schedulers its server is stopping in
    order, so a SIGTERM then is not a failure (it must match
    sglang.srt.disaggregation.ced_pair_stop._orderly_path)."""
    directory = os.path.dirname(pair_lost_marker(server_pid))
    return os.path.join(directory, f"sglang-orderly-stop-{server_pid}")


def mark_workers_orderly(processes, worker_names):
    """Before a teardown signals anything: the schedulers it SIGTERMs (directly,
    when nvidia-smi lists them) must not mark their servers failed, so a
    deliberate stop exits 0; a server already marked lost still exits 3."""
    for name, proc in processes:
        if name in worker_names and proc.poll() is None:
            try:
                Path(orderly_stop_marker(proc.pid)).write_text("launcher teardown\n")
            except OSError as error:
                print(f"{name}: could not write its orderly-stop marker: {error}", flush=True)


def clear_stale_pair_lost_markers():
    """Remove the stop markers (pair lost, orderly stop) of processes that are
    gone, so a later server that reuses the pid does not read them. A live pid's
    marker may belong to another pair on this host; each server also clears its
    own pid's at start."""
    removed = []
    directory = Path(pair_lost_marker(0)).parent
    for pattern in ("sglang-ced-pair-lost-*", "sglang-orderly-stop-*"):
        for path in sorted(directory.glob(pattern)):
            pid = path.name.rsplit("-", 1)[1]
            if pid.isdigit() and _process_start(int(pid)) is not None:
                continue
            path.unlink(missing_ok=True)
            removed.append(path)
    return removed


class PairDown(RuntimeError):
    """The pair is coming down; the message is already logged."""


def watch_pair(
    processes,
    *,
    interval=2.0,
    rescan_s=30.0,
    keep=_spawned_worker,
    marker_names=(),
    rounds=None,
):
    """Return never (or after ``rounds``, tests): raise as soon as any process of
    the pair (a worker's server, router, or a worker's scheduler, which can die
    while its server process lingers) exits, or a worker reports its CED pair
    lost (its pair-lost marker, written the moment a scheduler finds out,
    seconds before anything exits), naming it. A 503 from /health is not
    enough: it also means a health check that did not finish in time under
    load. The caller tears everything down, the router first."""
    children = {}
    servers = {proc.pid: name for name, proc in processes if name in marker_names}
    next_scan = 0.0
    while rounds is None or rounds > 0:
        if rounds is not None:
            rounds -= 1
        now = time.monotonic()
        for pid, name in servers.items():
            if os.path.exists(pair_lost_marker(pid)):
                message = f"{name} reports its CED pair lost; tearing the pair down"
                print(message, flush=True)
                raise PairDown(message)
        for name, proc in processes:
            if proc.poll() is not None:
                message = f"{name} exited with {proc.returncode}; tearing the pair down"
                print(message, flush=True)
                raise PairDown(message)
        for (name, pid), start in children.items():
            if _process_start(pid) != start:
                message = (
                    f"{name}: its process {pid} exited (its server is still up); "
                    "tearing the pair down"
                )
                print(message, flush=True)
                raise PairDown(message)
        if now >= next_scan:
            # Schedulers spawn after the server: rescan now and then.
            for name, proc in processes:
                for pid, start in process_descendants(proc.pid, keep).items():
                    children.setdefault((name, pid), start)
            next_scan = now + rescan_s
        time.sleep(interval)


def gpu_compute_pids(gpus):
    """PIDs holding a CUDA context on the assigned GPUs."""
    try:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True,
        )
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return set()
    allowed = {
        uuid.strip()
        for line in inventory.splitlines()
        for index, uuid in [line.split(",")]
        if int(index) in gpus
    }
    return {
        int(pid)
        for line in apps.splitlines()
        for pid, uuid in [line.split(",")]
        if uuid.strip() in allowed
    }


# Children whose exit code teardown has logged.
_EXITS_LOGGED = set()


def holds_gpu(pid):
    """Whether ``pid`` has a GPU device open (/dev/nvidia<N>): it may hold a CUDA
    context. nvidia-smi's compute-app list does not show every such process on
    these VMs, so teardown checks the descriptors too."""
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return False
    for fd in fds:
        try:
            target = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if target.startswith("/dev/nvidia") and target[len("/dev/nvidia") :].isdigit():
            return True
    return False


def session_members(session_ids):
    """Live processes in any of these sessions. Each worker server starts its
    own session, and its schedulers stay in it after the server exits."""
    members = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if os.getsid(pid) in session_ids and _process_start(pid) is not None:
                members.add(pid)
        except OSError:
            continue
    return members


def teardown(
    processes,
    *,
    owned_pids,
    gpu_pids,
    router_wait_s=5.0,
    other_wait_s=10.0,
    gpu_wait_s=120.0,
    poll_s=0.5,
    kill=os.kill,
    gpu_holder=holds_gpu,
):
    """Stop the pair: the router first (it stops taking requests the moment
    anything is wrong, instead of answering /health 200 for a dead pair), then
    SIGTERM to every owned process. A process still holding a GPU context is
    waited for, up to gpu_wait_s, and never SIGKILLed: SIGKILL of a GPU process
    has left these VMs' driver in NV_ERR_NO_MEMORY. Only processes without one
    are SIGKILLed, after other_wait_s.

    Every process left in a worker server's session that holds a GPU is waited
    for too, whether or not nvidia-smi lists it: the launcher is the
    container's main process, and returning ends the container, whose PID
    namespace teardown SIGKILLs whatever still runs."""

    def signal_pid(pid, sig):
        try:
            kill(pid, sig)
        except ProcessLookupError:
            pass

    def reap():
        """Reap our children, logging each one's exit code once per process,
        across teardown calls (3: its CED pair was lost)."""
        for name, proc in processes:
            if proc.poll() is not None and proc.pid not in _EXITS_LOGGED:
                _EXITS_LOGGED.add(proc.pid)
                print(f"{name} (pid {proc.pid}) exited with {proc.returncode}", flush=True)

    for name, proc in processes:
        if name == "router" and proc.poll() is None:
            print("Stopping the router first", flush=True)
            signal_pid(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=router_wait_s)
            except subprocess.TimeoutExpired:
                signal_pid(proc.pid, signal.SIGKILL)  # no GPU context
                proc.wait()
    reap()
    sessions = {proc.pid for name, proc in processes if name != "router"}
    try:
        owned = set(owned_pids())
    except Exception as exc:  # the wait below must still run
        print(f"Teardown: could not list the GPU processes ({exc})", flush=True)
        owned = {proc.pid for _, proc in processes if proc.poll() is None}
    for pid in owned:
        signal_pid(pid, signal.SIGTERM)
    start = time.monotonic()
    # A server waits for its schedulers and exits after them: it gets
    # other_wait_s from the last moment anything held a GPU, not from SIGTERM.
    last_on_gpu = start
    reported = None
    while True:
        reap()
        alive = {pid for pid in owned if _process_start(pid) is not None}
        # Not signalled (their servers stop them); waited for while on a GPU.
        on_gpu = {pid for pid in session_members(sessions) - owned if gpu_holder(pid)}
        if not alive and not on_gpu:
            reap()
            print(
                f"Teardown: every worker process is gone after "
                f"{time.monotonic() - start:.1f} s",
                flush=True,
            )
            return
        holding = (alive & gpu_pids()) | {pid for pid in alive if gpu_holder(pid)}
        holding |= on_gpu
        now = time.monotonic()
        if holding:
            last_on_gpu = now
        if holding != reported:
            print(
                f"Teardown at {now - start:.1f} s: waiting for {sorted(alive | on_gpu)}"
                f", on a GPU: {sorted(holding)}",
                flush=True,
            )
            reported = holding
        if (not holding and now - last_on_gpu >= other_wait_s) or (
            now - start >= gpu_wait_s
        ):
            break
        time.sleep(poll_s)
    for pid in alive - holding:
        signal_pid(pid, signal.SIGKILL)
    time.sleep(poll_s)
    reap()
    if holding:
        print(
            f"Processes {sorted(holding)} still hold a GPU {gpu_wait_s:.0f} s after "
            "SIGTERM; not killing them",
            flush=True,
        )
    for name, proc in processes:
        if proc.poll() is None:
            print(f"{name} (pid {proc.pid}) still running at teardown's end", flush=True)


def owned_cleanup_pids(processes, gpus, resident_engram_pid):
    """Resolve exact scheduler PIDs on the assigned GPUs and our direct children."""
    parents = {proc.pid for _, proc in processes if proc.poll() is None}
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        text=True,
    )
    allowed = {
        uuid.strip()
        for line in inventory.splitlines()
        for index, uuid in [line.split(",")]
        if int(index) in gpus
    }
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    owned = set(parents)
    for line in apps.splitlines():
        pid, uuid = line.split(",")
        pid = int(pid)
        if uuid.strip() not in allowed or pid == resident_engram_pid:
            continue
        try:
            # Each worker was started in its own session. A child may survive
            # its parent; the session id still proves which launch owns it.
            if os.getsid(pid) in {proc.pid for _, proc in processes}:
                owned.add(pid)
        except ProcessLookupError:
            pass
    owned.discard(resident_engram_pid)
    return owned


def raise_open_file_limit():
    """Soft RLIMIT_NOFILE to the hard limit, inherited by every child. At docker's
    default soft limit of 1024 the router ran out of sockets near 24 req/s
    (2026-11-09): "error sending request" to the workers opened the circuit on
    the pair's only prefill, and the router answered 503 to everything."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and soft != resource.RLIM_INFINITY and soft < hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def serve(args, plan):
    processes, logs = [], []
    print(f"Open-file limit: {raise_open_file_limit()}", flush=True)
    (args.output_dir / READY_FILE).unlink(missing_ok=True)
    for path in clear_stale_pair_lost_markers():
        print(f"Removed stale pair-lost marker {path}", flush=True)

    tearing_down = False

    def stop(_signum, _frame):
        # Once teardown runs, another SIGTERM (docker stop) must not cut it short.
        if tearing_down:
            print("SIGTERM during teardown; finishing it", flush=True)
            return
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        groups = (
            [plan["workers"]]
            if args.parallel_load
            else [[item] for item in plan["workers"]]
        )
        for group in [*groups, [plan["router"]]]:
            if args.compact_host_memory and group[0]["name"] != "router":
                blocks = compact_host_memory()
                print(f"Compacted host memory: {blocks} free 2 MiB blocks", flush=True)
            for item in group:
                log = (args.output_dir / f"{item['name']}.log").open("w")
                logs.append(log)
                proc = subprocess.Popen(
                    item["command"],
                    env=clean_environment(item["env"]),
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes.append((item["name"], proc))
                print(
                    f"Started {item['name']} PID {proc.pid}; waiting for readiness",
                    flush=True,
                )
            for item in group:
                wait_ready(
                    item["url"],
                    processes,
                    args.startup_timeout,
                    path="/readiness" if item["name"] == "router" else "/health",
                )
                if item["name"] != "router":
                    with urllib.request.urlopen(
                        item["url"] + "/server_info", timeout=30
                    ) as response:
                        (
                            args.output_dir / f"{item['name']}-server-info.json"
                        ).write_bytes(response.read())
                    if args.custom_all_reduce == "on" and has_tp_group(item):
                        log_path = args.output_dir / f"{item['name']}.log"
                        require_custom_all_reduce(log_path)
        # Exercise the full router -> prefill -> decode path, beyond /health.
        request = urllib.request.Request(
            plan["router"]["url"] + "/v1/completions",
            data=json.dumps(
                dict(
                    model="dsv41",
                    prompt="The capital of France is",
                    max_tokens=8,
                    temperature=0,
                )
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        result = _post_json(request, args.smoke_timeout)
        (args.output_dir / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
        if (
            not result.get("choices")
            or not result["choices"][0].get("text", "").strip()
        ):
            raise RuntimeError("PD smoke returned no generated text")
        if pair_warmup_enabled(args):
            pair_warmup(
                plan["router"]["url"],
                decode_requests=args.decode_requests,
                context_length=args.context_length,
                timeout=args.smoke_timeout,
            )
        if args.serving_mark_dir is not None:
            write_serving_marks(plan["workers"], args.serving_mark_dir)
        write_ready(args.output_dir, router_url=plan["router"]["url"])
        print(
            f"PD smoke passed: {plan['router']['url']}/v1 (model dsv41). Performance remains unqualified.",
            flush=True,
        )
        watch_pair(
            processes, marker_names=[worker["name"] for worker in plan["workers"]]
        )
    finally:
        (args.output_dir / READY_FILE).unlink(missing_ok=True)
        tearing_down = True
        mark_workers_orderly(processes, {worker["name"] for worker in plan["workers"]})
        # Signal only verified exact PIDs, including orphaned GPU schedulers.
        gpus, _ = validate(args)
        teardown(
            processes,
            owned_pids=lambda: owned_cleanup_pids(
                processes, gpus, args.resident_engram_pid
            ),
            gpu_pids=lambda: gpu_compute_pids(gpus),
        )
        for log in logs:
            log.close()


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        plan = build_plan(args)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=False)
        record = source_record()
        plan["git_status"] = record["status"]
        if "diff_sha256" in record:
            plan["source_diff_sha256"] = record["diff_sha256"]
        (args.output_dir / "launch-plan.json").write_text(
            json.dumps(plan, indent=2) + "\n"
        )
        print(
            "Checking checkpoint, hardware, dependencies, and CPU Engram access",
            flush=True,
        )
        checks = preflight(args, plan)
        (args.output_dir / "preflight.json").write_text(
            json.dumps(checks, indent=2) + "\n"
        )
        if not checks["passed"]:
            print("Preflight failed:\n" + "\n".join(checks["errors"]), file=sys.stderr)
            return 1
        if not args.preflight_only:
            serve(args, plan)
        return 0
    except KeyboardInterrupt:
        return 130
    except PairDown:
        return 1  # logged when it was found
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
