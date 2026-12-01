"""Warm the DeepSeek-V4.1 GEMMs that run at the live row count.

The low-ratio source projections (the compressor's wkv/wgate, the indexer's
wq_b, weights_proj and wk) run in eager breaks of the breakable prefill graph
at the batch's real row count, and again in decode's eager tails. cuBLASLt
picks a kernel per M and loads its library (nvjet_sm100_*) on first use, even
under CUDA_MODULE_LOADING=EAGER, so a new M after warmup loads a module, which
under Confidential Computing can stall or hang behind waiting GPU work. This
runs each distinct projection once at every M from 1 to the most rows a batch
can carry, so cuBLASLt has picked and loaded every kernel those calls can use
before the server serves.
"""

from __future__ import annotations

import logging
import time
from typing import Iterable, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _synchronize(device) -> None:
    """Warmups time their own GPU work: drain what earlier work queued first."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def live_row_projections(model) -> List[Tuple[str, object]]:
    """One (description, attention module) per distinct set of live-row
    projections among this stage's layers (layers share their shapes)."""
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
        DeepseekV41Compressor,
        DeepseekV41Indexer,
    )

    seen, out = set(), []
    inner = model.model
    for index in range(inner.start_layer, inner.end_layer):
        attn = inner.layers[index].self_attn
        compressor = attn.compressor
        indexer = attn.indexer
        key = (
            (compressor.compress_ratio, compressor.use_fused_gate)
            if isinstance(compressor, DeepseekV41Compressor)
            else None,
            indexer.owns_k if isinstance(indexer, DeepseekV41Indexer) else None,
        )
        if key == (None, None) or key in seen:
            continue
        seen.add(key)
        out.append((f"layer {index} {key}", attn))
    return out


def row_counts(max_rows: int) -> Iterable[int]:
    """Every M from 1 to max_rows: cuBLASLt's heuristic picks by the exact M,
    so no coarser sweep is known to reach every kernel it can choose."""
    return range(1, max_rows + 1)


@torch.inference_mode()
def warm_live_row_gemms(model, *, max_rows: int, device) -> int:
    """Run each distinct live-row projection at every M up to max_rows.
    Returns how many calls ran."""
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
        DeepseekV41Compressor,
        DeepseekV41Indexer,
    )

    targets = live_row_projections(model)
    if not targets:
        return 0
    config = model.config
    x = torch.randn(max_rows, config.hidden_size, device=device).to(torch.bfloat16)
    q_lora = torch.randn(max_rows, config.q_lora_rank, device=device).to(torch.bfloat16)
    positions = torch.zeros(max_rows, dtype=torch.int64, device=device)
    _synchronize(device)
    calls, start = 0, time.monotonic()
    for _, attn in targets:
        compressor, indexer = attn.compressor, attn.indexer
        latent = (
            torch.randn(max_rows, attn.head_dim, device=device).to(torch.bfloat16)
            if isinstance(indexer, DeepseekV41Indexer) and indexer.owns_k
            else None
        )
        freqs = attn.freqs_cis[positions]
        for m in row_counts(max_rows):
            if isinstance(compressor, DeepseekV41Compressor):
                compressor.project(x[:m])
                calls += 1
            if isinstance(indexer, DeepseekV41Indexer):
                indexer.queries(q_lora[:m], freqs[:m])
                indexer.head_weights(x[:m])
                calls += 2
                if latent is not None:
                    indexer.forward_wk(latent[:m])
                    calls += 1
    _synchronize(device)
    logger.info(
        "DSV4.1 live-row GEMM warmup: %d projection sets, M 1..%d, %d calls, %.1f s",
        len(targets),
        max_rows,
        calls,
        time.monotonic() - start,
    )
    return calls


def moe_token_counts(*, max_rows: int, top_k: int, num_local_experts: int) -> List[int]:
    """Token counts that reach every MoE GEMM configuration: each power of two
    (the FlashInfer autotuner's buckets) and, for each trtllm-gen tile, the
    counts at and just above the tokens-per-expert threshold where the default
    tile changes (_trtllm_moe_default_tile_n)."""
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import _FP4_MXFP8_TILE_NS

    counts = {1, max_rows}
    m = 1
    while m <= max_rows:
        counts.add(m)
        m *= 2
    for tile in _FP4_MXFP8_TILE_NS:
        edge = tile * num_local_experts // top_k
        counts.update(c for c in (edge, edge + 1) if 1 <= c <= max_rows)
    return sorted(counts)


def moe_representatives(model) -> List[Tuple[str, object]]:
    """One routed MoE block per distinct expert method among this stage's
    layers (hash-routed layers excluded: their top-k reads token ids)."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    seen, out = set(), []
    inner = model.model
    for index in range(inner.start_layer, inner.end_layer):
        mlp = inner.layers[index].mlp
        if not isinstance(mlp, DeepseekV2MoE) or mlp.is_hash:
            continue
        key = type(mlp.experts.quant_method).__name__
        if key in seen:
            continue
        seen.add(key)
        out.append((f"layer {index} {key}", mlp))
    return out


@torch.inference_mode()
def warm_moe_tiles(model, *, max_rows: int, device) -> int:
    """Run each distinct routed MoE block (gate, top-k, experts) at every token
    count of moe_token_counts, so the trtllm-gen kernels of every tile and
    tactic load now. Returns how many runs completed."""
    targets = moe_representatives(model)
    _synchronize(device)
    runs, start = 0, time.monotonic()
    for name, mlp in targets:
        counts = moe_token_counts(
            max_rows=max_rows,
            top_k=mlp.experts.top_k,
            num_local_experts=mlp.experts.num_local_experts,
        )
        x = torch.randn(max_rows, model.config.hidden_size, device=device).to(
            torch.bfloat16
        )
        for m in counts:
            rows = x[:m]
            mlp.experts(rows, mlp.topk(rows, mlp.gate(rows)))
            runs += 1
        logger.info("DSV4.1 MoE tile warmup: %s at %d token counts", name, len(counts))
    _synchronize(device)
    logger.info(
        "DSV4.1 MoE tile warmup: %d blocks, %d runs, %.1f s",
        len(targets),
        runs,
        time.monotonic() - start,
    )
    return runs


# Sort lengths, one per kernel family torch's CUDA sort picks by slice length:
# bitonic (<= 32), warp merge (<= 128), block radix (<= 4096) and the cub
# segmented or one-sweep radix sort above; the last is a vocabulary row.
TORCH_SORT_LENGTHS = (16, 100, 2000, 5000, 131072)
# One row takes cub's single-sequence radix sort, several the segmented one.
TORCH_SORT_ROWS = (1, 64)
# Trailing shapes of cat inputs (after the row dim): ranks 1 to 3, rows a
# multiple of 16 bytes or not, so every rank and alignment variant runs.
TORCH_CAT_SHAPES = ((2048,), (7,), (4, 2048), (4, 5), (2, 4, 64), (3, 3, 3))
TORCH_WARM_DTYPES = (
    torch.float32,
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
)


@torch.inference_mode()
def warm_torch_size_classes(*, device) -> int:
    """Run torch's sort, index_fill_ and cat once per dtype and size class the
    sampling, grammar and boundary paths can reach: each picks a kernel by
    slice length, row count, dtype or layout and loads it at first use.
    Returns how many ops ran."""
    _synchronize(device)
    ops, start = 0, time.monotonic()
    for dtype in TORCH_WARM_DTYPES:
        for length in TORCH_SORT_LENGTHS:
            for rows in TORCH_SORT_ROWS:
                keys = _random(rows, length, dtype=dtype, device=device)
                for descending in (False, True):
                    for stable in (False, True):
                        torch.sort(keys, dim=-1, descending=descending, stable=stable)
                        ops += 1
                torch.argsort(keys, dim=0)
                ops += 1
        for rows in TORCH_SORT_ROWS:
            target = _random(rows, 2048, dtype=dtype, device=device)
            for dim, size in ((0, rows), (1, 2048)):
                index = torch.arange(0, size, 2, device=device)
                target.index_fill_(dim, index, 0)
                ops += 1
            parts = [target, target[:, :1000], target.t().contiguous().t()]
            for dim in (0, 1):
                torch.cat([p[:, :1000] for p in parts], dim=dim)
                ops += 1
            torch.cat([target.reshape(-1)] * 3)
            torch.cat([target[i] for i in range(rows)] * (64 // rows))
            ops += 2
            # Contiguous same-shape inputs take CatArrayBatchedCopy_contig, one
            # instance per rank, 16-byte aligned or not.
            for shape in TORCH_CAT_SHAPES:
                part = torch.zeros((rows, *shape), dtype=dtype, device=device)
                for dim in range(len(shape) + 1):
                    torch.cat([part, part], dim=dim)
                    torch.cat([part] * 8, dim=dim)
                    ops += 2
    bools = torch.zeros(64, 2048, dtype=torch.bool, device=device)
    bools.index_fill_(1, torch.arange(0, 2048, 2, device=device), True)
    torch.cat([bools, bools])
    ops += 2
    _synchronize(device)
    logger.info(
        "DSV4.1 torch size-class warmup: %d ops, %.1f s",
        ops,
        time.monotonic() - start,
    )
    return ops


def _random(rows: int, cols: int, *, dtype: torch.dtype, device) -> torch.Tensor:
    if dtype.is_floating_point:
        return torch.randn(rows, cols, device=device).to(dtype)
    return torch.randint(0, 1 << 20, (rows, cols), device=device, dtype=dtype)


def hc_mix_row_counts(*, max_rows: int, num_sms: Optional[int]) -> List[int]:
    """Row counts reaching every mHC mix-stats kernel variant: Triton specializes
    on a row count of 1 and on divisibility by 16, the path changes at 32 and
    4096 rows (deepgemm, bf16x3), and the deepgemm path halves its slices past
    one wave of prenorm blocks (_hc_mix_deepgemm_slices)."""
    from sglang.kernels.ops.layernorm import mhc as mhc_ops

    counts = {1, 2, 15, 16, 17, 31, 32, 33, 127, 128, 129, 1000, 1024}
    counts.update((4095, 4096, 4097, max_rows - 1, max_rows))
    if num_sms is not None:
        wave = (
            num_sms // mhc_ops._HC_MIX_COMPENSATED_SLICES
        ) * mhc_ops._HC_PRENORM_BLOCK_M
        counts.update((wave - 1, wave, wave + 1))
    return sorted(c for c in counts if 1 <= c <= max_rows)


@torch.inference_mode()
def warm_hc_mix_shapes(model, *, max_rows: int, device) -> int:
    """Run the mHC mix stats (projection, reduce and Sinkhorn) of the stage's
    first layer's attention and FFN hyper-connections at every row count of
    hc_mix_row_counts: lane 10 loaded _hc_mix_reduce_sinkhorn_kernel at the
    first stable prompt (a boundary post on a prefill shape no warmup ran).
    Returns how many runs completed."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    inner = model.model
    layer = inner.layers[inner.start_layer]
    hcs = [hc for hc in (layer.attn_hc, layer.ffn_hc) if hc is not None]
    if not hcs:
        return 0
    num_sms = (
        torch.cuda.get_device_properties(device).multi_processor_count
        if torch.device(device).type == "cuda"
        else None
    )
    counts = hc_mix_row_counts(max_rows=max_rows, num_sms=num_sms)
    cfg = hcs[0].cfg
    x = torch.randn(max_rows, cfg.mult, cfg.hidden, device=device).to(torch.bfloat16)
    _synchronize(device)
    runs, start = 0, time.monotonic()
    for hc in hcs:
        for m in counts:
            mhc.mix_stats(hc, x[:m])
            runs += 1
    del x
    _synchronize(device)
    logger.info(
        "DSV4.1 mHC mix warmup: %d row counts x %d hyper-connections, %.1f s",
        len(counts),
        len(hcs),
        time.monotonic() - start,
    )
    return runs
