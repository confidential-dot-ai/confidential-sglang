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
from typing import Iterable, List, Tuple

import torch

logger = logging.getLogger(__name__)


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
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    logger.info(
        "DSV4.1 live-row GEMM warmup: %d projection sets, M 1..%d, %d calls, %.1f s",
        len(targets),
        max_rows,
        calls,
        time.monotonic() - start,
    )
    return calls
