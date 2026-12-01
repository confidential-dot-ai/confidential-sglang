"""Eager GEMM shapes, swept over every row count so cuBLASLt loads its kernels
before serving.

cuBLASLt picks a kernel per M and loads its library (nvjet_sm100_*) on the first
use of that kernel, even under CUDA_MODULE_LOADING=EAGER; under Confidential
Computing a load after warmup can stall or hang behind GPU work that waits on
another process. A GEMM call site on an eager path calls ``note`` (guarded by
``active``) with its row operand, its weight and a function that runs the same
GEMM on other rows. Each distinct shape (site, weight shape and dtype, row
operand's trailing shape and dtype) is swept once, at every M from 1 to the most
rows a batch carries: shapes noted while the server boots (graph capture, its
warmups) when ``start_sweeping`` runs, later ones inline at their first note
outside a graph capture (the DSV4.1 launcher's pair warmup sends that traffic
before the serving mark).

Under the module-load watch, a GEMM after the serving mark at a shape or M no
sweep covered logs its Python stack once (``set_serving``).
"""

from __future__ import annotations

import contextlib
import logging
import threading
import traceback
from typing import Callable, Dict, Iterator, Optional, Set, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Read on the hot path by every noting call site: on from import (the server's
# own warmups run before start_sweeping) until stop().
active = envs.SGLANG_OPT_DSV41_WARM_LIVE_ROW_GEMMS.get()

# Arbitrary: bounds the row operand allocated for one sweep, which may run inside
# a forward; a shape with wider rows is swept up to the M that fits.
SWEEP_BUDGET_BYTES = 256 << 20

_Key = Tuple[str, torch.Size, torch.dtype, torch.Size, torch.dtype]


class _Shapes:
    def __init__(self):
        self.max_rows: Optional[int] = None
        self.serving = False
        # Set while another warmup runs a shape at every M up to this many rows.
        self.covering: Optional[int] = None
        # Shape -> (row operand's device, runner); the key holds the rest.
        self.pending: Dict[_Key, Tuple[torch.device, Callable]] = {}
        # Shape -> the largest M swept.
        self.swept: Dict[_Key, int] = {}
        self.sweeping: Set[_Key] = set()
        self.logged: Set[Tuple[_Key, int]] = set()
        self.lock = threading.Lock()


_shapes = _Shapes()


def _key(site: str, x: torch.Tensor, weight: torch.Tensor) -> _Key:
    return (site, weight.shape, weight.dtype, x.shape[1:], x.dtype)


def note(
    site: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    run: Callable[[torch.Tensor], object],
) -> None:
    """A GEMM at ``site`` with row operand ``x`` ([M, ...]) and ``weight``;
    ``run(rows)`` runs the same GEMM on ``rows`` (same trailing shape)."""
    if torch.compiler.is_compiling():
        return
    key = _key(site, x, weight)
    if _shapes.covering is not None:
        _shapes.swept[key] = max(_shapes.covering, _shapes.swept.get(key, 0))
        return
    swept = _shapes.swept.get(key)
    if swept is not None and (not _shapes.serving or x.shape[0] <= swept):
        return
    # A sweep's own GEMMs come back here.
    if key in _shapes.sweeping:
        return
    if _shapes.serving:
        _log_after_mark(key, x.shape[0])
    if swept is not None:
        return
    if _shapes.max_rows is None or (
        x.is_cuda and torch.cuda.is_current_stream_capturing()
    ):
        _shapes.pending.setdefault(key, (x.device, run))
        return
    _sweep(key, x.device, run)


def start_sweeping(*, max_rows: int) -> int:
    """Sweep the shapes noted so far; from now on a new shape is swept at its
    first note. Returns how many GEMMs ran."""
    _shapes.max_rows = max_rows
    calls = 0
    while _shapes.pending:
        key, (device, run) = _shapes.pending.popitem()
        calls += _sweep(key, device, run)
    return calls


def linear(site: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """F.linear, noted."""
    if active:
        note(site, x, weight, lambda rows: torch.nn.functional.linear(rows, weight))
    return torch.nn.functional.linear(x, weight)


def stop() -> None:
    """No call site notes from now on (a model without eager GEMM warmup)."""
    global active
    active = False


def set_serving() -> None:
    """The serving mark: report GEMMs at shapes or M no sweep covered."""
    _shapes.serving = True


@contextlib.contextmanager
def covering(max_m: int) -> Iterator[None]:
    """Another warmup runs the GEMMs noted inside at every M up to ``max_m``:
    they count as swept."""
    _shapes.covering = max_m
    try:
        yield
    finally:
        _shapes.covering = None


def sweep_rows(row_bytes: int) -> int:
    """The largest M a sweep runs for rows of ``row_bytes``."""
    assert _shapes.max_rows is not None
    return max(1, min(_shapes.max_rows, SWEEP_BUDGET_BYTES // max(row_bytes, 1)))


def _sweep(key: _Key, device: torch.device, run: Callable) -> int:
    with _shapes.lock:
        if key in _shapes.swept or key in _shapes.sweeping:
            return 0
        _shapes.sweeping.add(key)
    try:
        trailing, dtype = key[3], key[4]
        row_bytes = trailing.numel() * torch.empty((), dtype=dtype).element_size()
        max_m = sweep_rows(row_bytes)
        rows = torch.randn((max_m, *trailing), device=device).to(dtype)
        with torch.no_grad():
            for m in range(1, max_m + 1):
                run(rows[:m])
        del rows
        _shapes.swept[key] = max_m
        logger.info(
            "Eager GEMM warmup: %s weight %s %s, rows %s %s, M 1..%d",
            key[0],
            tuple(key[1]),
            key[2],
            tuple(key[3]),
            key[4],
            max_m,
        )
        return max_m
    finally:
        _shapes.sweeping.discard(key)


def _log_after_mark(key: _Key, m: int) -> None:
    with _shapes.lock:
        if (key, m) in _shapes.logged:
            return
        _shapes.logged.add((key, m))
    stack = "".join(traceback.format_stack(limit=14)[:-3])
    logger.warning(
        "Eager GEMM after the serving mark at an unswept shape or M: %s weight %s "
        "%s, rows %s %s, M %d (swept to %s); stack:\n%s",
        key[0],
        tuple(key[1]),
        key[2],
        tuple(key[3]),
        key[4],
        m,
        _shapes.swept.get(key),
        stack,
    )
