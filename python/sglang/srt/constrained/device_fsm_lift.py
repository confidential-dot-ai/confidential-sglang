# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Byte DFA -> token DFA tables, computed with tensor ops (GPU when given one).

For every state reachable at a token boundary, all vocabulary tokens are walked
through the byte DFA at once: one gather per byte position over the tokens long
enough to have that byte (tokens are sorted by length, so the active set is a
prefix). A chunk of states is one [chunk, V] walk.

Free text and string values allow nearly every token, so a row is stored as a
*default* next state (the most common one, ties to the lowest id) plus the
tokens that go elsewhere; the allowed-token bitmask says which tokens take the
default. Advancing is: explicit edge if present, else the default if the
token's mask bit is set, else DEAD.

All integer ops, ties broken by index: every TP rank builds identical tables.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import torch

from sglang.srt.constrained.device_fsm_ebnf import ByteDFA, GrammarTooLarge
from sglang.srt.constrained.device_token_fsm import (
    DeviceTokenFSM,
    _pack_mask_words,
    bitmask_width,
)

logger = logging.getLogger(__name__)

# Arbitrary: bounds one chunk's [rows, V] int64 walk buffer.
_CHUNK_BUDGET_BYTES = 256 << 20


class TokenByteTable:
    """The vocabulary's token bytes, sorted by length, on one device."""

    def __init__(
        self,
        token_bytes: Sequence[Optional[bytes]],
        *,
        vocab_size: int,
        exclude_ids: Iterable[int],
        device: Union[str, torch.device],
    ):
        self.vocab_size = int(vocab_size)
        self.device = torch.device(device)
        excluded = {int(t) for t in exclude_ids}
        ids = [
            t
            for t in range(min(len(token_bytes), vocab_size))
            if token_bytes[t] and t not in excluded
        ]
        ids.sort(key=lambda t: (-len(token_bytes[t]), t))
        lengths = np.asarray([len(token_bytes[t]) for t in ids], dtype=np.int64)
        flat = b"".join(token_bytes[t] for t in ids)
        offsets = np.zeros(len(ids), dtype=np.int64)
        if len(ids):
            offsets[1:] = np.cumsum(lengths)[:-1]
        max_len = int(lengths[0]) if len(ids) else 0
        # active[i] = number of tokens longer than i (a prefix of the order).
        self.active = [int((lengths > i).sum()) for i in range(max_len)]
        self.num_tokens = len(ids)
        self.token_ids = torch.tensor(ids, dtype=torch.int64, device=self.device)
        self.offsets = torch.from_numpy(offsets).to(self.device)
        self.flat = torch.frombuffer(bytearray(flat or b"\0"), dtype=torch.uint8).to(
            self.device, dtype=torch.int64
        )

    def walk(
        self,
        byte_class: torch.Tensor,
        delta_flat: torch.Tensor,
        num_classes: int,
        states: torch.Tensor,
    ) -> torch.Tensor:
        """[k, num_tokens] end state of each token from each of ``states``
        (byte DFA ids), -1 where the walk leaves the DFA."""
        cur = states.to(torch.int64)[:, None].repeat(1, self.num_tokens)
        for i, n in enumerate(self.active):
            cls = byte_class[self.flat[self.offsets[:n] + i]]
            sub = cur[:, :n]
            nxt = delta_flat[sub.clamp(min=0) * num_classes + cls]
            cur[:, :n] = torch.where(sub >= 0, nxt, sub)
        return cur


def _pack_rows(allowed: torch.Tensor, width: int) -> torch.Tensor:
    """bool [k, V] -> int32 [k, width] in the xgrammar bitmask layout."""
    k, v = allowed.shape
    pad = width * 32 - v
    bits = torch.nn.functional.pad(allowed, (0, pad)).view(k, width, 32).to(torch.int64)
    shifts = torch.arange(32, dtype=torch.int64, device=allowed.device)
    words = (bits << shifts).sum(-1)
    return (words - (words >= (1 << 31)).to(torch.int64) * (1 << 32)).to(torch.int32)


class _MaskTable:
    """Distinct mask rows, numbered by first use (exact: keyed on the bytes)."""

    def __init__(self):
        self.rows: List[np.ndarray] = []
        self._ids: Dict[bytes, int] = {}

    def intern(self, row: np.ndarray) -> int:
        key = row.tobytes()
        rid = self._ids.get(key)
        if rid is None:
            rid = self._ids[key] = len(self.rows)
            self.rows.append(row)
        return rid


class _Rows:
    """Compressed per-state rows, keyed by byte DFA state id."""

    def __init__(self):
        self.default: Dict[int, int] = {}
        self.masks = _MaskTable()
        self.mask: Dict[int, int] = {}
        self.exc_tok: Dict[int, np.ndarray] = {}
        self.exc_dst: Dict[int, np.ndarray] = {}
        self.succ: Dict[int, List[int]] = {}


def _lift_chunk(
    *, table: TokenByteTable, dfa_t, states: List[int], rows: _Rows, width: int
) -> None:
    byte_class, delta_flat, num_classes, num_dfa = dfa_t
    dev = table.device
    st = torch.tensor(states, dtype=torch.int64, device=dev)
    ends = table.walk(byte_class, delta_flat, num_classes, st)  # [k, T]
    k = len(states)
    counts = torch.zeros((k, num_dfa + 1), dtype=torch.int32, device=dev)
    counts.scatter_add_(1, ends + 1, torch.ones_like(ends, dtype=torch.int32))
    counts[:, 0] = 0
    best = counts[:, 1:].max(dim=1)
    default = torch.where(
        best.values > 0, best.indices, torch.full_like(best.indices, -1)
    )
    allowed_sorted = ends >= 0
    exc = allowed_sorted & (ends != default[:, None])
    allowed = torch.zeros((k, table.vocab_size), dtype=torch.bool, device=dev)
    allowed[:, table.token_ids] = allowed_sorted
    masks = _pack_rows(allowed, width).cpu().numpy()
    r_idx, t_idx = exc.nonzero(as_tuple=True)
    exc_rows = r_idx.cpu().numpy()
    exc_tok = table.token_ids[t_idx].cpu().numpy()
    exc_dst = ends[r_idx, t_idx].cpu().numpy()
    succ_r, succ_s = (counts[:, 1:] > 0).nonzero(as_tuple=True)
    succ_r, succ_s = succ_r.cpu().numpy(), succ_s.cpu().numpy()
    default = default.cpu().numpy()
    # Edges come out row-major, tokens ascending within a row.
    exc_bounds = np.searchsorted(exc_rows, np.arange(k + 1))
    succ_bounds = np.searchsorted(succ_r, np.arange(k + 1))
    for j, s in enumerate(states):
        lo, hi = exc_bounds[j], exc_bounds[j + 1]
        order = np.argsort(exc_tok[lo:hi], kind="stable")
        rows.default[s] = int(default[j])
        rows.mask[s] = rows.masks.intern(masks[j])
        rows.exc_tok[s] = exc_tok[lo:hi][order]
        rows.exc_dst[s] = exc_dst[lo:hi][order]
        rows.succ[s] = succ_s[succ_bounds[j] : succ_bounds[j + 1]].tolist()


def _explore(
    *, dfa: ByteDFA, table: TokenByteTable, max_states: int, width: int
) -> _Rows:
    dev = table.device
    num_dfa, num_classes = dfa.delta.shape
    dfa_t = (
        torch.from_numpy(dfa.byte_class.astype(np.int64)).to(dev),
        torch.from_numpy(dfa.delta.astype(np.int64).reshape(-1)).to(dev),
        num_classes,
        num_dfa,
    )
    chunk = max(1, min(256, _CHUNK_BUDGET_BYTES // max(1, table.num_tokens * 24)))
    rows = _Rows()
    seen = {dfa.start}
    frontier = deque([dfa.start])
    while frontier:
        batch = [frontier.popleft() for _ in range(min(chunk, len(frontier)))]
        _lift_chunk(table=table, dfa_t=dfa_t, states=batch, rows=rows, width=width)
        for s in batch:
            for n in rows.succ[s]:
                if n not in seen:
                    seen.add(n)
                    frontier.append(n)
                    if len(seen) > max_states:
                        raise GrammarTooLarge(
                            f"token automaton exceeds {max_states} states"
                        )
    return rows


def _trim(rows: _Rows, finals: np.ndarray, vocab_size: int) -> set:
    """Drop states no token sequence leads from to a final state; returns the
    kept set and fixes up the kept rows' edges and masks."""
    rev: Dict[int, List[int]] = {}
    for s, succ in rows.succ.items():
        for n in succ:
            rev.setdefault(n, []).append(s)
    keep = {s for s in rows.succ if finals[s]}
    queue = deque(keep)
    while queue:
        n = queue.popleft()
        for p in rev.get(n, ()):
            if p not in keep:
                keep.add(p)
                queue.append(p)
    for s in keep:
        dst = rows.exc_dst[s]
        ok = np.fromiter((int(d) in keep for d in dst), dtype=bool, count=dst.size)
        default_dropped = rows.default[s] >= 0 and rows.default[s] not in keep
        if ok.all() and not default_dropped:
            continue
        bad_tok = rows.exc_tok[s][~ok]
        rows.exc_tok[s], rows.exc_dst[s] = rows.exc_tok[s][ok], dst[ok]
        if default_dropped:
            rows.default[s] = -1
            tok = rows.exc_tok[s]
            row = _pack_mask_words(
                np.zeros(tok.size, dtype=np.int64), tok, 1, vocab_size
            )[0]
            rows.mask[s] = rows.masks.intern(row)
        elif bad_tok.size:
            words = rows.masks.rows[rows.mask[s]].view(np.uint32).copy()
            np.bitwise_and.at(
                words,
                bad_tok >> 5,
                ~np.left_shift(np.uint32(1), (bad_tok & 31).astype(np.uint32)),
            )
            rows.mask[s] = rows.masks.intern(words.view(np.int32))
    return keep


def lift_byte_dfa(
    *,
    dfa: ByteDFA,
    table: TokenByteTable,
    eos_token_ids: Iterable[int],
    max_states: int,
) -> DeviceTokenFSM:
    vocab_size = table.vocab_size
    width = bitmask_width(vocab_size)
    eos = sorted({int(e) for e in eos_token_ids})
    if not eos:
        raise ValueError("at least one EOS token id is required")
    rows = _explore(dfa=dfa, table=table, max_states=max_states, width=width)
    keep = _trim(rows, dfa.finals, vocab_size)
    if dfa.start not in keep:
        raise ValueError(
            "the grammar cannot be completed with this vocabulary: no token "
            "sequence from the start state reaches a final state"
        )

    # Canonical numbering: BFS from start, default first, then edges by token.
    remap = {dfa.start: 0}
    order = [dfa.start]
    i = 0
    while i < len(order):
        s = order[i]
        nexts = ([rows.default[s]] if rows.default[s] >= 0 else []) + rows.exc_dst[
            s
        ].tolist()
        for n in nexts:
            if n not in remap:
                remap[n] = len(order)
                order.append(n)
        i += 1
    num_states = len(order)
    accept_sink = num_states
    num_real_states = num_states + 1
    dead = num_real_states

    eos_arr = np.asarray(eos, dtype=np.int64)
    eos_bits = _pack_mask_words(
        np.zeros(eos_arr.size, dtype=np.int64), eos_arr, 1, vocab_size
    )[0]
    masks = _MaskTable()
    mask_index = np.zeros(num_real_states + 1, dtype=np.int32)
    default_next = np.full(num_real_states + 1, dead, dtype=np.int32)
    e_src, e_tok, e_dst = [], [], []
    for new, s in enumerate(order):
        row = rows.masks.rows[rows.mask[s]]
        mask_index[new] = masks.intern(row | eos_bits if dfa.finals[s] else row)
        if rows.default[s] >= 0:
            default_next[new] = remap[rows.default[s]]
        tok = rows.exc_tok[s].astype(np.int64)
        e_src.append(np.full(tok.size, new, dtype=np.int64))
        e_tok.append(tok)
        e_dst.append(np.fromiter((remap[int(d)] for d in rows.exc_dst[s]), np.int64))
    mask_index[accept_sink] = masks.intern(eos_bits)
    mask_index[dead] = masks.intern(np.full(width, -1, dtype=np.int32))
    finals_new = [remap[s] for s in order if dfa.finals[s]]
    for f in finals_new + [accept_sink]:
        e_src.append(np.full(eos_arr.size, f, dtype=np.int64))
        e_tok.append(eos_arr)
        e_dst.append(np.full(eos_arr.size, accept_sink, dtype=np.int64))
    src = np.concatenate(e_src)
    keys = src * vocab_size + np.concatenate(e_tok)
    vals = np.concatenate(e_dst)
    ordr = np.argsort(keys, kind="stable")
    keys, vals = keys[ordr], vals[ordr].astype(np.int32)
    if keys.size > 1 and (keys[1:] == keys[:-1]).any():
        raise ValueError("an EOS token id is also a grammar token")
    return DeviceTokenFSM(
        vocab_size=vocab_size,
        num_real_states=num_real_states,
        start_state=0,
        accept_sink=accept_sink,
        eos_token_ids=eos,
        mask_rows=torch.from_numpy(np.stack(masks.rows)),
        mask_index=torch.from_numpy(mask_index),
        trans_keys=torch.from_numpy(np.ascontiguousarray(keys)),
        trans_vals=torch.from_numpy(np.ascontiguousarray(vals)),
        default_next=torch.from_numpy(default_next),
    )
