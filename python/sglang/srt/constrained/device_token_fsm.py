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
"""Token-level DFA grammars whose state can live on the device
(``--grammar-backend device_fsm``).

The host backends (xgrammar, outlines, llguidance) advance a per-request CPU
matcher and rebuild a token bitmask on the host for every position they mask.
Under speculative decoding that is one matcher walk plus one bitmask fill per
verify position per request, every step, followed by a host-to-device copy.

This backend covers the grammar class where the alternative is possible:
grammars expressible as a *token-level deterministic finite automaton* (regex,
and JSON schema through outlines-core's schema -> regex conversion). A DFA
compiles once into three tables --

  - ``mask_rows`` / ``mask_index``: the distinct packed allowed-token
    bitmasks [M, ceil(V / 32)] (the xgrammar bitmask layout: bit ``t % 32`` of
    word ``t // 32``, set = allowed) and each state's row [S + 1]; the extra
    last state is DEAD, allow-all. Most states sit inside a literal and share
    a handful of rows, so M is usually far below S.
  - ``trans_keys`` / ``trans_vals``: the sparse transition map, as a sorted
    key array (``state * vocab_size + token``) plus next-state values
  - ``default_next``: per state, where an allowed token without an explicit
    edge goes (DEAD when every allowed token has an edge; device_fsm_lift.py
    uses it for free-text rows that allow nearly the whole vocabulary)

-- after which masking a row and advancing a state are fixed-shape tensor ops
(index_select / searchsorted / where) that need no host round trip. The
per-request state is one int: on the host (``DeviceFSMGrammar.state``, the
mirror every BaseGrammarObject caller sees) and, under DSpark, in a device
pool indexed by the request's pool slot (dspark_device_grammar.py).

The regex is lifted to tokens over UTF-8 bytes, not characters, so tokens that
end inside a multi-byte character (byte-level BPE splits most CJK) stay legal.

EBNF and structural tags (strict tool calls) compile here too when they are
regular: xgrammar normalizes them to EBNF, device_fsm_ebnf.py builds the byte
DFA and device_fsm_lift.py lifts it to tokens with tensor ops. Grammars with
unbounded nesting (any-JSON, recursive EBNF) are pushdown automata, whose
stack does not tabulate; with ``SGLANG_DEVICE_FSM_HOST_FALLBACK=xgrammar`` (the
default) they compile on xgrammar and take the host path. The masks share one
layout, so both kinds can sit in the same batch.

Invariants the speculative integration relies on:

  1. Verify row j is masked with the state reached by advancing through the
     verify chain's tokens 1..j (token 0 is the previous step's bonus, already
     in the base state). An illegal draft token cannot equal the masked target
     argmax at its position and has zero masked target probability, so every
     accept rule stops before it, and the bonus, drawn from a masked row at a
     still-valid state, is legal.
  2. DEAD (reached through an illegal draft) masks nothing. Safe: by (1) no
     committed token is ever drawn from a DEAD row; allow-all keeps the row's
     softmax finite.
  3. Committed tokens are legal, so advancing over them never reaches DEAD.
  4. After EOS from a final state the FSM sits in an accept sink that allows
     only EOS and loops on it.

Compiled tables are canonical: states are numbered in breadth-first order from
the start state, visiting edges by token id, so every TP rank compiles the
same grammar to identical tables (and the same ``digest``) regardless of hash
seeds or the regex library's internal numbering.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import re
import threading
import time
from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    GrammarRow,
    GrammarStats,
    InvalidGrammarObject,
)
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)

# Upper bound on the character-DFA size a regex may compile to. Larger DFAs
# (wide bounded repeats, long enums of long literals) cost minutes of host
# compile and megabytes of device tables per grammar; they go to the host
# fallback instead.
DEFAULT_MAX_CHAR_STATES = 4096


def bitmask_width(vocab_size: int) -> int:
    return (vocab_size + 31) // 32


def _pack_mask_words(
    states: np.ndarray, tokens: np.ndarray, num_rows: int, vocab_size: int
) -> np.ndarray:
    """int32 [num_rows, W]: bit ``t % 32`` of word ``t // 32`` set for each
    (state, token) pair."""
    width = bitmask_width(vocab_size)
    words = np.zeros((num_rows, width), dtype=np.uint32)
    if states.size:
        flat = states.astype(np.int64) * width + (tokens.astype(np.int64) >> 5)
        bits = np.left_shift(np.uint32(1), (tokens.astype(np.int64) & 31)).astype(
            np.uint32
        )
        order = np.argsort(flat, kind="stable")
        flat = flat[order]
        bits = bits[order]
        starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
        words.reshape(-1)[flat[starts]] = np.bitwise_or.reduceat(bits, starts)
    return words.view(np.int32)


def unique_rows(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(ids, first) for the distinct rows of a 2-D integer array, numbered by
    first occurrence: ``a[first[ids]] == a``. Groups rows by a 64-bit hash and
    checks each against its representative (exact; falls back to a row-wise
    unique on a collision)."""
    wide = np.ascontiguousarray(a, dtype=np.int64)
    weights = (
        np.random.default_rng(0x5EED).integers(
            1, 1 << 62, size=wide.shape[1], dtype=np.int64
        )
        | 1
    )
    with np.errstate(over="ignore"):
        h = (wide.view(np.uint64) * weights.view(np.uint64)).sum(
            axis=1, dtype=np.uint64
        )
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    if not (wide == wide[first[inv]]).all():
        _, first, inv = np.unique(wide, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[inv], first[order]


def dedupe_masks(mask: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-state masks [S, W] -> (mask_rows [M, W], mask_index [S])."""
    ids, first = unique_rows(mask)
    return (
        torch.from_numpy(np.ascontiguousarray(mask[first])),
        torch.from_numpy(ids.astype(np.int32)),
    )


def apply_token_bitmask_(logits: torch.Tensor, bitmask: torch.Tensor) -> None:
    """In place: logits[r, t] = -inf where bit t of bitmask row r is clear.

    ``logits`` is [R, V'] and ``bitmask`` [R, W] int32 (the xgrammar layout);
    columns past ``W * 32`` are left alone, like xgrammar's kernels.
    """
    device_type = logits.device.type
    if device_type in ("cuda", "xpu", "musa"):
        from sglang.srt.utils import is_hip

        if is_hip():
            from sgl_kernel import apply_token_bitmask_inplace_cuda

            apply_token_bitmask_inplace_cuda(logits, bitmask)
        else:
            from sglang.kernels.ops.grammar.bitmask_ops import (
                apply_token_bitmask_inplace_triton,
            )

            apply_token_bitmask_inplace_triton(logits, bitmask)
        return
    if device_type == "npu":
        import sgl_kernel_npu  # noqa: F401

        torch.ops.npu.apply_token_bitmask(logits, bitmask)
        return
    width = min(logits.shape[-1], bitmask.shape[-1] * 32)
    tok = torch.arange(width, dtype=torch.int64, device=logits.device)
    words = bitmask.to(logits.device).index_select(-1, tok >> 5)
    allowed = (words >> (tok & 31).to(torch.int32)) & 1
    logits[..., :width].masked_fill_(allowed == 0, float("-inf"))


class DeviceTokenFSM:
    """A token-level DFA compiled to tables. Immutable after compile and shared
    by every request using the grammar; per-request state lives elsewhere.

    Host tables are CPU tensors (``mask_row_host`` is what ``fill_vocab_mask``
    copies); ``on_device`` gives a cached copy for device-side ops.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        num_real_states: int,
        start_state: int,
        accept_sink: int,
        eos_token_ids: Sequence[int],
        mask_rows: torch.Tensor,
        mask_index: torch.Tensor,
        trans_keys: torch.Tensor,
        trans_vals: torch.Tensor,
        default_next: Optional[torch.Tensor] = None,
        _host: Optional[DeviceTokenFSM] = None,
    ):
        self.vocab_size = int(vocab_size)
        self.num_real_states = int(num_real_states)
        self.start_state = int(start_state)
        self.accept_sink = int(accept_sink)
        # DEAD is the extra, last mask row: no outgoing transitions, so advance
        # from DEAD stays DEAD (a missing key is DEAD).
        self.dead_state = int(num_real_states)
        self.eos_token_ids = tuple(sorted(int(e) for e in eos_token_ids))
        self.mask_rows = mask_rows  # [M, W] int32
        self.mask_index = mask_index  # [S + 1] int32 into mask_rows
        self.trans_keys = trans_keys  # [E] int64, sorted
        self.trans_vals = trans_vals  # [E] int32
        if default_next is None:
            default_next = torch.full(
                (self.num_real_states + 1,), self.dead_state, dtype=torch.int32
            )
        self.default_next = default_next  # [S + 1] int32
        if _host is None:
            self._keys_np = trans_keys.numpy()
            self._vals_np = trans_vals.numpy()
            self._default_np = default_next.numpy()
            self._mask_np = mask_rows.numpy().view(np.uint32)
            self._mask_index_np = mask_index.numpy()
            self.has_defaults = bool(
                (self._default_np[: self.num_real_states] != self.dead_state).any()
            )
            self._device_cache: Dict[str, DeviceTokenFSM] = {
                str(mask_rows.device): self
            }
            self._digest: Optional[str] = None
        else:
            self._keys_np = _host._keys_np
            self._vals_np = _host._vals_np
            self._default_np = _host._default_np
            self._mask_np = _host._mask_np
            self._mask_index_np = _host._mask_index_np
            self.has_defaults = _host.has_defaults
            self._device_cache = _host._device_cache
            self._digest = _host.digest

    # ---- construction -------------------------------------------------------

    @staticmethod
    def compile(
        *,
        transitions: Dict[int, Dict[int, int]],
        start_state: int,
        final_states: Iterable[int],
        vocab_size: int,
        eos_token_ids: Iterable[int],
    ) -> DeviceTokenFSM:
        """Build from an explicit token-level DFA. ``transitions[s][t]`` is the
        next state after token ``t`` in state ``s``; a token without an entry is
        disallowed there. ``final_states`` are where the grammar is complete,
        i.e. where EOS becomes legal. State ids may be arbitrary ints."""
        src: List[int] = []
        tok: List[int] = []
        dst: List[int] = []
        for s, outs in transitions.items():
            for t, n in outs.items():
                src.append(int(s))
                tok.append(int(t))
                dst.append(int(n))
        return DeviceTokenFSM.from_edges(
            src=np.asarray(src, dtype=np.int64),
            tok=np.asarray(tok, dtype=np.int64),
            dst=np.asarray(dst, dtype=np.int64),
            start_state=start_state,
            final_states=final_states,
            vocab_size=vocab_size,
            eos_token_ids=eos_token_ids,
        )

    @staticmethod
    def from_edges(
        *,
        src: np.ndarray,
        tok: np.ndarray,
        dst: np.ndarray,
        start_state: int,
        final_states: Iterable[int],
        vocab_size: int,
        eos_token_ids: Iterable[int],
    ) -> DeviceTokenFSM:
        """Build from parallel edge arrays (one entry per (state, token)).

        States that cannot reach a final state are trimmed, together with the
        edges into them: such a token could never be part of a complete match.
        Raises ValueError when the start state itself cannot complete."""
        eos = sorted({int(e) for e in eos_token_ids})
        if not eos:
            raise ValueError("at least one EOS token id is required")
        for e in eos:
            if not 0 <= e < vocab_size:
                raise ValueError(
                    f"eos_token_id {e} out of range for vocab_size {vocab_size}"
                )
        src = np.asarray(src, dtype=np.int64)
        tok = np.asarray(tok, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        if tok.size and (tok.min() < 0 or tok.max() >= vocab_size):
            raise ValueError(f"transition token out of range for vocab {vocab_size}")
        finals = {int(s) for s in final_states}
        start = int(start_state)

        # Trim: keep states reachable from start that can reach a final state.
        pairs = np.unique(np.stack([src, dst], axis=1), axis=0) if src.size else []
        fwd: Dict[int, List[int]] = {}
        rev: Dict[int, List[int]] = {}
        for a, b in pairs:
            fwd.setdefault(int(a), []).append(int(b))
            rev.setdefault(int(b), []).append(int(a))
        reach = _bfs({start}, fwd)
        coreach = _bfs({f for f in finals if f in reach}, rev)
        keep = reach & coreach
        if start not in keep:
            raise ValueError(
                "the grammar cannot be completed with this vocabulary: no token "
                "sequence from the start state reaches a final state"
            )
        sel = np.fromiter(
            (int(a) in keep and int(b) in keep for a, b in zip(src, dst)),
            dtype=bool,
            count=src.size,
        )
        src, tok, dst = src[sel], tok[sel], dst[sel]

        # A DFA has one edge per (state, token).
        order = np.lexsort((tok, src))
        src, tok, dst = src[order], tok[order], dst[order]
        if src.size > 1:
            dup = (src[1:] == src[:-1]) & (tok[1:] == tok[:-1])
            if dup.any():
                raise ValueError("token automaton is not deterministic")

        # Canonical numbering: BFS from start, edges visited by token id.
        starts = np.searchsorted(src, np.asarray(sorted(keep), dtype=np.int64))
        bounds = {
            s: (int(lo), int(np.searchsorted(src, s, side="right")))
            for s, lo in zip(sorted(keep), starts)
        }
        remap: Dict[int, int] = {start: 0}
        queue = deque([start])
        while queue:
            s = queue.popleft()
            lo, hi = bounds[s]
            for n in dst[lo:hi].tolist():
                if n not in remap:
                    remap[n] = len(remap)
                    queue.append(n)
        num_states = len(remap)
        accept_sink = num_states
        num_real_states = num_states + 1

        lut_keys = np.fromiter(remap.keys(), dtype=np.int64, count=num_states)
        lut_vals = np.fromiter(remap.values(), dtype=np.int64, count=num_states)
        lut_order = np.argsort(lut_keys)
        lut_keys, lut_vals = lut_keys[lut_order], lut_vals[lut_order]

        def renumber(a: np.ndarray) -> np.ndarray:
            return lut_vals[np.searchsorted(lut_keys, a)]

        e_src = [renumber(src)]
        e_tok = [tok]
        e_dst = [renumber(dst)]
        final_ids = sorted(remap[f] for f in finals if f in remap)
        eos_arr = np.asarray(eos, dtype=np.int64)
        for f in final_ids + [accept_sink]:
            e_src.append(np.full(eos_arr.size, f, dtype=np.int64))
            e_tok.append(eos_arr)
            e_dst.append(np.full(eos_arr.size, accept_sink, dtype=np.int64))
        all_src = np.concatenate(e_src)
        all_tok = np.concatenate(e_tok)
        all_dst = np.concatenate(e_dst)
        keys = all_src * vocab_size + all_tok
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        if keys.size > 1 and (keys[1:] == keys[:-1]).any():
            # EOS spelled by a grammar token edge out of a final state.
            raise ValueError("an EOS token id is also a grammar token")
        vals = all_dst[order].astype(np.int32)

        mask = _pack_mask_words(all_src, all_tok, num_real_states + 1, vocab_size)
        mask[num_real_states].fill(-1)  # DEAD: allow-all (invariant 2)
        mask_rows, mask_index = dedupe_masks(mask)

        return DeviceTokenFSM(
            vocab_size=vocab_size,
            num_real_states=num_real_states,
            start_state=0,
            accept_sink=accept_sink,
            eos_token_ids=eos,
            mask_rows=mask_rows,
            mask_index=mask_index,
            trans_keys=torch.from_numpy(np.ascontiguousarray(keys)),
            trans_vals=torch.from_numpy(np.ascontiguousarray(vals)),
        )

    def on_device(self, device) -> DeviceTokenFSM:
        """The same FSM with its tables on ``device`` (cached per device)."""
        key = str(torch.device(device))
        cached = self._device_cache.get(key)
        if cached is None:
            cached = DeviceTokenFSM(
                vocab_size=self.vocab_size,
                num_real_states=self.num_real_states,
                start_state=self.start_state,
                accept_sink=self.accept_sink,
                eos_token_ids=self.eos_token_ids,
                mask_rows=self.mask_rows.to(device),
                mask_index=self.mask_index.to(device),
                trans_keys=self.trans_keys.to(device),
                trans_vals=self.trans_vals.to(device),
                default_next=self.default_next.to(device),
                _host=self,
            )
            self._device_cache[key] = cached
        return cached

    # ---- identity ------------------------------------------------------------

    @property
    def num_edges(self) -> int:
        return int(self.trans_keys.numel())

    @property
    def host_trans_keys(self) -> np.ndarray:
        return self._keys_np

    @property
    def host_trans_vals(self) -> np.ndarray:
        return self._vals_np

    @property
    def digest(self) -> str:
        """Content hash of the tables: equal across TP ranks for one grammar."""
        if self._digest is None:
            h = hashlib.sha256()
            h.update(
                np.asarray(
                    [self.vocab_size, self.num_real_states, self.accept_sink],
                    dtype=np.int64,
                ).tobytes()
            )
            h.update(np.asarray(self.eos_token_ids, dtype=np.int64).tobytes())
            h.update(self._keys_np.tobytes())
            h.update(self._vals_np.tobytes())
            if self.has_defaults:
                # Tokens taking the default path exist only in the masks.
                h.update(self._default_np.tobytes())
                h.update(self._mask_np.tobytes())
                h.update(self._mask_index_np.tobytes())
            self._digest = h.hexdigest()[:16]
        return self._digest

    # ---- host-side operations --------------------------------------------------

    def advance_host(self, state: int, token: int) -> int:
        if not 0 <= token < self.vocab_size or state >= self.dead_state:
            return self.dead_state
        key = state * self.vocab_size + token
        i = int(np.searchsorted(self._keys_np, key))
        if i < self._keys_np.size and self._keys_np[i] == key:
            return int(self._vals_np[i])
        row = self._mask_index_np[state]
        if (int(self._mask_np[row, token >> 5]) >> (token & 31)) & 1:
            return int(self._default_np[state])
        return self.dead_state

    def allowed_tokens_host(self, state: int) -> np.ndarray:
        """Token ids allowed in ``state`` (all of them for DEAD)."""
        if state >= self.dead_state:
            return np.arange(self.vocab_size)
        if self._default_np[state] != self.dead_state:
            row = self._mask_np[self._mask_index_np[state]]
            bits = np.unpackbits(row.view(np.uint8), bitorder="little")
            return np.flatnonzero(bits[: self.vocab_size])
        lo = np.searchsorted(self._keys_np, state * self.vocab_size)
        hi = np.searchsorted(self._keys_np, (state + 1) * self.vocab_size)
        return self._keys_np[lo:hi] - state * self.vocab_size

    # ---- device-side, fixed-shape operations -----------------------------------

    def advance(self, states: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Next state per (state, token); DEAD where the token is not allowed."""
        dead = torch.full_like(states, self.dead_state)
        tokens = tokens.to(torch.int64)
        valid = (tokens >= 0) & (tokens < self.vocab_size) & (states < self.dead_state)
        st = states.to(torch.int64).clamp(0, self.dead_state)
        tok = tokens.clamp(0, self.vocab_size - 1)
        rows = self.mask_index[st].to(torch.int64)
        allowed = (self.mask_rows[rows, tok >> 5] >> (tok & 31).to(torch.int32)) & 1
        nxt = torch.where(allowed == 1, self.default_next[st].to(states.dtype), dead)
        num_edges = self.trans_keys.numel()
        if num_edges:
            keys = st * self.vocab_size + tok
            idx = torch.searchsorted(self.trans_keys, keys).clamp_(max=num_edges - 1)
            hit = self.trans_keys[idx] == keys
            nxt = torch.where(hit, self.trans_vals[idx].to(states.dtype), nxt)
        return torch.where(valid, nxt, dead)

    def mask_logits_(self, logits: torch.Tensor, states: torch.Tensor) -> None:
        """In place: -inf for tokens not allowed in each row's state. ``logits``
        is [..., V], ``states`` the matching leading shape."""
        idx = self.mask_index.index_select(0, states.reshape(-1).to(torch.int64))
        rows = self.mask_rows.index_select(0, idx.to(torch.int64))
        apply_token_bitmask_(logits.view(-1, logits.shape[-1]), rows)

    def mask_row_host(self, state: int) -> torch.Tensor:
        return self.mask_rows[int(self._mask_index_np[state])]


def _bfs(seeds: Set[int], adj: Dict[int, List[int]]) -> Set[int]:
    seen = set(seeds)
    queue = deque(seeds)
    while queue:
        s = queue.popleft()
        for n in adj.get(s, ()):
            if n not in seen:
                seen.add(n)
                queue.append(n)
    return seen


def _allocate_token_bitmask(vocab_size: int, batch_size: int) -> torch.Tensor:
    """Allow-all int32 bitmask on the host, pinned where pinning exists.

    The same layout and initial value as xgrammar's: rows nobody fills
    (requests without a grammar, finished ones) stay unconstrained, and a
    batch may mix this backend's grammars with xgrammar fallback ones.
    """
    return torch.full(
        (batch_size, bitmask_width(vocab_size)),
        -1,
        dtype=torch.int32,
        pin_memory=is_pin_memory_available(),
    )


class DeviceFSMGrammar(BaseGrammarObject):
    """BaseGrammarObject over a DeviceTokenFSM.

    The host ``state`` is what every generic caller (the non-speculative
    sampler, the scheduler's accept_token, the host speculative path) sees.
    Under DSpark's device path the device pool is authoritative during a step
    and this mirror catches up when the scheduler processes the step's result;
    both advance the same DFA over the same committed tokens.
    """

    def __init__(
        self,
        fsm: DeviceTokenFSM,
        key_string: Optional[str] = None,
        grammar_stats: Optional[GrammarStats] = None,
    ):
        super().__init__()
        self.fsm = fsm
        self.key_string = key_string
        self.grammar_stats = grammar_stats
        self.state: int = fsm.start_state
        self._history: List[int] = []

    def accept_token(self, token: int) -> None:
        token = int(token)
        nxt = self.fsm.advance_host(self.state, token)
        if nxt == self.fsm.dead_state:
            raise ValueError(
                f"token {token} is not allowed by the grammar in state "
                f"{self.state} (grammar {self.fsm.digest})"
            )
        self.current_token = token
        self._history.append(self.state)
        self.state = nxt

    def rollback(self, k: int) -> None:
        if k > len(self._history):
            raise ValueError(
                f"cannot roll back {k} tokens; only {len(self._history)} accepted"
            )
        for _ in range(k):
            self.state = self._history.pop()

    def is_terminated(self) -> bool:
        return self.state == self.fsm.accept_sink

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        return _allocate_token_bitmask(vocab_size, batch_size)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        row = self.fsm.mask_row_host(self.state)
        width = min(vocab_mask.shape[-1], row.shape[-1])
        vocab_mask[idx, :width].copy_(row[:width])

    @staticmethod
    def fill_vocab_mask_batched(
        entries: List[GrammarRow], vocab_mask: torch.Tensor
    ) -> None:
        by_fsm: Dict[int, Tuple[DeviceTokenFSM, List[int], List[int]]] = {}
        for entry in entries:
            grammar = entry.grammar
            if not isinstance(grammar, DeviceFSMGrammar):
                grammar.fill_vocab_mask(vocab_mask, entry.row)
                continue
            _, rows, states = by_fsm.setdefault(id(grammar.fsm), (grammar.fsm, [], []))
            rows.append(entry.row)
            states.append(grammar.state)
        for fsm, rows, states in by_fsm.values():
            idx = fsm.mask_index.index_select(0, torch.tensor(states))
            words = fsm.mask_rows.index_select(0, idx.to(torch.int64))
            width = min(vocab_mask.shape[-1], words.shape[-1])
            vocab_mask[torch.tensor(rows), :width] = words[:, :width].to(
                vocab_mask.device
            )

    @staticmethod
    def reset_vocab_mask(vocab_mask: torch.Tensor) -> None:
        vocab_mask.fill_(-1)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask.to(device, non_blocking=True)

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        apply_token_bitmask_(logits, vocab_mask)

    def copy(self) -> DeviceFSMGrammar:
        # Fresh state over the same immutable tables (the backend cache hands
        # one compiled grammar to many requests).
        stats = self.grammar_stats
        if stats is not None:
            stats = GrammarStats(
                compilation_time=stats.compilation_time,
                dispatch_type=stats.dispatch_type,
                is_cache_hit=True,
            )
        return DeviceFSMGrammar(self.fsm, self.key_string, stats)

    def try_jump_forward(self, tokenizer) -> Optional[Tuple[List[int], str]]:
        return None

    def __repr__(self) -> str:
        # Content-only (no object addresses): TP ranks compare reprs.
        return (
            f"DeviceFSMGrammar(fsm={self.fsm.digest}, "
            f"states={self.fsm.num_real_states}, state={self.state}, "
            f"accepted={len(self._history)})"
        )


# ---- vocabulary ---------------------------------------------------------------


def _gpt2_byte_decoder() -> Dict[str, int]:
    """Inverse of GPT-2's bytes_to_unicode: printable stand-in char -> byte."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_SP_BYTE_PIECE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _token_pieces(tokenizer, count: int) -> List[Optional[str]]:
    ids = list(range(count))
    try:
        return list(tokenizer.convert_ids_to_tokens(ids))
    except Exception:
        pieces: List[Optional[str]] = []
        for i in ids:
            try:
                pieces.append(tokenizer.convert_ids_to_tokens([i])[0])
            except Exception:
                pieces.append(None)
        return pieces


def extract_token_bytes(tokenizer, vocab_size: int) -> List[Optional[bytes]]:
    """Per-id UTF-8 bytes the token emits, or None for ids a grammar must never
    produce (special tokens, ids past the tokenizer). Handles byte-level BPE
    (U+0120-style stand-ins, through the GPT-2 byte map; added tokens are raw
    text) and sentencepiece (U+2581 word marker, '<0xNN>' byte-fallback pieces). Pieces
    may be partial UTF-8: the byte-level lift walks them byte by byte."""
    try:
        known = min(int(len(tokenizer)), vocab_size)
    except TypeError:
        known = vocab_size
    pieces = _token_pieces(tokenizer, known)
    pieces += [None] * (vocab_size - len(pieces))
    special = set(getattr(tokenizer, "all_special_ids", None) or [])
    try:
        added = {int(i) for i in tokenizer.get_added_vocab().values()}
    except Exception:
        added = set()
    byte_level = any(isinstance(p, str) and "\u0120" in p for p in pieces)
    byte_decoder = _gpt2_byte_decoder() if byte_level else None

    out: List[Optional[bytes]] = []
    for i, piece in enumerate(pieces):
        if not isinstance(piece, str) or not piece or i in special:
            out.append(None)
        elif i in added:
            out.append(piece.encode("utf-8"))
        elif byte_decoder is not None:
            try:
                out.append(bytes(byte_decoder[c] for c in piece))
            except KeyError:
                out.append(piece.encode("utf-8"))
        elif (m := _SP_BYTE_PIECE.match(piece)) is not None:
            out.append(bytes([int(m.group(1), 16)]))
        else:
            out.append(piece.replace("\u2581", " ").encode("utf-8"))
    return out


# ---- regex -> byte DFA -> token DFA ------------------------------------------------


def _utf8_len(lead: int) -> int:
    return 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4


_CONTINUATION_BYTES = range(0x80, 0xC0)
_LEAD_BYTES = range(0xC2, 0xF5)


def byte_dfa_from_char_fsm(char_fsm) -> Dict[int, Dict[int, int]]:
    """Expand an interegular character DFA to a byte DFA over UTF-8.

    Each multi-byte character becomes a path through intermediate states, so a
    token that ends inside a character (byte-level BPE splits most CJK) leaves
    the walk in an intermediate state the next token continues. Intermediate
    states are exact (one per state and prefix) only for prefixes of characters
    the regex names; any other prefix can only complete to an unnamed character,
    which takes the ``anything_else`` edge, so those share one state per
    (target, continuation bytes left). Continuations are not checked for
    overlong or surrogate encodings."""
    from interegular.fsm import anything_else

    alphabet = char_fsm.alphabet
    else_cls = None
    named_prefixes: Set[bytes] = set()
    for cls, chars in alphabet.by_transition.items():
        for ch in chars:
            if ch is anything_else:
                else_cls = int(cls)
            elif ord(ch) >= 0x80:
                enc = ch.encode("utf-8")
                named_prefixes.update(enc[:i] for i in range(1, len(enc)))
    char_map = {
        int(s): {int(c): int(t) for c, t in m.items()} for s, m in char_fsm.map.items()
    }
    ascii_cls = [alphabet[chr(b)] for b in range(0x80)]

    byte_map: Dict[int, Dict[int, int]] = {}
    ids: Dict[tuple, int] = {}
    next_id = [max(set(char_map) | {int(char_fsm.initial)}) + 1]
    pending: deque = deque()

    def state_id(key: tuple) -> int:
        sid = ids.get(key)
        if sid is None:
            sid = ids[key] = next_id[0]
            next_id[0] += 1
            pending.append((sid, key))
        return sid

    def partial(s: int, else_t: Optional[int], prefix: bytes, n: int) -> Optional[int]:
        if prefix in named_prefixes:
            return state_id(("exact", s, prefix))
        if else_t is not None:
            return state_id(("any", else_t, n - len(prefix)))
        return None

    for s, row_t in char_map.items():
        row = {
            b: row_t[c] for b, c in enumerate(ascii_cls) if c is not None and c in row_t
        }
        else_t = row_t.get(else_cls) if else_cls is not None else None
        for lead in _LEAD_BYTES:
            nxt = partial(s, else_t, bytes([lead]), _utf8_len(lead))
            if nxt is not None:
                row[lead] = nxt
        byte_map[s] = row

    while pending:
        sid, key = pending.popleft()
        row = {}
        if key[0] == "any":
            _, target, left = key
            nxt = target if left == 1 else state_id(("any", target, left - 1))
            row = {cb: nxt for cb in _CONTINUATION_BYTES}
        else:
            _, s, prefix = key
            n = _utf8_len(prefix[0])
            row_t = char_map.get(s, {})
            else_t = row_t.get(else_cls) if else_cls is not None else None
            for cb in _CONTINUATION_BYTES:
                ext = prefix + bytes([cb])
                if len(ext) < n:
                    nxt = partial(s, else_t, ext, n)
                else:
                    try:
                        cls = alphabet[ext.decode("utf-8")]
                    except UnicodeDecodeError:
                        cls = None
                    nxt = row_t.get(cls) if cls is not None else None
                if nxt is not None:
                    row[cb] = nxt
        byte_map[sid] = row
    return byte_map


def _byte_classes(byte_map: Dict[int, Dict[int, int]]) -> List[Optional[int]]:
    """Partition the 256 byte values by their column in the byte DFA; None for
    bytes no state accepts."""
    states = sorted(byte_map)
    classes: List[Optional[int]] = [None] * 256
    by_column: Dict[tuple, int] = {}
    for b in range(256):
        column = tuple(byte_map[s].get(b) for s in states)
        if all(t is None for t in column):
            continue
        classes[b] = by_column.setdefault(column, len(by_column))
    return classes


class _ClassTrie:
    """Tokens grouped by the byte-class sequence of their bytes. Tokens with
    equal sequences behave identically in the DFA, so the lift walks each
    sequence prefix once per state instead of every token's bytes."""

    def __init__(
        self,
        byte_classes: Sequence[Optional[int]],
        token_bytes: Sequence[Optional[bytes]],
    ):
        groups: Dict[Tuple[int, ...], List[int]] = {}
        for tid, raw in enumerate(token_bytes):
            if not raw:
                continue
            seq = tuple(byte_classes[b] for b in raw)
            if None not in seq:
                groups.setdefault(seq, []).append(tid)
        self.children: List[Dict[int, int]] = [{}]
        self.tokens: List[Optional[np.ndarray]] = [None]
        for seq, tids in groups.items():
            node = 0
            for cls in seq:
                nxt = self.children[node].get(cls)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][cls] = nxt
                    self.children.append({})
                    self.tokens.append(None)
                node = nxt
            self.tokens[node] = np.asarray(tids, dtype=np.int64)


def token_edges_from_class_dfa(
    *,
    class_map: Dict[int, Dict[int, int]],
    initial: int,
    trie: _ClassTrie,
    max_states: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lift a DFA over byte classes (``class_map[state][cls] -> state``) to token
    edges: token t is allowed in state s iff walking its classes from s stays
    inside the DFA, and leads to the walk's end state. Only states reachable at
    token boundaries from ``initial`` are expanded."""
    src: List[np.ndarray] = []
    tok: List[np.ndarray] = []
    dst: List[np.ndarray] = []
    seen = {initial}
    queue = deque([initial])
    children = trie.children
    tokens = trie.tokens
    while queue:
        s = queue.popleft()
        stack = [(0, s)]
        while stack:
            node, cur = stack.pop()
            row = class_map.get(cur)
            if not row:
                continue
            kids = children[node]
            if len(kids) <= len(row):
                items = ((k, row.get(c)) for c, k in kids.items())
            else:
                items = ((kids.get(c), n) for c, n in row.items())
            for child, nxt in items:
                if child is None or nxt is None:
                    continue
                tids = tokens[child]
                if tids is not None:
                    src.append(np.full(tids.size, s, dtype=np.int64))
                    tok.append(tids)
                    dst.append(np.full(tids.size, nxt, dtype=np.int64))
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
                        if max_states is not None and len(seen) > max_states:
                            raise ValueError(
                                f"token automaton exceeds {max_states} states"
                            )
                if children[child]:
                    stack.append((child, nxt))
    if not src:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    return np.concatenate(src), np.concatenate(tok), np.concatenate(dst)


def _as_bytes(token: Union[None, bytes, str]) -> Optional[bytes]:
    return token.encode("utf-8") if isinstance(token, str) else token


def compile_regex_to_token_fsm(
    *,
    regex: str,
    token_bytes: Sequence[Union[None, bytes, str]],
    vocab_size: int,
    eos_token_ids: Iterable[int],
    max_char_states: Optional[int] = DEFAULT_MAX_CHAR_STATES,
) -> DeviceTokenFSM:
    """regex -> character DFA (interegular) -> UTF-8 byte DFA -> token DFA.

    Unnamed characters follow interegular's ``anything_else`` symbol, so negated
    classes (how a JSON string body is written) keep every character they
    admit, including the multi-byte ones byte-level tokens split."""
    import interegular

    char_fsm = interegular.parse_pattern(regex).to_fsm().reduce()
    if max_char_states is not None and len(char_fsm.states) > max_char_states:
        raise ValueError(
            f"regex compiles to {len(char_fsm.states)} character states "
            f"(limit {max_char_states})"
        )
    byte_map = byte_dfa_from_char_fsm(char_fsm)
    byte_classes = _byte_classes(byte_map)
    representative: Dict[int, int] = {}
    for b, cls in enumerate(byte_classes):
        if cls is not None:
            representative.setdefault(cls, b)
    class_map = {
        s: {cls: row[b] for cls, b in representative.items() if b in row}
        for s, row in byte_map.items()
    }
    trie = _ClassTrie(byte_classes, [_as_bytes(t) for t in token_bytes])
    src, tok, dst = token_edges_from_class_dfa(
        class_map=class_map,
        initial=int(char_fsm.initial),
        trie=trie,
        max_states=max_char_states,
    )
    return DeviceTokenFSM.from_edges(
        src=src,
        tok=tok,
        dst=dst,
        start_state=int(char_fsm.initial),
        final_states={int(s) for s in char_fsm.finals},
        vocab_size=vocab_size,
        eos_token_ids=eos_token_ids,
    )


def _build_regex_from_schema():
    """outlines-core's schema -> regex converter (outlines' re-export for
    older installs), or None when neither is installed."""
    try:
        from outlines_core.fsm.json_schema import build_regex_from_schema

        return build_regex_from_schema
    except ImportError:
        pass
    try:
        from outlines_core.json_schema import build_regex_from_schema

        return build_regex_from_schema
    except ImportError:
        pass
    try:
        from outlines.fsm.json_schema import build_regex_from_schema

        return build_regex_from_schema
    except ImportError:
        return None


def resolve_compile_device(name: Optional[str]) -> torch.device:
    """``auto``: this thread's current CUDA device when there is one, else CPU.
    Resolve on the scheduler thread: compiles run on pool threads, whose
    current CUDA device is not the scheduler's."""
    if name in (None, "", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")
    return torch.device(name)


class DeviceFSMGrammarBackend(BaseGrammarBackend):
    """Grammar backend producing DeviceFSMGrammar objects for regex, JSON
    schema, and the regular EBNF and structural-tag grammars (strict tool calls).
    Non-regular grammars, and JSON the converter cannot express, go to
    ``fallback_backend`` (host xgrammar by default) when one is given, else
    fail visibly."""

    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        eos_token_ids: Iterable[int],
        *,
        whitespace_pattern: Optional[str] = None,
        fallback_backend: Optional[BaseGrammarBackend] = None,
        max_char_states: Optional[int] = DEFAULT_MAX_CHAR_STATES,
        compile_device: Union[None, str, torch.device] = "cpu",
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.eos_token_ids = sorted({int(e) for e in eos_token_ids})
        if not self.eos_token_ids:
            raise ValueError("device_fsm needs at least one EOS token id")
        self.whitespace_pattern = whitespace_pattern
        self.fallback_backend = fallback_backend
        self.max_char_states = max_char_states
        self._token_bytes = extract_token_bytes(tokenizer, self.vocab_size)
        self.compile_device = (
            compile_device
            if isinstance(compile_device, torch.device)
            else resolve_compile_device(compile_device)
        )
        self._lift_lock = threading.Lock()
        self._token_table = None
        self._compile_stream = None

    # ReasonerGrammarBackend (installed with --reasoning-parser) reads these off
    # the backend, not a grammar object.
    @property
    def is_support_token_filter(self):
        return True

    @staticmethod
    def set_token_filter(
        vocab_mask: torch.Tensor,
        token_ids: List[int],
        batch_idx: int,
        is_allowed: bool = True,
        reset_vocab_mask: bool = True,
    ):
        from sglang.srt.constrained.torch_ops.token_filter_torch_ops import (
            set_token_filter_torch,
        )

        set_token_filter_torch(
            vocab_mask,
            token_ids,
            batch_idx,
            is_allowed=is_allowed,
            reset_vocab_mask=reset_vocab_mask,
        )

    @staticmethod
    def allocate_vocab_mask(vocab_size: int, batch_size: int, device) -> torch.Tensor:
        return _allocate_token_bitmask(vocab_size, batch_size)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return DeviceFSMGrammar.move_vocab_mask(vocab_mask, device)

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        apply_token_bitmask_(logits, vocab_mask)

    def reserve_framing_tokens(self, token_ids: Sequence[int]) -> None:
        if self.fallback_backend is not None:
            self.fallback_backend.reserve_framing_tokens(token_ids)

    def compile_framed_grammar(self, grammar, frame):
        # Framing embeds the grammar into an xgrammar structural tag; only the
        # fallback's own grammars can be embedded. A device grammar stays
        # unframed (the reasoner wrapper gates it on the reasoning end).
        if self.fallback_backend is not None and not isinstance(
            grammar, DeviceFSMGrammar
        ):
            return self.fallback_backend.compile_framed_grammar(grammar, frame)
        return None

    def _fallback(self, kind: str, key_string: str, reason: str):
        if self.fallback_backend is not None:
            logger.info(
                "device_fsm: %s compiles on the host fallback (%s)", kind, reason
            )
            dispatch = {
                "json": self.fallback_backend.dispatch_json,
                "regex": self.fallback_backend.dispatch_regex,
                "ebnf": self.fallback_backend.dispatch_ebnf,
                "structural_tag": self.fallback_backend.dispatch_structural_tag,
            }[kind]
            return dispatch(key_string)
        return InvalidGrammarObject(f"device_fsm cannot compile {kind}: {reason}")

    def _compile_regex(self, regex: str, kind: str, key_string: str):
        try:
            fsm = compile_regex_to_token_fsm(
                regex=regex,
                token_bytes=self._token_bytes,
                vocab_size=self.vocab_size,
                eos_token_ids=self.eos_token_ids,
                max_char_states=self.max_char_states,
            )
        except Exception as e:
            logger.warning("device_fsm: failed to compile %s %r: %s", kind, regex, e)
            return InvalidGrammarObject(f"device_fsm {kind} compile failed: {e}")
        return DeviceFSMGrammar(fsm, key_string, GrammarStats(dispatch_type=kind))

    def dispatch_regex(self, key_string: str) -> BaseGrammarObject:
        return self._compile_regex(key_string, "regex", key_string)

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        if key_string == "$$ANY$$":
            # Arbitrary JSON nests without bound: not a regular language.
            return self._fallback("json", key_string, "any-JSON is not regular")
        build_regex_from_schema = _build_regex_from_schema()
        if build_regex_from_schema is None:
            return self._fallback(
                "json",
                key_string,
                "json_schema needs outlines-core (schema -> regex); install it",
            )
        from sglang.srt.constrained.json_schema_validation import (
            validate_outlines_json_schema,
        )

        try:
            validate_outlines_json_schema(json.loads(key_string))
            regex = build_regex_from_schema(key_string, self.whitespace_pattern)
        except json.decoder.JSONDecodeError as e:
            return InvalidGrammarObject(f"invalid json_schema: {e}")
        except Exception as e:
            return self._fallback("json", key_string, f"schema -> regex failed: {e}")
        grammar = self._compile_regex(regex, "json", key_string)
        if isinstance(grammar, InvalidGrammarObject) and self.fallback_backend:
            return self._fallback("json", key_string, grammar.error_message)
        return grammar

    def dispatch_ebnf(self, key_string: str) -> BaseGrammarObject:
        try:
            import xgrammar
        except ImportError:
            return self._fallback("ebnf", key_string, "EBNF needs xgrammar to parse")
        try:
            text = str(xgrammar.Grammar.from_ebnf(key_string))
        except (RuntimeError, ValueError) as e:
            return self._fallback("ebnf", key_string, f"xgrammar cannot parse it: {e}")
        return self._compile_ebnf(text, "ebnf", key_string)

    def dispatch_structural_tag(self, key_string: str) -> BaseGrammarObject:
        try:
            import xgrammar

            from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
        except ImportError:
            return self._fallback(
                "structural_tag", key_string, "structural tags need xgrammar"
            )
        try:
            tag = XGrammarGrammarBackend.normalize_structural_tag(key_string)
            text = str(xgrammar.Grammar.from_structural_tag(tag))
        except Exception as e:
            # The fallback (xgrammar) reports malformed tags the way it always has.
            return self._fallback(
                "structural_tag", key_string, f"xgrammar cannot parse it: {e}"
            )
        return self._compile_ebnf(text, "structural_tag", key_string)

    def _compile_ebnf(self, text: str, kind: str, key_string: str):
        from sglang.srt.constrained.device_fsm_ebnf import (
            GrammarTooLarge,
            NotRegularGrammar,
            UnsupportedGrammar,
        )

        start = time.perf_counter()
        try:
            fsm = self._lift_ebnf(text)
        except (NotRegularGrammar, GrammarTooLarge, UnsupportedGrammar) as e:
            return self._fallback(kind, key_string, str(e))
        except Exception as e:
            # Anything else (an unsatisfiable grammar, a compiler bug) is the
            # host backend's to judge: never fail a request the fallback serves.
            logger.warning("device_fsm: failed to compile %s: %r", kind, e)
            return self._fallback(kind, key_string, f"device compile failed: {e!r}")
        elapsed = time.perf_counter() - start
        logger.info(
            "device_fsm: %s compiled on %s in %.3fs (%d states, %d edges)",
            kind,
            self.compile_device,
            elapsed,
            fsm.num_real_states,
            fsm.num_edges,
        )
        return DeviceFSMGrammar(
            fsm,
            key_string,
            GrammarStats(compilation_time=elapsed, dispatch_type=kind),
        )

    def _lift_ebnf(self, text: str) -> DeviceTokenFSM:
        from sglang.srt.constrained.device_fsm_ebnf import compile_ebnf_to_byte_dfa
        from sglang.srt.constrained.device_fsm_lift import TokenByteTable, lift_byte_dfa

        # Token states cost 8 bytes plus their edges (mask rows are shared), so
        # this path allows 4x the regex path's character-state bound.
        max_states = 4 * self.max_char_states if self.max_char_states else 1 << 16
        dfa = compile_ebnf_to_byte_dfa(text, max_states=max_states)
        # One lift at a time: each holds a [chunk, V] walk buffer.
        with self._lift_lock, self._on_compile_device():
            if self._token_table is None:
                self._token_table = TokenByteTable(
                    self._token_bytes,
                    vocab_size=self.vocab_size,
                    exclude_ids=self.eos_token_ids,
                    device=self.compile_device,
                )
            return lift_byte_dfa(
                dfa=dfa,
                table=self._token_table,
                eos_token_ids=self.eos_token_ids,
                max_states=max_states,
            )

    @contextlib.contextmanager
    def _on_compile_device(self):
        if self.compile_device.type != "cuda":
            yield
            return
        with torch.cuda.device(self.compile_device):
            if self._compile_stream is None:
                # Side stream: compiles overlap the forward instead of queuing on it.
                self._compile_stream = torch.cuda.Stream(device=self.compile_device)
            with torch.cuda.stream(self._compile_stream):
                yield

    def reset(self):
        super().reset()
        if self.fallback_backend is not None:
            self.fallback_backend.reset()


def bitmask_from_tokens(vocab_size: int, tokens: Iterable[int]) -> torch.Tensor:
    """[W] int32 bitmask with the given tokens allowed (tests, debugging)."""
    width = bitmask_width(vocab_size)
    words = [0] * width
    for t in tokens:
        words[t // 32] |= 1 << (t % 32)
    return torch.tensor([ctypes.c_int32(w).value for w in words], dtype=torch.int32)
