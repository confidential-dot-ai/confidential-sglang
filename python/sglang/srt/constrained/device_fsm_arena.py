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
"""One set of fixed-capacity device tables holding every live device-FSM grammar.

A batch mixes requests with different grammars (and requests with none). With
each grammar in its own tensors, masking a batch is a Python loop of small
kernels per row. The arena instead places every grammar at an offset in one
global state space, so per-row states are plain ints into shared tables and one
fixed-shape op masks or advances the whole batch:

  - ``mask_rows``    [M_cap, W] int32, xgrammar bitmask layout; row 0 allows all
  - ``mask_index``   [S_cap] int32, each state's row in ``mask_rows``
  - ``default_next`` [S_cap] int32, the next state for an allowed token
                     without an edge (a disallowed one goes to DEAD)
  - ``trans_keys``   [E_cap] int64, ``global_state * V + token``, sorted;
                     the unused tail holds INT64_MAX
  - ``trans_vals``   [E_cap] int32

Global state 0 is FREE (rows without a grammar: allow-all, loops on every
token) and 1 is DEAD (allow-all, absorbing). A placement may prepend reasoning
states for a grammar gated on a reasoning terminator (ReasonerGrammarObject):
they allow every token, follow the terminator's KMP matcher on its own tokens,
fall back to the first of them on any other token, and enter the grammar's
start state once the terminator completes -- the wrapper's host semantics
without strict-thinking filters.

Placements are bump-allocated (states, mask rows, edges) in increasing order,
so the key array stays sorted without moving existing entries. When the arena
is full the caller ``reset``s it (bumping ``epoch``) and re-initializes every
request's state from its host mirror. Tensor addresses never change after
allocation.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence, Tuple

import msgspec
import numpy as np
import torch

from sglang.srt.constrained.device_token_fsm import (
    DeviceTokenFSM,
    apply_token_bitmask_,
    bitmask_width,
)
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher

logger = logging.getLogger(__name__)

FREE_STATE = 0
DEAD_STATE = 1
_NUM_RESERVED_STATES = 2
_ALLOW_ALL_MASK = 0
_NUM_RESERVED_MASKS = 1
_KEY_PAD = torch.iinfo(torch.int64).max


class ArenaPlacement(msgspec.Struct, frozen=True):
    """Where one (grammar, reasoning terminator) pair lives in the arena."""

    key: Tuple[str, Tuple[int, ...]]
    base: int
    think_len: int
    num_states: int
    num_edges: int
    num_masks: int = 0

    @property
    def grammar_base(self) -> int:
        return self.base + self.think_len

    def grammar_state(self, local_state: int) -> int:
        return self.grammar_base + int(local_state)

    def think_state(self, matched: int) -> int:
        return self.base + int(matched)


def placement_key(
    fsm: DeviceTokenFSM, think_end_ids: Sequence[int]
) -> Tuple[str, Tuple[int, ...]]:
    return (fsm.digest, tuple(int(t) for t in think_end_ids))


def _think_edges(
    *, base: int, grammar_start: int, think_end_ids: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(global src, token, global dst) for the reasoning states, sorted."""
    matcher = TokenSequenceMatcher(think_end_ids)
    m = len(matcher)
    tokens = sorted(set(int(t) for t in think_end_ids))
    src, tok, dst = [], [], []
    for k in range(m):
        for t in tokens:
            nxt = matcher.advance(k, t)
            src.append(base + k)
            tok.append(t)
            dst.append(grammar_start if nxt == m else base + nxt)
    return (
        np.asarray(src, dtype=np.int64),
        np.asarray(tok, dtype=np.int64),
        np.asarray(dst, dtype=np.int64),
    )


class DeviceFSMArena:
    def __init__(
        self,
        *,
        vocab_size: int,
        max_states: int,
        max_edges: int,
        device,
        max_masks: Optional[int] = None,
    ) -> None:
        if max_states <= _NUM_RESERVED_STATES:
            raise ValueError(f"arena needs more than {_NUM_RESERVED_STATES} states")
        self.vocab_size = int(vocab_size)
        self.max_states = int(max_states)
        self.max_edges = int(max_edges)
        self.max_masks = int(max_masks) if max_masks is not None else self.max_states
        if self.max_masks <= _NUM_RESERVED_MASKS:
            raise ValueError(f"arena needs more than {_NUM_RESERVED_MASKS} mask rows")
        self.device = torch.device(device)
        width = bitmask_width(self.vocab_size)
        self.mask_rows = torch.full(
            (self.max_masks, width), -1, dtype=torch.int32, device=self.device
        )
        self.mask_index = torch.full(
            (self.max_states,), _ALLOW_ALL_MASK, dtype=torch.int32, device=self.device
        )
        self.default_next = torch.full(
            (self.max_states,), DEAD_STATE, dtype=torch.int32, device=self.device
        )
        self.default_next[FREE_STATE] = FREE_STATE
        self.trans_keys = torch.full(
            (self.max_edges,), _KEY_PAD, dtype=torch.int64, device=self.device
        )
        self.trans_vals = torch.full(
            (self.max_edges,), DEAD_STATE, dtype=torch.int32, device=self.device
        )
        self.epoch = 0
        self._num_states = _NUM_RESERVED_STATES
        self._num_edges = 0
        self._num_masks = _NUM_RESERVED_MASKS
        self._placements: Dict[Tuple[str, Tuple[int, ...]], ArenaPlacement] = {}

    @property
    def num_states(self) -> int:
        return self._num_states

    @property
    def num_edges(self) -> int:
        return self._num_edges

    def lookup(
        self, fsm: DeviceTokenFSM, think_end_ids: Sequence[int] = ()
    ) -> Optional[ArenaPlacement]:
        return self._placements.get(placement_key(fsm, think_end_ids))

    def place(
        self, fsm: DeviceTokenFSM, think_end_ids: Sequence[int] = ()
    ) -> Optional[ArenaPlacement]:
        """The grammar's placement, writing its tables on first use; None when
        it does not fit in the remaining capacity."""
        key = placement_key(fsm, think_end_ids)
        placement = self._placements.get(key)
        if placement is not None:
            return placement
        if fsm.vocab_size != self.vocab_size:
            raise ValueError(
                f"grammar vocab {fsm.vocab_size} != arena vocab {self.vocab_size}"
            )
        think_len = len(think_end_ids)
        base = self._num_states
        grammar_base = base + think_len
        # The FSM's DEAD row is not placed: missing edges go to the arena's DEAD.
        num_states = think_len + fsm.num_real_states
        t_src, t_tok, t_dst = (
            _think_edges(
                base=base,
                grammar_start=grammar_base + fsm.start_state,
                think_end_ids=think_end_ids,
            )
            if think_len
            else (np.zeros(0, dtype=np.int64),) * 3
        )
        num_edges = t_src.size + fsm.num_edges
        num_masks = int(fsm.mask_rows.shape[0])
        if (
            base + num_states > self.max_states
            or self._num_edges + num_edges > self.max_edges
            or self._num_masks + num_masks > self.max_masks
        ):
            return None

        keys = np.concatenate(
            [
                t_src * self.vocab_size + t_tok,
                fsm.host_trans_keys + grammar_base * self.vocab_size,
            ]
        )
        vals = np.concatenate(
            [t_dst, fsm.host_trans_vals.astype(np.int64) + grammar_base]
        )
        e0 = self._num_edges
        self.trans_keys[e0 : e0 + num_edges].copy_(torch.from_numpy(keys))
        self.trans_vals[e0 : e0 + num_edges].copy_(
            torch.from_numpy(vals.astype(np.int32))
        )
        m0 = self._num_masks
        self.mask_rows[m0 : m0 + num_masks].copy_(fsm.mask_rows)
        if think_len:
            self.mask_index[base:grammar_base].fill_(_ALLOW_ALL_MASK)
            self.default_next[base:grammar_base].fill_(base)
        self.mask_index[grammar_base : base + num_states].copy_(
            fsm.mask_index[: fsm.num_real_states] + m0
        )
        local_default = fsm.default_next[: fsm.num_real_states].to(torch.int64)
        self.default_next[grammar_base : base + num_states].copy_(
            torch.where(
                local_default == fsm.dead_state,
                torch.full_like(local_default, DEAD_STATE),
                local_default + grammar_base,
            ).to(torch.int32)
        )

        placement = ArenaPlacement(
            key=key,
            base=base,
            think_len=think_len,
            num_states=num_states,
            num_edges=num_edges,
            num_masks=num_masks,
        )
        self._placements[key] = placement
        self._num_states += num_states
        self._num_edges += num_edges
        self._num_masks += num_masks
        return placement

    def reset(self) -> None:
        """Drop every placement. States written before the reset are invalid."""
        self.trans_keys[: self._num_edges].fill_(_KEY_PAD)
        self.trans_vals[: self._num_edges].fill_(DEAD_STATE)
        self.mask_rows[_NUM_RESERVED_MASKS : self._num_masks].fill_(-1)
        self.mask_index[_NUM_RESERVED_STATES : self._num_states].fill_(_ALLOW_ALL_MASK)
        self.default_next[_NUM_RESERVED_STATES : self._num_states].fill_(DEAD_STATE)
        self._placements.clear()
        self._num_states = _NUM_RESERVED_STATES
        self._num_edges = 0
        self._num_masks = _NUM_RESERVED_MASKS
        self.epoch += 1

    # ---- fixed-shape ops over global states --------------------------------------

    def advance(self, states: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Next global state per (state, token). Tokens outside the vocab go to
        DEAD (their key would alias the next state's range)."""
        tokens = tokens.to(torch.int64)
        st = states.to(torch.int64)
        tok = tokens.clamp(0, self.vocab_size - 1)
        keys = st * self.vocab_size + tok
        idx = torch.searchsorted(self.trans_keys, keys).clamp_(max=self.max_edges - 1)
        hit = self.trans_keys[idx] == keys
        rows = self.mask_index[st].to(torch.int64)
        allowed = (self.mask_rows[rows, tok >> 5] >> (tok & 31).to(torch.int32)) & 1
        default = self.default_next[st]
        fallback = torch.where(
            allowed == 1, default, torch.full_like(default, DEAD_STATE)
        )
        nxt = torch.where(hit, self.trans_vals[idx], fallback)
        in_vocab = (tokens >= 0) & (tokens < self.vocab_size)
        return torch.where(in_vocab, nxt, torch.full_like(nxt, DEAD_STATE))

    def mask_logits_(self, logits: torch.Tensor, states: torch.Tensor) -> None:
        """In place on ``logits`` [R, V']: -inf where row r's state disallows."""
        idx = self.mask_index.index_select(0, states.reshape(-1).to(torch.int64))
        rows = self.mask_rows.index_select(0, idx.to(torch.int64))
        apply_token_bitmask_(logits, rows)

    def chain_states(
        self, base_states: torch.Tensor, chain_tokens: torch.Tensor
    ) -> torch.Tensor:
        """[bs, L] states for a verify chain: column 0 is ``base_states`` (which
        already includes ``chain_tokens[:, 0]``), column j the state after
        ``chain_tokens[:, 1..j]``."""
        cols = [base_states]
        for j in range(1, chain_tokens.shape[1]):
            cols.append(self.advance(cols[-1], chain_tokens[:, j]))
        return torch.stack(cols, dim=1)

    def advance_committed(
        self,
        base_states: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> torch.Tensor:
        """The state after each row's first ``commit_lens`` out_tokens."""
        state = base_states
        for j in range(out_tokens.shape[1]):
            nxt = self.advance(state, out_tokens[:, j])
            state = torch.where(commit_lens > j, nxt, state)
        return state

    def __repr__(self) -> str:
        return (
            f"DeviceFSMArena(epoch={self.epoch}, states={self._num_states}/"
            f"{self.max_states}, edges={self._num_edges}/{self.max_edges}, "
            f"masks={self._num_masks}/{self.max_masks}, "
            f"placements={sorted(self._placements)})"
        )
