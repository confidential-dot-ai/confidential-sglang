"""Device-resident grammar state for DSpark verify (``--grammar-backend device_fsm``).

The host grammar path (spec_utils.build_grammar_vocab_mask) waits for the verify
chain on the host, walks each request's matcher over it to fill one bitmask row
per verify position, and copies the mask to the device; the scheduler's grammar
barrier must first advance every matcher over the previous step. For grammars
that are token DFAs (constrained/device_token_fsm.py) this module does the same
on the device:

  plan    host only, before the target verify: is every live grammar row a
          device grammar, and which rows need their device state (re)set
  mask    after the verify: seed the rows that need it from their host mirror
          (after the grammar barrier), walk the verify chain through the arena,
          mask the target logits in place
  commit  after the accept: advance each row's state over its committed tokens

Per-request state is one int32 per request pool slot in ``_pool`` (global arena
states; FREE for slots without a grammar). After a seed the device copy is
authoritative; the host mirror catches up when the scheduler processes the
step's result, and both walk the same DFA over the same committed tokens. A row
is reseeded whenever it might have missed a step on this path: it was absent
from the previous decode step, went through an extend, moved slot, or the arena
was reset. Rows the device path cannot express (host-fallback grammars, strict
thinking filters) send the whole step to the host path.

Every op is fixed-shape over the batch: the masks, transitions and pool are
persistent device tensors and the per-step host input is the slot vector, which
is what a later in-graph version needs (see the design notes in the port report).
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.constrained.device_fsm_arena import (
    FREE_STATE,
    ArenaPlacement,
    DeviceFSMArena,
)
from sglang.srt.constrained.device_token_fsm import DeviceFSMGrammar, DeviceTokenFSM
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)


class DeviceGrammarView(msgspec.Struct, frozen=True):
    """The device-expressible part of a request's grammar: its token DFA and the
    reasoning terminator gating it (empty when it applies from the first token)."""

    fsm: DeviceTokenFSM
    think_end_ids: Tuple[int, ...] = ()


def device_grammar_view(grammar) -> Optional[DeviceGrammarView]:
    if isinstance(grammar, DeviceFSMGrammar):
        return DeviceGrammarView(fsm=grammar.fsm)
    if isinstance(grammar, ReasonerGrammarObject):
        inner = grammar.grammar
        # Strict-thinking filters (excluded tokens, think budgets) stay on the host.
        if not isinstance(inner, DeviceFSMGrammar) or grammar.enable_token_filter:
            return None
        if grammar.reasoning_in_grammar:
            return DeviceGrammarView(fsm=inner.fsm)
        return DeviceGrammarView(
            fsm=inner.fsm, think_end_ids=tuple(grammar.think_end_ids)
        )
    return None


def host_global_state(grammar, placement: ArenaPlacement) -> int:
    """The arena state matching a grammar's host mirror."""
    if isinstance(grammar, DeviceFSMGrammar):
        return placement.grammar_state(grammar.state)
    assert isinstance(grammar, ReasonerGrammarObject)
    matched = grammar.thinking_match()
    if placement.think_len == 0 or matched is None:
        return placement.grammar_state(grammar.grammar.state)
    return placement.think_state(matched)


class DeviceGrammarRow(msgspec.Struct, frozen=True):
    row: int
    rid: str
    slot: int
    placement: ArenaPlacement
    grammar: object

    def track_key(self, epoch: int) -> Tuple[int, int, Tuple]:
        return (epoch, self.slot, self.placement.key)


class DeviceGrammarStep(msgspec.Struct):
    bs: int
    rows: List[DeviceGrammarRow]
    seed_rows: List[DeviceGrammarRow]
    # Set by mask(): [bs] pool slot per row (the scratch slot for rows without
    # a device grammar) and the rows' states before this step.
    slot_index: Optional[torch.Tensor] = None
    base_states: Optional[torch.Tensor] = None


class DsparkDeviceGrammar:
    def __init__(
        self,
        *,
        device,
        resolve_pool_size: Callable[[], int],
        max_states: int,
        max_edges: int,
        max_masks: Optional[int] = None,
    ) -> None:
        self._device = torch.device(device)
        # Resolved on first use: the request pool may not exist at worker init.
        self._resolve_pool_size = resolve_pool_size
        self._pool_size: Optional[int] = None
        self._max_states = int(max_states)
        self._max_edges = int(max_edges)
        self._max_masks = max_masks
        self._arena: Optional[DeviceFSMArena] = None
        self._pool: Optional[torch.Tensor] = None
        # rid -> (track key, decode step) of the rows the last device step committed.
        self._tracked: Dict[str, Tuple[Tuple, int]] = {}
        self._decode_ct = 0
        self.num_device_steps = 0
        self.num_seeded_rows = 0

    @property
    def _scratch_slot(self) -> int:
        return self._num_slots()

    def _num_slots(self) -> int:
        if self._pool_size is None:
            self._pool_size = int(self._resolve_pool_size())
        return self._pool_size

    @property
    def arena(self) -> Optional[DeviceFSMArena]:
        return self._arena

    def begin_decode_step(self) -> None:
        self._decode_ct += 1

    def note_extend(self, reqs: Sequence) -> None:
        for req in reqs:
            self._tracked.pop(req.rid, None)

    def plan(self, reqs: Sequence) -> Optional[DeviceGrammarStep]:
        """This step's device grammar rows, or None for the host path."""
        views = []
        for row, req in enumerate(reqs):
            grammar = req.grammar
            if grammar is None or grammar.finished or grammar.is_terminated():
                continue
            view = device_grammar_view(grammar)
            if view is None:
                return self.skip_step()
            slot = int(req.kv.req_pool_idx)
            if not 0 <= slot < self._num_slots():
                return self.skip_step()
            views.append((row, req, view, slot))
        if not views:
            return self.skip_step()
        placements = self._place([view for _, _, view, _ in views])
        if placements is None:
            return self.skip_step()
        rows = [
            DeviceGrammarRow(
                row=row,
                rid=req.rid,
                slot=slot,
                placement=placement,
                grammar=req.grammar,
            )
            for (row, req, _, slot), placement in zip(views, placements)
        ]
        epoch = self._arena.epoch
        seed_rows = [
            r
            for r in rows
            if self._tracked.get(r.rid) != (r.track_key(epoch), self._decode_ct - 1)
        ]
        return DeviceGrammarStep(bs=len(reqs), rows=rows, seed_rows=seed_rows)

    def mask(
        self,
        step: DeviceGrammarStep,
        *,
        logits: torch.Tensor,
        chain_tokens: torch.Tensor,
        barrier: Optional[Callable[[], None]],
    ) -> None:
        """Mask ``logits`` [bs * L, V] in place for the [bs, L] verify chain."""
        bs, chain_len = chain_tokens.shape
        if bs != step.bs or logits.shape[0] != bs * chain_len:
            raise ValueError(
                f"device grammar mask: logits {tuple(logits.shape)} do not match "
                f"the verify chain {tuple(chain_tokens.shape)} for bs {step.bs}"
            )
        if step.seed_rows:
            self._seed(step.seed_rows, barrier)
        slots = [self._scratch_slot] * bs
        for r in step.rows:
            slots[r.row] = r.slot
        step.slot_index = self._to_device(slots, torch.int64)
        step.base_states = self._pool.index_select(0, step.slot_index)
        states = self._arena.chain_states(step.base_states, chain_tokens)
        self._arena.mask_logits_(logits, states.reshape(-1))
        self.num_device_steps += 1

    def commit(
        self,
        step: DeviceGrammarStep,
        *,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Advance each row's pool state over its first ``commit_lens`` out_tokens."""
        final = self._arena.advance_committed(
            step.base_states, out_tokens, commit_lens.to(torch.int64)
        )
        active = step.slot_index != self._scratch_slot
        final = torch.where(active, final, torch.full_like(final, FREE_STATE))
        # Real slots are unique per batch; only the scratch slot repeats, always FREE.
        self._pool.index_copy_(0, step.slot_index, final)
        epoch = self._arena.epoch
        self._tracked = {
            r.rid: (r.track_key(epoch), self._decode_ct) for r in step.rows
        }

    def pool_state(self, slot: int) -> int:
        return int(self._pool[slot])

    def skip_step(self) -> None:
        """This step takes the host path: every row reseeds on its next device step."""
        self._tracked.clear()
        return None

    def _place(
        self, views: Sequence[DeviceGrammarView]
    ) -> Optional[List[ArenaPlacement]]:
        arena = self._ensure_allocated(views[0].fsm.vocab_size)
        if arena.vocab_size != views[0].fsm.vocab_size:
            return None
        for attempt in range(2):
            placements = [arena.place(v.fsm, v.think_end_ids) for v in views]
            if all(p is not None for p in placements):
                return placements
            if attempt == 0:
                logger.info("device grammar arena full; resetting (%r)", arena)
                arena.reset()
                self._tracked.clear()
        logger.warning(
            "device grammar: this batch's grammars exceed the arena (%d states, "
            "%d edges); the step takes the host path",
            self._max_states,
            self._max_edges,
        )
        return None

    def _ensure_allocated(self, vocab_size: int) -> DeviceFSMArena:
        if self._arena is None:
            self._arena = DeviceFSMArena(
                vocab_size=vocab_size,
                max_states=self._max_states,
                max_edges=self._max_edges,
                max_masks=self._max_masks,
                device=self._device,
            )
            # One extra scratch slot absorbs the writes of rows without a grammar.
            self._pool = torch.full(
                (self._num_slots() + 1,),
                FREE_STATE,
                dtype=torch.int32,
                device=self._device,
            )
        return self._arena

    def _seed(
        self, rows: Sequence[DeviceGrammarRow], barrier: Optional[Callable[[], None]]
    ) -> None:
        # The barrier advances the host mirrors over the previous step's tokens.
        if barrier is not None:
            barrier()
        states = [host_global_state(r.grammar, r.placement) for r in rows]
        self._pool.index_copy_(
            0,
            self._to_device([r.slot for r in rows], torch.int64),
            self._to_device(states, torch.int32),
        )
        self.num_seeded_rows += len(rows)

    def _to_device(self, values: List[int], dtype: torch.dtype) -> torch.Tensor:
        host = torch.tensor(values, dtype=dtype)
        if self._device.type == "cpu":
            return host
        if is_pin_memory_available():
            host = host.pin_memory()
        return host.to(self._device, non_blocking=True)
