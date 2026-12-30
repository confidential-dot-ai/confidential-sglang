"""confidential-sglang: skip the host grammar mask on DSpark verify steps where no
row of the batch can be inside a tool call (SGLANG_DSPARK_GRAMMAR_ACTIVE_GATING).

With tools and SGLANG_TOOL_STRICT_LEVEL >= 1, every DeepSeek-V4.1 request carries
the xgrammar tool-call structural tag. The tag is "triggered": outside a call
the text is free except for the reasoning tags it excludes, and a call opens with
"<｜DSML｜ calls>", whose every spelling holds the special token ｜DSML｜. Yet each
step the host built the whole mask (a DFS of accept / fill / rollback over every
verify position of every row), copied it to the device and took the eager accept.

Per step, after the barrier has advanced the matchers, a row needs that mask only
when it may be in or entering a call (｜DSML｜ in its output so far, sticky, or in
this step's verify chain), when a thinking row ends its reasoning in the chain,
when its reasoning has a budget or excluded tokens, or when its grammar is not
the tool tag (json_schema, required or named tool_choice, response_format). Every
other row in free text only needs <think> and </think> banned, and a thinking row
nothing. With no row needing the mask, the bans are applied on the device and the
step keeps its graphed accept; otherwise the DFS runs for the rows that need it
and the bans are written into the other rows of the host mask.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional, Sequence

import torch

from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject

logger = logging.getLogger(__name__)

DSML_TOKEN = "｜DSML｜"
# A batch row that skips the host DFS (generate_token_bitmask reads `.grammar`).
NO_GRAMMAR_ROW = SimpleNamespace(grammar=None)
LOG_INTERVAL_S = 60.0
THINK_TAGS = ("<think>", "</think>")


def is_tool_trigger_tag(structural_tag: Optional[str]) -> bool:
    """The DeepSeek-V4.1 tool-call tag of tool_choice=auto: triggered tags that
    need no call, open only on DSML triggers and exclude at most the reasoning
    tags in free text."""
    if not structural_tag:
        return False
    try:
        tag = json.loads(structural_tag)
    except ValueError:
        return False
    fmt = tag.get("format") if isinstance(tag, dict) else None
    if not isinstance(fmt, dict) or fmt.get("type") != "triggered_tags":
        return False
    triggers = fmt.get("triggers") or []
    return (
        not fmt.get("at_least_one", False)
        and bool(triggers)
        and all(isinstance(t, str) and DSML_TOKEN in t for t in triggers)
        and set(fmt.get("excludes") or ()) <= set(THINK_TAGS)
    )


@dataclass
class GatePlan:
    # Rows whose grammar builds the host mask this step.
    active: List[int]
    # Free-text rows (reasoning done) that only need the reasoning tags banned.
    banned: List[int]

    @property
    def needs_mask(self) -> bool:
        return bool(self.active)


class ToolGrammarGate:
    def __init__(self, *, dsml_id: int, think_ids: Sequence[int]):
        self.dsml_id = dsml_id
        self.think_ids = list(think_ids)
        self._ban_cpu = torch.tensor(self.think_ids, dtype=torch.long)
        self._ban_dev = {}
        self.num_free_steps = 0
        self.num_mask_steps = 0
        # Since the last log: steps, grammar rows and active (host-DFS) rows.
        self._window = [0, 0, 0]
        self._window_t = time.monotonic()
        self._free_in_window = 0

    @classmethod
    def from_tokenizer(cls, tokenizer) -> Optional["ToolGrammarGate"]:
        if tokenizer is None:
            return None
        ids = [tokenizer.convert_tokens_to_ids(t) for t in (DSML_TOKEN, *THINK_TAGS)]
        unk = getattr(tokenizer, "unk_token_id", None)
        if any(i is None or i == unk for i in ids):
            logger.warning("grammar gating: the tokenizer lacks %s; off", DSML_TOKEN)
            return None
        return cls(dsml_id=ids[0], think_ids=ids[1:])

    def _row_gateable(self, req) -> Optional[ReasonerGrammarObject]:
        grammar = req.grammar
        if not isinstance(grammar, ReasonerGrammarObject) or grammar.grammar is None:
            return None
        gateable = getattr(req, "_tool_gate_tag", None)
        if gateable is None:
            gateable = is_tool_trigger_tag(
                getattr(req.sampling_params, "structural_tag", None)
            )
            req._tool_gate_tag = gateable
        if (
            not gateable
            or grammar.reasoning_in_grammar
            or grammar.think_excluded_token_ids
            or grammar.max_think_tokens >= 0
            or grammar.enable_token_filter
        ):
            return None
        return grammar

    def _seen_dsml(self, req, chain: Sequence[int]) -> bool:
        """Sticky: ｜DSML｜ in the output so far or in this step's chain."""
        if getattr(req, "_tool_gate_seen", False):
            return True
        output = req.output_ids
        start = getattr(req, "_tool_gate_scanned", 0)
        seen = self.dsml_id in chain or self.dsml_id in output[start:]
        req._tool_gate_scanned = len(output)
        if seen:
            req._tool_gate_seen = True
        return seen

    def plan(self, reqs, chain_tokens: torch.Tensor) -> GatePlan:
        """`chain_tokens`: the host (bs, chain_len) verify ids. Call it after the
        grammar barrier, which brings each matcher up to its committed tokens."""
        active, banned = [], []
        think_end = self.think_ids[1]
        for row, req in enumerate(reqs):
            if req.grammar is None:
                continue
            grammar = self._row_gateable(req)
            chain = chain_tokens[row].tolist()
            if grammar is None or self._seen_dsml(req, chain):
                active.append(row)
            elif grammar._is_generation():
                banned.append(row)
            elif grammar._is_thinking() and think_end not in chain:
                pass
            else:
                active.append(row)
        if active:
            self.num_mask_steps += 1
        else:
            self.num_free_steps += 1
            self._free_in_window += 1
            if self.num_free_steps == 1:
                logger.info("DSpark grammar gating: a step without a host mask (first).")
        self._note(grammar_rows=sum(req.grammar is not None for req in reqs), active=len(active))
        return GatePlan(active=active, banned=banned)

    def _note(self, *, grammar_rows: int, active: int) -> None:
        """Log, about once a minute, the share of steps without a host mask and the
        mean grammar and active rows per step."""
        window = self._window
        window[0] += 1
        window[1] += grammar_rows
        window[2] += active
        now = time.monotonic()
        if now - self._window_t < LOG_INTERVAL_S:
            return
        steps, rows, active_rows = window
        logger.info(
            "DSpark grammar gating: %d steps, %.1f%% without a host mask, "
            "%.2f grammar rows and %.2f host-DFS rows per step (total %d free / %d masked)",
            steps,
            100.0 * self._free_in_window / steps,
            rows / steps,
            active_rows / steps,
            self.num_free_steps,
            self.num_mask_steps,
        )
        self._window = [0, 0, 0]
        self._free_in_window = 0
        self._window_t = now

    @staticmethod
    def mask_rows(reqs, plan: GatePlan):
        """`reqs` with every row outside `plan.active` replaced by a grammar-less
        row, so generate_token_bitmask runs the DFS for the active rows only."""
        active = set(plan.active)
        return [req if row in active else NO_GRAMMAR_ROW for row, req in enumerate(reqs)]

    def ban_on_device(self, logits: torch.Tensor, rows: List[int], chain_len: int):
        """Set the reasoning tags' logits to -inf at every chain position of `rows`."""
        if not rows:
            return
        device = logits.device
        ban = self._ban_dev.get(device)
        if ban is None:
            ban = self._ban_dev[device] = self._ban_cpu.to(device)
        positions = (
            torch.tensor(rows, dtype=torch.long).unsqueeze(1) * chain_len
            + torch.arange(chain_len, dtype=torch.long)
        ).flatten()
        positions = positions.pin_memory().to(device, non_blocking=True)
        logits[positions.unsqueeze(1), ban.unsqueeze(0)] = float("-inf")

    def ban_in_host_mask(self, vocab_mask: torch.Tensor, rows: List[int], chain_len: int):
        """Clear the reasoning tags' bits in the int32 bitmask rows of `rows`."""
        for row in rows:
            for pos in range(row * chain_len, (row + 1) * chain_len):
                for token in self.think_ids:
                    vocab_mask[pos, token // 32] &= ~(1 << (token % 32))
