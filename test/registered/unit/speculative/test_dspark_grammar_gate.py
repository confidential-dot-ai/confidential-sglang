"""DSpark grammar gating (grammar_gate.py) against the full host mask, on a tool
replay with the DeepSeek-V4.1 tokenizer and the real xgrammar tool-call tag.

Every verify step of every replay builds both masks from the same matcher state:
the full one (generate_token_bitmask, the prod path) and the gated one (all bits
set except the reasoning tags for a row the gate leaves out, the full DFS for a row
it keeps). The gated mask must allow exactly what the full mask allows, and every
replayed token must stay allowed.
"""

import json
import unittest
import unittest.mock
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
CHAIN = 6  # DSpark verify chain: the committed token plus 5 drafts.

_P = "<｜DSML｜ parameter"
_INV = "<｜DSML｜ invoke"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
]


def _call(name, params):
    body = "".join(
        f'{_P} name="{k}" string="{"true" if isinstance(v, str) else "false"}">'
        f"{v}</｜DSML｜ parameter>\n"
        for k, v in params.items()
    )
    return f'{_INV} name="{name}">\n{body}</｜DSML｜ invoke>\n'


def _calls(*calls):
    return "<｜DSML｜ calls>\n" + "".join(calls) + "</｜DSML｜ calls>"


# (reasoning?, assistant output) as the model writes it.
REPLAYS = [
    (True, "The user wants the file. Let me read it.</think>I'll read it.\n\n"
     + _calls(_call("read_file", {"path": "/etc/hosts", "limit": 20}))),
    (True, "Two calls are needed.</think>"
     + _calls(_call("run_shell", {"cmd": "ls -la | grep 'a<b>'"}),
              _call("read_file", {"path": "東京/é.txt"}))),
    (True, "No tool is needed here.</think>The answer is 42 < 43 and x > y.\n"
     "```python\nprint('<tag>')\n```\nDone."),
    (False, "Sure, here is a plain answer with markup <b>bold</b> and 中文.\n"),
    (False, "Checking.\n\n" + _calls(_call("run_shell", {"cmd": "echo </｜DSML｜ x"}))),
    (True, "Thinking a lot. " * 20 + "</think>Short answer, then a call.\n\n"
     + _calls(_call("read_file", {"path": "a"}))),
]


def _tokenizer_file():
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


class TestGrammarGateParity(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import xgrammar
        from transformers import PreTrainedTokenizerFast

        from sglang.srt.constrained.reasoner_grammar_backend import (
            ReasonerGrammarBackend,
        )
        from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        tok = PreTrainedTokenizerFast(tokenizer_file=_tokenizer_file())
        cls.tok = tok
        cls.vocab_size = len(tok)
        cls.eos = tok.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
        info = xgrammar.TokenizerInfo.from_huggingface(
            tok, vocab_size=cls.vocab_size, stop_token_ids=[cls.eos]
        )
        holder = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: tok.encode(
                text, add_special_tokens=False
            ),
            init_xgrammar=lambda: (info, None),
        )
        inner = XGrammarGrammarBackend(holder, cls.vocab_size)
        cls.backend = ReasonerGrammarBackend(
            inner, ReasoningParser("deepseek-v41"), tok
        )
        cls.tag = xgrammar.get_model_structural_tag(
            model="deepseek_v4_1",
            tools=TOOLS,
            tool_choice="auto",
            reasoning=False,
            parallel_tool_calls=True,
        ).model_dump_json()

    def _grammar(self, reasoning):
        grammar = self.backend._init_value_dispatch(
            ("structural_tag", self.tag), reasoning=reasoning
        )
        grammar.maybe_init_reasoning(reasoning)
        return grammar

    def _encode(self, text):
        return self.tok.encode(text, add_special_tokens=False) + [self.eos]

    def test_gated_mask_matches_the_full_mask_on_every_step(self):
        from sglang.srt.speculative.dspark_components.grammar_gate import (
            NO_GRAMMAR_ROW,
            ToolGrammarGate,
            is_tool_trigger_tag,
        )
        from sglang.srt.speculative.spec_utils import GrammarTree, generate_token_bitmask

        self.assertTrue(is_tool_trigger_tag(self.tag))
        gate = ToolGrammarGate.from_tokenizer(self.tok)
        free_steps = mask_steps = 0
        for reasoning, text in REPLAYS:
            tokens = self._encode(text)
            full_g, gated_g = self._grammar(reasoning), self._grammar(reasoning)
            req = SimpleNamespace(
                grammar=gated_g,
                sampling_params=SimpleNamespace(structural_tag=self.tag),
                output_ids=[],
            )
            # The first chain starts on the prompt's last token, already committed.
            committed = 0
            while committed < len(tokens) - 1:
                chain = tokens[committed : committed + CHAIN]
                chain += [chain[-1]] * (CHAIN - len(chain))
                chain_t = torch.tensor([chain])
                tree = GrammarTree.from_linear_chain(chain_t)
                full, _ = generate_token_bitmask(
                    [SimpleNamespace(grammar=full_g)], *tree.resolve(), self.vocab_size
                )
                plan = gate.plan([req], chain_t)
                if plan.needs_mask:
                    mask_steps += 1
                    gated, _ = generate_token_bitmask(
                        [req], *tree.resolve(), self.vocab_size
                    )
                else:
                    free_steps += 1
                    gated, _ = generate_token_bitmask(
                        [NO_GRAMMAR_ROW], *tree.resolve(), self.vocab_size
                    )
                    if gated is None:
                        gated = full_g.allocate_vocab_mask(
                            self.vocab_size, CHAIN, "cpu"
                        )
                        gated.fill_(-1)
                gate.ban_in_host_mask(gated, plan.banned, CHAIN)
                # Row r masks the token after chain[r]; past the EOS the request is
                # done (the full DFS leaves those rows unfilled).
                live = chain.index(self.eos) if self.eos in chain else CHAIN
                with self.subTest(text=text[:30], at=committed):
                    self.assertTrue(torch.equal(full[:live], gated[:live]))
                # Commit the chain (all drafts plus the next token), as the barrier would.
                advance = min(CHAIN, len(tokens) - 1 - committed)
                for token in tokens[committed + 1 : committed + 1 + advance]:
                    for g in (full_g, gated_g):
                        g.accept_token(token)
                req.output_ids += tokens[committed + 1 : committed + 1 + advance]
                committed += advance
        # The replay must exercise both kinds of step.
        print(f"grammar gate replay: {free_steps} free steps, {mask_steps} mask steps")
        self.assertGreater(free_steps, 0)
        self.assertGreater(mask_steps, 0)


class TestGatePlan(CustomTestCase):
    def _gate(self):
        from sglang.srt.speculative.dspark_components.grammar_gate import ToolGrammarGate

        return ToolGrammarGate(dsml_id=9, think_ids=[7, 8])

    def _req(self, *, thinking, tag=True, output=(), **grammar_fields):
        from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject

        grammar = ReasonerGrammarObject(grammar=object(), think_end_ids=[8])
        grammar.maybe_init_reasoning(thinking)
        for key, value in grammar_fields.items():
            setattr(grammar, key, value)
        structural = TestGrammarGateParity_tag() if tag else '{"type": "json_schema"}'
        return SimpleNamespace(
            grammar=grammar,
            sampling_params=SimpleNamespace(structural_tag=structural),
            output_ids=list(output),
        )

    def test_rows_that_need_the_host_mask(self):
        gate = self._gate()
        reqs = [
            self._req(thinking=False),  # free text: bans only
            self._req(thinking=True),  # thinking, no </think> in chain: nothing
            self._req(thinking=True),  # thinking, </think> in chain: mask
            self._req(thinking=False, output=[1, 9, 2]),  # in a call (sticky)
            self._req(thinking=False),  # DSML in this chain
            self._req(thinking=False, tag=False),  # another grammar: always
            self._req(thinking=False, max_think_tokens=100),  # budget: always
            SimpleNamespace(grammar=None),  # no grammar
        ]
        chains = torch.tensor(
            [[1] * 6, [1] * 6, [1, 1, 8, 1, 1, 1], [1] * 6, [1, 1, 1, 9, 1, 1], [1] * 6,
             [1] * 6, [1] * 6]
        )
        plan = gate.plan(reqs, chains)
        self.assertEqual(plan.active, [2, 3, 4, 5, 6])
        self.assertEqual(plan.banned, [0])
        # Once seen, DSML keeps the row on the mask path.
        plan = gate.plan(reqs[4:5], torch.tensor([[1] * 6]))
        self.assertEqual(plan.active, [0])
        self.assertEqual((gate.num_mask_steps, gate.num_free_steps), (2, 0))
        plan = gate.plan(reqs[:2], chains[:2])
        self.assertFalse(plan.needs_mask)
        self.assertEqual(gate.num_free_steps, 1)

    def test_host_dfs_runs_for_the_active_rows_only(self):
        from sglang.srt.speculative import spec_utils

        gate = self._gate()
        reqs = [self._req(thinking=False) for _ in range(8)]
        reqs[5].output_ids = [9]  # the one row in a tool call
        chains = torch.tensor([[1] * 6] * 8)
        plan = gate.plan(reqs, chains)
        rows = gate.mask_rows(reqs, plan)
        self.assertEqual(plan.active, [5])
        self.assertEqual([r.grammar is not None for r in rows].count(True), 1)
        visited = []
        reqs[5].grammar.grammar = SimpleNamespace(
            allocate_vocab_mask=lambda vocab_size, batch_size, device: torch.full(
                (batch_size, (vocab_size + 31) // 32), -1, dtype=torch.int32
            )
        )
        with unittest.mock.patch.object(
            spec_utils, "traverse_tree", lambda *a, **k: visited.append(a[3])
        ):
            spec_utils.generate_token_bitmask(
                rows,
                *spec_utils.GrammarTree.from_linear_chain(chains).resolve(),
                vocab_size=64,
            )
        self.assertEqual(visited, [reqs[5].grammar])

    def test_logs_the_mask_free_share_and_rows_per_step(self):
        from sglang.srt.speculative.dspark_components import grammar_gate

        gate = self._gate()
        reqs = [self._req(thinking=False), self._req(thinking=False, tag=False)]
        chains = torch.tensor([[1] * 6, [1] * 6])
        with (
            unittest.mock.patch.object(grammar_gate, "LOG_INTERVAL_S", 0.0),
            self.assertLogs(grammar_gate.logger, "INFO") as logs,
        ):
            gate.plan(reqs, chains)  # one row needs the DFS
            gate.plan(reqs[:1], chains[:1])  # mask-free
        line = logs.output[-1]
        self.assertIn("1 steps, 100.0% without a host mask", line)
        self.assertIn("1.00 grammar rows and 0.00 host-DFS rows", line)
        self.assertIn("1 steps, 0.0% without", logs.output[0])

    def test_device_ban_hits_every_chain_position_of_the_banned_rows(self):
        gate = self._gate()
        logits = torch.zeros(3 * 4, 12)
        with unittest.mock.patch.object(torch.Tensor, "pin_memory", lambda t: t):
            gate.ban_on_device(logits, [1], chain_len=4)
        banned = torch.isinf(logits).nonzero().tolist()
        self.assertEqual(banned, [[p, t] for p in range(4, 8) for t in (7, 8)])


def test_grammar_steps_route_to_the_graphed_accept_only_as_flagged():
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
        DSparkWorkerV2,
    )

    worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
    worker._sampling_accept_graph = object()
    worker._verify_planner = SimpleNamespace(mode_value="static")
    info = SimpleNamespace(
        is_any_greedy=False, is_all_greedy=False, need_top_k_sampling=False,
        need_top_p_sampling=False, need_min_p_sampling=False,
        has_custom_logit_processor=False, acc_additive_penalties=None,
        acc_scaling_penalties=None, penalizer_orchestrator=None, grammar_mask=None,
        logit_bias=None,
    )

    def eligible(free=False, masked=False):
        return worker._sampling_graph_eligible(
            batch=SimpleNamespace(has_grammar=True),
            proposal_folded=True,
            sampling_info=info,
            simulate_bonus_sampling_info=None,
            grammar_free_step=free,
            grammar_masked_step=masked,
        )

    worker._grammar_graph_accept = False
    assert not eligible()
    assert eligible(free=True)
    assert not eligible(masked=True)
    worker._grammar_graph_accept = True
    assert eligible(masked=True)


def TestGrammarGateParity_tag():
    return json.dumps(
        {
            "type": "structural_tag",
            "format": {
                "type": "triggered_tags",
                "triggers": ["<｜DSML｜ calls>"],
                "tags": [],
                "at_least_one": False,
                "stop_after_first": False,
                "excludes": ["<think>", "</think>"],
            },
        }
    )


if __name__ == "__main__":
    unittest.main()
