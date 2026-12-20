"""Unit tests for the device_fsm grammar backend (constrained/device_token_fsm.py):
table compilation, the regex -> byte DFA -> token DFA lift, the host mirror's
BaseGrammarObject contract, and the backend's dispatch and fallback. CPU only."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import json
import os
import random
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.constrained.base_grammar_backend import (
    GrammarRow,
    InvalidGrammarObject,
    create_grammar_backend,
)
from sglang.srt.constrained.device_token_fsm import (
    DeviceFSMGrammar,
    DeviceFSMGrammarBackend,
    DeviceTokenFSM,
    _gpt2_byte_decoder,
    bitmask_from_tokens,
    compile_regex_to_token_fsm,
    extract_token_bytes,
)
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase

# Toy vocab: 0 unused, 1='a', 2='b', 3='ab', 4='c', 5=EOS (no surface string).
# Grammar a(ab)*b: from the start only 'a' or the fused 'ab' is legal.
TOKENS = [None, "a", "b", "ab", "c", None]
VOCAB = 6
EOS = 5

try:
    from outlines_core.fsm.json_schema import build_regex_from_schema
except ImportError:
    build_regex_from_schema = None


def _toy_fsm() -> DeviceTokenFSM:
    return compile_regex_to_token_fsm(
        regex="a(ab)*b", token_bytes=TOKENS, vocab_size=VOCAB, eos_token_ids={EOS}
    )


def _allowed(fsm: DeviceTokenFSM, state: int) -> list:
    logits = torch.zeros(1, fsm.vocab_size)
    fsm.mask_logits_(logits, torch.tensor([state], dtype=torch.int32))
    return [i for i in range(fsm.vocab_size) if logits[0, i] == 0]


def _naive_token_edges(regex: str, token_bytes, vocab_size: int):
    """Reference lift: walk every token's decoded characters from every
    token-boundary state of the character DFA (ASCII-only vocabularies)."""
    import interegular

    fsm = interegular.parse_pattern(regex).to_fsm().reduce()
    edges = {}
    seen, queue = {fsm.initial}, [fsm.initial]
    while queue:
        s = queue.pop()
        for tid, raw in enumerate(token_bytes):
            if not raw:
                continue
            cur = s
            for ch in raw.decode():
                cls = fsm.alphabet[ch]
                cur = fsm.map.get(cur, {}).get(cls) if cls is not None else None
                if cur is None:
                    break
            if cur is not None:
                edges[(s, tid)] = cur
                if cur not in seen:
                    seen.add(cur)
                    queue.append(cur)
    return edges, fsm.initial, set(fsm.finals)


def _language_sample(fsm: DeviceTokenFSM, steps: int, rng: random.Random):
    """A random walk of allowed tokens, ending in EOS when it reaches a final."""
    state, out = fsm.start_state, []
    for _ in range(steps):
        allowed = fsm.allowed_tokens_host(state).tolist()
        if not allowed:
            break
        t = rng.choice(allowed)
        out.append(t)
        state = fsm.advance_host(state, t)
        if state == fsm.accept_sink:
            break
    return out


def _toy_bpe_tokenizer():
    """A byte-level BPE tokenizer trained in memory (GPT-2 style byte pieces)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700,
        special_tokens=["<eos>", "<think>", "</think>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    corpus = [
        '[{"name": "get_weather", "parameters": {"city": "Paris", "unit": "c"}}]',
        '{"name": "search", "parameters": {"query": "東京の天気", "limit": 3}}',
        "the quick brown fox jumps over the lazy dog 0123456789",
    ] * 40
    tok.train_from_iterator(corpus, trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<eos>",
        additional_special_tokens=["<think>", "</think>"],
    )


class TestDeviceTokenFSMCore(CustomTestCase):
    def test_unsatisfiable_start_is_rejected(self):
        # State 1 is reachable but cannot complete; nothing is final.
        with self.assertRaises(ValueError):
            DeviceTokenFSM.compile(
                transitions={0: {1: 1}},
                start_state=0,
                final_states=set(),
                vocab_size=VOCAB,
                eos_token_ids={EOS},
            )

    def test_dead_end_edges_are_trimmed(self):
        # 'c' leads into a state that can never complete: the token is dropped.
        fsm = DeviceTokenFSM.compile(
            transitions={0: {1: 1, 4: 2}, 2: {4: 2}},
            start_state=0,
            final_states={1},
            vocab_size=VOCAB,
            eos_token_ids={EOS},
        )
        self.assertEqual(_allowed(fsm, fsm.start_state), [1])

    def test_advance_matches_host_and_dead_on_missing(self):
        fsm = _toy_fsm()
        states = torch.tensor([fsm.start_state] * 3, dtype=torch.int32)
        nxt = fsm.advance(states, torch.tensor([1, 4, 99]))  # legal, illegal, OOV
        self.assertEqual(int(nxt[0]), fsm.advance_host(fsm.start_state, 1))
        self.assertEqual(int(nxt[1]), fsm.dead_state)
        self.assertEqual(int(nxt[2]), fsm.dead_state)
        again = fsm.advance(nxt[1:2], torch.tensor([1]))
        self.assertEqual(int(again[0]), fsm.dead_state)

    def test_mask_semantics(self):
        fsm = _toy_fsm()
        self.assertEqual(_allowed(fsm, fsm.start_state), [1, 3])
        after_a = fsm.advance_host(fsm.start_state, 1)
        self.assertEqual(_allowed(fsm, after_a), [1, 2, 3])
        self.assertEqual(_allowed(fsm, fsm.dead_state), list(range(VOCAB)))

    def test_final_state_allows_only_eos_and_sink_loops(self):
        fsm = _toy_fsm()
        s = fsm.start_state
        for t in (1, 2):
            s = fsm.advance_host(s, t)
        self.assertEqual(_allowed(fsm, s), [EOS])
        sink = fsm.advance_host(s, EOS)
        self.assertEqual(sink, fsm.accept_sink)
        self.assertEqual(_allowed(fsm, sink), [EOS])
        self.assertEqual(fsm.advance_host(sink, EOS), fsm.accept_sink)

    def test_bit31_tokens_roundtrip(self):
        fsm = DeviceTokenFSM.compile(
            transitions={0: {31: 1}, 1: {63: 0}},
            start_state=0,
            final_states={0},
            vocab_size=64,
            eos_token_ids={7},
        )
        self.assertEqual(_allowed(fsm, fsm.start_state), [7, 31])
        self.assertEqual(_allowed(fsm, fsm.advance_host(0, 31)), [63])

    def test_tables_are_canonical(self):
        # Relabelled copies of one DFA compile to identical tables.
        a = DeviceTokenFSM.compile(
            transitions={10: {1: 20}, 20: {2: 10, 3: 30}},
            start_state=10,
            final_states={30},
            vocab_size=VOCAB,
            eos_token_ids={EOS},
        )
        b = DeviceTokenFSM.compile(
            transitions={7: {1: 3}, 3: {2: 7, 3: 1}},
            start_state=7,
            final_states={1},
            vocab_size=VOCAB,
            eos_token_ids={EOS},
        )
        self.assertEqual(a.digest, b.digest)
        self.assertTrue(torch.equal(a.mask_rows, b.mask_rows))
        self.assertTrue(torch.equal(a.mask_index, b.mask_index))

    def test_digest_is_stable_across_hash_seeds(self):
        """TP ranks compile independently; their tables must agree."""
        script = (
            "from sglang.srt.constrained.device_token_fsm import compile_regex_to_token_fsm\n"
            "t=[None]+[chr(c) for c in range(32,127)]+['ab','\"x','yz\"',None]\n"
            'f=compile_regex_to_token_fsm(regex=r\'\\{"k": "([^"\\\\]|\\\\.)*", '
            '"n": (0|[1-9][0-9]*)\\}\', token_bytes=t, vocab_size=len(t), '
            "eos_token_ids={len(t)-1})\nprint(f.digest)\n"
        )
        digests = set()
        for seed in ("0", "1", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            out = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            digests.add(out.stdout.strip().splitlines()[-1])
        self.assertEqual(len(digests), 1, digests)


class TestRegexLift(CustomTestCase):
    def test_matches_naive_walk(self):
        rng = random.Random(0)
        alphabet = 'ab"{}:, 019\\x'
        vocab = [None] + sorted(
            {
                "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 4)))
                for _ in range(300)
            }
        )
        vocab.append(None)
        eos = len(vocab) - 1
        token_bytes = [None if t is None else t.encode() for t in vocab]
        for regex in [
            r'\{"a": "([^"\\]|\\.)*"\}',
            r"(ab|ba)*x[0-9]{1,3}",
            r'"[^"]*"(, "[^"]*")*',
            r"(a|b)+\{\}",
        ]:
            fsm = compile_regex_to_token_fsm(
                regex=regex,
                token_bytes=token_bytes,
                vocab_size=len(vocab),
                eos_token_ids={eos},
            )
            edges, initial, finals = _naive_token_edges(regex, token_bytes, len(vocab))
            ref = DeviceTokenFSM.compile(
                transitions={
                    s: {t: n for (s2, t), n in edges.items() if s2 == s}
                    for s in {s for s, _ in edges}
                },
                start_state=initial,
                final_states=finals,
                vocab_size=len(vocab),
                eos_token_ids={eos},
            )
            self.assertEqual(fsm.digest, ref.digest, regex)

    def test_unnamed_chars_follow_anything_else(self):
        # [^b]: 'z' is unnamed, so it takes the catch-all; 'b' is named, rejected.
        fsm = compile_regex_to_token_fsm(
            regex="[^b]",
            token_bytes=[None, "a", "b", "z", None],
            vocab_size=5,
            eos_token_ids={4},
        )
        self.assertEqual(_allowed(fsm, fsm.start_state), [1, 3])

    def test_json_string_field_admits_a_real_value(self):
        if build_regex_from_schema is None:
            self.skipTest("outlines-core not installed")
        regex = build_regex_from_schema(
            json.dumps(
                {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                }
            )
        )
        target = '{"location":"Beijing"}'
        vocab = [None] + sorted(set(target)) + [None]
        fsm = compile_regex_to_token_fsm(
            regex=regex,
            token_bytes=vocab,
            vocab_size=len(vocab),
            eos_token_ids={len(vocab) - 1},
        )
        g = DeviceFSMGrammar(fsm)
        for ch in target:
            g.accept_token(vocab.index(ch))
        g.accept_token(len(vocab) - 1)
        self.assertTrue(g.is_terminated())

    def test_tokens_splitting_utf8_characters(self):
        # Byte-level vocabularies split CJK characters across tokens.
        text = '"東京x"'
        raw = text.encode()
        # quote, half of the first char, its rest + start of the second, rest + 'x', quote
        pieces = [raw[0:1], raw[1:3], raw[3:5], raw[5:8], raw[8:9]]
        vocab = [None] + pieces + [None]
        fsm = compile_regex_to_token_fsm(
            regex=r'"[^"\\]*"',
            token_bytes=vocab,
            vocab_size=len(vocab),
            eos_token_ids={len(vocab) - 1},
        )
        g = DeviceFSMGrammar(fsm)
        for tid in range(1, len(pieces) + 1):
            g.accept_token(tid)
        g.accept_token(len(vocab) - 1)
        self.assertTrue(g.is_terminated())
        # A continuation byte cannot start a character.
        bad = DeviceFSMGrammar(fsm)
        bad.accept_token(1)
        with self.assertRaises(ValueError):
            bad.accept_token(3)

    def test_named_multibyte_character_is_exact(self):
        # The regex names one CJK char: only its exact byte path is allowed.
        to, kyo = "東".encode(), "京".encode()
        vocab = [None, to[:1], to[1:], kyo[:1], kyo[1:], to, None]
        fsm = compile_regex_to_token_fsm(
            regex="東", token_bytes=vocab, vocab_size=7, eos_token_ids={6}
        )
        self.assertEqual(_allowed(fsm, fsm.start_state), [1, 5])
        mid = fsm.advance_host(fsm.start_state, 1)
        self.assertEqual(_allowed(fsm, mid), [2])

    def test_eos_with_grammar_text_is_not_a_grammar_token(self):
        """A stop id whose surface text the grammar matches must stay EOS: allowed
        only where the grammar can end, and never a reason to fail the compile."""
        tokens = list(TOKENS)
        tokens[EOS] = "a"
        fsm = compile_regex_to_token_fsm(
            regex="a+", token_bytes=tokens, vocab_size=VOCAB, eos_token_ids={EOS}
        )
        self.assertEqual(_allowed(fsm, fsm.start_state), [1])
        after_a = fsm.advance_host(fsm.start_state, 1)
        self.assertEqual(_allowed(fsm, after_a), [1, EOS])

    def test_char_state_limit(self):
        with self.assertRaises(ValueError):
            compile_regex_to_token_fsm(
                regex="a{0,200}",
                token_bytes=TOKENS,
                vocab_size=VOCAB,
                eos_token_ids={EOS},
                max_char_states=50,
            )


class TestDeviceFSMGrammarMirror(CustomTestCase):
    def test_regex_end_to_end_accepts_and_rejects(self):
        g = DeviceFSMGrammar(_toy_fsm())
        for t in (1, 3, 2):
            g.accept_token(t)
        self.assertFalse(g.is_terminated())
        g.accept_token(EOS)
        self.assertTrue(g.is_terminated())
        with self.assertRaises(ValueError):
            DeviceFSMGrammar(_toy_fsm()).accept_token(2)

    def test_rollback_restores_state(self):
        g = DeviceFSMGrammar(_toy_fsm())
        g.accept_token(1)
        after_a = g.state
        g.accept_token(3)
        g.accept_token(2)
        g.rollback(2)
        self.assertEqual(g.state, after_a)
        with self.assertRaises(ValueError):
            g.rollback(5)

    def test_rejected_token_leaves_state(self):
        g = DeviceFSMGrammar(_toy_fsm())
        g.accept_token(1)
        before = g.state
        with self.assertRaises(ValueError):
            g.accept_token(4)
        self.assertEqual(g.state, before)
        g.rollback(1)
        self.assertEqual(g.state, g.fsm.start_state)

    def test_copy_gives_fresh_state_shared_tables(self):
        g = DeviceFSMGrammar(_toy_fsm(), key_string="a(ab)*b")
        g.accept_token(1)
        fresh = g.copy()
        self.assertIs(fresh.fsm, g.fsm)
        self.assertEqual(fresh.state, g.fsm.start_state)
        self.assertEqual(fresh.key_string, "a(ab)*b")

    def test_repr_has_no_addresses(self):
        """Ranks compare grammar reprs; an object address differs per process."""
        r = repr(DeviceFSMGrammar(_toy_fsm()))
        self.assertNotIn("0x", r)
        self.assertNotIn(" at ", r)
        self.assertEqual(r, repr(DeviceFSMGrammar(_toy_fsm())))

    def test_allocated_mask_is_allow_all(self):
        # Rows nobody fills (no grammar, finished) must stay unconstrained.
        g = DeviceFSMGrammar(_toy_fsm())
        mask = g.allocate_vocab_mask(vocab_size=1000, batch_size=2, device="cpu")
        self.assertEqual(tuple(mask.shape), (2, 32))
        self.assertEqual(mask.dtype, torch.int32)
        self.assertTrue(bool((mask == -1).all()))
        logits = torch.zeros(2, 1000)
        DeviceFSMGrammar.apply_vocab_mask(logits, mask)
        self.assertFalse(torch.isinf(logits).any())

    def test_vocab_mask_interface(self):
        g = DeviceFSMGrammar(_toy_fsm())
        g.accept_token(1)
        mask = g.allocate_vocab_mask(vocab_size=VOCAB, batch_size=2, device="cpu")
        g.fill_vocab_mask(mask, 1)
        logits = torch.zeros(2, VOCAB)
        DeviceFSMGrammar.apply_vocab_mask(logits, mask)
        self.assertFalse(torch.isinf(logits[0]).any())
        self.assertEqual([i for i in range(VOCAB) if logits[1, i] == 0], [1, 2, 3])
        DeviceFSMGrammar.reset_vocab_mask(mask)
        self.assertTrue(bool((mask == -1).all()))

    def test_batched_fill_matches_rowwise(self):
        fsm = _toy_fsm()
        grammars = [DeviceFSMGrammar(fsm) for _ in range(3)]
        grammars[1].accept_token(1)
        grammars[2].accept_token(3)
        rowwise = grammars[0].allocate_vocab_mask(VOCAB, 4, "cpu")
        batched = grammars[0].allocate_vocab_mask(VOCAB, 4, "cpu")
        for row, g in zip((0, 2, 3), grammars):
            g.fill_vocab_mask(rowwise, row)
        DeviceFSMGrammar.fill_vocab_mask_batched(
            [GrammarRow(row=row, grammar=g) for row, g in zip((0, 2, 3), grammars)],
            batched,
        )
        self.assertTrue(torch.equal(rowwise, batched))

    def test_mask_layout_matches_xgrammar(self):
        """Batches mix device grammars with xgrammar-fallback ones."""
        from xgrammar import apply_token_bitmask_inplace

        allowed = [0, 31, 32, 63, 64, 999]
        mask = bitmask_from_tokens(1000, allowed).unsqueeze(0)
        ours = torch.zeros(1, 1000)
        theirs = torch.zeros(1, 1000)
        DeviceFSMGrammar.apply_vocab_mask(ours, mask)
        apply_token_bitmask_inplace(theirs, mask, backend="cpu")
        self.assertTrue(torch.equal(ours, theirs))


class _ToyTokenizer:
    all_special_ids = [EOS]
    eos_token_id = EOS

    def __len__(self):
        return VOCAB

    def convert_ids_to_tokens(self, ids):
        return [
            {0: "<pad>", 1: "a", 2: "b", 3: "ab", 4: "c", 5: "</s>"}[i] for i in ids
        ]

    def get_added_vocab(self):
        return {}


class TestTokenBytes(CustomTestCase):
    def test_byte_level_pieces_decode_to_bytes(self):
        enc = {b: c for c, b in _gpt2_byte_decoder().items()}
        piece = "".join(enc[b] for b in " 東".encode())
        tok = MagicMock()
        tok.__len__.return_value = 3
        tok.convert_ids_to_tokens.return_value = ["Ġa", piece, "<s>"]
        tok.all_special_ids = [2]
        tok.get_added_vocab.return_value = {"<s>": 2}
        self.assertEqual(
            extract_token_bytes(tok, 5), [b" a", " 東".encode(), None, None, None]
        )

    def test_sentencepiece_pieces(self):
        tok = MagicMock()
        tok.__len__.return_value = 4
        tok.convert_ids_to_tokens.return_value = ["▁hi", "<0x0A>", "<0xE6>", "</s>"]
        tok.all_special_ids = [3]
        tok.get_added_vocab.return_value = {}
        self.assertEqual(extract_token_bytes(tok, 4), [b" hi", b"\n", b"\xe6", None])


class TestDeviceFSMGrammarBackend(CustomTestCase):
    def _backend(self, **kw):
        return DeviceFSMGrammarBackend(
            _ToyTokenizer(), vocab_size=VOCAB, eos_token_ids={EOS}, **kw
        )

    def test_dispatch_regex_produces_working_grammar(self):
        g = self._backend().dispatch_regex("a(ab)*b")
        self.assertIsInstance(g, DeviceFSMGrammar)
        for t in (1, 2, EOS):
            g.accept_token(t)
        self.assertTrue(g.is_terminated())

    def test_cfg_kinds_without_fallback_fail_visibly(self):
        backend = self._backend()
        for result in (
            backend.dispatch_ebnf("root ::= 'x'"),
            backend.dispatch_structural_tag("{}"),
            backend.dispatch_json("$$ANY$$"),
        ):
            self.assertIsInstance(result, InvalidGrammarObject)
            self.assertIn("device_fsm", result.error_message)

    def test_cfg_kinds_go_to_the_fallback(self):
        fallback = MagicMock()
        fallback.dispatch_ebnf.return_value = "ebnf-grammar"
        fallback.dispatch_structural_tag.return_value = "tag-grammar"
        fallback.dispatch_json.return_value = "any-json"
        backend = self._backend(fallback_backend=fallback)
        self.assertEqual(backend.dispatch_ebnf("root ::= 'x'"), "ebnf-grammar")
        self.assertEqual(backend.dispatch_structural_tag("{}"), "tag-grammar")
        self.assertEqual(backend.dispatch_json("$$ANY$$"), "any-json")
        self.assertIsInstance(backend.dispatch_regex("a(ab)*b"), DeviceFSMGrammar)

    def test_uncompilable_regex_goes_to_the_fallback_without_logging_it(self):
        """A regex the device cannot compile is the fallback's to serve, and the
        request's text never reaches the worker log."""
        fallback = MagicMock()
        fallback.dispatch_regex.return_value = "host-regex"
        backend = self._backend(fallback_backend=fallback)
        sentinel = "zSECRETz+"
        with self.assertLogs("sglang.srt.constrained.device_token_fsm", "INFO") as logs:
            self.assertEqual(backend.dispatch_regex(sentinel), "host-regex")
        fallback.dispatch_regex.assert_called_once_with(sentinel)
        self.assertNotIn("SECRET", "\n".join(logs.output))

    def test_rejected_grammar_message_carries_no_request_text(self):
        """Without a fallback the scheduler logs the invalid grammar's message, so
        it must name only the kind and error class, never the request's rules."""
        g = self._backend().dispatch_ebnf(
            'root ::= zSECRETz\nzSECRETz ::= "(" zSECRETz ")" | "a"'
        )
        self.assertIsInstance(g, InvalidGrammarObject)
        self.assertIn("NotRegularGrammar", g.error_message)
        self.assertNotIn("SECRET", g.error_message)

    def test_uncompilable_regex_returns_invalid_object(self):
        # No token spells 'z': the start state can never complete.
        self.assertIsInstance(
            self._backend().dispatch_regex("z+"), InvalidGrammarObject
        )

    def test_json_without_outlines_core_fails_clearly(self):
        with patch(
            "sglang.srt.constrained.device_token_fsm._build_regex_from_schema",
            return_value=None,
        ):
            result = self._backend().dispatch_json('{"type": "string"}')
        self.assertIsInstance(result, InvalidGrammarObject)
        self.assertIn("outlines-core", result.error_message)

    def test_invalid_json_is_rejected(self):
        self.assertIsInstance(
            self._backend().dispatch_json("{not json"), InvalidGrammarObject
        )

    def test_reasoner_backend_contract(self):
        for name in (
            "allocate_vocab_mask",
            "move_vocab_mask",
            "apply_vocab_mask",
            "_init_value_dispatch",
            "is_support_token_filter",
            "set_token_filter",
            "reserve_framing_tokens",
            "compile_framed_grammar",
        ):
            self.assertTrue(hasattr(DeviceFSMGrammarBackend, name), name)
        mask = DeviceFSMGrammarBackend.allocate_vocab_mask(1000, 2, "cpu")
        self.assertTrue(bool((mask == -1).all()))
        DeviceFSMGrammarBackend.set_token_filter(mask, [3, 40], 1, is_allowed=True)
        logits = torch.zeros(2, 1000)
        DeviceFSMGrammarBackend.apply_vocab_mask(logits, mask)
        self.assertEqual(torch.nonzero(logits[1] == 0).flatten().tolist(), [3, 40])

    def test_device_grammar_is_never_framed(self):
        fallback = MagicMock()
        backend = self._backend(fallback_backend=fallback)
        g = backend.dispatch_regex("a(ab)*b")
        self.assertIsNone(backend.compile_framed_grammar(g, lambda c: c))
        fallback.compile_framed_grammar.assert_not_called()


class TestToolCallSchemas(CustomTestCase):
    """JSON-schema tool calls (the OpenAI function-call array format) through a
    byte-level BPE vocabulary, including non-ASCII argument values."""

    @classmethod
    def setUpClass(cls):
        if build_regex_from_schema is None:
            raise unittest.SkipTest("outlines-core not installed")
        cls.tok = _toy_bpe_tokenizer()
        cls.backend = DeviceFSMGrammarBackend(
            cls.tok, vocab_size=len(cls.tok), eos_token_ids={cls.tok.eos_token_id}
        )
        from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
        from sglang.srt.function_call.utils import get_json_schema_constraint

        tools = [
            Tool(
                type="function",
                function={
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["c", "f"]},
                        },
                        "required": ["city", "unit"],
                    },
                },
            ),
            Tool(
                type="function",
                function={
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                },
            ),
        ]
        cls.required_schema = get_json_schema_constraint(tools, "required")
        cls.named_schema = get_json_schema_constraint(
            tools,
            ToolChoice(type="function", function={"name": "search"}),
            parallel_tool_calls=False,
        )

    def _walk(self, grammar, text: str):
        for t in self.tok.encode(text, add_special_tokens=False):
            grammar.accept_token(t)

    def test_required_tool_calls(self):
        g = self.backend.dispatch_json(json.dumps(self.required_schema))
        self.assertIsInstance(g, DeviceFSMGrammar)
        self._walk(
            g,
            '[{"name": "get_weather", "parameters": {"city": "東京, \\"JP\\"", "unit": "c"}}, '
            '{"name": "search", "parameters": {"query": "天気", "limit": 3}}]',
        )
        g.accept_token(self.tok.eos_token_id)
        self.assertTrue(g.is_terminated())

    def test_eos_only_when_complete(self):
        g = self.backend.dispatch_json(json.dumps(self.required_schema))
        self._walk(g, '[{"name": "search", "parameters": {"query": "x"}}')
        self.assertNotIn(
            self.tok.eos_token_id, g.fsm.allowed_tokens_host(g.state).tolist()
        )
        with self.assertRaises(ValueError):
            g.accept_token(self.tok.eos_token_id)

    def test_unknown_tool_and_bad_enum_rejected(self):
        for bad in (
            '[{"name": "delete_all',
            '[{"name": "get_weather", "parameters": {"city": "x", "unit": "k',
        ):
            g = self.backend.dispatch_json(json.dumps(self.required_schema))
            with self.assertRaises(ValueError):
                self._walk(g, bad)

    def test_named_tool_single_call(self):
        g = self.backend.dispatch_json(json.dumps(self.named_schema))
        self.assertIsInstance(g, DeviceFSMGrammar)
        self._walk(g, '[{"name": "search", "parameters": {"query": "fox"}}]')
        g.accept_token(self.tok.eos_token_id)
        self.assertTrue(g.is_terminated())
        g2 = self.backend.dispatch_json(json.dumps(self.named_schema))
        with self.assertRaises(ValueError):
            self._walk(g2, '[{"name": "search", "parameters": {"query": "fox"}}, ')

    def test_special_tokens_never_allowed(self):
        g = self.backend.dispatch_json(json.dumps(self.required_schema))
        rng = random.Random(1)
        specials = set(self.tok.all_special_ids)
        state = g.fsm.start_state
        for _ in range(60):
            allowed = set(g.fsm.allowed_tokens_host(state).tolist())
            self.assertFalse((allowed & specials) - {self.tok.eos_token_id})
            t = rng.choice(sorted(allowed))
            state = g.fsm.advance_host(state, t)
            if state == g.fsm.accept_sink:
                break

    def test_random_walks_decode_to_valid_json(self):
        g = self.backend.dispatch_json(json.dumps(self.required_schema))
        rng = random.Random(2)
        done = 0
        for _ in range(40):
            walk = _language_sample(g.fsm, 400, rng)
            if walk and walk[-1] == self.tok.eos_token_id:
                text = self.tok.decode(walk[:-1])
                calls = json.loads(text)
                self.assertIsInstance(calls, list)
                self.assertTrue(
                    all(c["name"] in ("get_weather", "search") for c in calls)
                )
                done += 1
        self.assertGreater(done, 0)


class TestCreateDeviceFSMBackend(CustomTestCase):
    def _publish(self, **fields):
        published = {
            "grammar_backend": "device_fsm",
            "reasoning_parser": None,
            "enable_strict_thinking": False,
            "constrained_json_whitespace_pattern": None,
            "constrained_json_disable_any_whitespace": False,
            "constrained_json_max_whitespace_cnt": None,
        }
        published.update(fields)
        override = get_context().override_server_args(**published)
        override.install()
        self.addCleanup(override.restore)

    def test_factory_builds_device_backend_with_xgrammar_fallback(self):
        self._publish()
        tok = _toy_bpe_tokenizer()
        backend = create_grammar_backend(MagicMock(), tok, len(tok), {tok.eos_token_id})
        self.assertIsInstance(backend, DeviceFSMGrammarBackend)
        from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend

        self.assertIsInstance(backend.fallback_backend, XGrammarGrammarBackend)
        self.assertIsInstance(backend.dispatch_regex("[a-z]+"), DeviceFSMGrammar)
        self.assertIsInstance(backend.dispatch_ebnf('root ::= "hi"'), DeviceFSMGrammar)
        # Self-embedding is not regular: the xgrammar fallback compiles it.
        self.assertNotIsInstance(
            backend.dispatch_ebnf('root ::= "h" root "i" | "hi"'),
            (DeviceFSMGrammar, InvalidGrammarObject),
        )

    def test_factory_without_fallback(self):
        from sglang.srt.environ import envs

        self._publish()
        tok = _toy_bpe_tokenizer()
        with envs.SGLANG_DEVICE_FSM_HOST_FALLBACK.override("none"):
            backend = create_grammar_backend(
                MagicMock(), tok, len(tok), {tok.eos_token_id}
            )
        self.assertIsNone(backend.fallback_backend)

    def test_factory_requires_eos(self):
        self._publish()
        tok = MagicMock(spec=["convert_ids_to_tokens"])
        with self.assertRaisesRegex(ValueError, "EOS"):
            create_grammar_backend(MagicMock(), tok, 10, None)

    def test_reasoning_parser_wraps_device_backend(self):
        from sglang.srt.constrained.reasoner_grammar_backend import (
            ReasonerGrammarBackend,
        )

        self._publish(reasoning_parser="deepseek-r1")
        tok = _toy_bpe_tokenizer()
        backend = create_grammar_backend(
            MagicMock(),
            tok,
            len(tok),
            {tok.eos_token_id},
            think_end_ids=[tok.convert_tokens_to_ids("</think>")],
        )
        self.assertIsInstance(backend, ReasonerGrammarBackend)
        self.assertIsInstance(backend.grammar_backend, DeviceFSMGrammarBackend)


# Raw-text vocab for the structural-tag tests: every printable ASCII char plus
# the multi-char pieces DSV4.1's DSML tool-call format is spelled with.
_RAW_PIECES = (
    ["</s>"]
    + [chr(c) for c in range(32, 127)]
    + ["\n", "é", "東京", "｜", "｜DSML｜", "</", " calls", " invoke", " name", '="']
    + ['">\n', '">', " parameter", " string", "true", "false", ">\n", "<think>"]
    + ["</think>", "get_weather", "run_shell", "Paris", " is"]
)
_RAW_EOS = 0


class _RawTokenizer:
    all_special_ids = [_RAW_EOS]
    eos_token_id = _RAW_EOS

    def __len__(self):
        return len(_RAW_PIECES)

    def convert_ids_to_tokens(self, ids):
        return [_RAW_PIECES[i] for i in ids]

    def get_added_vocab(self):
        return {p: i for i, p in enumerate(_RAW_PIECES) if i != _RAW_EOS}


def _raw_encode(text: str) -> list:
    """Greedy longest-match over _RAW_PIECES."""
    ids, i = [], 0
    by_len = sorted(range(1, len(_RAW_PIECES)), key=lambda t: -len(_RAW_PIECES[t]))
    while i < len(text):
        t = next(t for t in by_len if text.startswith(_RAW_PIECES[t], i))
        ids.append(t)
        i += len(_RAW_PIECES[t])
    return ids


def _dsml_tool_tag(thinking_excludes=True) -> str:
    def invoke(name, schema):
        return {
            "type": "tag",
            "begin": f'<｜DSML｜ invoke name="{name}">\n',
            "content": {
                "type": "json_schema",
                "json_schema": schema,
                "style": "deepseek_v4_1_xml",
            },
            "end": "</｜DSML｜ invoke>\n",
        }

    weather = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"type": "string", "enum": ["c", "f"]},
            "opts": {"type": "object", "properties": {"k": {"type": "boolean"}}},
        },
        "required": ["city"],
    }
    shell = {
        "type": "object",
        "properties": {"cmd": {"type": "string"}},
        "required": ["cmd"],
    }
    calls = {
        "type": "tag",
        "begin": "<｜DSML｜ calls>\n",
        "content": {
            "type": "tags_with_separator",
            "tags": [invoke("get_weather", weather), invoke("run_shell", shell)],
            "separator": "",
            "at_least_one": True,
            "stop_after_first": False,
        },
        "end": "</｜DSML｜ calls>",
    }
    fmt = {
        "type": "triggered_tags",
        "triggers": ["<｜DSML｜ calls>"],
        "tags": [calls],
        "at_least_one": False,
        "stop_after_first": False,
    }
    if thinking_excludes:
        fmt["excludes"] = ["<think>", "</think>"]
    return json.dumps({"type": "structural_tag", "format": fmt})


_P = "<｜DSML｜ parameter"
_INV = "<｜DSML｜ invoke"


def _calls(body: str) -> str:
    return f"Sure.\n\n<｜DSML｜ calls>\n{body}</｜DSML｜ calls>"


_WEATHER_CALL = _calls(
    f'{_INV} name="get_weather">\n{_P} name="city" string="true">東京 é</｜DSML｜ parameter>\n'
    f'{_P} name="days" string="false">3</｜DSML｜ parameter>\n'
    f'{_P} name="opts" string="false">{{"k": true}}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
)


class TestEBNFToByteDFA(CustomTestCase):
    """device_fsm_ebnf.py on xgrammar's normalized EBNF."""

    def test_strict_tool_call_language(self):
        import xgrammar

        from sglang.srt.constrained.device_fsm_ebnf import compile_ebnf_to_byte_dfa

        text = str(xgrammar.Grammar.from_structural_tag(_dsml_tool_tag()))
        dfa = compile_ebnf_to_byte_dfa(text)
        good = [
            _WEATHER_CALL,
            "plain text, no call",
            _calls(
                f'{_INV} name="run_shell">\n{_P} name="cmd" string="true">a <b> </｜DSML｜ x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
            )
            + " after",
        ]
        bad = {
            "unknown tool": _calls(
                f'{_INV} name="get_wether">\n{_P} name="city" string="true">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
            ),
            "missing required": _calls(
                f'{_INV} name="get_weather">\n{_P} name="days" string="false">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
            ),
            "int not a number": _calls(
                f'{_INV} name="get_weather">\n{_P} name="city" string="true">x</｜DSML｜ parameter>\n{_P} name="days" string="false">three</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
            ),
            "enum outside set": _calls(
                f'{_INV} name="get_weather">\n{_P} name="city" string="true">x</｜DSML｜ parameter>\n{_P} name="unit" string="true">k</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
            ),
            "unknown param": _calls(
                f'{_INV} name="run_shell">\n{_P} name="command" string="true">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
            ),
            "empty calls block": "<｜DSML｜ calls>\n</｜DSML｜ calls>",
            "excluded text": "a </think> b",
            "unclosed block": _WEATHER_CALL[: -len("</｜DSML｜ calls>")],
        }
        for text_ in good:
            self.assertTrue(dfa.accepts(text_.encode()), text_)
        for name, text_ in bad.items():
            self.assertFalse(dfa.accepts(text_.encode()), name)

    def test_tail_recursion_is_regular_self_embedding_is_not(self):
        import xgrammar

        from sglang.srt.constrained.device_fsm_ebnf import (
            NotRegularGrammar,
            compile_ebnf_to_byte_dfa,
        )

        tail = compile_ebnf_to_byte_dfa(
            str(xgrammar.Grammar.from_ebnf('root ::= "a" b\nb ::= "" | "c" b'))
        )
        self.assertTrue(tail.accepts(b"acccc"))
        self.assertFalse(tail.accepts(b"acca"))
        with self.assertRaises(NotRegularGrammar):
            compile_ebnf_to_byte_dfa(
                str(xgrammar.Grammar.from_ebnf('root ::= "(" root ")" | "x"'))
            )

    def test_lookahead_is_dropped_exactly_like_xgrammar(self):
        """The compiler drops (= ...) because the pinned xgrammar does not narrow
        acceptance with it; if xgrammar starts to, the two disagree here."""
        import xgrammar

        from sglang.srt.constrained.device_fsm_ebnf import compile_ebnf_to_byte_dfa

        ebnf = 'root ::= a [a-z]\na ::= "x" (= "b")'
        grammar = xgrammar.Grammar.from_ebnf(ebnf)
        self.assertIn("(=", str(grammar))
        dfa = compile_ebnf_to_byte_dfa(str(grammar))
        vocab = [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["</s>"]
        info = xgrammar.TokenizerInfo(
            vocab, vocab_type=xgrammar.VocabType.RAW, stop_token_ids=[len(vocab) - 1]
        )
        compiled = xgrammar.GrammarCompiler(info).compile_grammar(grammar)

        def xgrammar_accepts(text):
            matcher = xgrammar.GrammarMatcher(compiled)
            return all(matcher.accept_token(vocab.index(c)) for c in text) and (
                matcher.accept_token(len(vocab) - 1)
            )

        for text in ("xb", "xc", "x", "yb"):
            self.assertEqual(dfa.accepts(text.encode()), xgrammar_accepts(text), text)
        self.assertTrue(dfa.accepts(b"xc"))

    def test_negated_class_is_exact_over_unicode(self):
        from sglang.srt.constrained.device_fsm_ebnf import compile_ebnf_to_byte_dfa

        dfa = compile_ebnf_to_byte_dfa('root ::= [^"\\\\\\0-\\x1f\\u00e9-\\u4e00]')
        rng = random.Random(0)
        points = [0x1F, 0x20, 0x22, 0x5C, 0x7F, 0x80, 0xE8, 0xE9, 0x4E00, 0x4E01]
        points += [0x7FF, 0x800, 0xFFFF, 0x10000, 0x10FFFF]
        points += [rng.randrange(0x110000) for _ in range(3000)]
        for cp in points:
            if 0xD800 <= cp <= 0xDFFF:
                continue
            excluded = cp < 0x20 or cp in (0x22, 0x5C) or 0xE9 <= cp <= 0x4E00
            self.assertEqual(dfa.accepts(chr(cp).encode()), not excluded, hex(cp))
        self.assertFalse(dfa.accepts(b"\xed\xa0\x80"))  # a UTF-8 encoded surrogate


class TestStructuralTagOnDevice(CustomTestCase):
    """Strict DSV4.1 tool calls compiled to device tables, against xgrammar's own
    matcher on the same vocabulary."""

    @classmethod
    def setUpClass(cls):
        import xgrammar

        cls.vocab = len(_RAW_PIECES)
        cls.backend = DeviceFSMGrammarBackend(
            _RawTokenizer(), vocab_size=cls.vocab, eos_token_ids={_RAW_EOS}
        )
        cls.grammar = cls.backend.dispatch_structural_tag(_dsml_tool_tag())
        info = xgrammar.TokenizerInfo(
            _RAW_PIECES,
            vocab_type=xgrammar.VocabType.RAW,
            vocab_size=cls.vocab,
            stop_token_ids=[_RAW_EOS],
        )
        cls.compiled = xgrammar.GrammarCompiler(info).compile_structural_tag(
            _dsml_tool_tag()
        )

    def _xg_allowed(self, matcher) -> list:
        import xgrammar

        mask = xgrammar.allocate_token_bitmask(1, self.vocab)
        matcher.fill_next_token_bitmask(mask)
        return [t for t in range(self.vocab) if (int(mask[0, t // 32]) >> (t % 32)) & 1]

    def test_masks_match_xgrammar_along_walks(self):
        import xgrammar

        self.assertIsInstance(self.grammar, DeviceFSMGrammar)
        self.assertTrue(self.grammar.fsm.has_defaults)
        rng = random.Random(0)
        structural = [t for t, p in enumerate(_RAW_PIECES) if set(p) & set('<>"\n=｜')]
        for walk in range(30):
            ours = self.grammar.copy()
            theirs = xgrammar.GrammarMatcher(self.compiled)
            forced = _raw_encode(_WEATHER_CALL) if walk % 3 == 0 else []
            for step in range(200):
                allowed = ours.fsm.allowed_tokens_host(ours.state).tolist()
                self.assertEqual(allowed, self._xg_allowed(theirs), (walk, step))
                if step < len(forced):
                    t = forced[step]
                else:
                    pref = [t for t in allowed if t in structural]
                    t = rng.choice(pref if pref and rng.random() < 0.6 else allowed)
                ours.accept_token(t)
                self.assertTrue(theirs.accept_token(t))
                if t == _RAW_EOS:
                    self.assertTrue(ours.is_terminated())
                    break

    def test_gpu_compile_gives_identical_tables(self):
        """TP ranks compile independently; a CUDA lift must equal the CPU lift."""
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA")
        gpu = DeviceFSMGrammarBackend(
            _RawTokenizer(),
            vocab_size=self.vocab,
            eos_token_ids={_RAW_EOS},
            compile_device="cuda",
        ).dispatch_structural_tag(_dsml_tool_tag())
        self.assertEqual(gpu.fsm.digest, self.grammar.fsm.digest)
        self.assertTrue(torch.equal(gpu.fsm.mask_rows, self.grammar.fsm.mask_rows))

    def test_device_advance_and_arena_match_host(self):
        """Default transitions are gated by the mask bit: a disallowed token
        goes to DEAD on the device exactly as on the host."""
        from sglang.srt.constrained.device_fsm_arena import DEAD_STATE, DeviceFSMArena

        fsm = self.grammar.fsm
        states = torch.arange(fsm.num_real_states + 1, dtype=torch.int32)
        s = states.repeat_interleave(self.vocab)
        t = torch.arange(self.vocab).repeat(states.numel())
        host = torch.tensor(
            [fsm.advance_host(int(a), int(b)) for a, b in zip(s, t)],
            dtype=torch.int32,
        )
        self.assertTrue(torch.equal(fsm.advance(s, t), host))

        arena = DeviceFSMArena(
            vocab_size=self.vocab, max_states=4096, max_edges=1 << 16, device="cpu"
        )
        arena.place(_toy_fsm_for_vocab(self.vocab))  # something placed before it
        placement = arena.place(fsm)
        real = s < fsm.dead_state
        got = arena.advance(s[real] + placement.grammar_base, t[real])
        want = torch.where(
            host[real] == fsm.dead_state,
            torch.full_like(host[real], DEAD_STATE),
            host[real] + placement.grammar_base,
        )
        self.assertTrue(torch.equal(got, want))


def _toy_fsm_for_vocab(vocab: int) -> DeviceTokenFSM:
    return DeviceTokenFSM.compile(
        transitions={0: {1: 1}, 1: {2: 1}},
        start_state=0,
        final_states={1},
        vocab_size=vocab,
        eos_token_ids={_RAW_EOS},
    )


if __name__ == "__main__":
    unittest.main()
