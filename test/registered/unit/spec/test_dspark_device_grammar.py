"""DSpark's device-resident grammar path (dspark_device_grammar.py) and the arena
under it (constrained/device_fsm_arena.py), driven through the real DSpark greedy
accept and out-token kernels' torch implementations. CPU only."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy
from sglang.kernels.ops.speculative.dspark.dspark_verify_window import build_out_tokens
from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.constrained.device_fsm_arena import (
    DEAD_STATE,
    FREE_STATE,
    DeviceFSMArena,
)
from sglang.srt.constrained.device_token_fsm import (
    DeviceFSMGrammar,
    compile_regex_to_token_fsm,
)
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.speculative.dspark_components.dspark_device_grammar import (
    DsparkDeviceGrammar,
    host_global_state,
)
from sglang.test.test_utils import CustomTestCase

# 0 unused, 1='a', 2='b', 3='ab', 4='c', 5=EOS, 6='</think>' (special, no text).
TOKENS = [None, "a", "b", "ab", "c", None, None]
VOCAB = 7
EOS = 5
THINK_END = 6
CHAIN = 4


def _toy_fsm():
    return compile_regex_to_token_fsm(
        regex="a(ab)*b", token_bytes=TOKENS, vocab_size=VOCAB, eos_token_ids={EOS}
    )


def _digits_fsm():
    # A second grammar, so the arena holds two placements.
    return compile_regex_to_token_fsm(
        regex="(ab|c)+", token_bytes=TOKENS, vocab_size=VOCAB, eos_token_ids={EOS}
    )


def _req(rid, grammar, slot):
    return SimpleNamespace(
        rid=rid, grammar=grammar, kv=SimpleNamespace(req_pool_idx=slot)
    )


def _reasoner(inner, think_end_ids=(THINK_END,)):
    g = ReasonerGrammarObject(grammar=inner, think_end_ids=list(think_end_ids))
    g.maybe_init_reasoning(True)
    return g


def _helper(pool_size=8, max_states=64, max_edges=256):
    return DsparkDeviceGrammar(
        device="cpu",
        resolve_pool_size=lambda: pool_size,
        max_states=max_states,
        max_edges=max_edges,
    )


def _host_accept(grammar, tokens):
    """The scheduler's _accept_grammar_tokens: stop at termination."""
    for t in tokens:
        grammar.accept_token(int(t))
        if grammar.is_terminated():
            break


def _decode_step(helper, reqs, chain, logits, barrier=None):
    """One DSpark decode step on the device path: plan, mask, greedy accept,
    commit. Returns (step, out_tokens, commit_lens)."""
    helper.begin_decode_step()
    step = helper.plan(reqs)
    if step is None:
        return None, None, None
    helper.mask(step, logits=logits, chain_tokens=chain, barrier=barrier)
    correct_len, bonus, _ = AcceptGreedy.torch(
        candidates=chain, target_logits=logits, verify_num_draft_tokens=CHAIN
    )
    out_tokens = build_out_tokens(
        draft_tokens=chain[:, 1:],
        correct_len=correct_len,
        bonus=bonus,
        verify_num_draft_tokens=CHAIN,
        gamma=CHAIN - 1,
    )
    commit_lens = correct_len.to(torch.int32) + 1
    helper.commit(step, out_tokens=out_tokens, commit_lens=commit_lens)
    return step, out_tokens, commit_lens


class TestVerifyMasking(CustomTestCase):
    def test_illegal_draft_clips_commit_and_bonus_is_legal(self):
        """Masking per chain position makes the unmodified greedy accept stop at
        the first grammar-illegal draft and draw a legal bonus."""
        grammar = DeviceFSMGrammar(_toy_fsm())
        grammar.accept_token(1)  # 'a' was committed by the previous step
        helper = _helper()
        # Chain: previous bonus 'a', drafts 'ab' (legal), 'c' (illegal), 'b'.
        chain = torch.tensor([[1, 3, 4, 2]])
        logits = torch.zeros(CHAIN, VOCAB)
        logits[:, 4] = 10.0  # unmasked, the target would agree with 'c'
        logits[:, 3] = 5.0
        _, out_tokens, commit_lens = _decode_step(
            helper, [_req("r", grammar, 3)], chain, logits
        )
        self.assertEqual(int(commit_lens[0]), 2)  # 'ab' + bonus
        committed = out_tokens[0, :2].tolist()
        self.assertEqual(committed[0], 3)
        _host_accept(grammar, committed)  # raises if the bonus were illegal
        self.assertEqual(
            helper.pool_state(3),
            host_global_state(grammar, helper.arena.lookup(grammar.fsm)),
        )

    def test_rows_without_grammar_are_untouched(self):
        helper = _helper()
        logits = torch.randn(2 * CHAIN, VOCAB)
        before = logits.clone()
        reqs = [_req("g", DeviceFSMGrammar(_toy_fsm()), 1), _req("plain", None, 2)]
        _decode_step(helper, reqs, torch.tensor([[1, 1, 1, 1], [4, 4, 4, 4]]), logits)
        self.assertTrue(torch.equal(logits[CHAIN:], before[CHAIN:]))
        self.assertTrue(torch.isinf(logits[:CHAIN]).any())
        self.assertEqual(helper.pool_state(2), FREE_STATE)
        self.assertEqual(helper.pool_state(8), FREE_STATE)  # scratch slot

    def test_host_grammar_row_sends_step_to_host_path(self):
        host_only = MagicMock(spec=BaseGrammarObject)
        host_only.finished = False
        host_only.is_terminated.return_value = False
        reqs = [_req("d", DeviceFSMGrammar(_toy_fsm()), 1), _req("x", host_only, 2)]
        helper = _helper()
        helper.begin_decode_step()
        self.assertIsNone(helper.plan(reqs))
        # A strict-thinking wrapper filters on the host as well.
        strict = _reasoner(DeviceFSMGrammar(_toy_fsm()))
        strict.enable_token_filter = True
        self.assertIsNone(helper.plan([_req("s", strict, 1)]))


class TestWorkerGate(CustomTestCase):
    """DSparkWorkerV2._plan_device_grammar: which steps take the device path."""

    def _worker(self, helper, simulated_correct_len=None):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        worker = object.__new__(DSparkWorkerV2)
        worker._device_grammar = helper
        worker._simulated_correct_len = simulated_correct_len
        return worker

    def _plan(self, worker, reqs, oracle_window=None):
        sampling_info = SimpleNamespace(grammar_mask="host-mask")
        step = worker._plan_device_grammar(
            batch=SimpleNamespace(reqs=reqs, has_grammar=True),
            sampling_info=sampling_info,
            oracle_window=oracle_window,
        )
        return step, sampling_info.grammar_mask

    def _host_only(self):
        grammar = MagicMock(spec=BaseGrammarObject)
        grammar.finished = False
        grammar.is_terminated.return_value = False
        return grammar

    def test_device_step_drops_the_host_mask(self):
        """A stale extend-stage host mask must not land on the verify logits."""
        helper = _helper()
        helper.begin_decode_step()
        step, mask = self._plan(
            self._worker(helper), [_req("d", DeviceFSMGrammar(_toy_fsm()), 1)]
        )
        self.assertIsNotNone(step)
        self.assertIsNone(mask)

    def test_host_steps_keep_the_host_mask_and_reseed(self):
        """One host-only row, an Oracle window or simulated acceptance sends the
        whole step to the host path; device rows then reseed next time."""
        cases = {
            "host row": dict(extra=[_req("x", self._host_only(), 2)]),
            "oracle": dict(oracle_window=object()),
            "simulated": dict(simulated_correct_len=1),
        }
        for name, case in cases.items():
            with self.subTest(name):
                helper = _helper()
                device = _req("d", DeviceFSMGrammar(_toy_fsm()), 1)
                _decode_step(
                    helper,
                    [device],
                    torch.ones(1, CHAIN, dtype=torch.int64),
                    torch.zeros(CHAIN, VOCAB),
                )
                self.assertTrue(helper._tracked)
                worker = self._worker(
                    helper, simulated_correct_len=case.get("simulated_correct_len")
                )
                helper.begin_decode_step()
                step, mask = self._plan(
                    worker,
                    [device] + case.get("extra", []),
                    oracle_window=case.get("oracle_window"),
                )
                self.assertIsNone(step)
                self.assertEqual(mask, "host-mask")
                self.assertFalse(helper._tracked)


class TestLockstep(CustomTestCase):
    def test_random_steps_keep_device_and_host_in_lockstep(self):
        """Over many steps with random drafts and logits, every committed token is
        accepted by the host mirror and the pool equals the mirror's state."""
        torch.manual_seed(0)
        helper = _helper(max_states=128, max_edges=512)
        steps = 0
        slots = iter(range(8))
        reqs = []
        for k, make in enumerate(
            (
                lambda: DeviceFSMGrammar(_toy_fsm()),
                lambda: DeviceFSMGrammar(_digits_fsm()),
                lambda: _reasoner(DeviceFSMGrammar(_toy_fsm())),
                lambda: _reasoner(DeviceFSMGrammar(_digits_fsm()), (THINK_END, 4)),
                lambda: None,
            )
        ):
            reqs.append(_req(f"r{k}", make(), next(slots)))
        while any(r.grammar is not None for r in reqs) and steps < 40:
            steps += 1
            bs = len(reqs)
            chain = torch.randint(0, VOCAB, (bs, CHAIN))
            logits = torch.randn(bs * CHAIN, VOCAB) * 3
            barrier_calls = []
            step, out_tokens, commit_lens = _decode_step(
                helper, reqs, chain, logits, barrier=lambda: barrier_calls.append(1)
            )
            self.assertIsNotNone(step)
            if steps > 1:
                self.assertEqual(barrier_calls, [], "steady state needs no barrier")
            keep = []
            for i, req in enumerate(reqs):
                g = req.grammar
                committed = out_tokens[i, : int(commit_lens[i])].tolist()
                if g is not None:
                    _host_accept(g, committed)
                    placement = helper.arena.lookup(
                        *(
                            (g.fsm, ())
                            if isinstance(g, DeviceFSMGrammar)
                            else (g.grammar.fsm, tuple(g.think_end_ids))
                        )
                    )
                    if not g.is_terminated():
                        self.assertEqual(
                            helper.pool_state(req.kv.req_pool_idx),
                            host_global_state(g, placement),
                        )
                    if g.is_terminated():
                        continue  # finishes; its slot is not reused here
                keep.append(req)
            reqs = keep
        self.assertGreater(steps, 3)


class TestSeeding(CustomTestCase):
    def _run(self, helper, reqs, barrier):
        bs = len(reqs)
        return _decode_step(
            helper,
            reqs,
            torch.ones(bs, CHAIN, dtype=torch.int64),
            torch.zeros(bs * CHAIN, VOCAB),
            barrier,
        )

    def test_reseed_rules(self):
        """The device state is trusted only across consecutive device steps of
        the same slot and arena epoch; anything else reseeds from the mirror
        after the grammar barrier."""
        helper = _helper()
        calls = []
        barrier = lambda: calls.append(1)  # noqa: E731
        req = _req("r", DeviceFSMGrammar(_toy_fsm()), 2)
        other = _req("o", None, 3)

        self._run(helper, [req], barrier)
        self.assertEqual(len(calls), 1)  # first sight
        self._run(helper, [req], barrier)
        self.assertEqual(len(calls), 1)  # consecutive: device state trusted

        helper.begin_decode_step()  # a decode step without this request
        self._run(helper, [other, req], barrier)
        self.assertEqual(len(calls), 2)

        helper.note_extend([req])
        self._run(helper, [req], barrier)
        self.assertEqual(len(calls), 3)

        helper.skip_step()
        self._run(helper, [req], barrier)
        self.assertEqual(len(calls), 4)

        req.kv.req_pool_idx = 5
        self._run(helper, [req], barrier)
        self.assertEqual(len(calls), 5)

    def test_seed_reads_the_mirror_after_the_barrier(self):
        """Under overlap the mirror lags one step until the barrier runs."""
        helper = _helper()
        grammar = DeviceFSMGrammar(_toy_fsm())
        logits = torch.zeros(CHAIN, VOCAB)
        helper.begin_decode_step()
        step = helper.plan([_req("r", grammar, 1)])
        helper.mask(
            step,
            logits=logits,
            chain_tokens=torch.tensor([[1, 1, 1, 1]]),
            barrier=lambda: grammar.accept_token(1),  # the previous step's 'a'
        )
        # Row 0 is masked with the state after 'a', where 'b' is legal.
        self.assertEqual(logits[0, 2].item(), 0.0)
        self.assertTrue(torch.isinf(logits[0, 4]))

    def test_full_arena_resets_and_reseeds(self):
        fsm_a, fsm_b = _toy_fsm(), _digits_fsm()
        # Room for one placement at a time.
        need = max(fsm_a.num_real_states, fsm_b.num_real_states) + 2
        helper = _helper(max_states=need + 1, max_edges=64)
        calls = []
        a = _req("a", DeviceFSMGrammar(fsm_a), 1)
        b = _req("b", DeviceFSMGrammar(fsm_b), 2)
        self._run(helper, [a], lambda: calls.append(1))
        epoch = helper.arena.epoch
        self._run(helper, [b], lambda: calls.append(1))
        self.assertEqual(helper.arena.epoch, epoch + 1)
        self.assertIsNone(helper.arena.lookup(fsm_a))
        # Both at once cannot fit: the step takes the host path.
        helper.begin_decode_step()
        self.assertIsNone(helper.plan([a, b]))


class TestArena(CustomTestCase):
    def test_advance_matches_each_grammar(self):
        arena = DeviceFSMArena(
            vocab_size=VOCAB, max_states=64, max_edges=256, device="cpu"
        )
        fsms = [_toy_fsm(), _digits_fsm()]
        placements = [arena.place(f) for f in fsms]
        for fsm, p in zip(fsms, placements):
            for s in range(fsm.num_real_states):
                for t in range(-1, VOCAB + 2):
                    want = fsm.advance_host(s, t)
                    want = (
                        DEAD_STATE if want == fsm.dead_state else p.grammar_state(want)
                    )
                    got = int(
                        arena.advance(
                            torch.tensor([p.grammar_state(s)]), torch.tensor([t])
                        )[0]
                    )
                    self.assertEqual(got, want, (s, t))
        free = arena.advance(torch.tensor([FREE_STATE] * 3), torch.tensor([0, 3, 6]))
        self.assertEqual(free.tolist(), [FREE_STATE] * 3)
        logits = torch.zeros(2, VOCAB)
        arena.mask_logits_(logits, torch.tensor([FREE_STATE, DEAD_STATE]))
        self.assertFalse(torch.isinf(logits).any())

    def test_reasoning_prefix_matches_the_wrapper(self):
        """Reasoning states follow ReasonerGrammarObject: no mask while thinking,
        the terminator's KMP matcher, then the grammar from its start."""
        rng = random.Random(3)
        arena = DeviceFSMArena(
            vocab_size=VOCAB, max_states=64, max_edges=256, device="cpu"
        )
        terminator = (THINK_END, 4, THINK_END)
        for _ in range(50):
            wrapper = _reasoner(DeviceFSMGrammar(_toy_fsm()), terminator)
            placement = arena.place(wrapper.grammar.fsm, terminator)
            state = torch.tensor([host_global_state(wrapper, placement)])
            for _ in range(12):
                logits = torch.zeros(1, VOCAB)
                arena.mask_logits_(logits, state)
                allowed = [t for t in range(VOCAB) if logits[0, t] == 0]
                if wrapper.thinking_match() is not None:
                    self.assertEqual(allowed, list(range(VOCAB)))
                    t = rng.choice([THINK_END, THINK_END, 4, 1, 2])
                else:
                    if not allowed or wrapper.is_terminated():
                        break
                    t = rng.choice(allowed)
                wrapper.accept_token(t)
                state = arena.advance(state, torch.tensor([t]))
                self.assertEqual(int(state[0]), host_global_state(wrapper, placement))

    def test_reset_bumps_epoch_and_frees_capacity(self):
        fsm = _toy_fsm()
        arena = DeviceFSMArena(
            vocab_size=VOCAB,
            max_states=2 + fsm.num_real_states,
            max_edges=64,
            device="cpu",
        )
        self.assertIsNotNone(arena.place(fsm))
        self.assertIsNone(arena.place(_digits_fsm()))
        arena.reset()
        self.assertEqual(arena.epoch, 1)
        self.assertIsNotNone(arena.place(_digits_fsm()))
        # The freed key range must not answer for the old grammar's states.
        self.assertEqual(arena.num_edges, _digits_fsm().num_edges)

    def test_repr_has_no_addresses(self):
        arena = DeviceFSMArena(
            vocab_size=VOCAB, max_states=64, max_edges=256, device="cpu"
        )
        arena.place(_toy_fsm())
        self.assertNotIn("0x", repr(arena))


if __name__ == "__main__":
    unittest.main()
