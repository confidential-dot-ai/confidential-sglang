"""The PD prefill start deadline (SGLANG_PREFILL_ADMIT_DEADLINE_S).

`_prefill_admit_aborts` is bookkeeping over token counts and timestamps, so it
is driven directly on a stand-in scheduler: no model, no GPU.
"""

import asyncio
import time
import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest import mock

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation import prefill as disagg_prefill
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.entrypoints.openai.serving_base import (
    prefetch_first_chunk,
    validation_event,
)
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    PrefillStartedReq,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import (
    Scheduler,
    _parse_admit_curve,
    hrrn_overtakes,
    prefill_admit_deadline,
    prefill_admit_work_s,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# OpenRouter uncached first-token averages, DeepSeek-V4.1-Flash-1017 (the 1M plans' deadline curve).
_OPENROUTER = (
    "1000:0.51,10000:0.62,30000:0.78,50000:1.30,100000:1.82,"
    "200000:3.74,300000:6.41,500000:10.16,750000:13.83,1000000:30.38"
)


def _req(rid, uncached, arrived, state="new", prompt=None, fill=None, deadline=30.0):
    return SimpleNamespace(
        rid=rid,
        admit_uncached=uncached,
        admit_deadline=deadline,
        admit_t=arrived,
        admit_state=state,
        origin_input_ids=[0] * (prompt or uncached),
        extend_end=fill,
        prefix_len=0,
    )


class _Sched(SimpleNamespace):
    _prefill_admit_note = Scheduler._prefill_admit_note
    _prefill_admit_rate = Scheduler._prefill_admit_rate
    _prefill_admit_aborts = Scheduler._prefill_admit_aborts
    _prefill_admit_next_pass = Scheduler._prefill_admit_next_pass
    _prefill_start_notify = Scheduler._prefill_start_notify
    _prefill_start_mark = Scheduler._prefill_start_mark
    _poll_timeout_aborts = Scheduler._poll_timeout_aborts


class _ToTokenizer:
    def __init__(self):
        self.sent = []

    def send_output(self, output, recv_obj=None):
        self.sent.append(output)


def _sched(bootstrap=(), waiting=(), chunked=None, counter=0, policy="fcfs"):
    return _Sched(
        rust_server=None,
        ipc_channels=SimpleNamespace(send_to_tokenizer=_ToTokenizer()),
        schedule_policy=policy,
        chunked_prefill_size=12288,
        page_size=64,
        disagg_prefill_bootstrap_queue=SimpleNamespace(queue=list(bootstrap)),
        waiting_queue=list(waiting),
        chunked_req=chunked,
        processed_tokens_counter=counter,
        _admit_rate_state=None,
        admit_pass=0,
    )


def _poll(sched):
    return sched._prefill_admit_aborts()


class TestPrefillAdmitDeadline(CustomTestCase):
    def setUp(self):
        self._envs = [
            envs.SGLANG_PREFILL_ADMIT_DEADLINE_S.override(30.0),
            envs.SGLANG_PREFILL_ADMIT_MARGIN_S.override(2.0),
            envs.SGLANG_PREFILL_ADMIT_INIT_TOK_S.override(10000.0),
            envs.SGLANG_PREFILL_ADMIT_MIN_TOK_S.override(1000.0),
            envs.SGLANG_PREFILL_ADMIT_TTFT_CURVE.override(""),
        ]
        for e in self._envs:
            e.__enter__()

    def tearDown(self):
        for e in reversed(self._envs):
            e.__exit__(None, None, None)

    def test_disabled_by_default(self):
        with envs.SGLANG_PREFILL_ADMIT_DEADLINE_S.override(-1):
            now = time.perf_counter()
            s = _sched(bootstrap=[_req("a", 10**6, now), _req("b", 10**6, now)])
            self.assertEqual(_poll(s), [])

    def test_lone_request_admitted_whatever_its_size(self):
        now = time.perf_counter()
        r = _req("big", 10**7, now)
        self.assertEqual(_poll(_sched(bootstrap=[r])), [])
        self.assertEqual(r.admit_state, "admitted")

    def test_refuses_what_cannot_start_in_time_with_429(self):
        # 10K tok/s: 200K tokens = 20 s each. The first fits, the second would
        # end at 40 s + margin and is refused, the third (small) still fits.
        now = time.perf_counter()
        a, b, c = (
            _req("a", 200_000, now),
            _req("b", 200_000, now + 0.001),
            _req("c", 10_000, now + 0.002),
        )
        aborts = _poll(_sched(bootstrap=[a, b, c]))
        self.assertEqual([x.rid for x in aborts], ["b"])
        reason = aborts[0].finished_reason
        self.assertEqual(reason["status_code"], HTTPStatus.TOO_MANY_REQUESTS)
        self.assertEqual(
            (a.admit_state, b.admit_state, c.admit_state),
            ("admitted", "refused", "admitted"),
        )
        # A refused request is not refused twice, and adds nothing ahead.
        d = _req("d", 50_000, now + 0.003)
        self.assertEqual(_poll(_sched(bootstrap=[a, b, c], waiting=[d])), [])

    def test_started_requests_are_reported_once_and_refused_ones_never(self):
        now = time.perf_counter()
        a, b, c = (
            _req("a", 200_000, now),
            _req("b", 200_000, now + 0.001),
            _req("c", 10_000, now + 0.002),
        )
        s = _sched(bootstrap=[a, b, c])
        _poll(s)
        sent = s.ipc_channels.send_to_tokenizer.sent
        self.assertEqual(sent, [])  # admission alone does not release a stream
        s._prefill_start_mark([a, b, c])
        s._prefill_start_mark([a, c])  # later chunks of the same requests
        self.assertTrue(all(isinstance(m, PrefillStartedReq) for m in sent))
        self.assertEqual([m.rid for m in sent], ["a", "c"])
        self.assertEqual((a.admit_state, b.admit_state), ("started", "refused"))

    def test_started_request_back_in_the_queue_is_still_work_ahead(self):
        # 10K tok/s: a started 200K prompt requeued (preempted) is 20 s ahead.
        now = time.perf_counter()
        a = _req("a", 200_000, now, state="started")
        b = _req("b", 200_000, now + 0.001)
        aborts = _poll(_sched(waiting=[a], bootstrap=[b]))
        self.assertEqual([x.rid for x in aborts], ["b"])

    def test_rate_scale_slows_the_estimate(self):
        # 10K tok/s halved: the second 100K prompt ends at 40 s + margin, past 30 s.
        now = time.perf_counter()
        a, b = _req("a", 100_000, now), _req("b", 100_000, now + 0.001)
        self.assertEqual(_poll(_sched(bootstrap=[a, b])), [])
        with envs.SGLANG_PREFILL_ADMIT_RATE_SCALE.override(0.5):
            a2, b2 = _req("a2", 100_000, now), _req("b2", 100_000, now + 0.001)
            aborts = _poll(_sched(bootstrap=[a2, b2]))
        self.assertEqual([x.rid for x in aborts], ["b2"])

    def test_counts_admitted_work_in_both_queues_and_the_chunk(self):
        now = time.perf_counter()
        chunk = _req(
            "ch", 100_000, now - 5, state="admitted", prompt=150_000, fill=50_000
        )
        queued = _req("q", 100_000, now - 4, state="admitted")
        new = _req("n", 60_000, now)
        # ahead = 100K left in the chunk + 100K queued = 20 s; + 6 s + 2 s = 28 s.
        self.assertEqual(_poll(_sched(waiting=[queued, new], chunked=chunk)), [])
        late = _req("l", 30_000, now)
        # Now 26 s ahead + 3 s + 2 s = 31 s.
        aborts = _poll(_sched(waiting=[queued, new, late], chunked=chunk))
        self.assertEqual([x.rid for x in aborts], ["l"])

    def test_hrrn_short_request_waits_only_for_smaller_work(self):
        # HRRN serves smaller prefills first: a 5K request behind 400K of
        # admitted 200K prompts starts at once there, while FCFS refuses it.
        now = time.perf_counter()

        def queue():
            return [
                _req("a", 200_000, now - 3, state="admitted"),
                _req("b", 200_000, now - 2, state="admitted"),
                _req("s", 5_000, now),
            ]

        self.assertEqual(_poll(_sched(bootstrap=queue(), policy="hrrn")), [])
        aborts = _poll(_sched(bootstrap=queue(), policy="fcfs"))
        self.assertEqual([x.rid for x in aborts], ["s"])

    def test_hrrn_short_request_passes_a_chunking_prompt_after_one_chunk(self):
        now = time.perf_counter()
        chunk = _req(
            "ch", 900_000, now - 5, state="admitted", prompt=900_000, fill=12_288
        )
        short = _req("s", 2_000, now, deadline=4.0)
        self.assertEqual(
            _poll(_sched(waiting=[short], chunked=chunk, policy="hrrn")), []
        )
        short2 = _req("s2", 2_000, now, deadline=4.0)
        aborts = _poll(_sched(waiting=[short2], chunked=chunk, policy="fcfs"))
        self.assertEqual([x.rid for x in aborts], ["s2"])

    def test_hrrn_near_equal_prompt_waits_out_the_running_and_queued_ones(self):
        # A 1M prompt passes neither a running nor a queued one of nearly its size:
        # HRRN ages the earlier one ahead, and the chunk reservation ends at once.
        # Counting either as one chunk stacked three 1M prompts on one prefill.
        now = time.perf_counter()
        running = _req("a", 10**6, now - 6, state="admitted", prompt=1_028_328)
        running.prefix_len = 100_000
        queued = _req("b", 1_028_324, now - 2, state="admitted")
        new = _req("d", 1_028_322, now)
        with envs.SGLANG_PREFILL_ADMIT_MARGIN_S.override(0.3):
            s = _sched(waiting=[queued, new], chunked=running, policy="hrrn")
            s._admit_rate_state = {
                "t": now,
                "tok": 0,
                "busy": True,
                "acc_s": 0.0,
                "acc_tok": 0,
                "rate": 38_000.0,
                "log_t": now,
            }
            self.assertEqual([x.rid for x in _poll(s)], ["d"])
        # A short prompt still overtakes the queued 1M one that has waited.
        self.assertTrue(
            hrrn_overtakes(
                own=10_000, queued=1_028_324, queued_waited=76_000, before_start=12_288
            )
        )
        self.assertFalse(
            hrrn_overtakes(
                own=1_028_322,
                queued=1_028_324,
                queued_waited=76_000,
                before_start=928_328,
            )
        )

    def test_running_prompt_counts_only_what_is_left(self):
        # Between rounds extend_end is None; prefix_len holds the progress.
        now = time.perf_counter()
        running = _req("a", 10**6, now - 90, state="admitted", prompt=10**6)
        running.prefix_len = 900_000
        new = _req("n", 150_000, now)
        # 100K left + 150K at 10K tok/s + 2 s margin = 27 s, inside 30 s.
        self.assertEqual(_poll(_sched(waiting=[new], chunked=running)), [])

    def test_deadline_follows_the_curve_within_its_bounds(self):
        curve = "1000:0.5,100000:2,1000000:30"
        with envs.SGLANG_PREFILL_ADMIT_TTFT_CURVE.override(curve):
            # 2x slack, at least 2 s, at most 30 s; linear between points.
            self.assertAlmostEqual(prefill_admit_deadline(500), 2.0)
            self.assertAlmostEqual(prefill_admit_deadline(100_000), 4.0)
            self.assertAlmostEqual(prefill_admit_deadline(550_000), 30.0)
            self.assertAlmostEqual(prefill_admit_deadline(325_000), 2 * 9.0)
        self.assertAlmostEqual(prefill_admit_deadline(10), 30.0)  # no curve: flat cap

    def test_uncached_basis_reads_the_curve_at_own_work_plus_a_queue_tolerance(self):
        curve = "1000:0.5,100000:2,1000000:30"
        with envs.SGLANG_PREFILL_ADMIT_TTFT_CURVE.override(curve):
            # The default basis ignores the uncached count.
            self.assertAlmostEqual(prefill_admit_deadline(100_000, 1_000), 4.0)
            with envs.SGLANG_PREFILL_ADMIT_DEADLINE_BASIS.override("uncached"):
                # A long, mostly cached turn: 2 x curve(1000) + 5 s, not 2 x curve(100K).
                self.assertAlmostEqual(prefill_admit_deadline(100_000, 1_000), 6.0)
                # A big miss keeps its own time plus the tolerance, within the cap.
                self.assertAlmostEqual(prefill_admit_deadline(100_000, 100_000), 9.0)
                self.assertAlmostEqual(prefill_admit_deadline(10**6, 10**6), 30.0)
                # Unknown uncached count: the prompt basis, as before.
                self.assertAlmostEqual(prefill_admit_deadline(100_000), 4.0)
                with envs.SGLANG_PREFILL_ADMIT_QUEUE_TOLERANCE_S.override(0.0):
                    self.assertAlmostEqual(prefill_admit_deadline(100_000, 1_000), 2.0)
            with (
                envs.SGLANG_PREFILL_ADMIT_DEADLINE_BASIS.override("tokens"),
                self.assertRaisesRegex(ValueError, "prompt or uncached"),
            ):
                prefill_admit_deadline(100_000, 1_000)

    def test_uncached_basis_admits_a_short_request_behind_moderate_work(self):
        # 10K tok/s, 2 s margin: 30K tokens ahead put a 2K request at ~5.2 s. The
        # 2 s floor of the prompt basis refuses it; the uncached basis (2 x
        # curve(2K) + 5 s, about 6 s) admits it.
        curve = _OPENROUTER
        now = time.perf_counter()
        for basis, refused in (("prompt", ["s"]), ("uncached", [])):
            with (
                self.subTest(basis=basis),
                envs.SGLANG_PREFILL_ADMIT_TTFT_CURVE.override(curve),
                envs.SGLANG_PREFILL_ADMIT_DEADLINE_BASIS.override(basis),
            ):
                ahead = _req("a", 30_000, now, state="admitted")
                short = _req(
                    "s", 2_000, now, deadline=prefill_admit_deadline(2_000, 2_000)
                )
                aborts = _poll(_sched(waiting=[ahead], bootstrap=[short]))
                self.assertEqual([x.rid for x in aborts], refused)

    def test_note_prices_the_deadline_from_the_cache_match(self):
        # A 165K turn with 157K cached: the note's deadline uses the 8K uncached.
        def real(rid, n):
            params = SamplingParams(max_new_tokens=8)
            params.normalize(None)
            return Req(rid, "", array("q", range(n)), params, bootstrap_host="10.0.0.2")

        sched = _sched()
        sched.tree_cache = SimpleNamespace(
            match_prefix=lambda params: SimpleNamespace(device_prefix_len=157_000)
        )
        with (
            envs.SGLANG_PREFILL_ADMIT_TTFT_CURVE.override(_OPENROUTER),
            envs.SGLANG_PREFILL_ADMIT_DEADLINE_BASIS.override("uncached"),
            mock.patch(
                "sglang.srt.managers.scheduler._req_radix_key",
                lambda cache, req, tokens: tokens,
            ),
        ):
            r = real("turn", 165_000)
            sched._prefill_admit_note(r, False)
            expected = prefill_admit_deadline(165_000, 8_000)
        self.assertEqual(r.admit_uncached, 8_000)
        self.assertAlmostEqual(r.admit_deadline, expected)
        self.assertAlmostEqual(r.admit_deadline, 2 * (0.51 + 0.11 * 7 / 9) + 5.0)

    def test_real_requests_carry_every_field_the_check_reads(self):
        # The check reads Req fields directly; a stand-in with a field Req lacks
        # (as fill_ids once was) hides an AttributeError on the scheduler loop.
        def real(rid, n):
            params = SamplingParams(max_new_tokens=8)
            params.normalize(None)
            return Req(rid, "", array("q", range(n)), params)

        now = time.perf_counter()
        unjudged = real("u", 50_000)
        self.assertIsNone(unjudged.admit_state)
        chunked = real("ch", 400_000)
        chunked.admit_state, chunked.admit_uncached = "admitted", 400_000
        chunked.extend_end = 12_288
        new = real("n", 300_000)
        new.admit_state, new.admit_uncached = "new", 300_000
        new.admit_t, new.admit_deadline = now, 30.0
        aborts = _poll(_sched(bootstrap=[unjudged, new], chunked=chunked))
        # 388K left in the chunk + 300K at 10K tok/s is far past 30 s.
        self.assertEqual([x.rid for x in aborts], ["n"])

    def test_server_warmup_is_never_refused(self):
        # The startup warmup's requests (fake bootstrap) were refused when a cold
        # first step held them past the 2 s floor, and the 429 failed startup.
        def real(rid, n, host=None):
            params = SamplingParams(max_new_tokens=8)
            params.normalize(None)
            return Req(rid, "", array("q", range(n)), params, bootstrap_host=host)

        sched = _sched()
        ahead = real("ahead", 65)
        warmup = real("warmup", 66, host=FAKE_BOOTSTRAP_HOST)
        client = real("client", 66, host="10.0.0.2")
        for r in (ahead, warmup, client):
            sched._prefill_admit_note(r, False)
        self.assertIsNone(warmup.admit_state)
        self.assertEqual(client.admit_state, "new")
        now = time.perf_counter()
        ahead.admit_state, ahead.admit_t = "admitted", now - 3.0
        for r in (warmup, client):
            r.admit_t, r.admit_deadline = now - 2.7, 2.0
        sched.disagg_prefill_bootstrap_queue.queue = [ahead, warmup, client]
        self.assertEqual([x.rid for x in _poll(sched)], ["client"])

    def test_prompt_too_big_for_a_step_waits_out_a_chunking_1m_prompt(self):
        # One prompt chunks at a time, so a waiting prompt runs beside a chunking
        # one only if it fits whole in the step's room (8192 less the 25% chunk
        # share). A larger one was admitted as if it ran alongside, then waited
        # out the whole 1M prompt and hit the waiting timeout.
        b300 = (
            "1000:0.20,10000:0.34,30000:0.71,50000:1.06,100000:2.26,"
            "200000:4.30,300000:6.05,500000:11.4,750000:21.5,1000000:27.8"
        )
        now = time.perf_counter()

        def poll(rid, uncached):
            chunk = _req(
                "ch", 10**6, now - 15, state="admitted", prompt=10**6, fill=100_000
            )
            new = _req(rid, uncached, now, deadline=prefill_admit_deadline(uncached))
            s = _sched(waiting=[new], chunked=chunk, policy="hrrn")
            s.chunked_prefill_size = 8192
            s._admit_rate_state = {
                "t": now,
                "tok": 0,
                "busy": True,
                "acc_s": 0.0,
                "acc_tok": 0,
                "rate": 25_000.0,
                "log_t": now,
            }
            return [x.rid for x in _poll(s)]

        with (
            envs.SGLANG_PREFILL_ADMIT_MARGIN_S.override(0.3),
            envs.SGLANG_PREFILL_ADMIT_TTFT_CURVE.override(_OPENROUTER),
            envs.SGLANG_PREFILL_ADMIT_RATE_SCALE.override(0.5),
        ):
            self.assertEqual(poll("fits", 6_000), [])
            self.assertEqual(poll("too-big", 8_000), ["too-big"])
            with envs.SGLANG_PREFILL_ADMIT_COST_CURVE.override(b300):
                self.assertEqual(poll("fits-cost", 6_000), [])
                self.assertEqual(poll("too-big-cost", 36_000), ["too-big-cost"])

    def test_alone_means_nothing_else_queued_or_chunking(self):
        # Work the admitted list does not hold (a prompt never judged, like the
        # warmup's, or one queued unjudged) still makes a long prompt wait.
        now = time.perf_counter()
        unjudged = _req("u", 10**6, now - 5, state=None, prompt=10**6, fill=8192)
        new = _req("n", 10**6, now)
        aborts = _poll(_sched(waiting=[new], chunked=unjudged, policy="hrrn"))
        self.assertEqual([x.rid for x in aborts], ["n"])
        queued = _req("q", 10**6, now - 1, state=None)
        new2 = _req("n2", 10**6, now)
        aborts = _poll(_sched(waiting=[queued, new2], policy="hrrn"))
        self.assertEqual([x.rid for x in aborts], ["n2"])

    def test_bootstrap_queue_holds_a_request_until_admission_judged_it(self):
        # Admission judges at the start of a pass, before that pass's requests
        # arrive; a request that left the bootstrap queue in its arrival pass
        # started prefilling unjudged, so a second 1M prompt arriving with it
        # was admitted as if alone and waited behind it.
        def real(rid, n):
            params = SamplingParams(max_new_tokens=8)
            params.normalize(None)
            return Req(rid, "", array("q", range(n)), params, bootstrap_host="10.0.0.2")

        sched = _sched(policy="hrrn")
        bootstrap = IndexedReqList(ListKind.PD_BOOTSTRAP)
        waiting = IndexedReqList(ListKind.WAITING)
        sched.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=bootstrap)
        sched.waiting_queue = waiting
        queue = SimpleNamespace(
            queue=bootstrap,
            pp_size=1,
            scheduler=SimpleNamespace(
                admit_pass=0,
                attn_cp_cpu_group=None,
                attn_tp_cpu_group=None,
                processed_tokens_counter=0,
            ),
            can_prefill_before_bootstrap=lambda req: True,
            ensure_metadata_buffer=lambda req: True,
            scheduler_stage_metrics=None,
        )

        def ingest_pass(new):
            # Scheduler.ingest_requests: count the pass, judge, then note arrivals.
            sched._prefill_admit_next_pass()
            queue.scheduler.admit_pass = sched.admit_pass
            refused = {a.rid for a in sched._prefill_admit_aborts()}
            bootstrap.leave([r for r in bootstrap if r.rid in refused])
            for r in new:
                sched._prefill_admit_note(r, False)
                move([r], bootstrap)
            with mock.patch.object(
                disagg_prefill,
                "poll_and_all_reduce_attn_cp_tp_group",
                lambda senders, *a: [KVPoll.Bootstrapping] * len(senders),
            ):
                moved = disagg_prefill.PrefillBootstrapQueue.move_bootstrapped(
                    queue, waiting
                )
            return [r.rid for r in moved], refused

        first, second = real("a", 10**6), real("b", 10**6)
        self.assertEqual(ingest_pass([first, second]), ([], set()))
        self.assertEqual(ingest_pass([]), (["a"], {"b"}))
        self.assertEqual([r.rid for r in waiting], ["a"])

        warmup = real("warmup", 66)
        warmup.bootstrap_host = FAKE_BOOTSTRAP_HOST
        self.assertEqual(ingest_pass([warmup]), (["warmup"], set()))

    def test_cost_curve_prices_queued_long_prompts_by_size(self):
        # Each prompt costs its curve time less the first point (per-pass overhead),
        # and the overhead is paid once: three 240K prompts are ~14.6 s, not 15.
        curve = "1000:0.20,10000:0.34,200000:4.30,300000:6.05"

        def work(queued):
            return prefill_admit_work_s(
                curve=_parse_admit_curve(curve),
                queued=queued,
                chunk_done=0,
                chunk_ahead=0,
                shares_steps=False,
            )

        self.assertAlmostEqual(work([240_000] * 3), 0.2 + 3 * (5.0 - 0.2), places=2)
        self.assertAlmostEqual(work([10_000, 10_000]), 0.2 + 2 * 0.14, places=3)
        # Sharing steps with a chunking prompt slows queued work by 1 / (1 - 0.25);
        # the chunk ahead adds its own slice of the curve.
        shared = prefill_admit_work_s(
            curve=_parse_admit_curve(curve),
            queued=[10_000],
            chunk_done=200_000,
            chunk_ahead=10_000,
            shares_steps=True,
        )
        self.assertAlmostEqual(shared, 0.34 / 0.75 + 0.175, places=3)

    def test_time_already_waited_counts(self):
        now = time.perf_counter()
        ahead = _req("a", 10_000, now - 28, state="admitted")
        old = _req("o", 10_000, now - 27)  # 27 s since arrival + 2 s + 2 s
        aborts = _poll(_sched(bootstrap=[ahead, old]))
        self.assertEqual([x.rid for x in aborts], ["o"])

    def test_rate_is_measured_while_busy(self):
        now = time.perf_counter()
        s = _sched(waiting=[_req("w", 1, now, state="admitted")], counter=0)
        _poll(s)  # busy from here
        s._admit_rate_state["t"] -= 4.0  # 4 s later, 200K tokens done
        s.processed_tokens_counter = 200_000
        _poll(s)
        self.assertAlmostEqual(s._admit_rate_state["rate"], 50_000, delta=500)


class _TokenizerSide(SimpleNamespace):
    _waits_for_prefill_start = TokenizerManager._waits_for_prefill_start
    _handle_prefill_started = TokenizerManager._handle_prefill_started


class TestStreamWaitsForPrefillStart(CustomTestCase):
    """A PD prefill stream answers HTTP 200 only once its prefill started, so a
    429 never follows a 200 (it would only end the stream)."""

    def test_started_message_survives_ipc(self):
        sent = PrefillStartedReq(rid="r1", http_worker_ipc="ipc://w")
        got = msgpack_decode(msgpack_encode(sent))
        self.assertIsInstance(got, PrefillStartedReq)
        self.assertEqual((got.rid, got.http_worker_ipc), ("r1", "ipc://w"))

    def test_only_judged_requests_wait(self):
        prefill = _TokenizerSide(disaggregation_mode=DisaggregationMode.PREFILL)
        decode = _TokenizerSide(disaggregation_mode=DisaggregationMode.DECODE)
        real = GenerateReqInput(text="x", bootstrap_host="10.0.0.1")
        warmup = GenerateReqInput(text="x", bootstrap_host=FAKE_BOOTSTRAP_HOST)
        # Admission is off by default.
        self.assertFalse(prefill._waits_for_prefill_start(real))
        with envs.SGLANG_PREFILL_ADMIT_DEADLINE_S.override(30.0):
            self.assertTrue(prefill._waits_for_prefill_start(real))
            self.assertFalse(prefill._waits_for_prefill_start(warmup))
            self.assertFalse(decode._waits_for_prefill_start(real))

    def test_prefill_start_releases_the_stream(self):
        async def scenario():
            obj = SimpleNamespace()
            validated = validation_event(obj)
            tm = _TokenizerSide(rid_to_state={"r1": SimpleNamespace(obj=obj)})

            async def gen():
                await asyncio.sleep(5)
                yield "first token"

            loop = asyncio.get_running_loop()
            loop.call_later(
                0.3, tm._handle_prefill_started, PrefillStartedReq(rid="r1")
            )
            t0 = loop.time()
            first = await prefetch_first_chunk(
                gen(), wait_s=0.05, validated=validated, validated_wait_s=10
            )
            waited = loop.time() - t0
            first.cancel()
            tm._handle_prefill_started(PrefillStartedReq(rid="gone"))
            return validated.is_set(), waited

        is_set, waited = asyncio.run(scenario())
        self.assertTrue(is_set)
        # Not before the start message (0.3 s), then the usual keep-alive wait.
        self.assertGreaterEqual(waited, 0.3)
        self.assertLess(waited, 2.0)


class TestWaitingTimeoutRefusalComesBefore200(CustomTestCase):
    """An admitted request that never started its prefill (a cold server
    compiling kernels) is refused by the waiting timeout as HTTP 429. Its
    stream must not have answered 200 by then, or the 429 only breaks it."""

    def test_admitted_then_timed_out_is_answered_429(self):
        with envs.SGLANG_PREFILL_ADMIT_DEADLINE_S.override(
            30.0
        ), envs.SGLANG_REQ_WAITING_TIMEOUT.override(60.0):
            now = time.perf_counter()
            r = _req("r1", 10_000, now)
            r.time_stats = SimpleNamespace(wait_queue_entry_time=now - 61.0)
            s = _sched(waiting=[r])
            self.assertEqual(_poll(s), [])
            self.assertEqual(r.admit_state, "admitted")
            aborts = s._poll_timeout_aborts()
        self.assertEqual([a.rid for a in aborts], ["r1"])
        code = aborts[0].finished_reason["status_code"]
        self.assertEqual(code, HTTPStatus.TOO_MANY_REQUESTS)
        sent = s.ipc_channels.send_to_tokenizer.sent
        self.assertEqual(sent, [])

        serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
        refusal = serving.create_streaming_error_response(
            "Request waiting timeout reached.",
            err_type="TooManyRequests",
            status_code=int(code),
        )

        async def scenario():
            obj = SimpleNamespace()
            validated = validation_event(obj)
            tm = _TokenizerSide(rid_to_state={"r1": SimpleNamespace(obj=obj)})
            for m in sent:
                tm._handle_prefill_started(m)

            async def gen():
                # Well past the keep-alive wait, as at a cold start.
                await asyncio.sleep(0.3)
                yield f"data: {refusal}\n\n"

            return await prefetch_first_chunk(
                gen(), wait_s=0.05, validated=validated, validated_wait_s=10
            )

        first = asyncio.run(scenario())
        self.assertTrue(first.done())  # no 200 + keep-alive was started
        response = serving.error_response_for_first_chunk(first.result())
        self.assertIsNotNone(response)
        self.assertEqual(response.status_code, 429)


if __name__ == "__main__":
    unittest.main()
