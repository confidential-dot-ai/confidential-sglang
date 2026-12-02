"""The PD prefill start deadline (SGLANG_PREFILL_ADMIT_DEADLINE_S).

`_prefill_admit_aborts` is bookkeeping over token counts and timestamps, so it
is driven directly on a stand-in scheduler: no model, no GPU.
"""

import time
import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler, prefill_admit_deadline
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid, uncached, arrived, state="new", prompt=None, fill=None, deadline=30.0):
    return SimpleNamespace(
        rid=rid,
        admit_uncached=uncached,
        admit_deadline=deadline,
        admit_t=arrived,
        admit_state=state,
        origin_input_ids=[0] * (prompt or uncached),
        extend_end=fill,
    )


class _Sched(SimpleNamespace):
    _prefill_admit_rate = Scheduler._prefill_admit_rate
    _prefill_admit_aborts = Scheduler._prefill_admit_aborts


def _sched(bootstrap=(), waiting=(), chunked=None, counter=0, policy="fcfs"):
    return _Sched(
        schedule_policy=policy,
        chunked_prefill_size=12288,
        disagg_prefill_bootstrap_queue=SimpleNamespace(queue=list(bootstrap)),
        waiting_queue=list(waiting),
        chunked_req=chunked,
        processed_tokens_counter=counter,
        _admit_rate_state=None,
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
        a, b, c = _req("a", 200_000, now), _req("b", 200_000, now + 0.001), _req(
            "c", 10_000, now + 0.002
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
        chunk = _req("ch", 100_000, now - 5, state="admitted", prompt=150_000, fill=50_000)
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
        chunk = _req("ch", 900_000, now - 5, state="admitted", prompt=900_000, fill=12_288)
        short = _req("s", 2_000, now, deadline=4.0)
        self.assertEqual(_poll(_sched(waiting=[short], chunked=chunk, policy="hrrn")), [])
        short2 = _req("s2", 2_000, now, deadline=4.0)
        aborts = _poll(_sched(waiting=[short2], chunked=chunk, policy="fcfs"))
        self.assertEqual([x.rid for x in aborts], ["s2"])

    def test_deadline_follows_the_curve_within_its_bounds(self):
        curve = "1000:0.5,100000:2,1000000:30"
        with envs.SGLANG_PREFILL_ADMIT_TTFT_CURVE.override(curve):
            # 2x slack, at least 2 s, at most 30 s; linear between points.
            self.assertAlmostEqual(prefill_admit_deadline(500), 2.0)
            self.assertAlmostEqual(prefill_admit_deadline(100_000), 4.0)
            self.assertAlmostEqual(prefill_admit_deadline(550_000), 30.0)
            self.assertAlmostEqual(prefill_admit_deadline(325_000), 2 * 9.0)
        self.assertAlmostEqual(prefill_admit_deadline(10), 30.0)  # no curve: flat cap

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


if __name__ == "__main__":
    unittest.main()
