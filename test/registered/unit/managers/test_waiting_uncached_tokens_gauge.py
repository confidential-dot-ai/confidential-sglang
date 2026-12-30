"""PD prefill exports the uncached prompt tokens it has waiting
(sglang:num_waiting_uncached_tokens), the value /v1/loads reports."""

import unittest
from types import SimpleNamespace

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _reporter(mode, waiting_uncached):
    reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
    lists = {kind: [] for kind in ListKind}
    reporter.scheduler = SimpleNamespace(
        request_lists=lambda: lists,
        disaggregation_mode=mode,
        load_inquirer=SimpleNamespace(
            get_num_waiting_uncached_tokens=lambda: waiting_uncached
        ),
    )
    reporter.stats = SchedulerStats()
    return reporter


class TestWaitingUncachedTokensStat(CustomTestCase):
    def test_prefill_reports_its_waiting_uncached_tokens(self):
        reporter = _reporter(DisaggregationMode.PREFILL, 123_456)
        reporter._update_queue_stats(priority_enabled=False)
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 123_456)

    def test_other_roles_leave_it_at_zero(self):
        for mode in (DisaggregationMode.DECODE, DisaggregationMode.NULL):
            reporter = _reporter(mode, 999)
            reporter._update_queue_stats(priority_enabled=False)
            self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 0)


if __name__ == "__main__":
    unittest.main()
