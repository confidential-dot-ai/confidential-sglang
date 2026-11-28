# Copyright 2023-2024 SGLang Team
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
"""Tests for SubprocessWatchdog in watchdog.py"""

import multiprocessing as mp
import os
import signal
import tempfile
import threading
import time
import unittest.mock

from sglang.srt.disaggregation import ced_pair_stop
from sglang.srt.utils import watchdog
from sglang.srt.utils.watchdog import SubprocessWatchdog
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="stage-b-test-cpu-intel")


def healthy_worker():
    time.sleep(10)


def crashing_worker():
    os._exit(1)


def slow_crash_worker(delay: float = 0.5):
    time.sleep(delay)
    os._exit(42)


def noop_worker():
    pass


class TestSubprocessWatchdog(CustomTestCase):
    def setUp(self):
        self.sigquit_triggered = threading.Event()
        self._procs = []
        self._monitor = None

        original_kill = os.kill

        def mock_kill(pid, sig):
            if sig == signal.SIGQUIT:
                self.sigquit_triggered.set()
            else:
                original_kill(pid, sig)

        self._patcher = unittest.mock.patch("os.kill", side_effect=mock_kill)
        self._patcher.start()
        # A crash leaves the server's stop marker: keep it out of /dev/shm.
        self._marker_dir = tempfile.TemporaryDirectory()
        self._marker_patcher = unittest.mock.patch.object(
            ced_pair_stop, "_marker_dir", return_value=self._marker_dir.name
        )
        self._marker_patcher.start()
        # The real deadline exits the process: only the test that checks it.
        self._arm_patcher = unittest.mock.patch.object(watchdog, "_arm_orderly_exit")
        self._arm_orderly_exit = self._arm_patcher.start()

    def tearDown(self):
        if self._monitor is not None:
            self._monitor.stop()
        self._patcher.stop()
        self._marker_patcher.stop()
        self._arm_patcher.stop()
        self._marker_dir.cleanup()
        for p in self._procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=1)

    def _spawn(self, target, args=()):
        proc = mp.Process(target=target, args=args)
        proc.start()
        self._procs.append(proc)
        return proc

    def _watch(self, procs, names=None, interval=0.1):
        if not isinstance(procs, list):
            procs = [procs]
        self._monitor = SubprocessWatchdog(
            processes=procs,
            process_names=names,
            interval=interval,
        )
        self._monitor.start()
        return self._monitor

    def test_healthy_processes_no_sigquit(self):
        proc = self._spawn(healthy_worker)
        self._watch(proc)
        time.sleep(0.5)
        self.assertFalse(self.sigquit_triggered.is_set())

    def test_crashed_process_triggers_sigquit(self):
        proc = self._spawn(slow_crash_worker, args=(0.2,))
        self._watch(proc)
        self.assertTrue(
            self.sigquit_triggered.wait(timeout=5.0),
            "SIGQUIT was not triggered within timeout",
        )

    def test_immediate_crash_detection(self):
        proc = self._spawn(crashing_worker)
        self._watch(proc, interval=0.05)
        self.assertTrue(
            self.sigquit_triggered.wait(timeout=5.0),
            "Immediate crash was not detected",
        )

    def test_multiple_processes_one_crashes(self):
        healthy = self._spawn(healthy_worker)
        crashing = self._spawn(slow_crash_worker, args=(0.2,))
        self._watch([healthy, crashing], names=["healthy", "crashing"])
        self.assertTrue(
            self.sigquit_triggered.wait(timeout=5.0),
            "Crash was not detected when one of multiple processes crashed",
        )

    def test_empty_processes_list(self):
        self._watch([], interval=0.1)
        time.sleep(0.3)
        self.assertFalse(self.sigquit_triggered.is_set())

    def test_normal_exit_no_sigquit(self):
        proc = self._spawn(noop_worker)
        proc.join(timeout=2)
        self._watch(proc)
        time.sleep(0.3)
        self.assertFalse(
            self.sigquit_triggered.is_set(),
            "SIGQUIT should not be triggered for normal exit (exitcode=0)",
        )

    def test_a_child_stopped_in_an_orderly_stop_is_not_a_crash(self):
        """A deliberate stop must exit 0: the server's orderly stop SIGTERMs its
        children (a detokenizer exits -15) while this watchdog still runs, and
        that exit must not take the crash path or mark the server failed."""
        proc = self._spawn(healthy_worker)
        ced_pair_stop.mark_orderly_stop(os.getpid())
        proc.terminate()
        proc.join(timeout=5)
        monitor = self._watch(proc)
        time.sleep(0.5)
        self.assertEqual(proc.exitcode, -signal.SIGTERM)
        self.assertFalse(self.sigquit_triggered.is_set())
        self.assertIsNone(ced_pair_stop.read_pair_lost(os.getpid()))
        self.assertFalse(monitor._thread.is_alive())

    def test_an_orderly_stop_that_does_not_finish_exits_anyway(self):
        """A server whose schedulers are gone must not outlive its orderly stop
        (a uvicorn worker that never exits kept the supervisor in its join
        until the container was killed): a few seconds after a child exits
        in the stop, the server stops what is left and exits 0, or 3 when it
        was marked failed before the stop."""
        for failed, code in ((False, 0), (True, ced_pair_stop.EXIT_PAIR_LOST)):
            with self.subTest(failed=failed):
                exits, trees = [], []
                done = threading.Event()

                def record_exit(value):
                    exits.append(value)
                    done.set()

                ced_pair_stop.clear_pair_lost(os.getpid())
                if failed:
                    ced_pair_stop.mark_pair_lost(os.getpid(), "decode TP1 raised")
                ced_pair_stop.mark_orderly_stop(os.getpid())
                proc = self._spawn(healthy_worker)
                proc.terminate()
                proc.join(timeout=5)
                with (
                    unittest.mock.patch.object(
                        watchdog, "_arm_orderly_exit", self._arm_patcher.temp_original
                    ),
                    unittest.mock.patch.object(watchdog, "_ORDERLY_EXIT_GRACE_S", 0.2),
                    unittest.mock.patch.object(os, "_exit", side_effect=record_exit),
                    unittest.mock.patch(
                        "sglang.srt.utils.process.kill_process_tree",
                        side_effect=lambda *a, **k: trees.append(k),
                    ),
                ):
                    self._watch(proc)
                    self.assertTrue(done.wait(timeout=5))
                self._monitor.stop()
                self.assertEqual(exits, [code])
                self.assertFalse(trees[0]["include_parent"])

    def test_stop_from_any_thread(self):
        """The main thread, Rust mode's crash-dump grace and the monitor thread
        itself may all stop the watchdog; none of them raises."""
        proc = self._spawn(healthy_worker)
        errors = []
        monitor_threads = []
        stopped_inside = threading.Event()
        monitor = SubprocessWatchdog(processes=[proc], interval=0.05)

        def check_and_stop():
            monitor_threads.append(threading.current_thread())
            try:
                monitor.stop()
            except Exception as e:
                errors.append(e)
            stopped_inside.set()
            return False

        monitor._check_processes = check_and_stop
        self._monitor = monitor
        thread_started = monitor._thread
        monitor.start()
        self.assertIsNone(thread_started)
        self.assertTrue(stopped_inside.wait(5))
        (thread,) = monitor_threads
        outside = [threading.Thread(target=monitor.stop) for _ in range(3)]
        for stopper in outside:
            stopper.start()
        for stopper in outside:
            stopper.join(timeout=5)
        thread.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    import unittest

    unittest.main()
