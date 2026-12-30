"""Exercise code-only capture with real processes and a real signal dump."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'confidential/helpers'))
import pair_supervisor as pair
from pair_diagnostics import StackSnapshots

PUBLIC_FILE = '/opt/sglang/python/sglang/srt/layers/public_fixture.py'
PUBLIC_LABEL = 'sglang/srt/layers/public_fixture.py'
CHILD = r'''
import importlib.util, os, signal, sys, time
from pathlib import Path
delayed = sys.argv[4] == 'delay'
if delayed: signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR2})
spec=importlib.util.spec_from_file_location('progress',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
os.environ['SGLANG_PAIR_ROLE']='decode'
os.environ['SGLANG_PAIR_RUN_DIR']=sys.argv[2]
module.initialize(0)
secret_prompt='PRIVATE_PROMPT_TEXT'
secret_response='PRIVATE_RESPONSE_TEXT'
credential='PRIVATE_API_CREDENTIAL'
request_id='PRIVATE_CLIENT_REQUEST_ID'
source='def PRIVATE_FUNCTION_NAME():\n local_value="PRIVATE_LOCAL_VALUE"\n ready.write_text("ready")\n if delayed:\n  time.sleep(0.3)\n  signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR2})\n while True: time.sleep(0.01)\n'
namespace={'time':time,'ready':Path(sys.argv[2])/'fixture.ready','delayed':delayed,'signal':signal}
exec(compile(source,sys.argv[3],'exec'),namespace)
exec(compile('PRIVATE_FUNCTION_NAME()', '/PRIVATE_FILENAME_SECRET.py', 'exec'),namespace)
'''


def retried(test):
    """Run a timing-sensitive snapshot test up to 3 times. Its budgets are real time (SNAPSHOT_SECONDS),
    and a CI runner busy with parallel image builds can miss one; a privacy assertion fails every attempt."""
    def run(self):
        for attempt in range(3):
            try:
                return test(self)
            except AssertionError:
                if attempt == 2:
                    raise
    run.__name__ = test.__name__
    return run


class SnapshotPrivacyTests(unittest.TestCase):
    def check_snapshot(self, stopped=False, delayed=False):
        fork = Path(os.environ.get('SGLANG_FORK_ROOT', str(Path(__file__).resolve().parents[3])))
        progress = fork / 'python/sglang/srt/utils/pair_progress.py'
        self.assertTrue(progress.is_file(), 'set SGLANG_FORK_ROOT to the tested fork')
        output, errors = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            pair.CODE_LOCATIONS.add(PUBLIC_LABEL)
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                snapshots = StackSnapshots(directory, [('decode', 0)], pair.emit,
                                           catalog={PUBLIC_FILE: PUBLIC_LABEL})
                child = subprocess.Popen([sys.executable, '-c', CHILD, str(progress), directory, PUBLIC_FILE,
                                          'delay' if delayed else 'normal'],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    # The child starts Python and imports pair_progress: slow on a loaded runner.
                    deadline = time.monotonic() + 30
                    while ('decode', 0) not in snapshots.peers or not (Path(directory)/'fixture.ready').is_file():
                        self.assertIsNone(child.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)
                    if stopped:
                        os.kill(child.pid, signal.SIGSTOP)
                    requested = time.monotonic()
                    snapshots.request({('decode', 0): child.pid})
                    deadline = time.monotonic() + 15
                    while 'stack_dump_' not in output.getvalue():
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)
                    self.elapsed = time.monotonic() - requested
                finally:
                    if stopped:
                        os.kill(child.pid, signal.SIGCONT)
                    child.terminate()
                    child.wait(timeout=3)
                    snapshots.close()
                    pair.CODE_LOCATIONS.discard(PUBLIC_LABEL)
        raw = output.getvalue() + errors.getvalue()
        for value in ('PRIVATE_PROMPT_TEXT', 'PRIVATE_RESPONSE_TEXT', 'PRIVATE_API_CREDENTIAL',
                      'PRIVATE_CLIENT_REQUEST_ID', 'PRIVATE_LOCAL_VALUE', 'PRIVATE_FILENAME_SECRET',
                      'PRIVATE_FUNCTION_NAME'):
            self.assertNotIn(value, raw)
        self.assertEqual('', errors.getvalue())
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertLessEqual(len(rows), 130)
        return rows

    @retried
    def test_real_faulthandler_exports_only_reviewed_locations(self):
        rows = self.check_snapshot()
        frames = [row for row in rows if row['event'] == 'stack_frame']
        self.assertTrue(frames, json.dumps(rows))
        self.assertTrue(all(row['location'] == PUBLIC_LABEL for row in frames))
        self.assertTrue(all(set(row) == {'timestamp_ns','run_id','source_revision','event','role','rank','thread','frame','location','line'} for row in frames))
        summary = next(row for row in rows if row['event'] == 'stack_dump_complete')
        self.assertGreater(summary['rejected'], 0)

    @retried
    def test_unresponsive_process_does_not_block_snapshot_deadline(self):
        rows = self.check_snapshot(stopped=True)
        # From the request: the snapshot budget, not the child's start-up.
        self.assertLess(self.elapsed, 4)
        self.assertTrue(any(row['event'] == 'stack_dump_unavailable' for row in rows))

    @retried
    def test_delayed_signal_still_provides_code_frames_within_capture_budget(self):
        rows = self.check_snapshot(delayed=True)
        self.assertTrue(any(row['event'] == 'stack_frame' for row in rows), json.dumps(rows))

    def test_unapproved_location_cannot_enter_log_schema(self):
        record={'event':'stack_frame','role':'decode','rank':0,'location':'PRIVATE_PROMPT_TEXT','line':1}
        self.assertIsNone(pair.reviewed_event(record))
        for value in ('PRIVATE_API_CREDENTIAL', True, float('nan'), {}, []):
            record['location']=PUBLIC_LABEL
            record['line']=value
            self.assertIsNone(pair.reviewed_event(record))

    def test_slow_step_sample_respects_cooldown_and_does_not_block_fatal_request(self):
        from pair_diagnostics import SNAPSHOT_SECONDS
        emitted = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snap = StackSnapshots(root, [('prefill', 0), ('decode', 0)],
                                  lambda event, role='pair', **fields: emitted.append({'event': event, 'role': role, **fields}),
                                  catalog={})
            try:
                # Non-fatal sample targets decode only and skips NCCL unavailable noise.
                self.assertTrue(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1000.0))
                # Active sample or cooldown rejects a second sample.
                self.assertFalse(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1001.0))
                time.sleep(SNAPSHOT_SECONDS + 0.3)
                self.assertFalse(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1100.0))
                # Sample emitted decode only, no prefill and no nccl_snapshot_unavailable.
                self.assertEqual([r['role'] for r in emitted], ['decode'])
                self.assertFalse(any(r['event'] == 'nccl_snapshot_unavailable' for r in emitted))
                # After cooldown, a second sample is allowed.
                emitted.clear()
                self.assertTrue(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1301.0))
                time.sleep(SNAPSHOT_SECONDS + 0.3)
                self.assertEqual([r['role'] for r in emitted], ['decode'])
                # Fatal request() still runs even after samples.
                emitted.clear()
                snap.request({})
                time.sleep(SNAPSHOT_SECONDS + 0.3)
                self.assertTrue(any(r['event'] == 'nccl_snapshot_unavailable' and r['role'] == 'prefill' for r in emitted))
                self.assertTrue(any(r['event'] == 'nccl_snapshot_unavailable' and r['role'] == 'decode' for r in emitted))
            finally:
                snap.close()

    def test_rank_status_accepts_last_step_ms_and_rejects_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'decode-0.json'
            now = time.monotonic()
            base = {'pid': os.getpid(), 'state': 'busy', 'updated': now, 'completed': now, 'pending_since': now}
            path.write_text(json.dumps({**base, 'last_step_ms': 420}))
            state, pid, step_ms = pair.rank_status(path, now, 10, None)
            self.assertEqual((state, pid, step_ms), ('ready', os.getpid(), 420))
            for bad in (-1, '420', True, 1.5):
                path.write_text(json.dumps({**base, 'last_step_ms': bad}))
                self.assertEqual(pair.rank_status(path, now, 10, None)[0], 'failed')

    def test_scheduler_stage_metrics_nested_sub_stages(self):
        import contextlib, importlib.util, types
        mod_path = ROOT / 'python/sglang/srt/observability/scheduler_stage_metrics.py'
        saved = {k: sys.modules.get(k) for k in (
            'sglang', 'sglang.srt', 'sglang.srt.utils',
            'sglang.srt.utils.pair_progress', 'sglang.srt.utils.nvtx_utils',
        )}
        try:
            for name in saved:
                sys.modules[name] = types.ModuleType(name)
            sys.modules['sglang.srt.utils'].pair_progress = sys.modules['sglang.srt.utils.pair_progress']
            sys.modules['sglang.srt.utils.pair_progress'].stage = lambda _n: contextlib.nullcontext()
            sys.modules['sglang.srt.utils.nvtx_utils'].NVTX_SCHEDULER_ENABLED = False
            sys.modules['sglang.srt.utils.nvtx_utils'].profile_range = lambda *_a, **_k: contextlib.nullcontext()
            sys.modules['sglang.srt.utils.nvtx_utils'].scheduler_nvtx_method = lambda _n: (lambda f: f)
            spec = importlib.util.spec_from_file_location('_test_ssm', mod_path)
            ssm = importlib.util.module_from_spec(spec)
            sys.modules['_test_ssm'] = ssm
            spec.loader.exec_module(ssm)
        finally:
            sys.modules.pop('_test_ssm', None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        rec = ssm.SchedulerStageMetricsRecorder(enabled=True)
        rec.start(time.monotonic_ns())
        with rec.record(ssm.SCHEDULER_STAGE_RUN_BATCH):
            time.sleep(0.01)
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_GRAMMAR_MASK):
                time.sleep(0.02)
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_ENGRAM_STAGING):
                time.sleep(0.01)
        drained = rec.drain(time.monotonic_ns())
        by_stage = {}
        for (stage, _), ns in drained.items():
            by_stage[stage] = by_stage.get(stage, 0) + ns
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_GRAMMAR_MASK, 0), 10_000_000)
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_ENGRAM_STAGING, 0), 5_000_000)
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_RUN_BATCH, 0), 5_000_000)


if __name__ == '__main__':
    unittest.main()
