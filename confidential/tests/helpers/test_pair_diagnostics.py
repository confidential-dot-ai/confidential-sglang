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
                # Missing peer must not consume cooldown when require_peer=True.
                self.assertFalse(snap.request_burst({}, target_roles={'decode'}, samples=2, cooldown_seconds=300.0, now=900.0, require_peer=True))
                # Non-fatal sample targets decode only and skips NCCL unavailable noise.
                self.assertTrue(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1000.0, require_peer=False))
                # Active sample or cooldown rejects a second sample for the same role.
                self.assertFalse(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1001.0, require_peer=False))
                time.sleep(SNAPSHOT_SECONDS + 0.3)
                self.assertFalse(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1100.0, require_peer=False))
                # Independent per-role cooldown: prefill is NOT blocked by decode's cooldown.
                self.assertTrue(snap.request_sample({}, target_roles={'prefill'}, cooldown_seconds=300.0, now=1100.0, require_peer=False))
                time.sleep(SNAPSHOT_SECONDS + 0.3)
                # First sample emitted decode only, second emitted prefill only, no nccl_snapshot_unavailable.
                self.assertEqual([r['role'] for r in emitted], ['decode', 'prefill'])
                self.assertFalse(any(r['event'] == 'nccl_snapshot_unavailable' for r in emitted))
                # After cooldown, a second sample is allowed.
                emitted.clear()
                self.assertTrue(snap.request_sample({}, target_roles={'decode'}, cooldown_seconds=300.0, now=1301.0, require_peer=False))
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

    def test_persistent_socket_exceeds_256kib_cumulatively_and_fatal_supersedes_sample(self):
        import socket
        from pair_diagnostics import SAMPLE_SIGNAL, SNAPSHOT_SECONDS
        emitted = []
        catalog = {
            '/opt/sglang/python/sglang/srt/managers/scheduler.py': 'sglang/srt/managers/scheduler.py',
            '/usr/lib/python3.12/threading.py': 'python/threading.py',
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            now = time.monotonic()
            (root / 'decode-0.json').write_text(json.dumps({
                'pid': os.getpid(), 'state': 'busy', 'updated': now, 'completed': now, 'pending_since': now,
            }))
            snap = StackSnapshots(root, [('decode', 0)],
                                  lambda event, role='pair', **fields: emitted.append({'event': event, 'role': role, **fields}),
                                  catalog=catalog)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sample_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(str(root / 'stacks.sock'))
                sock.sendall(json.dumps({'role': 'decode', 'rank': 0}).encode() + b'\n')
                sock.sendall(b'ready\n')
                sample_sock.connect(str(root / 'stacks.sock'))
                sample_sock.sendall(json.dumps({'role': 'decode', 'rank': 0, 'channel': 'sample'}).encode() + b'\n')
                sample_sock.sendall(b'ready\n')
                deadline = time.monotonic() + 2
                while (('decode', 0) not in snap.peers or ('decode', 0) not in snap.sample_peers) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertIn(('decode', 0), snap.peers)
                self.assertIn(('decode', 0), snap.sample_peers)

                # Build a ~72 KiB dump with 150 background frames before 2 scheduler frames.
                bg_line = '  File "/usr/lib/python3.12/threading.py", line 100 in run\n'
                pad_line = '  File "/tmp/unapproved_padding_file_for_byte_budget_test.py", line 1 in f\n'
                sched_line = '  File "/opt/sglang/python/sglang/srt/managers/scheduler.py", line 5756 in run_batch\n'
                payload = (
                    'Thread 0x1:\n' + bg_line * 150 + pad_line * 850
                    + 'Thread 0x2:\n' + sched_line * 2
                ).encode()
                self.assertGreater(len(payload), 70_000)

                # 5 captures = >350 KiB cumulatively over one persistent sample socket (exceeds 256 KiB).
                old_sig = signal.signal(signal.SIGUSR2, lambda *_: None)
                old_sample_sig = signal.signal(SAMPLE_SIGNAL, lambda *_: None) if SAMPLE_SIGNAL is not None else None
                try:
                    for i in range(5):
                        emitted.clear()
                        self.assertTrue(snap.request_sample({('decode', 0): os.getpid()},
                                                            target_roles={'decode'}, cooldown_seconds=0.0,
                                                            now=1000.0 + i * 10.0, require_peer=True))
                        sample_sock.sendall(payload)
                        time.sleep(SNAPSHOT_SECONDS + 0.25)
                        frames = [r for r in emitted if r['event'] == 'stack_frame']
                        self.assertTrue(any(r['event'] == 'stack_dump_complete' for r in emitted), f'capture {i} failed: {emitted}')
                        # Scheduler frames must be prioritized ahead of the 150 background frames.
                        self.assertEqual(frames[0]['location'], 'sglang/srt/managers/scheduler.py')

                    # Overlapping fatal request must supersede an active non-fatal sample
                    # without blocking, and delayed sample bytes must never contaminate fatal frames.
                    emitted.clear()
                    self.assertTrue(snap.request_sample({('decode', 0): os.getpid()},
                                                        target_roles={'decode'}, cooldown_seconds=0.0,
                                                        now=2000.0, require_peer=True))
                    time.sleep(0.05)
                    t0 = time.monotonic()
                    snap.request({('decode', 0): os.getpid()})
                    self.assertLess(time.monotonic() - t0, 0.05)
                    # Delayed sample bytes arrive on sample_sock AFTER fatal request() started.
                    sample_sock.sendall(('Current thread 0x9:\n' + bg_line).encode())
                    sock.sendall(('Current thread 0x3:\n' + sched_line).encode())
                    time.sleep(SNAPSHOT_SECONDS + 0.4)
                    frames = [r for r in emitted if r['event'] == 'stack_frame']
                    self.assertTrue(any(r['event'] == 'stack_dump_complete' for r in emitted), emitted)
                    self.assertFalse(any(r['event'] == 'stack_dump_unavailable' for r in emitted), emitted)
                    self.assertEqual([r['location'] for r in frames], ['sglang/srt/managers/scheduler.py'])
                finally:
                    signal.signal(signal.SIGUSR2, old_sig)
                    if SAMPLE_SIGNAL is not None and old_sample_sig is not None:
                        signal.signal(SAMPLE_SIGNAL, old_sample_sig)
            finally:
                sample_sock.close()
                sock.close()
                snap.close()

    def test_slow_decode_trigger_handles_idle_unchanged_alternating_and_inflight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            now = time.monotonic()
            path = root / 'decode-0.json'
            base = {'pid': os.getpid(), 'state': 'busy', 'updated': now, 'completed': now, 'pending_since': now}
            path.write_text(json.dumps({**base, 'step_seq': 1, 'slow_step_count': 1, 'last_step_ms': 420, 'max_step_ms': 420, 'run_batch_started': 0.0}))
            state, pid, info = pair.rank_status(path, now, 10, None)
            self.assertEqual((state, pid, info['last_step_ms'], info['step_seq']), ('ready', os.getpid(), 420, 1))
            for bad in (-1, '420', True, 1.5):
                path.write_text(json.dumps({**base, 'last_step_ms': bad}))
                self.assertEqual(pair.rank_status(path, now, 10, None)[0], 'failed')

            cfg = {
                'workers': [
                    {'role': 'prefill', 'ranks': 1, 'gpus': 1, 'port': 18041, 'command': ['true'], 'env': {}},
                    {'role': 'decode', 'ranks': 1, 'gpus': 1, 'port': 18043, 'command': ['true'], 'env': {}},
                ],
                'modelGate': ['true'], 'statusPort': 18090,
                'progressTimeoutSeconds': 30, 'startupTimeoutSeconds': 30, 'shutdownTimeoutSeconds': 5,
            }
            sup = pair.Supervisor(cfg, root, ['GPU-a', 'GPU-b'])
            rk = ('decode', 0)
            # 1) Unchanged step_seq does not accumulate slow steps.
            slow_rec = {'worker_state': 'busy', 'step_seq': 10, 'slow_step_count': 1, 'last_step_ms': 400, 'max_step_ms': 400, 'run_batch_started': 0.0}
            self.assertFalse(sup.should_sample_slow_decode(rk, slow_rec, 100.0))
            self.assertFalse(sup.should_sample_slow_decode(rk, slow_rec, 101.0))
            self.assertFalse(sup.should_sample_slow_decode(rk, slow_rec, 102.0))
            # 2) Idle clears previous slow history.
            self.assertFalse(sup.should_sample_slow_decode(rk, {'worker_state': 'idle', 'step_seq': 10, 'slow_step_count': 1, 'last_step_ms': 0, 'max_step_ms': 0, 'run_batch_started': 0.0}, 103.0))
            # 3) Alternating fast/slow steps still qualify once 3 slow steps occur in window.
            self.assertFalse(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 11, 'slow_step_count': 2, 'last_step_ms': 300, 'max_step_ms': 300, 'run_batch_started': 0.0}, 104.0))
            self.assertFalse(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 12, 'slow_step_count': 2, 'last_step_ms': 20, 'max_step_ms': 20, 'run_batch_started': 0.0}, 105.0))
            self.assertFalse(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 13, 'slow_step_count': 3, 'last_step_ms': 350, 'max_step_ms': 350, 'run_batch_started': 0.0}, 106.0))
            self.assertTrue(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 14, 'slow_step_count': 4, 'last_step_ms': 20, 'max_step_ms': 310, 'run_batch_started': 0.0}, 107.0))
            # 4) Multiple slow steps coalesced in one 500ms publish window still trigger via slow_step_count delta.
            self.assertFalse(sup.should_sample_slow_decode(rk, {'worker_state': 'idle', 'step_seq': 14, 'slow_step_count': 4, 'last_step_ms': 0, 'max_step_ms': 0, 'run_batch_started': 0.0}, 108.0))
            self.assertTrue(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 17, 'slow_step_count': 7, 'last_step_ms': 300, 'max_step_ms': 300, 'run_batch_started': 0.0}, 109.0))
            # 5) In-flight blocked step qualifies via live age (now - run_batch_started) even with frozen heartbeat.
            self.assertFalse(sup.should_sample_slow_decode(rk, {'worker_state': 'idle', 'step_seq': 17, 'slow_step_count': 7, 'last_step_ms': 0, 'max_step_ms': 0, 'run_batch_started': 0.0}, 110.0))
            self.assertTrue(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 17, 'slow_step_count': 7, 'last_step_ms': 0, 'max_step_ms': 0, 'run_batch_started': 110.0}, 111.5))

            # 6) Nested run_batch calls in pair_progress.Progress do not corrupt step_seq or last_step_ms.
            import importlib.util
            pp_spec = importlib.util.spec_from_file_location('_test_pp', ROOT / 'python/sglang/srt/utils/pair_progress.py')
            pp = importlib.util.module_from_spec(pp_spec)
            pp_spec.loader.exec_module(pp)
            fake_t = [1000.0]
            class _Evt:
                def query(self): return True
            prog = pp.Progress(root, 'decode', 1, event_factory=_Evt, clock=lambda: fake_t[0])
            prog.ready()
            with prog.stage('run_batch'):
                fake_t[0] += 0.1
                with prog.stage('run_batch'):
                    fake_t[0] += 0.2
                fake_t[0] += 0.1
            self.assertEqual(prog.step_seq, 1)
            self.assertEqual(prog.last_step_ms, 400)
            self.assertEqual(prog.run_batch_started, 0.0)

            # 7) Starting a new run_batch while already busy with last_published run_batch_started=0.0
            # must force-publish run_batch_started immediately so in-flight stalls are detected.
            class _PendingEvt:
                def query(self): return False
            prog2 = pp.Progress(root, 'decode', 2, event_factory=_PendingEvt, clock=lambda: fake_t[0])
            prog2.ready()
            with prog2.stage('run_batch'):
                fake_t[0] += 0.6  # > 0.5s so exit publishes state='busy', run_batch_started=0.0
            rec_after_exit = json.loads((root / 'decode-2.json').read_text())
            self.assertEqual(rec_after_exit['state'], 'busy')
            self.assertEqual(rec_after_exit['run_batch_started'], 0.0)
            fake_t[0] += 0.005  # within 0.5s throttle window
            with prog2.stage('run_batch'):
                rec_during_stall = json.loads((root / 'decode-2.json').read_text())
                self.assertAlmostEqual(rec_during_stall['run_batch_started'], fake_t[0])
            # 8) Supervisor passes SGLANG_PAIR_SLOW_STEP_MS through INHERITED_ENV.
            self.assertIn('SGLANG_PAIR_SLOW_STEP_MS', pair.INHERITED_ENV)
            # 9) Any-stage freeze on decode (>= 5s) and prefill in-flight stall (>= 15s, ignoring normal 3s prefill).
            self.assertFalse(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 17, 'slow_step_count': 7, 'last_step_ms': 0, 'max_step_ms': 0, 'run_batch_started': 0.0, 'stage_started': 120.0}, 122.0))
            self.assertTrue(sup.should_sample_slow_decode(rk, {'worker_state': 'busy', 'step_seq': 17, 'slow_step_count': 7, 'last_step_ms': 0, 'max_step_ms': 0, 'run_batch_started': 0.0, 'stage_started': 120.0}, 125.5))
            self.assertFalse(sup.should_sample_slow_prefill({'worker_state': 'busy', 'run_batch_started': 120.0, 'stage_started': 120.0}, 123.0))
            self.assertTrue(sup.should_sample_slow_prefill({'worker_state': 'busy', 'run_batch_started': 120.0, 'stage_started': 120.0}, 136.0))
            self.assertTrue(sup.should_sample_slow_prefill({'worker_state': 'busy', 'run_batch_started': 0.0, 'stage_started': 120.0}, 136.0))
            self.assertFalse(sup.should_sample_slow_prefill({'worker_state': 'idle', 'run_batch_started': 120.0, 'stage_started': 120.0}, 140.0))
            # Tracked non-run_batch stage force-publishes stage_started when busy with last published stage_started=0.0.
            fake_t[0] += 0.6
            prog2.publish()
            rec_before_stage = json.loads((root / 'decode-2.json').read_text())
            self.assertEqual(rec_before_stage['state'], 'busy')
            self.assertEqual(rec_before_stage['stage_started'], 0.0)
            fake_t[0] += 0.005  # within 0.5s throttle window so only force_stage=True can write
            with prog2.stage('get_next_batch_to_run'):
                rec_stage = json.loads((root / 'decode-2.json').read_text())
                self.assertAlmostEqual(rec_stage['stage_started'], fake_t[0])

    def test_scheduler_stage_metrics_nested_sub_stages_and_thread_isolation(self):
        import contextlib, importlib.util, threading, types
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
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_GRAMMAR_WAIT):
                time.sleep(0.01)
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_GRAMMAR_MASK):
                time.sleep(0.02)
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_ENGRAM_IDS_D2H):
                time.sleep(0.01)
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_ENGRAM_GATHER):
                time.sleep(0.01)
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_ENGRAM_FUTURE_WAIT):
                time.sleep(0.01)
            with ssm.record_active_stage(ssm.SCHEDULER_STAGE_KV_TRANSFER_POLL):
                time.sleep(0.01)
            # A background worker thread must NOT touch the scheduler thread's recorder.
            t = threading.Thread(target=lambda: (
                ssm.record_active_stage(ssm.SCHEDULER_STAGE_ENGRAM_H2D).__enter__(),
                time.sleep(0.02),
            ))
            t.start()
            t.join()
        drained = rec.drain(time.monotonic_ns())
        by_stage = {}
        for (stage, _), ns in drained.items():
            by_stage[stage] = by_stage.get(stage, 0) + ns
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_GRAMMAR_WAIT, 0), 5_000_000)
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_GRAMMAR_MASK, 0), 10_000_000)
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_ENGRAM_IDS_D2H, 0), 5_000_000)
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_ENGRAM_GATHER, 0), 5_000_000)
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_ENGRAM_FUTURE_WAIT, 0), 5_000_000)
        self.assertGreater(by_stage.get(ssm.SCHEDULER_STAGE_KV_TRANSFER_POLL, 0), 5_000_000)
        self.assertEqual(by_stage.get(ssm.SCHEDULER_STAGE_ENGRAM_H2D, 0), 0)


if __name__ == '__main__':
    unittest.main()
