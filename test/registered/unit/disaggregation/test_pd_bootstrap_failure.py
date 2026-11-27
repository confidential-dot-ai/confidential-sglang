"""A prefill room that fails in bootstrap must fail on decode at once.

Decode sent a room's KV indices and waited for a transfer status; prefill timed
the room out in KVPoll.Bootstrapping and told nobody, so decode held the request
until its own, longer waiting timeout or the client gave up.
"""

import threading
import time
import unittest
from types import SimpleNamespace

import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.index_log import IndexExchangeLog
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    KVArgsRegisterInfo,
    MooncakeKVManager,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOM = 262344319964256288


class _TestSender(CommonKVSender):
    def failure_exception(self):
        raise NotImplementedError


def _registration(*, session_id: str, port: int) -> KVArgsRegisterInfo:
    return KVArgsRegisterInfo(
        room="None",
        endpoint="127.0.0.1",
        dst_port=port,
        mooncake_session_id=session_id,
        dst_kv_ptrs=[],
        dst_aux_ptrs=[],
        dst_state_data_ptrs=[],
        dst_tp_rank=0,
        dst_attn_tp_size=1,
        dst_kv_item_len=0,
        dst_state_item_lens=[],
        dst_state_dim_per_tensor=[],
        dst_kv_layer_ids=[],
        dst_state_layer_ids=[],
    )


def _bare_manager(manager_type, mode: DisaggregationMode):
    mgr = object.__new__(manager_type)
    mgr.disaggregation_mode = mode
    mgr.request_status = {}
    mgr.transfer_infos = {}
    mgr._status_lock = threading.Lock()
    mgr.index_log = IndexExchangeLog()
    mgr.failure_lock = threading.Lock()
    mgr.failure_records = {}
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr._staging_outstanding = {}
    mgr._send_records = None
    mgr.attn_tp_rank = mgr.pp_rank = mgr.attn_cp_rank = 0
    mgr.pp_size = mgr.attn_cp_size = 1
    mgr._zmq_ctx = zmq.Context()
    mgr._socket_cache = {}
    mgr._monitor_cache = {}
    mgr._socket_send_locks = {}
    mgr._socket_lock = threading.Lock()
    return mgr


def _prefill_manager(*, registered_ports, failed_ports=()):
    mgr = _bare_manager(MooncakeKVManager, DisaggregationMode.PREFILL)
    mgr.is_dummy_cp_rank = False
    mgr.bootstrap_timeout = 300
    mgr.session_lock = threading.Lock()
    mgr.decode_kv_args_table = {
        f"decode-{port}": _registration(session_id=f"decode-{port}", port=port)
        for port in registered_ports
    }
    mgr.failed_sessions = {f"decode-{port}" for port in failed_ports}
    return mgr


def _timed_out_sender(mgr):
    with get_context().override_server_args(dp_size=1, enable_trace=False):
        sender = _TestSender(mgr, "unused", ROOM)
    sender.init_time = time.time() - mgr.bootstrap_timeout - 1
    return sender


class _FakeDecode:
    """A decode rank's status socket: receives what prefill sends and applies it
    to a decode manager that holds the room in KVPoll.WaitingForInput."""

    def __init__(self):
        self.ctx = zmq.Context()
        self.pull = self.ctx.socket(zmq.PULL)
        self.port = self.pull.bind_to_random_port("tcp://127.0.0.1")
        self.mgr = _bare_manager(CommonKVManager, DisaggregationMode.DECODE)
        self.mgr.prefill_response_tracker = {}
        self.mgr.required_prefill_response_num_table = {}
        self.mgr.update_status(ROOM, KVPoll.WaitingForInput)
        self.mgr.index_log.note(ROOM, "sent 4 indices to 127.0.0.1:1")

    def receive_one(self, timeout_ms: int = 5000) -> bool:
        if not self.pull.poll(timeout_ms):
            return False
        parsed = self.mgr.parse_kv_status_message(self.pull.recv_multipart())
        room, status, prefill_rank, reason = parsed
        self.mgr.apply_prefill_status(
            bootstrap_room=room,
            status=status,
            prefill_rank=prefill_rank,
            failure_reason=reason,
        )
        return True

    def close(self):
        self.pull.close(linger=0)
        self.ctx.term()


class TestBootstrapTimeoutReachesDecode(CustomTestCase):
    def test_timeout_without_indices_fails_the_room_on_registered_decode(self):
        decode = _FakeDecode()
        dead = _FakeDecode()
        try:
            prefill = _prefill_manager(
                registered_ports=[decode.port, dead.port], failed_ports=[dead.port]
            )
            sender = _timed_out_sender(prefill)
            with self.assertLogs(
                "sglang.srt.disaggregation.common.conn", level="WARNING"
            ) as logs:
                self.assertEqual(sender.poll(), KVPoll.Failed)
                self.assertTrue(decode.receive_one())
            self.assertEqual(decode.mgr.check_status(ROOM), KVPoll.Failed)
            self.assertIn(ROOM, decode.mgr.failure_records)
            self.assertFalse(dead.pull.poll(200))
            text = "\n".join(logs.output)
            self.assertIn("index messages from 0 decode ranks", text)
            self.assertIn("prefill request opened", text)
            self.assertIn("sent 4 indices to 127.0.0.1:1", text)
            self.assertIn("in KVPoll.Bootstrapping", prefill.failure_records[ROOM])
        finally:
            decode.close()
            dead.close()

    def test_partial_indices_tell_the_rooms_own_decode_too(self):
        decode = _FakeDecode()
        try:
            prefill = _prefill_manager(registered_ports=[])
            sender = _timed_out_sender(prefill)
            prefill.transfer_infos[ROOM] = {
                "decode-x": SimpleNamespace(
                    endpoint="127.0.0.1", dst_port=decode.port, is_dummy=False
                )
            }
            self.assertEqual(
                prefill.bootstrap_failure_targets(ROOM), [("127.0.0.1", decode.port)]
            )
            self.assertEqual(sender.poll(), KVPoll.Failed)
            self.assertTrue(decode.receive_one())
            self.assertEqual(decode.mgr.check_status(ROOM), KVPoll.Failed)
        finally:
            decode.close()

    def test_a_decode_that_does_not_hold_the_room_ignores_it(self):
        decode = _FakeDecode()
        try:
            decode.mgr.request_status.pop(ROOM)
            prefill = _prefill_manager(registered_ports=[decode.port])
            self.assertEqual(_timed_out_sender(prefill).poll(), KVPoll.Failed)
            self.assertTrue(decode.receive_one())
            self.assertNotIn(ROOM, decode.mgr.request_status)
            self.assertNotIn(ROOM, decode.mgr.failure_records)
        finally:
            decode.close()


class _ReadPausingStatusMap(dict):
    """Parks the named thread right after its first ``get``."""

    def __init__(self, pause_thread_name: str):
        super().__init__()
        self._pause_thread_name = pause_thread_name
        self.paused = threading.Event()
        self.resume = threading.Event()

    def get(self, key, default=None):
        value = super().get(key, default)
        if (
            threading.current_thread().name == self._pause_thread_name
            and not self.paused.is_set()
        ):
            self.paused.set()
            self.resume.wait(timeout=10)
        return value


class TestUpdateStatusOpeningRace(CustomTestCase):
    def test_late_bootstrapping_does_not_overwrite_waiting_for_input(self):
        """Indices that arrive while the sender opens the room keep it
        WaitingForInput; a lost update left it Bootstrapping until the timeout."""
        mgr = _bare_manager(CommonKVManager, DisaggregationMode.PREFILL)
        mgr.request_status = _ReadPausingStatusMap("sender-init")
        sender = threading.Thread(
            name="sender-init",
            target=mgr.update_status,
            args=(ROOM, KVPoll.Bootstrapping),
        )
        bootstrap = threading.Thread(
            name="bootstrap",
            target=mgr.update_status,
            args=(ROOM, KVPoll.WaitingForInput),
        )
        sender.start()
        self.assertTrue(mgr.request_status.paused.wait(timeout=10))
        bootstrap.start()
        bootstrap.join(timeout=0.2)
        mgr.request_status.resume.set()
        sender.join(timeout=10)
        bootstrap.join(timeout=10)
        self.assertEqual(mgr.request_status[ROOM], KVPoll.WaitingForInput)


if __name__ == "__main__":
    unittest.main()
