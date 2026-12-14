import queue
import threading
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch


from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mori_stub import mori_stub

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def make_sender(manager_type, room=42, *, sender_type=CommonKVSender):
    manager = object.__new__(manager_type)
    manager.disaggregation_mode = DisaggregationMode.PREFILL
    manager.request_status = {}
    manager.transfer_infos = {room: {"127.0.0.1:1234": SimpleNamespace(dst_port=1234)}}
    manager.is_dummy_cp_rank = False
    manager.enable_all_cp_ranks_for_transfer = False
    manager.attn_cp_size = 1
    manager.attn_cp_rank = 0
    manager.enable_staging = False
    manager._staging_outstanding = {}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._num_shards = 1
    manager.transfer_queues = [queue.Queue()]
    manager._transfer_queues = manager.transfer_queues
    with get_context().override_server_args(dp_size=1, enable_trace=False):
        sender = sender_type(manager, "unused", room)
    return sender, manager, manager.transfer_queues[0]


class FakePPStatus(dict):
    """PP rank 0's request_status: local statuses plus one peer stage."""

    def __init__(self, local, peer):
        super().__init__(local)
        self.peer = peer

    def collect(self, room):
        return [self.get(room), self.peer.get(room)]


class TestCommonSenderLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These tests exercise Mori's Python queue adapter, not its RDMA engine.
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager

        cls.mori_manager = MoriKVManager

    def test_success_waits_for_deferred_staging_chunk(self):
        sender, manager, _ = make_sender(MooncakeKVManager)
        manager.request_status[42] = KVPoll.Success
        manager._staging_outstanding[42] = 1
        self.assertEqual(sender.poll(), KVPoll.Transferring)
        manager._staging_outstanding[42] = 0
        self.assertEqual(sender.poll(), KVPoll.Success)

    def test_pp_consensus_poll_concludes_on_the_slowest_stage(self):
        sender, manager, _ = make_sender(MooncakeKVManager)
        manager.bootstrap_timeout = 300
        peer = {}
        manager.request_status = FakePPStatus(manager.request_status, peer)
        manager.request_status[42] = KVPoll.Success
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Bootstrapping)
        peer[42] = KVPoll.Transferring
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Transferring)
        peer[42] = KVPoll.Success
        manager._staging_outstanding[42] = 1
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Transferring)
        manager._staging_outstanding[42] = 0
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Success)
        self.assertEqual(sender.conclude_state, KVPoll.Success)

    def test_prefill_abort_release_clears_room_state(self):
        for abort_fails in (False, True):
            with self.subTest(abort_fails=abort_fails):
                sender, manager, _ = make_sender(
                    MooncakeKVManager, sender_type=MooncakeKVSender
                )
                manager.deferred_bootstrap = None
                manager.req_to_decode_prefix_len = {42: 0}
                manager.failure_records = {}
                manager.failure_lock = threading.Lock()
                manager._staging_ctx = None
                manager._maybe_ack_drained_abort = Mock()
                if abort_fails:
                    sender.abort = Mock(side_effect=RuntimeError("transport down"))
                req = SimpleNamespace(
                    rid="r", disagg_kv_sender=sender, pending_bootstrap=True
                )
                scheduler = SimpleNamespace(
                    clear_pending_chunk_send=Mock(),
                    req_to_metadata_buffer_idx_allocator=None,
                )
                # The real drain wait: the cleared room has no dequeued chunk left.
                scheduler._wait_sends_drained = MethodType(
                    SchedulerDisaggregationPrefillMixin._wait_sends_drained, scheduler
                )
                with patch(
                    "sglang.srt.disaggregation.prefill.maybe_release_metadata_buffer"
                ):
                    SchedulerDisaggregationPrefillMixin.release_prefill_sender(
                        scheduler, req, abort_sender=True
                    )
                self.assertNotIn(42, manager.request_status)
                self.assertNotIn(42, manager.transfer_infos)
                self.assertNotIn(42, manager.req_to_decode_prefix_len)
                self.assertNotIn(42, manager.failure_records)
                manager._maybe_ack_drained_abort.assert_called_once_with(42)

    def test_abort_before_the_handoff_ends_tells_decode(self):
        # A request dropped on prefill (queue timeout, refusal) before its KV went
        # out must fail the room on decode, or decode waits out its timeout; a
        # landed transfer stays Success (upstream #52654).
        for status, told in (
            (KVPoll.WaitingForInput, True),
            (KVPoll.Transferring, True),
            (KVPoll.Success, False),
        ):
            with self.subTest(status=status):
                sender, manager, _ = make_sender(
                    MooncakeKVManager, sender_type=MooncakeKVSender
                )
                manager.deferred_bootstrap = None
                manager.failure_records = {}
                manager.failure_lock = threading.Lock()
                manager.session_lock = threading.Lock()
                manager.decode_kv_args_table = {}
                manager.failed_sessions = set()
                manager.transfer_infos[42] = {
                    "s": SimpleNamespace(
                        endpoint="10.0.0.2", dst_port=1234, is_dummy=False
                    )
                }
                manager.request_status[42] = status
                manager.send_kv_status_message = Mock()
                manager._staging_outstanding = {}
                manager.defer_decode_allocation = False
                sender.abort()
                self.assertEqual(
                    manager.request_status[42], KVPoll.Failed if told else status
                )
                if told:
                    manager.send_kv_status_message.assert_called_once_with(
                        targets=[("10.0.0.2", 1234)],
                        bootstrap_room=42,
                        status=KVPoll.Failed,
                        failure_reason="Aborted by AbortReq.",
                    )
                else:
                    manager.send_kv_status_message.assert_not_called()


if __name__ == "__main__":
    unittest.main()
