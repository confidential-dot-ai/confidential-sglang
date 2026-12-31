import pickle
import unittest
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from sglang.srt.distributed.parallel_state import GroupCoordinator, _split_tensor_dict
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers import scheduler_pp_mixin as pp_mod
from sglang.srt.managers import utils as managers_utils
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.scheduler_pp_mixin import (
    SchedulerPPMixin,
    _pp_can_skip_output_comm,
)
from sglang.srt.managers.utils import GenerationBatchResult, create_pp_comm_stream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class FakeStream:
    def __init__(self, stream_id):
        self.cuda_stream = stream_id


class FakeEvent:
    def __init__(self):
        self.recorded_stream = None

    def record(self, stream):
        self.recorded_stream = stream


def _make_scheduler(**attrs):
    scheduler = object.__new__(SchedulerPPMixin)
    scheduler.__dict__.update(attrs)
    return scheduler


def _holds_tensor(value):
    if torch.is_tensor(value):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_tensor(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_tensor(item) for item in value.values())
    return False


class TestPPCommOverlap(CustomTestCase):
    def _send_last_stage_output(self, tensor_dict):
        """Send one queued output message from the last stage; returns the message as
        sent and the order of host waits and sends."""
        ops, sent = [], []

        def send_tensor_dict(tensor_dict, all_gather_group, async_send):
            ops.append("send")
            sent.append(dict(tensor_dict))
            return []

        scheduler = _make_scheduler(
            pp_group=SimpleNamespace(
                is_last_rank=True, send_tensor_dict=send_tensor_dict
            ),
            pp_comm_stream_ctx=nullcontext(),
            # The fork records sent tensors on the comm stream (none here).
            pp_comm_stream=None,
            attn_tp_group=None,
            device_module=SimpleNamespace(
                current_stream=lambda: SimpleNamespace(wait_event=lambda event: None)
            ),
            mb_metadata=[pp_mod.PPBatchMetadata(can_run_cuda_graph=False)],
        )
        rows_ready = SimpleNamespace(synchronize=lambda: ops.append("synchronize"))
        target = SimpleNamespace(forward_mode=pp_mod.ForwardMode.EXTEND)
        scheduler._pp_send_output_to_next_stage(
            0,
            [target],
            deque([(rows_ready, pp_mod.PPProxyTensors(tensor_dict))]),
            None,
        )
        return sent[0], ops

    def test_output_rows_reach_the_pickled_metadata_as_lists(self):
        """The output message pickles its per-request logprob rows: a device tensor
        there is rebuilt on the sender's device index by the receiver, and a host view
        pickles the whole buffer it shares with the other rows."""
        num_reqs, k = 256, 20
        message = {
            "next_token_ids": torch.zeros(num_reqs, dtype=torch.long),
            "next_token_top_logprobs_val": [
                torch.empty(k, device="meta") for _ in range(num_reqs)
            ],
            "next_token_top_logprobs_idx": [
                torch.empty(k, dtype=torch.long, device="meta") for _ in range(num_reqs)
            ],
            "next_token_token_ids_logprobs_idx": [[1, 2]] * num_reqs,
            "input_top_logprobs_val": None,
        }

        def to_host(tensor):
            return torch.arange(tensor.numel(), dtype=tensor.dtype)

        with patch.object(managers_utils, "_async_d2h", side_effect=to_host):
            self.assertTrue(pp_mod.pp_output_rows_to_host(message))
        sent, ops = self._send_last_stage_output(message)

        self.assertEqual(ops, ["synchronize", "send"])
        metadata, tensors = _split_tensor_dict(sent)
        self.assertEqual(len(tensors), 1)
        self.assertFalse(_holds_tensor([value for _, value in metadata]))
        self.assertEqual(sent["next_token_top_logprobs_idx"][1], list(range(k, 2 * k)))
        payload = num_reqs * k * (4 + 8)
        self.assertLess(len(pickle.dumps(metadata)), 3 * payload)

    def test_output_without_logprob_rows_sends_without_a_host_wait(self):
        token_ids = [[1, 2]]
        message = {
            "next_token_ids": torch.zeros(1, dtype=torch.long),
            "next_token_token_ids_logprobs_idx": token_ids,
        }
        self.assertFalse(pp_mod.pp_output_rows_to_host(message))
        sent, ops = self._send_last_stage_output(message)
        self.assertEqual(ops, ["send"])
        self.assertIs(sent["next_token_token_ids_logprobs_idx"], token_ids)

    def test_first_stage_processes_logprob_rows_received_as_lists(self):
        """The first stage builds its LogitsProcessorOutput from the received
        message, whose logprob rows are lists; prefill and decode result
        processing must take them as they take host tensor rows."""
        top_val = [torch.tensor([-0.5, -1.5]), torch.tensor([-0.25, -2.0])]
        top_idx = [torch.tensor([7, 3]), torch.tensor([1, 9])]
        ids_val = [torch.tensor([-3.0, -4.0]), torch.tensor([-5.0, -6.0])]
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                next_token_logprobs=torch.tensor([-0.5, -0.25]),
                next_token_top_logprobs_val=top_val,
                next_token_top_logprobs_idx=top_idx,
                next_token_token_ids_logprobs_val=ids_val,
                next_token_token_ids_logprobs_idx=[[5, 6], [5, 6]],
            ),
            next_token_ids=torch.tensor([7, 1]),
        )
        message = managers_utils.get_logprob_dict_from_result(result)
        pp_mod.pp_output_rows_to_lists(
            message, SimpleNamespace(synchronize=lambda: None)
        )
        received = pickle.loads(pickle.dumps(message))
        processor = object.__new__(SchedulerBatchResultProcessor)
        object.__setattr__(
            processor, "logprob_result_processor", SchedulerLogprobResultProcessor
        )
        object.__setattr__(processor, "still_in_batch", lambda req: True)
        batch = SimpleNamespace(
            reqs=[SimpleNamespace(grammar=None), SimpleNamespace(grammar=None)],
            forward_mode=ForwardMode.DECODE,
            return_logprob=True,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
        )

        prefill_output, _, _ = managers_utils.get_logprob_from_pp_outputs(
            pp_mod.PPProxyTensors(dict(received))
        )
        processor.move_logprobs_to_cpu(batch=batch, logits_output=prefill_output)
        self.assertEqual(prefill_output.next_token_top_logprobs_idx, [[7, 3], [1, 9]])
        self.assertEqual(
            prefill_output.next_token_token_ids_logprobs_val,
            [[-3.0, -4.0], [-5.0, -6.0]],
        )

        decode_output, _, _ = managers_utils.get_logprob_from_pp_outputs(
            pp_mod.PPProxyTensors(dict(received))
        )
        output_ids, next_token_logprobs = processor._normalize_decode_outputs(
            batch=batch,
            result=result,
            still_in_batch_rows=[True, True],
            logits_output=decode_output,
        )
        logprob = SimpleNamespace(
            top_logprobs_num=2,
            token_ids_logprob=[5, 6],
            output_token_logprobs_val=[],
            output_token_logprobs_idx=[],
            output_top_logprobs_val=[],
            output_top_logprobs_idx=[],
            output_token_ids_logprobs_val=[],
            output_token_ids_logprobs_idx=[],
        )
        processor._apply_decode_logprobs(
            req=SimpleNamespace(logprob=logprob),
            i=1,
            batch=batch,
            row_output_ids=output_ids[1],
            next_token_logprobs=next_token_logprobs,
            logits_output=decode_output,
        )
        self.assertEqual(logprob.output_token_logprobs_val, [-0.25])
        self.assertEqual(logprob.output_top_logprobs_val, [[-0.25, -2.0]])
        self.assertEqual(logprob.output_top_logprobs_idx, [[1, 9]])
        self.assertEqual(logprob.output_token_ids_logprobs_val, [[-5.0, -6.0]])

    def test_overlapped_tensors_stay_owned_by_the_streams_that_use_them(self):
        """With comm overlap, a received proxy must not be reallocated to the next
        recv while the forward still reads it, nor a sent one to the next forward
        while NCCL still reads it (silently wrong prefill activations)."""
        comm, schedule, forward, copy = (FakeStream(i) for i in range(4))
        received = Mock(spec=torch.Tensor, is_cuda=True)
        sent = Mock(spec=torch.Tensor, is_cuda=True)
        pp_group = Mock()
        pp_group.recv_tensor_dict.return_value = {
            "__msg_type__": "proxy",
            "hidden_states": received,
        }
        pp_group.send_tensor_dict.return_value = []
        scheduler = _make_scheduler(
            pp_comm_stream=comm,
            pp_comm_stream_ctx=nullcontext(),
            schedule_stream=schedule,
            forward_stream=forward,
            copy_stream=copy,
            device_module=SimpleNamespace(Event=FakeEvent),
            pp_group=pp_group,
            attn_tp_group=None,
            _pp_tensor_dict_inbox=defaultdict(deque),
        )

        scheduler._pp_recv_typed_dict("proxy")
        scheduler._pp_send_dict_to_next_stage({"hidden_states": sent}, msg_type="proxy")

        self.assertEqual(
            received.record_stream.call_args_list,
            [call(schedule), call(forward), call(copy)],
        )
        sent.record_stream.assert_called_once_with(comm)

    def test_unoverlapped_received_tensors_stay_owned_by_the_forward(self):
        """Without comm overlap a received proxy is allocated on the schedule stream
        and read by the forward; unrecorded, the next schedule-stream allocation
        overwrote it mid-forward (two-chunk prompts drifted run to run)."""
        schedule, forward, copy = (FakeStream(i) for i in range(3))
        received = Mock(spec=torch.Tensor, is_cuda=True)
        sent = Mock(spec=torch.Tensor, is_cuda=True)
        pp_group = Mock()
        pp_group.recv_tensor_dict.return_value = {
            "__msg_type__": "proxy",
            "hidden_states": received,
        }
        pp_group.send_tensor_dict.return_value = []
        scheduler = _make_scheduler(
            pp_comm_stream=None,
            pp_comm_stream_ctx=nullcontext(),
            schedule_stream=schedule,
            forward_stream=forward,
            copy_stream=copy,
            pp_group=pp_group,
            attn_tp_group=None,
            _pp_tensor_dict_inbox=defaultdict(deque),
        )

        scheduler._pp_recv_typed_dict("proxy")
        scheduler._pp_send_dict_to_next_stage({"hidden_states": sent}, msg_type="proxy")

        self.assertEqual(
            received.record_stream.call_args_list,
            [call(schedule), call(forward), call(copy)],
        )
        sent.record_stream.assert_not_called()

    def test_ced_prefill_skips_the_output_relay_only_when_no_output_is_read(self):
        def batch(**req_flags):
            req = SimpleNamespace(
                return_sampling_mask=False, return_routed_experts=False
            )
            req.__dict__.update(req_flags)
            return SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                return_logprob=False,
                contains_last_prefill_chunk=True,
                reqs=[req, SimpleNamespace(**vars(req))],
            )

        logprob_batch = batch()
        logprob_batch.return_logprob = True
        cases = [
            ("ced prefill last chunks", True, "prefill", batch(), True),
            ("logprob", True, "prefill", logprob_batch, False),
            ("sampling mask", True, "prefill", batch(return_sampling_mask=True), False),
            ("routed experts", True, "prefill", batch(return_routed_experts=True), False),
            ("not ced", False, "prefill", batch(), False),
            ("decode", True, "decode", batch(), False),
        ]
        for name, ced, mode, b, expected in cases:
            with self.subTest(name):
                with (
                    patch(
                        "sglang.srt.disaggregation.utils.ced_split_enabled",
                        return_value=ced,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
                        return_value=SimpleNamespace(disaggregation_mode=mode),
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_pp_mixin.get_exec",
                        return_value=SimpleNamespace(
                            features=SimpleNamespace(
                                enable_return_routed_experts=False
                            )
                        ),
                    ),
                ):
                    self.assertIs(_pp_can_skip_output_comm(b), expected)

    def test_skipped_output_result_waits_for_the_forward_and_keeps_the_boundary(self):
        """With the relay skipped, a last chunk's result (its KV send and boundary
        rows) must not be processed before the chunk's forward has run: its event
        is recorded on a side stream that waits on the forward's event."""
        forward_done = object()
        side_stream = Mock()
        boundary = object()
        scheduler = _make_scheduler(
            device="cpu",
            device_module=SimpleNamespace(
                Event=FakeEvent,
                Stream=lambda: side_stream,
                current_stream=lambda: FakeStream(7),
            ),
        )
        batch = SimpleNamespace(reqs=[object(), object()])
        metadata = SimpleNamespace(
            can_run_cuda_graph=False,
            ced_boundary=boundary,
            fpm_timing=None,
            forward_launch=None,
            prefix_observation=None,
            unified_forward_done=None,
            forward_done=forward_done,
        )

        _, result, d2h_event = scheduler._pp_make_skip_output_result(batch, metadata)

        side_stream.wait_event.assert_called_once_with(forward_done)
        self.assertIs(d2h_event.recorded_stream, side_stream)
        self.assertIs(result.ced_boundary, boundary)

    def test_recv_tensor_dict_host_part_matches_a_plain_receive(self):
        """The host half takes only the CPU-group messages (metadata, CPU tensors);
        the device half then receives the device tensors and returns the same dict
        a single recv_tensor_dict would."""
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                self._check_host_part(tp_size)

    def _check_host_part(self, tp_size):
        mailboxes = defaultdict(deque)
        work = SimpleNamespace(wait=lambda: None)
        cpu_group, device_group = object(), object()
        active = {"rank": 0}

        def send(tensor, dst, group=None, tag=0):
            mailboxes[active["rank"], dst, group].append(tensor.clone())
            return work

        def recv(tensor, src, group=None, tag=0):
            sent = mailboxes[src, active["rank"], group].popleft()
            self.assertEqual((tensor.shape, tensor.dtype), (sent.shape, sent.dtype))
            tensor.copy_(sent)
            return work

        groups = []
        for rank in (0, 1):
            group = object.__new__(GroupCoordinator)
            group.__dict__.update(
                rank=rank,
                rank_in_group=rank,
                ranks=[0, 1],
                world_size=2,
                cpu_group=cpu_group,
                device_group=device_group,
            )
            groups.append(group)
        all_gather_group = SimpleNamespace(
            world_size=tp_size,
            rank_in_group=0,
            all_gather=lambda tensor, dim=0: tensor.repeat(tp_size),
        )
        message = {
            "__msg_type__": "proxy",
            "seq_lens": torch.arange(4),
            "empty": torch.empty(0, dtype=torch.int32),
            "hidden_states": torch.empty(4, 8, device="meta"),
            # Not divisible by tp_size 2, so it is sent whole.
            "odd": torch.arange(10, 13),
            "flag": True,
        }
        with patch.multiple(
            torch.distributed, is_initialized=lambda: True, isend=send, irecv=recv
        ):
            received = []
            for split in (False, True):
                active["rank"] = 0
                groups[0].send_tensor_dict(
                    dict(message), all_gather_group=all_gather_group, async_send=True
                )
                active["rank"] = 1
                host_part = None
                if split:
                    host_part = groups[1].recv_tensor_dict_host_part(
                        all_gather_group=all_gather_group
                    )
                    self.assertEqual(list(host_part.cpu_tensors), ["seq_lens", "odd"])
                    # Only the device tensor is left, on the device group.
                    pending = {k[2] for k, q in mailboxes.items() if q}
                    self.assertEqual(pending, {device_group})
                received.append(
                    groups[1].recv_tensor_dict(
                        all_gather_group=all_gather_group, host_part=host_part
                    )
                )
                self.assertTrue(all(not q for q in mailboxes.values()))

        plain, split = received
        self.assertEqual(list(plain), list(split))
        for key, value in plain.items():
            if isinstance(value, torch.Tensor):
                self.assertEqual(
                    (value.shape, value.dtype, value.device),
                    (split[key].shape, split[key].dtype, split[key].device),
                )
                if value.device.type == "cpu":
                    torch.testing.assert_close(value, split[key])
            else:
                self.assertEqual(value, split[key])
        # This rank's slice gathered with the fake's copy of it.
        torch.testing.assert_close(
            split["seq_lens"], torch.arange(4 // tp_size).repeat(tp_size)
        )
        torch.testing.assert_close(split["odd"], torch.arange(10, 13))


class _StreamIdOnlyStream:
    """Like torch.xpu.Stream: names its pool slot by ``stream_id``, has no ``cuda_stream``."""

    def __init__(self, stream_id):
        self.stream_id = stream_id


class _RoundRobinStreamPool:
    """Device module whose ``Stream()`` cycles through a fixed pool, as CUDA and XPU do."""

    def __init__(self, size):
        self._size = size
        self._next = 0

    def Stream(self, priority=0):
        stream = _StreamIdOnlyStream(self._next % self._size)
        self._next += 1
        return stream


class TestPPCommStream(CustomTestCase):
    def test_xpu_comm_stream_skips_pool_slots_the_scheduler_holds(self):
        taken = [_StreamIdOnlyStream(slot) for slot in (0, 1, 2)]
        stream = create_pp_comm_stream(
            device="xpu:0",
            device_module=_RoundRobinStreamPool(size=4),
            avoid_streams=taken,
        )
        self.assertEqual(stream.stream_id, 3)

    def test_unsupported_device_ignores_the_flag_with_a_warning(self):
        with self.assertLogs(managers_utils.logger, "WARNING"):
            stream = create_pp_comm_stream(
                device="npu:0", device_module=None, avoid_streams=()
            )
        self.assertIsNone(stream)


if __name__ == "__main__":
    unittest.main()
