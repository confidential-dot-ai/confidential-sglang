"""CED decode scheduling: coalescing deadlines must not stop decode or diverge
across TP ranks, and grammar-constrained requests must reach preallocation."""

from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel


def scheduler(*, age=0.5, count=1, last_tail=False, tp_size=1):
    return SimpleNamespace(
        waiting_queue=[
            SimpleNamespace(time_stats=SimpleNamespace(wait_queue_entry_time=10 - age))
            for _ in range(count)
        ],
        last_batch=SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: last_tail)
        ),
        ps=SimpleNamespace(tp_size=tp_size),
        tp_cpu_group=object(),
    )


def defer(s, *, idle=False):
    # The scheduler reads its TP size from the published parallel namespace.
    with (
        patch("sglang.srt.disaggregation.decode.time.perf_counter", return_value=10),
        envs.SGLANG_DSV41_CED_TAIL_MAX_WAIT_MS.override(1000),
        get_parallel().override(tp_size=s.ps.tp_size),
    ):
        return SchedulerDisaggregationDecodeMixin._defer_ced_tail_batch(
            s, SimpleNamespace(is_empty=lambda: idle), 8
        )


def test_deadline_and_target_release_coalesced_tails():
    assert defer(scheduler(age=0.5))
    assert not defer(scheduler(age=1.1))
    assert not defer(scheduler(age=0.01, count=8))


def test_idle_is_immediate_and_backlog_yields_a_decode_step():
    assert not defer(scheduler(age=0.01), idle=True)
    assert defer(scheduler(age=10, count=16, last_tail=True))


def test_remote_rank_deadline_controls_dispatch_without_cuda_sync():
    s = scheduler(age=0.5, tp_size=2)

    def remote_expired(value, *, op, group):
        assert value.device.type == "cpu"
        assert op == torch.distributed.ReduceOp.MAX
        assert group is s.tp_cpu_group
        assert value.item() == 0
        value.fill_(1)

    with patch(
        "torch.distributed.all_reduce", side_effect=remote_expired
    ) as collective:
        assert not defer(s)
        collective.assert_called_once()


def test_ced_decode_promotes_requests_whose_grammar_compiled():
    """Under CED a tool_choice=required/named or response_format request waits for
    its grammar before preallocation; unless the CED scheduling path promotes it,
    decode never bootstraps and prefill holds the request until it times out."""
    req = object()
    queued = []
    s = SimpleNamespace(
        scheduler_stage_metrics=None,
        grammar_manager=SimpleNamespace(
            has_waiting_grammars=lambda: True,
            get_ready_grammar_requests=lambda: [req],
        ),
        _add_request_to_queue=queued.append,
        _merge_ced_tail_batch=lambda running: running,
        _get_new_ced_tail_batch=lambda running: None,
        dp_attn_adapter=SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b),
        invariant_checker=SimpleNamespace(
            maybe_check_running_reqs=lambda *a, **k: None
        ),
    )
    s._promote_ready_grammar_requests = MethodType(
        SchedulerDisaggregationDecodeMixin._promote_ready_grammar_requests, s
    )
    with patch("sglang.srt.disaggregation.decode.ced_split_enabled", return_value=True):
        SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run(
            s, SimpleNamespace(is_empty=lambda: True)
        )
    assert queued == [req]


def test_tail_batches_never_mix_short_and_full_window_prompts():
    """A late-layer graph holds exactly one SWA window of rows per request: one
    prompt shorter than the window in a tail batch sends the whole batch eager."""
    from sglang.srt.disaggregation.decode import ced_tail_pick

    lens = [20, 500, 30, 128, 127, 4000, 64]
    assert ced_tail_pick(lens, window=128, graph_reqs=4, max_reqs=16) == [0, 2, 4, 6]
    assert ced_tail_pick(lens[1:], window=128, graph_reqs=4, max_reqs=16) == [0, 2, 4]


def test_full_window_tails_keep_the_graph_size_and_short_tails_fill_the_cap():
    from sglang.srt.disaggregation.decode import ced_tail_pick

    assert ced_tail_pick([200] * 10, window=128, graph_reqs=4, max_reqs=16) == [
        0,
        1,
        2,
        3,
    ]
    assert ced_tail_pick([10] * 20, window=128, graph_reqs=4, max_reqs=16) == list(
        range(16)
    )
    # Free decode slots (max_reqs) bound both kinds.
    assert ced_tail_pick([200] * 10, window=128, graph_reqs=4, max_reqs=2) == [0, 1]


def test_tail_batch_is_built_with_the_real_init_new_signature():
    """The CED tail replay is the only caller of init_new outside upstream's own
    paths, so a new required argument there must fail here, not on decode."""
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    req = SimpleNamespace(
        origin_input_ids=list(range(300)), init_next_round_input=lambda cache: None
    )
    s = SimpleNamespace(
        waiting_queue=[req],
        req_to_token_pool=SimpleNamespace(size=4),
        max_running_requests=4,
        sliding_window_size=128,
        prefill_launched_reqs=[],
        token_to_kv_pool_allocator=SimpleNamespace(page_size=64),
        tree_cache=None,
        model_config=None,
        enable_overlap=False,
        spec_algorithm=None,
        device="cpu",
        _defer_ced_tail_batch=lambda running, target: False,
    )
    module = "sglang.srt.disaggregation.decode"
    with (
        patch.object(ScheduleBatch, "init_new", autospec=True) as init_new,
        patch(f"{module}.move"),
        patch(f"{module}.set_time_batch"),
        patch(f"{module}.ced_boundary_enabled", return_value=False),
        patch(
            f"{module}.get_disagg",
            return_value=SimpleNamespace(disaggregation_decode_enable_radix_cache=True),
        ),
    ):
        batch = SchedulerDisaggregationDecodeMixin._get_new_ced_tail_batch(
            s, SimpleNamespace(batch_size=lambda: 0)
        )
    assert batch is init_new.return_value
    assert init_new.call_args.kwargs["device"] == "cpu"
    # 300 - 128 = 172, page aligned down.
    assert (req.prefix_len, req.extend_end) == (128, 300)
