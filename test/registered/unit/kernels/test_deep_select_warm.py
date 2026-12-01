"""deep_select top-k: every cluster module launches once before serving."""

import torch

from sglang.kernels.ops.attention import deep_select
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_every_cluster_module_and_the_fallback_launch_once_on_a_shape_they_serve(
    monkeypatch,
):
    """Lane 10 loaded the indexer top-k's cluster-size 2, 3, 4, 8 and 16 modules
    after the serving mark: a call reaches only the module its row count picks.
    Warming launches each module once, on a shape the dispatch itself would
    send to that module, and runs once per dispatch, never inside a capture."""
    tiers = [(4, "c16"), (9, "c8"), (18, "c4")]
    dispatch = deep_select._CachedModuleDispatch(
        [name for _, name in tiers], [rows for rows, _ in tiers], "fallback"
    )
    launched = []

    def launch(module, rows, vocab):
        launched.append(module)
        assert dispatch(rows, vocab) == module

    dispatch.warm(launch)
    assert launched == ["c16", "c8", "c4", "fallback"] and dispatch.warmed

    cpu = torch.zeros(1)
    assert not deep_select._may_warm(cpu)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not deep_select._may_warm(cpu)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert deep_select._may_warm(cpu)
