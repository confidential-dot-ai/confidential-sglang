"""Captured CED attention must refresh every request-dependent input."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.model_executor.runner.ced_tail_graph import (
    _CORE_INPUTS,
    CedLateGraph,
    _late_spans,
)


def test_replay_refreshes_owned_inputs_without_rebinding():
    def metadata(value):
        return SimpleNamespace(
            core_attn_metadata=SimpleNamespace(
                **{
                    name: torch.full((2, 3), value, dtype=torch.int32)
                    for name in _CORE_INPUTS
                }
            ),
            late_layer_tail=SimpleNamespace(swa_out_cache_loc=torch.full((2,), value)),
        )

    graph = CedLateGraph.__new__(CedLateGraph)
    graph.metadata = metadata(-1)
    graph.inputs = [torch.zeros(2, 3), None]
    graph.outputs = object()
    graph.graph = Mock()
    pointers = [
        getattr(graph.metadata.core_attn_metadata, n).data_ptr() for n in _CORE_INPUTS
    ]
    for value in (7, 13):
        source = metadata(value)
        assert (
            graph.replay(
                SimpleNamespace(forward_metadata=source),
                [torch.full((2, 3), float(value)), None],
            )
            is graph.outputs
        )
        assert graph.inputs[0].eq(value).all()
        assert graph.metadata.late_layer_tail.swa_out_cache_loc.eq(value).all()
        for name, pointer in zip(_CORE_INPUTS, pointers):
            dst = getattr(graph.metadata.core_attn_metadata, name)
            assert dst.data_ptr() == pointer
            assert dst.eq(value).all()
            assert dst.data_ptr() != getattr(source.core_attn_metadata, name).data_ptr()
    assert graph.graph.replay.call_count == 2


def test_constructor_owns_frozen_tail_write_locations(monkeypatch):
    from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
    from sglang.srt.model_executor.runner import ced_tail_graph

    loc = torch.tensor([17, 18], dtype=torch.int32)
    tail = LateLayerTail(
        token_indices=torch.arange(2),
        positions=torch.arange(2),
        extend_seq_lens=torch.tensor([2]),
        extend_seq_lens_cpu=[2],
        swa_out_cache_loc=loc,
    )
    metadata = SimpleNamespace(
        core_attn_metadata=SimpleNamespace(**{name: None for name in _CORE_INPUTS}),
        late_layer_tail=tail,
    )
    backend = SimpleNamespace(forward_metadata=metadata)
    capture = SimpleNamespace(disable_dispose_tensor=False)
    monkeypatch.setattr(
        ced_tail_graph, "get_flags", lambda: SimpleNamespace(capture=capture)
    )
    for name in ("CUDAGraph", "Stream", "current_stream", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    from sglang.srt.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "graph_capture", lambda *a, **kw: nullcontext())
    graph = CedLateGraph(
        SimpleNamespace(late_layer_start=21, end_layer=21),
        backend,
        SimpleNamespace(num_token_non_padded=None),
        [torch.arange(2), torch.ones(2, 3), None, None, None],
        False,
    )
    assert backend.forward_metadata is metadata
    assert metadata.late_layer_tail is tail
    assert graph.metadata.late_layer_tail.swa_out_cache_loc.data_ptr() != loc.data_ptr()
    graph.metadata.late_layer_tail.swa_out_cache_loc.fill_(99)
    assert loc.tolist() == [17, 18]
    assert not capture.disable_dispose_tensor


def test_v41_late_index_sources_are_eager_boundaries():
    model = SimpleNamespace(
        late_layer_start=21,
        end_layer=40,
        layers=[
            SimpleNamespace(
                engram=None,
                self_attn=SimpleNamespace(
                    compressor=None, indexer=object() if i in (24, 28, 32, 36) else None
                ),
            )
            for i in range(40)
        ],
    )
    spans = list(_late_spans(model))
    assert [(a, b) for a, b, capture in spans if capture] == [
        (21, 24),
        (25, 28),
        (29, 32),
        (33, 36),
        (37, 40),
    ]
    assert [a for a, _, capture in spans if not capture] == [24, 28, 32, 36]
    assert [i for a, b, _ in spans for i in range(a, b)] == list(range(21, 40))


def test_late_source_break_uses_current_batch_and_publishes_owned_indices():
    graph = CedLateGraph.__new__(CedLateGraph)
    graph.break_sources = True
    graph.metadata = SimpleNamespace(
        core_attn_metadata=SimpleNamespace(
            **{name: torch.zeros(2, 3, dtype=torch.int32) for name in _CORE_INPUTS}
        )
    )
    captured_batch = object()
    seen = []
    backend = SimpleNamespace(forward_metadata=graph.metadata)

    def source(*, forward_batch):
        seen.append(forward_batch)
        assert backend.forward_metadata is graph.source_metadata
        for name in _CORE_INPUTS:
            getattr(backend.forward_metadata.core_attn_metadata, name).add_(1)

    backend.forward_low_ratio_sources = source
    graph.backend = backend
    for value in (7, 19):
        graph.live_batch = object()
        graph.live_metadata = SimpleNamespace(
            core_attn_metadata=SimpleNamespace(
                **{
                    name: torch.full((2, 3), value, dtype=torch.int32)
                    for name in _CORE_INPUTS
                }
            )
        )
        with graph.source_breaks():
            backend.forward_low_ratio_sources(forward_batch=captured_batch)
        assert seen[-1] is graph.live_batch
        assert backend.forward_metadata is graph.metadata
        assert backend.forward_low_ratio_sources is source
        for name in _CORE_INPUTS:
            assert getattr(graph.metadata.core_attn_metadata, name).eq(value + 1).all()
            assert getattr(graph.live_metadata.core_attn_metadata, name).eq(value).all()


def test_replay_refreshes_the_positions_mega_attention_ropes_with():
    # Stale capture positions roped every late layer's output at the wrong offsets.
    assert {"positions_casual", "seq_lens_casual"} <= set(_CORE_INPUTS)


def test_late_source_break_reads_the_live_request_state():
    # A break that read the capture batch's page table scored the wrong request's KV.
    graph = CedLateGraph.__new__(CedLateGraph)
    graph.break_sources = True
    graph.metadata = SimpleNamespace(
        core_attn_metadata=SimpleNamespace(
            page_table=torch.zeros(1, 4, dtype=torch.int32),
            raw_out_loc=torch.zeros(2, dtype=torch.int32),
            **{name: torch.zeros(2, 3, dtype=torch.int32) for name in _CORE_INPUTS},
        )
    )
    owned = {
        name: getattr(graph.metadata.core_attn_metadata, name) for name in _CORE_INPUTS
    }
    seen = []
    backend = SimpleNamespace(forward_metadata=graph.metadata)

    def source(*, forward_batch):
        core = backend.forward_metadata.core_attn_metadata
        seen.append((core.page_table, core.raw_out_loc))
        for name in _CORE_INPUTS:
            assert getattr(core, name) is owned[name]

    backend.forward_low_ratio_sources = source
    graph.backend = backend
    for value in (7, 19):
        live_core = SimpleNamespace(
            page_table=torch.full((1, 4), value, dtype=torch.int32),
            raw_out_loc=torch.full((2,), value, dtype=torch.int32),
            **{
                name: torch.full((2, 3), value, dtype=torch.int32)
                for name in _CORE_INPUTS
            },
        )
        graph.live_batch = object()
        graph.live_metadata = SimpleNamespace(core_attn_metadata=live_core)
        with graph.source_breaks():
            backend.forward_low_ratio_sources(forward_batch=None)
        page_table, raw_out_loc = seen[-1]
        assert page_table is live_core.page_table
        assert raw_out_loc is live_core.raw_out_loc
        for name in _CORE_INPUTS:
            assert getattr(live_core, name) is not owned[name]
            assert getattr(live_core, name).eq(value).all()
    assert graph.metadata.core_attn_metadata.page_table.eq(0).all()


def test_tail_start_source_layer_is_eager_and_precedes_the_full_graph():
    # Decoder SWA bounded replay starts the tail at the last kv_source layer,
    # which still owns its compressor (skipped inside the tail) and indexer.
    from sglang.srt.model_executor.runner.ced_tail_graph import _full_graph_start

    model = SimpleNamespace(
        late_layer_start=20,
        end_layer=40,
        layers=[
            SimpleNamespace(
                engram=None,
                self_attn=SimpleNamespace(
                    compressor=object() if i == 20 else None,
                    indexer=object() if i in (20, 24) else None,
                ),
            )
            for i in range(40)
        ],
    )
    spans = list(_late_spans(model))
    assert [a for a, _, capture in spans if not capture] == [20, 24]
    assert [(a, b) for a, b, capture in spans if capture] == [(21, 24), (25, 40)]
    assert [i for a, b, _ in spans for i in range(a, b)] == list(range(20, 40))
    assert _full_graph_start(model) == 21


def test_precapture_takes_the_largest_tail_first(monkeypatch):
    """The late graphs share one pool, so capturing small to large made each
    size allocate its own blocks (2.0 GiB for 128-384 rows on a 1M decode,
    and no room left for 512). Sizes are captured largest first, and a size
    that fails does not cost the smaller ones their graphs."""
    from types import SimpleNamespace

    from sglang.srt.disaggregation import ced_boundary
    from sglang.srt.model_executor.runner import ced_graph_cache, ced_tail_graph
    from sglang.srt import runtime_context

    monkeypatch.setenv("SGLANG_DSV41_CED_TAIL_GRAPH_PRECAPTURE_REQS", "2,4,1,3")
    monkeypatch.setenv("SGLANG_DSV41_CED_TAIL_LATE_GRAPH", "1")
    monkeypatch.setattr(ced_boundary, "ced_boundary_enabled", lambda: True)
    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="decode"),
    )
    monkeypatch.setattr(ced_graph_cache, "freeze_captures", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    order = []

    def dummy_run(num_reqs, **kwargs):
        order.append(num_reqs)
        if num_reqs == 4:
            raise RuntimeError("out of memory")

    eager_runner = Mock(_dummy_run=Mock(side_effect=dummy_run))
    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hc_mult=4, hidden_size=8)
        ),
        sliding_window_size=128,
        page_size=256,
        device="cpu",
        model=SimpleNamespace(
            model=SimpleNamespace(late_layer_start=0, end_layer=0, layers=[])
        ),
    )
    ced_tail_graph.precapture_ced_late_graphs(
        model_runner=model_runner, eager_runner=eager_runner
    )
    assert order == [4, 3, 2, 1]


def _precapture_with_free_memory(monkeypatch, free_gib):
    """Pre-capture sizes 1-4 (128-512 tail rows) against a fake allocator: a
    capture needs 8 GiB free first, costs 0.35 GiB per 128 rows, and reuses a
    freed block of the shared pool that is large enough (as the late graphs'
    pool does). Returns the capture order and the rows captured at the end."""
    from types import SimpleNamespace

    from sglang.srt import runtime_context
    from sglang.srt.disaggregation import ced_boundary
    from sglang.srt.model_executor.runner import ced_graph_cache, ced_tail_graph

    monkeypatch.setenv("SGLANG_DSV41_CED_TAIL_GRAPH_PRECAPTURE_REQS", "1,2,3,4")
    monkeypatch.setenv("SGLANG_DSV41_CED_TAIL_LATE_GRAPH", "1")
    monkeypatch.setattr(ced_boundary, "ced_boundary_enabled", lambda: True)
    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="decode"),
    )
    monkeypatch.setattr(ced_graph_cache, "freeze_captures", lambda: None)
    for name in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **kw: None)
    model = SimpleNamespace(late_layer_start=0, end_layer=0, layers=[])
    blocks, order = [], []

    def dummy_run(num_reqs, **kwargs):
        order.append(num_reqs)
        if getattr(model, "_ced_full_late_pool", None) is None:
            blocks.clear()
            model._ced_full_late_pool = object()
        if free_gib - sum(blocks) < 8.0:
            return
        cost = 0.35 * num_reqs
        if not any(block >= cost for block in blocks):
            blocks.append(cost)
        rows = num_reqs * 128
        cache = model.__dict__.setdefault("_ced_full_late_graphs", {})
        cache[((None, ((rows, 4, 8), torch.bfloat16)), False)] = object()

    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hc_mult=4, hidden_size=8)
        ),
        sliding_window_size=128,
        page_size=256,
        device="cpu",
        model=SimpleNamespace(model=model),
    )
    ced_tail_graph.precapture_ced_late_graphs(
        model_runner=model_runner,
        eager_runner=Mock(_dummy_run=Mock(side_effect=dummy_run)),
    )
    return order, ced_tail_graph._captured_tail_rows(model)


def test_precapture_keeps_the_small_tails_when_not_all_fit(monkeypatch):
    """With 8.41 GiB free after the verify graphs, largest first captured only
    the 512-row graph, so the common 128-384 row tails ran eagerly. When not
    every size fits, the pre-capture starts over smallest first."""
    order, captured = _precapture_with_free_memory(monkeypatch, free_gib=8.41)
    assert order == [4, 3, 2, 1, 1, 2, 3, 4]
    assert captured == [128, 256]


def test_precapture_keeps_largest_first_when_all_fit(monkeypatch):
    """Everything fits: one largest-first pass, sharing one block."""
    order, captured = _precapture_with_free_memory(monkeypatch, free_gib=9.5)
    assert order == [4, 3, 2, 1]
    assert captured == [128, 256, 384, 512]
