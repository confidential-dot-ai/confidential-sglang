"""DeepSeek-V4.1 live-row GEMM warmup: every distinct set of low-ratio source
projections on this stage (one layer each: layers of a kind share shapes) runs
at every M from 1 to the most rows a batch can carry. cuBLASLt loads a kernel
library for an M it has not seen, which after warmup can hang under CC (vb12,
lane 4: cublasLtTSSMatmul at a new M in an eager break)."""

from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.dsv4 import dsv41_sparse
from sglang.srt.models import deepseek_v4_warmup
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeCompressor:
    def __init__(self, ratio, fused, calls):
        self.compress_ratio, self.use_fused_gate, self.calls = ratio, fused, calls

    def project(self, x):
        self.calls.append(("project", self.compress_ratio, x.shape[0]))


class FakeIndexer:
    def __init__(self, owns_k, calls):
        self.owns_k, self.calls = owns_k, calls

    def queries(self, q_lora, freqs):
        assert q_lora.shape[0] == freqs.shape[0]
        self.calls.append(("queries", q_lora.shape[0]))

    def head_weights(self, x):
        self.calls.append(("head_weights", x.shape[0]))

    def forward_wk(self, latent):
        self.calls.append(("wk", latent.shape[0]))


def test_each_distinct_projection_set_runs_at_every_row_count(monkeypatch):
    monkeypatch.setattr(dsv41_sparse, "DeepseekV41Compressor", FakeCompressor)
    monkeypatch.setattr(dsv41_sparse, "DeepseekV41Indexer", FakeIndexer)
    calls = []

    def attn(compressor, indexer):
        return SimpleNamespace(
            compressor=compressor,
            indexer=indexer,
            head_dim=8,
            freqs_cis=torch.zeros(16, 4, dtype=torch.complex64),
        )

    layers = [
        attn(None, None),  # not a low-ratio layer
        attn(FakeCompressor(1, False, calls), FakeIndexer(True, calls)),
        attn(FakeCompressor(2, True, calls), None),
        attn(FakeCompressor(1, False, calls), FakeIndexer(True, calls)),  # repeat
        attn(FakeCompressor(2, True, calls), None),  # repeat
        attn(None, FakeIndexer(False, calls)),
    ]
    # A PP stage sees layers 1..5 only.
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8, q_lora_rank=4),
        model=SimpleNamespace(
            start_layer=1,
            end_layer=6,
            layers=[SimpleNamespace(self_attn=a) for a in layers],
        ),
    )
    n = deepseek_v4_warmup.warm_live_row_gemms(model, max_rows=40, device="cpu")
    every = list(range(1, 41))
    assert [
        m for op, r, m in (c for c in calls if c[0] == "project") if r == 1
    ] == every
    assert [
        m for op, r, m in (c for c in calls if c[0] == "project") if r == 2
    ] == every
    assert [c[-1] for c in calls if c[0] == "queries"] == every + every
    assert [c[-1] for c in calls if c[0] == "wk"] == every  # only the layer owning k
    assert n == 40 * (1 + 3) + 40 + 40 * 2


def test_every_eager_gemm_shape_is_swept_at_every_row_count(monkeypatch, caplog):
    """Lane 10: cuBLASLt loaded kernels after the serving mark for eager GEMM
    shapes the low-ratio sweep never ran. Every shape a call site notes is
    swept at every M once: the boot's shapes when sweeping starts, a later one
    at its first note, one the low-ratio warmup covered never again. After the
    serving mark a GEMM at an unswept M logs its stack once; a sweep's own GEMMs
    never log."""
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.srt.layers import eager_gemm_shapes as shapes

    monkeypatch.setattr(shapes, "_shapes", shapes._Shapes())
    monkeypatch.setattr(shapes, "active", True)
    runs = []

    def bf16(*shape):
        return torch.randn(*shape).to(torch.bfloat16)

    def gemm(cols, *, m):
        w = bf16(3, cols)

        def run(rows):
            runs.append((cols, rows.shape[0]))
            return linear_bf16_fp32(rows, w)

        shapes.note("site", bf16(m, cols), w, run)

    gemm(8, m=2)  # noted while the server boots
    gemm(16, m=3)
    with shapes.covering(6):
        linear_bf16_fp32(bf16(4, 24), bf16(5, 24))
    assert runs == []
    assert shapes.start_sweeping(max_rows=6) == 12
    assert sorted(runs) == [(8, m) for m in range(1, 7)] + [
        (16, m) for m in range(1, 7)
    ]
    runs.clear()
    gemm(32, m=1)  # first noted after boot: swept at once
    assert runs == [(32, m) for m in range(1, 7)]
    runs.clear()
    linear_bf16_fp32(bf16(2, 24), bf16(5, 24))  # covered by the low-ratio warmup
    gemm(8, m=5)
    assert runs == []
    shapes.set_serving()
    with caplog.at_level("WARNING"):
        gemm(8, m=6)
        gemm(8, m=7)
        gemm(8, m=7)
    logged = [r.getMessage() for r in caplog.records if "unswept" in r.getMessage()]
    assert len(logged) == 1 and "M 7 (swept to 6)" in logged[0]
    assert runs == []


def test_moe_tile_warmup_reaches_every_tile_and_bucket(monkeypatch):
    """Lane 10 loaded trtllm-gen MoE GEMMs (t128x32x256 and others) under a C=16
    load: the tile follows tokens per expert, the tactic the power-of-two
    bucket. Each distinct routed block (hash layers excluded) runs at every
    power of two and at and just above each tile threshold, and every count
    picks its own default tile in turn."""
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        _trtllm_moe_default_tile_n,
    )
    from sglang.srt.models import deepseek_v2

    counts = deepseek_v4_warmup.moe_token_counts(
        max_rows=8192, top_k=6, num_local_experts=256
    )
    assert {1, 2, 4, 4096, 8192} <= set(counts) and counts == sorted(set(counts))
    tiles = {_trtllm_moe_default_tile_n(m, 6, 256) for m in counts}
    reachable = {_trtllm_moe_default_tile_n(m, 6, 256) for m in range(1, 8193)}
    assert tiles == reachable
    many = deepseek_v4_warmup.moe_token_counts(
        max_rows=1 << 16, top_k=6, num_local_experts=256
    )
    assert {_trtllm_moe_default_tile_n(m, 6, 256) for m in many} == {
        _trtllm_moe_default_tile_n(m, 6, 256) for m in range(1, (1 << 16) + 1)
    }

    class FakeMoE:
        def __init__(self, method, is_hash, calls):
            self.is_hash = is_hash
            self.experts = _Experts(method, calls)
            self.gate = lambda x: x.sum(-1, keepdim=True)
            self.topk = lambda x, logits: logits

    class _Experts:
        def __init__(self, method, calls):
            self.top_k, self.num_local_experts = 2, 8
            self.quant_method = type(method, (), {})()
            self.calls = calls

        def __call__(self, x, topk_output):
            self.calls.append((type(self.quant_method).__name__, x.shape[0]))

    monkeypatch.setattr(deepseek_v2, "DeepseekV2MoE", FakeMoE)
    calls = []
    mlps = [
        FakeMoE("A", True, calls),  # hash layer
        FakeMoE("A", False, calls),
        SimpleNamespace(),  # dense
        FakeMoE("A", False, calls),  # repeat
        FakeMoE("B", False, calls),
    ]
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4),
        model=SimpleNamespace(
            start_layer=0,
            end_layer=5,
            layers=[SimpleNamespace(mlp=m) for m in mlps],
        ),
    )
    runs = deepseek_v4_warmup.warm_moe_tiles(model, max_rows=40, device="cpu")
    expected = deepseek_v4_warmup.moe_token_counts(
        max_rows=40, top_k=2, num_local_experts=8
    )
    assert calls == [("A", m) for m in expected] + [("B", m) for m in expected]
    assert runs == 2 * len(expected)


def test_torch_size_class_warmup_sorts_every_length_class_and_row_shape(monkeypatch):
    """Lane 10 loaded torch sort kernels (warp merge, bitonic, medium radix),
    index_fill_ and cat after the serving mark: torch picks the sort kernel by
    slice length and row count. The warmup sorts every dtype at a length in
    each class, one row and many, both directions, stable or not."""
    sorts = []
    real_sort = torch.sort

    def sort(keys, **kwargs):
        sorts.append((keys.dtype, keys.shape, kwargs["descending"], kwargs["stable"]))
        return real_sort(keys, **kwargs)

    monkeypatch.setattr(deepseek_v4_warmup, "TORCH_SORT_LENGTHS", (16, 100, 2000))
    monkeypatch.setattr(torch, "sort", sort)
    ops = deepseek_v4_warmup.warm_torch_size_classes(device="cpu")
    for dtype in deepseek_v4_warmup.TORCH_WARM_DTYPES:
        for length in (16, 100, 2000):
            for rows in deepseek_v4_warmup.TORCH_SORT_ROWS:
                for flags in (
                    (False, False),
                    (False, True),
                    (True, False),
                    (True, True),
                ):
                    assert (dtype, torch.Size([rows, length]), *flags) in sorts
    assert ops > len(sorts)


def test_hc_mix_warmup_covers_every_kernel_variant_row_class(monkeypatch):
    """Lane 10 loaded _hc_mix_reduce_sinkhorn_kernel at the first stable prompt:
    a prefill row count no warmup ran. The warmup runs the first layer's
    attention and FFN mix stats at a row count in every variant class: 1, both
    sides of divisibility by 16, the 32 and 4096 path edges, and the edge where
    the deepgemm path halves its slices."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    counts = deepseek_v4_warmup.hc_mix_row_counts(max_rows=8192, num_sms=148)
    assert {1, 15, 16, 17, 31, 32, 33, 4095, 4096, 4097, 8191, 8192} <= set(counts)
    assert {575, 576, 577} <= set(counts)  # 148 // 16 waves of 64-row blocks
    assert max(deepseek_v4_warmup.hc_mix_row_counts(max_rows=100, num_sms=None)) == 100

    seen = []
    monkeypatch.setattr(mhc, "mix_stats", lambda hc, x: seen.append((hc, x.shape)))
    cfg = SimpleNamespace(mult=4, hidden=8)
    layer = SimpleNamespace(
        attn_hc=SimpleNamespace(cfg=cfg), ffn_hc=SimpleNamespace(cfg=cfg)
    )
    model = SimpleNamespace(model=SimpleNamespace(start_layer=3, layers={3: layer}))
    runs = deepseek_v4_warmup.warm_hc_mix_shapes(model, max_rows=64, device="cpu")
    expected = deepseek_v4_warmup.hc_mix_row_counts(max_rows=64, num_sms=None)
    assert runs == 2 * len(expected)
    assert [s[0] for _, s in seen] == expected + expected
    assert all(s[1:] == (4, 8) for _, s in seen)


def test_torch_warmup_cats_contiguous_same_shape_parts_of_every_rank(monkeypatch):
    """Decode loaded CatArrayBatchedCopy_contig after the mark: torch picks it for
    contiguous same-shape inputs, one instance per rank and alignment. The warmup
    cats such parts at ranks 2 to 4 (rows included), aligned and not, along
    every dim."""
    cats = []
    real_cat = torch.cat

    def cat(parts, dim=0):
        if all(p.is_contiguous() and p.shape == parts[0].shape for p in parts):
            cats.append(
                (parts[0].dim(), tuple(parts[0].shape[1:]), dim, parts[0].dtype)
            )
        return real_cat(parts, dim=dim)

    monkeypatch.setattr(deepseek_v4_warmup, "TORCH_SORT_LENGTHS", (16,))
    monkeypatch.setattr(torch, "cat", cat)
    deepseek_v4_warmup.warm_torch_size_classes(device="cpu")
    for dtype in deepseek_v4_warmup.TORCH_WARM_DTYPES:
        for shape in deepseek_v4_warmup.TORCH_CAT_SHAPES:
            for dim in range(len(shape) + 1):
                assert (len(shape) + 1, shape, dim, dtype) in cats
