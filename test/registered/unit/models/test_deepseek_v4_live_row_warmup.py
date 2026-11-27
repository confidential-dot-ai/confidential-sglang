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
