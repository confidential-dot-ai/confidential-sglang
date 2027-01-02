"""A CED-split decode worker replays prompt tails and may have to encode images,
so it must keep the vision tower that other pure decode workers skip."""

from types import SimpleNamespace

import pytest

from sglang.srt import runtime_context
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("ced_split", [False, True])
def test_only_a_non_ced_decode_worker_skips_the_vision_tower(monkeypatch, ced_split):
    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(
            disaggregation_mode="decode", enable_pd_role_switch=False
        ),
    )
    config = SimpleNamespace(encoder_only=False, language_model_only=False)
    with envs.SGLANG_OPT_DSV41_CED_SPLIT.override(ced_split):
        assert runtime_context.should_skip_vision_tower(config) is not ced_split
