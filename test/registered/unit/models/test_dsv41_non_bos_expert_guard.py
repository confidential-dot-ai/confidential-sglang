"""Unit tests for the DeepSeek-V4.1-Flash-1214 non-BOS MoE router guard."""

from __future__ import annotations

import contextlib
import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.multimodal.dsv41.vl_routing as vr
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.forward_batch import set_forward_batch
from sglang.srt.runtime_context import get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@contextmanager
def _temp_env(**updates):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _make_fake_moe(
    layer_id: int = 20,
    model_type: str = "deepseek_v41",
    is_nextn: bool = False,
    num_experts: int = 384,
    num_hidden_layers: int = 40,
):
    torch.manual_seed(1234 + layer_id)
    bias = torch.randn(num_experts, dtype=torch.float32) * 0.2
    bias_vl = torch.randn(num_experts, dtype=torch.float32) * 0.2
    topk_config = SimpleNamespace(
        top_k=6,
        num_shared_topk_slots=0,
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        scoring_func="sqrtsoftplus",
        shared_experts=None,
        runner_backend=None,
    )
    topk = SimpleNamespace(
        topk_config=topk_config,
        routing_inputs=lambda: (None, None),
    )
    gate = SimpleNamespace(
        e_score_correction_bias=bias,
        e_score_correction_bias_vl=bias_vl,
    )
    config = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=num_hidden_layers,
        bos_token_id=0,
        image_token_id=129264,
    )
    return SimpleNamespace(
        layer_id=layer_id,
        is_nextn=is_nextn,
        config=config,
        gate=gate,
        topk=topk,
    )


class TestDSV41NonBosExpertGuard(CustomTestCase):
    def test_mask_table_invariants(self):
        table = vr._DSV41_1214_NON_BOS_EXPERT_MASK
        self.assertEqual(sum(len(v) for v in table.values()), 22)
        self.assertEqual(len(table), 19)
        for layer_id, experts in table.items():
            self.assertGreaterEqual(layer_id, 15)
            self.assertLessEqual(layer_id, 37)
            self.assertEqual(len(experts), len(set(experts)))
            for eid in experts:
                self.assertGreaterEqual(eid, 0)
                self.assertLess(eid, 384)
        # True BOS spine experts present; pruned non-BOS layers & L36 E370 untouched
        self.assertEqual(table[15], (355,))
        self.assertEqual(table[16], (3,))
        self.assertEqual(table[18], (147,))
        self.assertEqual(table[20], (180,))
        self.assertEqual(table[26], (170,))
        self.assertEqual(table[29], (18, 243))
        self.assertEqual(table[30], (50,))
        self.assertEqual(table[35], (282, 316, 364))
        self.assertEqual(table[37], (290,))
        self.assertNotIn(234, table[20])
        self.assertNotIn(299, table[21])
        for untouched in (0, 14, 17, 19, 32, 36, 38, 39):
            self.assertNotIn(untouched, table)

    def test_checkpoint_name_detection_and_env_gating(self):
        moe20 = _make_fake_moe(layer_id=20)
        moe14 = _make_fake_moe(layer_id=14)
        moe19 = _make_fake_moe(layer_id=19)
        moe36 = _make_fake_moe(layer_id=36)
        moe38 = _make_fake_moe(layer_id=38)
        moe_draft = _make_fake_moe(layer_id=20, is_nextn=True)
        moe_other = _make_fake_moe(layer_id=20, model_type="deepseek_v3")
        moe_60l = _make_fake_moe(layer_id=20, num_hidden_layers=60)
        moe_256e = _make_fake_moe(layer_id=20, num_experts=256)

        for off_val in ("0", "false", "off", ""):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD=off_val):
                self.assertFalse(vr.non_bos_expert_guard_active(moe20))

        for on_val in ("1", "true", "on"):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD=on_val):
                self.assertTrue(vr.non_bos_expert_guard_active(moe20))
                self.assertFalse(vr.non_bos_expert_guard_active(moe14))
                self.assertFalse(vr.non_bos_expert_guard_active(moe19))
                self.assertFalse(vr.non_bos_expert_guard_active(moe36))
                self.assertFalse(vr.non_bos_expert_guard_active(moe38))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_draft))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_other))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_60l))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_256e))

        auto_cases = [
            ("deepseek-ai/DeepSeek-V4.1-Flash-1214", None, True),
            ("/home/admin/DeepSeek-V4.1-Flash-1214/", None, True),
            ("nvidia/DeepSeek-V4.1-Flash-1214-NVFP4", None, True),
            ("/mnt/local-model", "DeepSeek-V4.1-Flash-1214", True),
            ("deepseek-ai/DeepSeek-V4.1-Flash", None, False),
            ("deepseek-ai/DeepSeek-V4.1-Flash-1017", None, False),
            ("/tmp/exp_1214/DeepSeek-V4.1-Flash-1017", None, False),
            ("deepseek-ai/DeepSeek-V4.1-Flash-12140", None, False),
            ("/mnt/local-model", "DeepSeek-V4.1-Flash", False),
        ]
        for model_path, served_name, expected in auto_cases:
            with (
                self.subTest(model_path=model_path, served_name=served_name),
                _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="auto"),
                mock.patch.object(
                    vr,
                    "get_model",
                    return_value=SimpleNamespace(model_path=model_path),
                ),
                mock.patch.object(
                    vr,
                    "get_serving",
                    return_value=SimpleNamespace(served_model_name=served_name),
                ),
            ):
                self.assertEqual(vr.non_bos_expert_guard_active(moe20), expected)

        with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="invalid_mode"):
            with self.assertRaises(ValueError):
                vr.non_bos_expert_guard_active(moe20)

    def test_bias_cache_pointer_stability_and_invalidation(self):
        moe = _make_fake_moe(layer_id=20)
        b = moe.gate.e_score_correction_bias
        bvl = moe.gate.e_score_correction_bias_vl
        with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
            pair1 = vr._get_non_bos_masked_biases(moe, b, bvl)
            pair2 = vr._get_non_bos_masked_biases(moe, b, bvl)
            self.assertIsNotNone(pair1)
            self.assertIs(pair1[0], pair2[0])
            self.assertIs(pair1[1], pair2[1])
            self.assertEqual(pair1[0][180].item(), vr._NON_BOS_MASK_PENALTY)
            self.assertEqual(pair1[0][234].item(), b[234].item())
            self.assertEqual(pair1[1][180].item(), vr._NON_BOS_MASK_PENALTY)
            self.assertEqual(pair1[0][0].item(), b[0].item())
            # In-place mutation increments _version and rebuilds cache
            b[0] += 0.5
            pair3 = vr._get_non_bos_masked_biases(moe, b, bvl)
            self.assertIsNot(pair1[0], pair3[0])
            self.assertAlmostEqual(pair3[0][0].item(), b[0].item(), places=6)

    def test_pytorch_routing_preserves_bos_and_masks_non_bos(self):
        moe20 = _make_fake_moe(layer_id=20)
        torch.manual_seed(7)
        logits = torch.randn(4, 384, dtype=torch.float32)
        logits[:, 180] = 100.0
        logits[:, 234] = 90.0
        input_ids = torch.tensor([0, 42, 129264, 999], dtype=torch.int32)

        def fake_finish(_moe, _logits, w, idx, _ntnp, _info, padded_rows_masked=False):
            return w, idx

        with (
            mock.patch.object(vr, "is_cuda", return_value=False),
            mock.patch.object(vr, "_finish_vision_topk", side_effect=fake_finish),
            mock.patch.object(
                vr,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: False),
            ),
        ):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="0"):
                out_base = vr.vision_topk(moe20, logits, input_ids)
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
                out_guard = vr.vision_topk(moe20, logits, input_ids)

            # Row 0 (BOS): bitwise identical to unpatched baseline, still selects 180 & 234
            self.assertTrue(torch.equal(out_guard.topk_ids[0], out_base.topk_ids[0]))
            self.assertTrue(
                torch.equal(out_guard.topk_weights[0], out_base.topk_weights[0])
            )
            self.assertIn(180, out_guard.topk_ids[0].tolist())
            self.assertIn(234, out_guard.topk_ids[0].tolist())

            # Rows 1, 2 (image), 3 (text): never select masked 180; unmasked 234 stays
            # selectable; weights stay renormalized to route_scale=2.5
            for row in (1, 2, 3):
                ids = out_guard.topk_ids[row].tolist()
                self.assertNotIn(180, ids)
                self.assertIn(234, ids)
                self.assertAlmostEqual(
                    float(out_guard.topk_weights[row].sum().item()), 2.5, places=4
                )

            # Multi-expert guarded layer L35: masks all three (282, 316, 364) for non-BOS
            moe35 = _make_fake_moe(layer_id=35)
            logits35 = torch.randn(3, 384, dtype=torch.float32)
            for eid in (282, 316, 364):
                logits35[:, eid] = 100.0
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
                out35 = vr.vision_topk(
                    moe35, logits35, torch.tensor([0, 42, 99], dtype=torch.int32)
                )
            self.assertTrue({282, 316, 364}.issubset(set(out35.topk_ids[0].tolist())))
            for row in (1, 2):
                self.assertTrue(
                    {282, 316, 364}.isdisjoint(set(out35.topk_ids[row].tolist()))
                )

            # Decode with input_ids=None still applies non-BOS mask
            decode_fb = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend=lambda: False)
            )
            with (
                _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"),
                get_forward().scoped(forward_batch=decode_fb),
            ):
                out_dec = vr.vision_topk(moe20, logits[:2], None)
            for row in (0, 1):
                self.assertNotIn(180, out_dec.topk_ids[row].tolist())

    def _run_cuda_dispatch(self, moe, logits, input_ids, num_non_padded, scope):
        """Run vision_topk's CUDA branch with a fake fused gate; return (calls, out)."""
        calls = []

        def fake_fused_gate(scores, bias, **kwargs):
            calls.append(kwargs)
            m = scores.shape[0]
            # Tag rows by which bias the kernel's alt slot carries.
            alt = kwargs.get("bias_alt")
            tag = 7 if alt is moe.gate.e_score_correction_bias else 9
            w = torch.full((m, kwargs["topk"]), float(tag))
            idx = torch.full((m, kwargs["topk"]), tag, dtype=torch.int32)
            if kwargs.get("packed_out") is not None:
                kwargs["packed_out"].fill_(tag)
            return w, idx

        def fake_finish(_moe, _logits, w, idx, _ntnp, _info, padded_rows_masked=False):
            return w, idx

        with (
            _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"),
            mock.patch.object(vr, "is_cuda", return_value=True),
            mock.patch.object(vr, "_finish_vision_topk", side_effect=fake_finish),
            mock.patch.object(
                vr,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: False),
            ),
            mock.patch(
                "sglang.kernels.ops.moe.moe_fused_gate.moe_fused_gate",
                side_effect=fake_fused_gate,
            ),
            scope(),
        ):
            out = vr.vision_topk(
                moe, logits, input_ids, num_token_non_padded=num_non_padded
            )
        return calls, out

    def test_cuda_dispatch_image_rows_do_not_depend_on_batch_contents(self):
        """Image rows must get the masked VL bias in every extend forward, also when
        no eager batch is published (prefill CUDA graph capture, which later replays
        image batches) and when this DP rank decodes while another rank extends."""
        moe = _make_fake_moe(layer_id=20)
        moe.topk.topk_config.runner_backend = SimpleNamespace(
            is_flashinfer_mxfp4=lambda: True
        )
        logits = torch.randn(4, 384, dtype=torch.float32)
        input_ids = torch.tensor([0, 42, 129264, 0], dtype=torch.int32)
        num_non_padded = torch.tensor(3, dtype=torch.int32)

        def batch(mode, is_extend_in_batch):
            return SimpleNamespace(
                forward_mode=mode, is_extend_in_batch=is_extend_in_batch
            )

        extend = batch(ForwardMode.EXTEND, True)
        decode_dp_extend = batch(ForwardMode.DECODE, True)
        decode = batch(ForwardMode.DECODE, False)
        verify = batch(ForwardMode.TARGET_VERIFY, False)

        three_bias_scopes = {
            "eager extend": lambda: get_forward().scoped(forward_batch=extend),
            "prefill graph capture": lambda: set_forward_batch(extend),
            "decode rank, DP group extends": lambda: get_forward().scoped(
                forward_batch=decode_dp_extend
            ),
        }
        for name, scope in three_bias_scopes.items():
            with self.subTest(name):
                calls, out = self._run_cuda_dispatch(
                    moe, logits, input_ids, num_non_padded, scope
                )
                self.assertEqual(len(calls), 2)
                text_kw, image_kw = calls
                self.assertEqual(text_kw["bias_alt_token_id"], 0)
                self.assertEqual(image_kw["bias_alt_token_id"], 129264)
                self.assertEqual(
                    image_kw["bias_alt"][180].item(), vr._NON_BOS_MASK_PENALTY
                )
                # Only the image row takes the image kernel; BOS keeps the text kernel.
                for row, tag in ((0, 7), (1, 7), (2, 9), (3, 7)):
                    self.assertEqual(out.topk_ids[row, 0].item(), tag)
                    self.assertEqual(out.packed_topk_ids[row, 0].item(), tag)

        single_kernel_scopes = {
            "decode graph capture": contextlib.nullcontext,
            "eager decode": lambda: get_forward().scoped(forward_batch=decode),
            "target verify": lambda: get_forward().scoped(forward_batch=verify),
        }
        for name, scope in single_kernel_scopes.items():
            with self.subTest(name):
                calls, _ = self._run_cuda_dispatch(
                    moe, logits, input_ids, num_non_padded, scope
                )
                self.assertEqual(len(calls), 1)
                self.assertIs(calls[0]["bias_alt"], moe.gate.e_score_correction_bias)
                self.assertEqual(calls[0]["bias_alt_token_id"], 0)

    def test_language_model_only_layers_keep_the_guard(self):
        """Without the VL bias (--language-model-only) guarded layers must still
        route through vision_topk, and its fused gate must not get ids without
        an alternate bias."""
        moe = _make_fake_moe(layer_id=20)
        moe.is_hash = False
        moe.gate.e_score_correction_bias_vl = None
        unguarded = _make_fake_moe(layer_id=19)
        unguarded.is_hash = False
        unguarded.gate.e_score_correction_bias_vl = None
        with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
            self.assertTrue(vr.routes_through_vision_topk(moe))
            self.assertFalse(vr.routes_through_vision_topk(unguarded))
            moe.is_hash = True
            self.assertFalse(vr.routes_through_vision_topk(moe))
            moe.is_hash = False
        with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="0"):
            self.assertFalse(vr.routes_through_vision_topk(moe))

        input_ids = torch.tensor([0, 42], dtype=torch.int32)
        logits = torch.randn(2, 384, dtype=torch.float32)
        extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, is_extend_in_batch=True
        )
        calls, out = self._run_cuda_dispatch(
            moe,
            logits,
            input_ids,
            None,
            lambda: get_forward().scoped(forward_batch=extend),
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["bias_alt_token_id"], 0)

        # Fake EP skips the mask; the plain gate then has no alternate bias.
        fake_ep = SimpleNamespace(ep_dispatch_algorithm="fake")
        with (
            mock.patch.object(
                vr,
                "transform_select_experts_inputs",
                side_effect=lambda l, b, _i: (l, b),
            ),
            mock.patch.object(moe.topk, "routing_inputs", return_value=(None, fake_ep)),
        ):
            calls, _ = self._run_cuda_dispatch(
                moe, logits, input_ids, None, contextlib.nullcontext
            )
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["bias_alt"])
        self.assertIsNone(calls[0]["input_ids"])

    def test_forced_guard_on_a_non_1214_checkpoint_warns(self):
        moe = _make_fake_moe(layer_id=20)
        vr._logged_guard_states.clear()
        with (
            _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"),
            mock.patch.object(
                vr,
                "get_model",
                return_value=SimpleNamespace(
                    model_path="deepseek-ai/DeepSeek-V4.1-Flash-1017"
                ),
            ),
            mock.patch.object(
                vr,
                "get_serving",
                return_value=SimpleNamespace(served_model_name=None),
            ),
            self.assertLogs(vr.logger, level="WARNING") as logs,
        ):
            self.assertTrue(vr.non_bos_expert_guard_active(moe))
        self.assertIn("1214-only", logs.output[0])

    def test_mega_gate_skips_only_guarded_layers(self):
        import sglang.srt.layers.moe.mega_gate as mg

        def _prep_mega_moe(layer_id: int):
            moe = _make_fake_moe(layer_id=layer_id)
            moe.topk.enable_waterfill = False
            moe.num_fused_shared_experts = 0
            moe.is_hash = False
            moe.gate.weight = torch.empty((384, 5120), dtype=torch.bfloat16)
            moe.config.num_experts_per_tok = 6
            moe.topk.topk_config.sqrtsoftplus_log1p = True
            moe.topk.topk_config.use_grouped_topk = False
            moe.topk.topk_config.custom_routing_function = None
            moe.topk.topk_config.torch_native = False
            return moe

        moe20 = _prep_mega_moe(20)
        moe19 = _prep_mega_moe(19)
        moe36 = _prep_mega_moe(36)

        det_exec = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        with (
            mock.patch.object(mg, "_device_sm", 100),
            mock.patch.object(mg, "get_exec", return_value=det_exec),
        ):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="0"):
                self.assertTrue(mg.mega_gate_supported(moe20))
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
                self.assertFalse(mg.mega_gate_supported(moe20))
                self.assertTrue(mg.mega_gate_supported(moe19))
                self.assertTrue(mg.mega_gate_supported(moe36))

    def test_bos_massive_activation_suppression_simulation(self):
        """Simulate L20 E180 massive-activation sink: BOS preserved, non-BOS protected."""
        moe20 = _make_fake_moe(layer_id=20)
        torch.manual_seed(42)
        hidden_dim = 64
        # Expert 180 produces a ~100x massive activation along dim 0 (BOS sink);
        # all other 383 experts produce unit-scale outputs.
        expert_outputs = torch.randn(384, hidden_dim, dtype=torch.float32) * 0.1
        expert_outputs[180] = 0.0
        expert_outputs[180, 0] = 100.0

        # Two tokens: row 0 is BOS (id=0), row 1 is an early non-BOS token (id=42)
        # whose router logits mistakenly peak on L20 E180 (the collapse trigger).
        logits = torch.randn(2, 384, dtype=torch.float32) * 0.5
        logits[0, 180] = 12.0
        logits[1, 180] = 10.0
        input_ids = torch.tensor([0, 42], dtype=torch.int32)

        def fake_finish(_moe, _logits, w, idx, _ntnp, _info, padded_rows_masked=False):
            return w, idx

        def run_moe_output(guard_val: str) -> torch.Tensor:
            with (
                _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD=guard_val),
                mock.patch.object(vr, "is_cuda", return_value=False),
                mock.patch.object(vr, "_finish_vision_topk", side_effect=fake_finish),
                mock.patch.object(
                    vr,
                    "get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_megamoe=lambda: False),
                ),
            ):
                out = vr.vision_topk(moe20, logits, input_ids)
            selected = expert_outputs[out.topk_ids.long()]  # [2, top_k, hidden_dim]
            return (selected * out.topk_weights.unsqueeze(-1)).sum(dim=1)

        y_base = run_moe_output("0")
        y_guard = run_moe_output("1")

        # Without guard: both BOS and non-BOS explode into the massive-activation sink
        self.assertGreater(y_base[0].norm().item(), 50.0)
        self.assertGreater(y_base[1].norm().item(), 50.0)

        # With guard: BOS retains bitwise-identical massive-activation sink;
        # non-BOS avoids E180 and stays at normal activation scale.
        self.assertTrue(torch.equal(y_guard[0], y_base[0]))
        self.assertLess(y_guard[1].norm().item(), 5.0)


class TestGuardRefusesDualStreamGraph(CustomTestCase):
    """trtllm in-kernel routing has no per-token bias, so a guarded layer must never
    take the dual-stream graph path."""

    def test_guarded_layer_refuses_dual_stream_graph(self):
        from sglang.srt.layers.moe.topk import TopKOutputFormat
        from sglang.srt.models import deepseek_v2

        moe = SimpleNamespace(
            moe_runner_backend=SimpleNamespace(is_flashinfer_trtllm=lambda: True),
            alt_stream=object(),
            num_fused_shared_experts=0,
            shared_experts=object(),
            experts=SimpleNamespace(use_flashinfer_trtllm_moe=True),
            _enable_a2a_moe=False,
            _fuse_shared_experts_inside_sbo=False,
            is_hash=False,
            topk=SimpleNamespace(
                topk_config=SimpleNamespace(output_format=TopKOutputFormat.BYPASSED)
            ),
        )
        hidden = torch.zeros(4, 8)
        with (
            mock.patch.object(deepseek_v2, "_enable_pcg_dsv2_dual_stream", True),
            mock.patch.object(
                deepseek_v2, "is_in_tc_piecewise_cuda_graph", return_value=True
            ),
            mock.patch.object(
                deepseek_v2, "is_expert_remapping_enabled", return_value=False
            ),
            mock.patch.object(
                deepseek_v2,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(ep_dispatch_algorithm=None)
                ),
            ),
        ):
            with mock.patch.object(
                deepseek_v2, "non_bos_expert_guard_active", return_value=False
            ):
                self.assertTrue(
                    deepseek_v2.DeepseekV2MoE._can_dual_stream_graph(moe, hidden)
                )
            with mock.patch.object(
                deepseek_v2, "non_bos_expert_guard_active", return_value=True
            ):
                self.assertFalse(
                    deepseek_v2.DeepseekV2MoE._can_dual_stream_graph(moe, hidden)
                )


if __name__ == "__main__":
    unittest.main()
