"""CPU tests for ``HALO_NEMOTRON_COMPACT_SINGLE_PASS`` (lossless part 2): off-by-default invariance, direct
``gc=False`` byte reduction, 3 lossless tiers on 52L EP8 H200 with spilled-floor-first boundedness at 49,152 tokens,
and auto micro-batching trigger on ``T > 32768``."""

from __future__ import annotations

import contextlib
import inspect
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.callbacks.micro_batched_forward import build_micro_batched_forward_callback
from halo.kernels.gated_rms_norm import gated_rms_norm_linear
from halo.kernels.nemotron_h_moe import (
    compact_adjoint_moe,
    compact_relu2_mlp,
    dequant_gather_1x128_fp8,
    quantize_1x128_fp8,
    relu2_square_fp8_r,
    relu2_square_readonly,
    set_nemotron_fp8_gemm_mode,
)
from halo.kernels.nemotron_mamba_scan import collapsed_shared_mlp_add
from halo.kernels.nemotron_tunable_gemm import NEMOTRON_TUNABLE_GEMM_ENV
from halo.models.families import nemotron_fast
from halo.models.micro_batched_forward import install_micro_batched_forward
from halo.models.nemotron_h_compact_moe import (
    estimate_compact_layer_bytes,
    estimate_fp8_gemm_moe_transient_bytes,
    is_nemotron_compact_single_pass_enabled,
    is_nemotron_fp8_saved_moe_enabled,
    resolve_nemotron_fp8_saved_moe_mode,
)
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm
from tests.cpu.models.test_nemotron_exact_ep_plan import _MockLightning52LBackbone

_GIB = float(1 << 30)
_H200_USABLE_GIB = 139.8
_H200_TOTAL_BYTES = int(140.4 * _GIB)


def _i295_lossless_direct_physical_hbm_gib(
    tokens: int,
    k_attn: int,
    k_moe: int,
    k_mamba: int,
    tier: int,
    *,
    skew: float,
    arena_tokens: int | None = None,
) -> float:
    h, k, m_moe, m_sh = 2688, 6, 1856, 3712
    e_uniq = 8.0 * (1.0 - math.comb(112, 6) / math.comb(128, 6))
    rr = e_uniq * min(skew, 1.15)
    spilled_moe = tokens * (4 * h + rr * (2 * h + 12 * k))
    direct_moe = tokens * (4 * h + k * 16 + 4 + 2 * m_sh + k * skew * (2 * m_moe + 12) + rr * (2 * h + 20 * k))
    spilled_mamba = tokens * 2 * h
    nchunks = (tokens + 127) // 128
    mamba_base = 2 * h + 2 * 10304 + 8 * 64 + 2 * 4096
    if tier == nemotron_fast.COMPACT_TIER_DIRECT:
        direct_mamba = tokens * (mamba_base + 2 * h + 2 * 4096 + 2 * 6144) + nchunks * (
            4 * 64 * 64 * 128 + 2 * 8 * 128 * 128
        )
    elif tier == nemotron_fast.COMPACT_TIER_EXACT:
        direct_mamba = tokens * (mamba_base + 2 * 6144)
    else:
        direct_mamba = tokens * mamba_base
    spilled_attn = tokens * 2 * h
    direct_attn = tokens * (4 * h + 4 + 4 * 32 * 128 + 4 * 2 * 128 + 4 * 32)
    act_bytes = (
        k_attn * direct_attn
        + (6 - k_attn) * spilled_attn
        + k_moe * direct_moe
        + (23 - k_moe) * spilled_moe
        + k_mamba * direct_mamba
        + (23 - k_mamba) * spilled_mamba
    )
    arena_gib = nemotron_fast._estimate_deepep_arena_bytes(arena_tokens or tokens, 8, h, k) / _GIB
    bwd_transient_gib = max(2.5, (tokens * 140 * 1024) / _GIB)
    return 37.5 + (act_bytes / _GIB) + bwd_transient_gib + arena_gib + 1.5


def test_compact_single_pass_off_by_default_and_direct_drops_scope_buffers(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_COMPACT_SINGLE_PASS", raising=False)
    monkeypatch.delenv("HALO_SFT_MICRO_BATCH_TOKENS", raising=False)
    assert not is_nemotron_compact_single_pass_enabled()

    model = _MockLightning52LBackbone(ep_size=8)
    cfg = SimpleNamespace(max_length=8192)
    assert build_micro_batched_forward_callback(cfg, model=model) is None

    moe_mixer = next(layer.mixer for layer in model.layers if layer.block_type == "moe")
    recompute_scope_bytes = estimate_compact_layer_bytes(moe_mixer, 32768, 2688, exact_ep_accounting=True)
    direct_bytes = estimate_compact_layer_bytes(moe_mixer, 32768, 2688, exact_ep_accounting=True, direct_no_gc=True)
    # Dropping RecomputeScope combined + SinglePassReplay leaf/mixed saves 2 * 2 * H * tokens per EP MoE layer.
    assert recompute_scope_bytes - direct_bytes == 2 * 2 * 2688 * 32768


def test_lossless_3_tier_planner_on_52l_h200_ep8(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FP8_SAVED_MOE", raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    monkeypatch.setattr(nemotron_fast, "_cuda_causal_conv1d_fn", object())

    model = _MockLightning52LBackbone(ep_size=8)
    dev = torch.device("cpu")

    # 1k..16k: Tier 0 (direct BF16, 0 extra recompute, 0/52 spill).
    plan_16k = nemotron_fast.build_compact_single_pass_plan(
        model, 16384, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert plan_16k.tier == nemotron_fast.COMPACT_TIER_DIRECT
    assert not plan_16k.drop_mamba_states_cb
    assert not plan_16k.drop_mamba_conv
    assert plan_16k.spilled_layers == 0

    # 24,576 (auto micro-batch steady steps for 40k/44k/48k): Tier 1 (drop states/cb + fused norm-linear), 0/52 spill!
    plan_24k = nemotron_fast.build_compact_single_pass_plan(
        model, 24576, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert plan_24k.tier == nemotron_fast.COMPACT_TIER_EXACT
    assert plan_24k.drop_mamba_states_cb
    assert plan_24k.drop_mamba_norm_outs
    assert not plan_24k.drop_mamba_conv
    assert plan_24k.spilled_layers == 0
    for skew in (1.20, 1.35):
        phys = _i295_lossless_direct_physical_hbm_gib(24576, 6, 23, 23, plan_24k.tier, skew=skew, arena_tokens=49152)
        assert phys <= 118.0, f"24k skew={skew}: phys={phys:.2f} GiB"

    # 32,768 (32768x1 / 1024x32): Tier 2 lossless rescues >=16 Mamba layers over Commit 1 while staying <= 139.8 GiB!
    plan_32k = nemotron_fast.build_compact_single_pass_plan(
        model, 32768, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert plan_32k.tier == nemotron_fast.COMPACT_TIER_EXACT_CONV
    assert plan_32k.drop_mamba_conv
    k_a = sum(plan_32k.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "full_attention")
    k_e = sum(plan_32k.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "moe")
    k_m = sum(plan_32k.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "linear_attention")
    assert (k_a, k_e) == (6, 23)
    assert k_m >= 16
    for skew in (1.20, 1.35):
        phys = _i295_lossless_direct_physical_hbm_gib(32768, k_a, k_e, k_m, plan_32k.tier, skew=skew)
        assert phys <= _H200_USABLE_GIB - 10.0, f"32k skew={skew}: phys={phys:.2f} GiB"

    # 49,152 (Step 1 whole before auto-MB splits): spilled-floor-first reserves all spilled MoE DeepEP caches!
    plan_48k = nemotron_fast.build_compact_single_pass_plan(
        model, 49152, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert plan_48k.planned_bytes <= plan_48k.budget_bytes
    assert plan_48k.spilled_layers > 0
    k_a48 = sum(plan_48k.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "full_attention")
    k_e48 = sum(plan_48k.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "moe")
    k_m48 = sum(plan_48k.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "linear_attention")
    assert k_a48 == 6
    for skew in (1.00, 1.20, 1.35):
        phys = _i295_lossless_direct_physical_hbm_gib(49152, k_a48, k_e48, k_m48, plan_48k.tier, skew=skew)
        assert phys <= _H200_USABLE_GIB - 10.0, f"48k skew={skew}: phys={phys:.2f} GiB"

    # Rank-symmetry.
    assert plan_48k == nemotron_fast.build_compact_single_pass_plan(
        model, 49152, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )


def test_auto_micro_batch_triggers_only_above_32768_on_nemotron_h(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_COMPACT_SINGLE_PASS", "1")
    monkeypatch.delenv("HALO_SFT_MICRO_BATCH_TOKENS", raising=False)

    nemotron_model = SimpleNamespace(config=SimpleNamespace(model_type="nemotron_h"))
    other_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3"))
    cfg = SimpleNamespace(max_length=8192)

    assert build_micro_batched_forward_callback(cfg, model=other_model) is None
    cb = build_micro_batched_forward_callback(cfg, model=nemotron_model)
    assert cb is not None
    assert cb.bound == 24576
    assert cb.trigger_tokens == 32768

    class _DummyModel(nn.Module):
        def forward(self, input_ids, labels, num_items_in_batch):
            return {"loss": input_ids.float().sum() / num_items_in_batch}

    dummy = _DummyModel()
    wrapped = install_micro_batched_forward(dummy, 24576, 8192, contextlib.nullcontext, trigger_tokens=32768)
    # 4 * 8192 = 32768 <= 32768 -> no split.
    assert wrapped._row_ranges({"labels": torch.zeros((4, 8192), dtype=torch.long), "num_items_in_batch": 100}) is None
    # 6 * 8192 = 49152 > 32768 -> 2 balanced micro-batches of 3 rows (24,576 tokens each).
    assert wrapped._row_ranges({"labels": torch.zeros((6, 8192), dtype=torch.long), "num_items_in_batch": 100}) == [
        (0, 3),
        (3, 6),
    ]


def test_fp8_saved_moe_1x128_cpu_parity_and_non_128_width(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_FP8_SAVED_MOE", raising=False)
    assert not is_nemotron_fp8_saved_moe_enabled()
    assert resolve_nemotron_fp8_saved_moe_mode() == "off"

    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(286)

    # Non-multiple of 128 width (192 = 128 + 64) exercises tail-group masking just like Lightning's 1856 = 14*128 + 64.
    h_in = torch.randn(16, 192, dtype=torch.bfloat16) * 2.0
    _, a_ref = relu2_square_readonly(h_in)
    r_fp8, r_scale, a_fp8 = relu2_square_fp8_r(h_in)
    assert torch.equal(a_fp8, a_ref)
    assert r_fp8.dtype == torch.float8_e4m3fn
    assert r_scale.shape == (16, 2)

    x_fp8, x_scale = quantize_1x128_fp8(h_in)
    idx = torch.tensor([0, 3, 7, 15, 2], dtype=torch.long)
    x_rec = dequant_gather_1x128_fp8(x_fp8, x_scale, idx, torch.bfloat16)
    cos_x = float(F.cosine_similarity(x_rec.float().flatten(), h_in[idx].float().flatten(), dim=0))
    assert cos_x > 0.998

    recv_x = torch.randn(8, 192, dtype=torch.bfloat16)
    weights = torch.rand(16, dtype=torch.float32)
    up_proj = torch.randn(4, 192, 192, dtype=torch.bfloat16) * 0.1
    down_proj = torch.randn(4, 192, 192, dtype=torch.bfloat16) * 0.1
    sorted_idx = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    inv_map = torch.tensor([[0, 8], [2, 9], [4, 10], [6, 11], [1, 12], [3, 13], [5, 14], [7, 15]], dtype=torch.long)
    offs = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
    grad_out = torch.randn(8, 192, dtype=torch.bfloat16)

    ref_in = [t.clone().requires_grad_(True) for t in (recv_x, weights, up_proj, down_proj)]
    out_ref = compact_adjoint_moe(*ref_in, sorted_idx, inv_map, offs, readonly_h=True)
    out_ref.backward(grad_out)

    fp8_in = [t.clone().requires_grad_(True) for t in (recv_x, weights, up_proj, down_proj)]
    out_fp8 = compact_adjoint_moe(
        *fp8_in, sorted_idx, inv_map, offs, readonly_h=True, fp8_saved_r=True, fp8_saved_x=True
    )
    out_fp8.backward(grad_out)

    assert torch.equal(out_fp8, out_ref)
    for name, a, b in zip(("x", "w", "up", "down"), ref_in, fp8_in, strict=True):
        cos = float(F.cosine_similarity(a.grad.float().flatten(), b.grad.float().flatten(), dim=0))
        assert cos > 0.995, f"{name} grad cos={cos}"

    x_s = torch.randn(2, 8, 192, dtype=torch.bfloat16)
    up_s = torch.randn(192, 192, dtype=torch.bfloat16) * 0.1
    dn_s = torch.randn(192, 192, dtype=torch.bfloat16) * 0.1
    go_s = torch.randn_like(x_s)
    s_ref = [t.clone().requires_grad_(True) for t in (x_s, up_s, dn_s)]
    compact_relu2_mlp(*s_ref, fp8_saved_r=False).backward(go_s)
    s_fp8 = [t.clone().requires_grad_(True) for t in (x_s, up_s, dn_s)]
    compact_relu2_mlp(*s_fp8, fp8_saved_r=True).backward(go_s)
    for name, a, b in zip(("x", "up", "down"), s_ref, s_fp8, strict=True):
        cos = float(F.cosine_similarity(a.grad.float().flatten(), b.grad.float().flatten(), dim=0))
        assert cos > 0.995, f"shared {name} grad cos={cos}"


def test_fp8_saved_moe_rescues_all_52_layers_zero_spill_at_32k_on_h200(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    monkeypatch.setenv("HALO_NEMOTRON_FP8_SAVED_MOE", "1")
    monkeypatch.setattr(nemotron_fast, "_cuda_causal_conv1d_fn", object())

    model = _MockLightning52LBackbone(ep_size=8)
    dev = torch.device("cpu")

    # 16k and 24k stay lossless (no unnecessary FP8 overhead when BF16 fits 0-spill).
    plan_24k = nemotron_fast.build_compact_single_pass_plan(
        model, 24576, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert not plan_24k.fp8_saved_r
    assert plan_24k.spilled_layers == 0

    # 32k (32768x1 / 1024x32): Tier 3 FP8 saved r fits ALL 52/52 layers with 0 spill!
    plan_32k = nemotron_fast.build_compact_single_pass_plan(
        model, 32768, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert plan_32k.tier == nemotron_fast.COMPACT_TIER_FP8_R
    assert plan_32k.fp8_saved_r
    assert not plan_32k.fp8_saved_x
    assert plan_32k.spilled_layers == 0
    assert (plan_32k.planned_bytes + plan_32k.non_torch_bytes) / _GIB < 120.0

    # Forced 'r' mode activates fp8_saved_r even at short token counts for direct kernel parity testing.
    monkeypatch.setenv("HALO_NEMOTRON_FP8_SAVED_MOE", "r")
    plan_4k_r = nemotron_fast.build_compact_single_pass_plan(
        model, 4096, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert plan_4k_r.fp8_saved_r and not plan_4k_r.fp8_saved_x


def test_planners_count_fp8_gemm_allocations_and_stay_within_h200_cap(monkeypatch):
    set_nemotron_fp8_gemm_mode(None)
    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FP8_GEMM", raising=False)
    monkeypatch.delenv(NEMOTRON_TUNABLE_GEMM_ENV, raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    monkeypatch.setenv("HALO_NEMOTRON_EXACT_EP_PLAN", "1")
    monkeypatch.setenv("HALO_NEMOTRON_FP8_SAVED_MOE", "1")
    monkeypatch.setattr(nemotron_fast, "_cuda_causal_conv1d_fn", object())

    model = _MockLightning52LBackbone(ep_size=8)
    moe_mixer = next(layer.mixer for layer in model.layers if layer.block_type == "moe")
    dev = torch.device("cpu")

    # Verify grouped MoE FP8 transient formula (wq_3d + aq_buf + as_buf + out_target) at 32k tokens (~1.74 GiB).
    moe_32k_extra = estimate_fp8_gemm_moe_transient_bytes(moe_mixer, 32768, 2688)
    assert 1.65 < (moe_32k_extra / _GIB) < 1.85

    # Compare FP8_GEMM off vs on (and + TUNABLE_GEMM=1) across 1k..48k on both exact EP and compact plans.
    for tokens in (1024, 8192, 16384, 24576, 32768, 49152):
        monkeypatch.delenv("HALO_NEMOTRON_FP8_GEMM", raising=False)
        monkeypatch.delenv(NEMOTRON_TUNABLE_GEMM_ENV, raising=False)
        exact_off = nemotron_fast.build_ep_single_pass_plan(
            model, tokens, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
        )
        compact_off = nemotron_fast.build_compact_single_pass_plan(
            model, tokens, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
        )

        monkeypatch.setenv("HALO_NEMOTRON_FP8_GEMM", "1")
        exact_on = nemotron_fast.build_ep_single_pass_plan(
            model, tokens, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
        )
        compact_on = nemotron_fast.build_compact_single_pass_plan(
            model, tokens, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
        )

        monkeypatch.setenv(NEMOTRON_TUNABLE_GEMM_ENV, "1")
        compact_both = nemotron_fast.build_compact_single_pass_plan(
            model, tokens, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES
        )

        fp8_nt, fp8_tr = nemotron_fast._estimate_fp8_gemm_overhead_bytes(model, tokens, 2688)
        assert fp8_nt == nemotron_fast._FP8_GEMM_NON_TORCH_RESERVE_BYTES
        assert fp8_tr >= int(1.0 * _GIB)

        assert exact_on is not None and exact_off is not None
        assert exact_on.non_torch_bytes - exact_off.non_torch_bytes == fp8_nt
        assert exact_off.budget_bytes - exact_on.budget_bytes == fp8_nt + fp8_tr
        assert exact_on.planned_bytes <= exact_on.budget_bytes

        assert compact_on.non_torch_bytes - compact_off.non_torch_bytes == fp8_nt
        assert compact_off.budget_bytes - compact_on.budget_bytes == fp8_nt + fp8_tr
        assert compact_on.planned_bytes <= compact_on.budget_bytes
        assert compact_on.budget_bytes - compact_both.budget_bytes == nemotron_fast._TUNABLE_GEMM_WORKSPACE_BYTES
        assert compact_both.planned_bytes <= compact_both.budget_bytes

        # 1k..32k stay 0/52 spill under compact single-pass + FP8 saved MoE even with FP8 GEMM + tunable reserves.
        if tokens <= 32768:
            assert compact_on.spilled_layers == 0
            assert compact_both.spilled_layers == 0
        else:
            # 49,152 sheds extra layers so physical HBM + FP8 GEMM overhead remains strictly inside H200 cap.
            assert compact_on.spilled_layers >= compact_off.spilled_layers
            assert compact_both.spilled_layers >= compact_on.spilled_layers

        k_a = sum(compact_on.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "full_attention")
        k_e = sum(compact_on.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "moe")
        k_m = sum(
            compact_on.layer_direct[id(layer)] for layer in model.layers if layer.block_type == "linear_attention"
        )
        assert k_a == 6
        if not compact_on.fp8_saved_r:
            for skew in (1.00, 1.20, 1.35):
                phys = _i295_lossless_direct_physical_hbm_gib(tokens, k_a, k_e, k_m, compact_on.tier, skew=skew)
                assert phys + (fp8_nt + fp8_tr) / _GIB <= _H200_USABLE_GIB - 10.0


def test_fp8_saved_moe_composes_with_fp8_gemm_cpu(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(299)
    assert "fp8_mode" in inspect.signature(gated_rms_norm_linear).parameters

    recv_x = torch.randn(8, 192, dtype=torch.bfloat16)
    weights = torch.rand(16, dtype=torch.float32)
    up_proj = (torch.randn(4, 192, 192) * 0.1).to(torch.bfloat16)
    down_proj = (torch.randn(4, 192, 192) * 0.1).to(torch.bfloat16)
    sorted_idx = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    inv_map = torch.tensor([[0, 8], [2, 9], [4, 10], [6, 11], [1, 12], [3, 13], [5, 14], [7, 15]], dtype=torch.long)
    offs = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
    grad_out = torch.randn(8, 192, dtype=torch.bfloat16)

    def _run_moe(fp8_mode, fp8_saved_r, fp8_saved_x, use_tg=False):
        s_idx = sorted_idx.to(torch.int32) if use_tg else sorted_idx
        imap = inv_map.to(torch.int32) if use_tg else inv_map
        inps = [t.clone().requires_grad_(True) for t in (recv_x, weights, up_proj, down_proj)]
        out = compact_adjoint_moe(
            *inps,
            s_idx,
            imap,
            offs,
            readonly_h=True,
            fp8_saved_r=fp8_saved_r,
            fp8_saved_x=fp8_saved_x,
            fp8_mode=fp8_mode,
            offs_cpu=offs if fp8_mode != "off" else None,
            use_tunable_gemm=use_tg,
            host_offs=offs if use_tg else None,
        )
        out.backward(grad_out)
        return out, [t.grad for t in inps]

    out_ref, g_ref = _run_moe("off", True, True, False)
    out_nat, g_nat = _run_moe("native", True, True, False)
    out_emu, g_emu = _run_moe("emulate", True, True, False)
    out_all, g_all = _run_moe("emulate", True, True, True)

    assert torch.equal(out_nat, out_ref)
    for a, b in zip(g_nat, g_ref, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(out_all, out_emu)
    for a, b in zip(g_all, g_emu, strict=True):
        assert torch.equal(a, b)
    assert F.cosine_similarity(out_emu.float().flatten(), out_ref.float().flatten(), dim=0) > 0.995
    for a, b in zip(g_emu, g_ref, strict=True):
        assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0) > 0.99

    # Empty dispatch (n_sorted == 0) returns exact 14-tuple backward grads with all features enabled.
    empty_inps = [
        recv_x.clone().requires_grad_(True),
        torch.empty(0, dtype=torch.float32, requires_grad=True),
        up_proj.clone().requires_grad_(True),
        down_proj.clone().requires_grad_(True),
    ]
    empty_out = compact_adjoint_moe(
        *empty_inps,
        torch.empty(0, dtype=torch.int32),
        torch.full((8, 2), -1, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
        readonly_h=True,
        fp8_saved_r=True,
        fp8_saved_x=True,
        fp8_mode="emulate",
        offs_cpu=torch.zeros(4, dtype=torch.int32),
        use_tunable_gemm=True,
        host_offs=torch.zeros(4, dtype=torch.int32),
    )
    empty_out.backward(grad_out)
    assert (empty_out == 0).all()
    for t in empty_inps:
        assert t.grad is not None and (t.grad == 0).all()

    # Shared MLP: fp8_saved_r + fp8_mode="emulate" on both compact_relu2_mlp and collapsed_shared_mlp_add.
    x_s = torch.randn(2, 6, 64, dtype=torch.bfloat16)
    up_s = (torch.randn(128, 64) * 0.15).to(torch.bfloat16)
    dn_s = (torch.randn(64, 128) * 0.15).to(torch.bfloat16)
    res_s = torch.randn_like(x_s)
    routed_s = torch.randn_like(x_s)
    go_s = torch.randn_like(x_s)

    c_ref = [t.clone().requires_grad_(True) for t in (x_s, up_s, dn_s)]
    c_out_ref = compact_relu2_mlp(*c_ref, fp8_saved_r=True, fp8_mode="off")
    c_out_ref.backward(go_s)
    c_emu = [t.clone().requires_grad_(True) for t in (x_s, up_s, dn_s)]
    c_out_emu = compact_relu2_mlp(*c_emu, fp8_saved_r=True, fp8_mode="emulate")
    c_out_emu.backward(go_s)
    assert F.cosine_similarity(c_out_emu.float().flatten(), c_out_ref.float().flatten(), dim=0) > 0.995
    for a, b in zip(c_emu, c_ref, strict=True):
        assert F.cosine_similarity(a.grad.float().flatten(), b.grad.float().flatten(), dim=0) > 0.99

    sh_ref = [t.clone().requires_grad_(True) for t in (x_s, up_s, dn_s, res_s, routed_s)]
    sh_out_ref = collapsed_shared_mlp_add(*sh_ref, fp8_saved_r=True, fp8_mode="off")
    sh_out_ref.backward(go_s)
    sh_emu = [t.clone().requires_grad_(True) for t in (x_s, up_s, dn_s, res_s, routed_s)]
    sh_out_emu = collapsed_shared_mlp_add(*sh_emu, fp8_saved_r=True, fp8_mode="emulate")
    sh_out_emu.backward(go_s)
    assert F.cosine_similarity(sh_out_emu.float().flatten(), sh_out_ref.float().flatten(), dim=0) > 0.995
    for a, b in zip(sh_emu, sh_ref, strict=True):
        assert F.cosine_similarity(a.grad.float().flatten(), b.grad.float().flatten(), dim=0) > 0.99


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
