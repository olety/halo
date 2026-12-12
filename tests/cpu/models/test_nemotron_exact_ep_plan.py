"""CPU tests for ``HALO_NEMOTRON_EXACT_EP_PLAN``: off-by-default invariance, exact hypergeometric EP8 ``recv_x``,
6-attention and spilled-MoE DeepEP cache floor accounting, DTensor + ``lm_head`` static bytes, rank symmetry, and
8x H200 (139.8 GiB usable) physical HBM boundedness across all 11 SFT points and offline GRPO 6144x8."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.models.families import nemotron_fast
from halo.models.nemotron_h_compact_moe import (
    estimate_compact_layer_bytes,
    estimate_ep_recv_rows_per_token,
    estimate_spilled_moe_layer_bytes,
    is_nemotron_exact_ep_plan_enabled,
)
from tests.common.nemotron_h import nemotron_h_lightning_config

_GIB = float(1 << 30)
_H200_USABLE_GIB = 139.8
_H200_TOTAL_BYTES = int(140.4 * _GIB)
_ALL_POINTS: tuple[tuple[str, int], ...] = (
    ("1024x1", 1024),
    ("1024x32", 32768),
    ("2048x1", 2048),
    ("2048x20", 40960),
    ("4096x1", 4096),
    ("4096x11", 45056),
    ("8192x1", 8192),
    ("8192x6", 49152),
    ("16384x1", 16384),
    ("16384x3", 49152),
    ("32768x1", 32768),
    ("6144x8_grpo", 49152),
)


class _FakeLocalView:
    def __init__(self, local_numel: int):
        self._local_numel = local_numel

    def numel(self) -> int:
        return self._local_numel


class _FakeShardedParam(nn.Parameter):
    def __new__(cls, global_numel: int, local_numel: int, *, requires_grad: bool = True):
        obj = super().__new__(cls, torch.empty((1,), dtype=torch.bfloat16), requires_grad=requires_grad)
        obj._global_numel = global_numel
        obj._local_view = _FakeLocalView(local_numel)
        return obj

    def numel(self) -> int:
        return self._global_numel

    def to_local(self) -> _FakeLocalView:
        return self._local_view


class _FakePlainParam(nn.Parameter):
    def __new__(cls, numel: int, *, requires_grad: bool = True):
        obj = super().__new__(cls, torch.empty((1,), dtype=torch.bfloat16), requires_grad=requires_grad)
        obj._reported_numel = numel
        return obj

    def numel(self) -> int:
        return self._reported_numel


class _ReLU2Activation:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x).square()


class _MockLightning52LBackbone(nn.Module):
    """Lightweight 52L Nemotron 3.5 Lightning backbone (excludes ``lm_head`` like real ``NemotronHModel``)."""

    def __init__(self, *, ep_size: int = 8, tie_word_embeddings: bool = False):
        super().__init__()
        cfg = nemotron_h_lightning_config()
        cfg["tie_word_embeddings"] = tie_word_embeddings
        self.config = SimpleNamespace(**cfg)
        self.layers = nn.ModuleList()

        # Backbone non-EP params (~1.858B, excluding 352.3M lm_head); local EP experts = 23 * (128/ep) * 2 * 2688 * 1856.
        non_ep_backbone = 1_858_000_000
        self.non_ep_param = (
            _FakeShardedParam(non_ep_backbone, non_ep_backbone // ep_size)
            if ep_size > 1
            else _FakePlainParam(non_ep_backbone)
        )
        ep_local_numel = 23 * (128 // ep_size) * 2 * 2688 * 1856
        self.ep_param = _FakePlainParam(ep_local_numel)

        class _MockEPLayer(nn.Module):
            pass

        _MockEPLayer.__name__ = "EPNemotronHMoELayer"

        for btype in cfg["layers_block_type"]:
            block = nn.Module()
            block.config = self.config
            block.norm = SimpleNamespace(variance_epsilon=1e-5)
            block.gradient_checkpointing = True
            if btype == "mamba":
                block.block_type = "linear_attention"
                mixer = SimpleNamespace(
                    intermediate_size=4096,
                    conv_dim=6144,
                    num_heads=64,
                    head_dim=64,
                    n_groups=8,
                    ssm_state_size=128,
                    chunk_size=128,
                    norm=SimpleNamespace(group_size=512, variance_epsilon=1e-5),
                    activation="silu",
                    in_proj=nn.Linear(1, 1, bias=False),
                    out_proj=nn.Linear(1, 1, bias=False),
                    conv1d=nn.Conv1d(1, 1, 1),
                )
                block.mixer = mixer
                nemotron_fast._block_plans[block] = (
                    id(mixer),
                    id(block.norm),
                    nemotron_fast._BlockPlan(
                        kind=nemotron_fast._KIND_MAMBA,
                        hidden_size=2688,
                        norm_eps=1e-5,
                        in_split=(4096, 6144, 64),
                        conv_split=(4096, 1024, 1024),
                        mamba_heads=64,
                        mamba_head_dim=64,
                        mamba_groups=8,
                        ssm_state_size=128,
                        chunk_size=128,
                        d_inner=4096,
                        norm_group_size=512,
                        mixer_norm_eps=1e-5,
                        activation="silu",
                        plain_in_proj=True,
                        plain_out_proj=True,
                    ),
                )
            elif btype == "moe":
                block.block_type = "moe"
                mixer = _MockEPLayer()
                mixer.ep_size = ep_size
                mixer.num_experts = 128
                mixer.experts_per_rank = 128 // ep_size
                mixer.top_k = 6
                mixer.n_group = 1
                mixer.topk_group = 1
                mixer.expert_tp_size = 1
                mixer.act_fn = _ReLU2Activation()
                mixer.gate = SimpleNamespace(weight=torch.empty((1, 1), dtype=torch.bfloat16))
                mixer.down_proj = SimpleNamespace(shape=(mixer.experts_per_rank, 1856, 2688))
                mixer.shared_experts = SimpleNamespace(
                    up_proj=SimpleNamespace(weight=SimpleNamespace(shape=(3712, 2688)))
                )
                mixer._shared_expert_attr = "shared_experts"
                mixer.ep_config = SimpleNamespace(experts_fsdp_managed=False, stage_world_size=ep_size)
                block.mixer = mixer
                nemotron_fast._block_plans[block] = (
                    id(mixer),
                    id(block.norm),
                    nemotron_fast._BlockPlan(
                        kind=nemotron_fast._KIND_EP_MOE,
                        hidden_size=2688,
                        norm_eps=1e-5,
                        shared_plain_relu2=True,
                        identity_latent=True,
                    ),
                )
            else:
                block.block_type = "full_attention"
                mixer = SimpleNamespace(head_dim=128, scaling=128**-0.5)
                block.mixer = mixer
                nemotron_fast._block_plans[block] = (
                    id(mixer),
                    id(block.norm),
                    nemotron_fast._BlockPlan(
                        kind=nemotron_fast._KIND_ATTENTION,
                        hidden_size=2688,
                        norm_eps=1e-5,
                        num_heads=32,
                        num_kv_heads=2,
                        head_dim=128,
                        scaling=128**-0.5,
                        plain_qkv=True,
                        plain_o_proj=True,
                    ),
                )
            self.layers.append(block)


def _i295_physical_hbm_gib(tokens: int, k_attn: int, k_moe: int, k_mamba: int, *, skew: float) -> float:
    """I-295 physical 8x H200 HBM model (static + activations + backward transient + DeepEP arena + NCCL)."""
    h, k, m_moe, m_sh = 2688, 6, 1856, 3712
    e_uniq = 8.0 * (1.0 - math.comb(112, 6) / math.comb(128, 6))
    rr = e_uniq * min(skew, 1.15)
    spilled_moe = tokens * (4 * h + rr * (2 * h + 12 * k))
    kept_moe = tokens * (8 * h + k * 16 + 4 + 2 * m_sh + k * skew * (2 * m_moe + 12) + rr * (2 * h + 20 * k))
    spilled_mamba = tokens * 2 * h
    nchunks = (tokens + 127) // 128
    kept_mamba = tokens * (6 * h + 2 * 10304 + 2 * 6144 + 8 * 64 + 4 * 4096) + nchunks * (
        4 * 64 * 64 * 128 + 2 * 8 * 128 * 128
    )
    spilled_attn = tokens * 2 * h
    kept_attn = tokens * (4 * h + 4 + 4 * 32 * 128 + 4 * 2 * 128 + 4 * 32)
    act_bytes = (
        k_attn * kept_attn
        + (6 - k_attn) * spilled_attn
        + k_moe * kept_moe
        + (23 - k_moe) * spilled_moe
        + k_mamba * kept_mamba
        + (23 - k_mamba) * spilled_mamba
    )
    arena_gib = nemotron_fast._estimate_deepep_arena_bytes(tokens, 8, h, k) / _GIB
    bwd_transient_gib = max(2.5, (tokens * 140 * 1024) / _GIB)
    return 37.5 + (act_bytes / _GIB) + bwd_transient_gib + arena_gib + 1.5


def test_exact_ep_plan_off_by_default_preserves_base_formula(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_EXACT_EP_PLAN", raising=False)
    assert not is_nemotron_exact_ep_plan_enabled()

    model = _MockLightning52LBackbone(ep_size=8)
    moe_layer = next(layer for layer in model.layers if layer.block_type == "moe")

    # Default estimate_compact_layer_bytes stays byte-identical to e27641a3.
    tokens = 49152
    base_bytes = estimate_compact_layer_bytes(moe_layer.mixer, tokens, 2688)
    expected_base = int(tokens * 6 * 1.25) * 1856 * 2 + tokens * 3712 * 2 + 3 * tokens * 2688 * 2
    assert base_bytes == expected_base

    # Exact accounting adds true EP8 recv_x (~5.37 unique rows/tok), routing metadata, and scope copies.
    exact_bytes = estimate_compact_layer_bytes(moe_layer.mixer, tokens, 2688, exact_ep_accounting=True)
    assert exact_bytes > base_bytes + int(1.5 * _GIB)

    # Off on CPU returns None just like e27641a3.
    assert nemotron_fast.build_ep_single_pass_plan(model, tokens, 2688, torch.device("cpu")) is None


def test_ep8_recv_rows_and_spilled_moe_deepep_cache_accounting():
    model = _MockLightning52LBackbone(ep_size=8)
    moe_mixer = next(layer.mixer for layer in model.layers if layer.block_type == "moe")

    e_uniq = 8.0 * (1.0 - math.comb(112, 6) / math.comb(128, 6))
    assert abs(e_uniq - 4.471104) < 1e-4
    rr = estimate_ep_recv_rows_per_token(moe_mixer)
    assert abs(rr - min(6.0, e_uniq * 1.20)) < 1e-6

    # Spilled MoE layer on EP8 retains ~1.83 GiB at 49,152 tokens (~42 GiB across 23 MoE layers).
    spilled_48k = estimate_spilled_moe_layer_bytes(moe_mixer, 49152, 2688)
    assert 1.75 < (spilled_48k / _GIB) < 1.95
    assert 40.0 < (23 * spilled_48k / _GIB) < 44.0

    # At ep_size == 1, spilled MoE retains only the 2*H block input (no DeepEP cache).
    model_ep1 = _MockLightning52LBackbone(ep_size=1)
    moe_ep1 = next(layer.mixer for layer in model_ep1.layers if layer.block_type == "moe")
    assert estimate_ep_recv_rows_per_token(moe_ep1) == 1.0
    assert estimate_spilled_moe_layer_bytes(moe_ep1, 49152, 2688) == 49152 * 2688 * 2


def test_static_bytes_accounts_for_dtensor_shards_and_lm_head():
    model = _MockLightning52LBackbone(ep_size=8, tie_word_embeddings=False)
    static_untied, dp_untied = nemotron_fast._estimate_static_resident_bytes(model)
    assert dp_untied == 8
    # Local EP8 experts (~29.06 GiB) + backbone non-EP (~5.63 GiB) + untied lm_head (~1.07 GiB) ~= 35.76 GiB.
    assert 34.5 < (static_untied / _GIB) < 37.0

    model_tied = _MockLightning52LBackbone(ep_size=8, tie_word_embeddings=True)
    static_tied, _ = nemotron_fast._estimate_static_resident_bytes(model_tied)
    lm_delta_gib = (static_untied - static_tied) / _GIB
    assert 0.95 < lm_delta_gib < 1.20


def test_exact_ep_plan_fits_139_8_gib_across_all_11_points_and_grpo_under_skew(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_EXACT_EP_PLAN", "1")
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", raising=False)
    monkeypatch.setattr(nemotron_fast, "_cuda_causal_conv1d_fn", object())

    model = _MockLightning52LBackbone(ep_size=8)
    dev = torch.device("cpu")

    # Sanity check: the old e27641a3 over-aggressive plan (keeping 23/23 MoE + 6A at 49,152) exceeds 139.8 GiB!
    assert _i295_physical_hbm_gib(49152, 6, 23, 0, skew=1.20) > _H200_USABLE_GIB

    for label, tokens in _ALL_POINTS:
        plan = nemotron_fast.build_ep_single_pass_plan(model, tokens, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES)
        assert plan is not None
        assert plan.attn_keep is not None
        assert plan.mamba_keep is not None

        k_attn = sum(plan.attn_keep.values())
        k_moe = sum(plan.moe_keep.values())
        k_mamba = sum(plan.mamba_keep.values())

        # Full single-pass retained through 16384x1 (zero unneeded spilling at short/medium points).
        if tokens <= 16384:
            assert (k_attn, k_moe, k_mamba) == (6, 23, 23), f"{label}: {(k_attn, k_moe, k_mamba)}"

        # All 6 attention layers stay single-pass on H200 and planned bytes stay within budget.
        assert k_attn == 6, f"{label}: k_attn={k_attn}"
        assert plan.planned_bytes <= plan.budget_bytes

        # Physical HBM under I-295 model stays strictly below 139.8 GiB at s_mem = 1.00, 1.20, AND 1.35!
        for skew in (1.00, 1.20, 1.35):
            phys_gib = _i295_physical_hbm_gib(tokens, k_attn, k_moe, k_mamba, skew=skew)
            assert phys_gib <= _H200_USABLE_GIB - 10.0, (
                f"{label} skew={skew}: phys={phys_gib:.2f} GiB > safe cap (kept A={k_attn}, E={k_moe}, M={k_mamba})"
            )

    # Rank-symmetry: identical deterministic plan without reading rank-local CUDA memory.
    plan_a = nemotron_fast.build_ep_single_pass_plan(model, 49152, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES)
    plan_b = nemotron_fast.build_ep_single_pass_plan(model, 49152, 2688, dev, total_memory_bytes=_H200_TOTAL_BYTES)
    assert plan_a == plan_b


def test_exact_ep_plan_respects_single_pass_off_and_ep1_cards(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_EXACT_EP_PLAN", "1")
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "0")
    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", raising=False)
    monkeypatch.setattr(nemotron_fast, "_cuda_causal_conv1d_fn", object())

    model = _MockLightning52LBackbone(ep_size=8)
    plan = nemotron_fast.build_ep_single_pass_plan(
        model, 32768, 2688, torch.device("cpu"), total_memory_bytes=_H200_TOTAL_BYTES
    )
    assert plan is not None
    assert sum(plan.moe_keep.values()) == 0
    assert sum(plan.mamba_keep.values()) == 0
    assert sum(plan.attn_keep.values()) == 6

    # Single-GPU (ep_size == 1) on 80 GiB A100 produces a valid plan without OOMing.
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    model_1x = _MockLightning52LBackbone(ep_size=1)
    plan_a100_32k = nemotron_fast.build_ep_single_pass_plan(
        model_1x, 32768, 2688, torch.device("cpu"), total_memory_bytes=int(80.0 * _GIB)
    )
    assert plan_a100_32k is not None
    assert sum(plan_a100_32k.mamba_keep.values()) == 0
    assert sum(plan_a100_32k.moe_keep.values()) < 23


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
