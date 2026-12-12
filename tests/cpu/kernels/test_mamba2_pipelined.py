"""CPU tests for ``HALO_MAMBA2_SCAN_PIPELINED``: default-off switch, geometry eligibility, algebraic 1D ``ddA``
identity, planner memory savings, and exact switch-off invariance."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.env import env_pinned
from halo.kernels.mamba2_scan.pipelined import (
    MAMBA2_SCAN_PIPELINED_ENV,
    estimate_pipelined_mamba_state_bytes,
    get_pipelined_mamba2_stats,
    mamba2_scan_pipelined_enabled,
    reset_pipelined_mamba2_stats,
    supports_pipelined_conv_scan_norm,
    supports_pipelined_scan,
)
from halo.models.families.nemotron_fast import build_compact_single_pass_plan


def test_switch_defaults_off_and_tracks_env():
    with env_pinned(MAMBA2_SCAN_PIPELINED_ENV, ""):
        assert not mamba2_scan_pipelined_enabled()
    with env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "0"):
        assert not mamba2_scan_pipelined_enabled()
    with env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "1"):
        assert mamba2_scan_pipelined_enabled()


def test_geometry_eligibility_covers_lightning_and_super_vl_and_refuses_unsupported():
    # Nemotron 3.5 Lightning (H=64, P=64, G=8, N=128, Q=128, group_size=512).
    assert supports_pipelined_conv_scan_norm(
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        conv_width=4,
        norm_group_size=512,
        activation="silu",
        dtype=torch.bfloat16,
    )
    # Nemotron 3.5 Super VL (H=128, P=64, G=8, N=128, Q=128, group_size=1024).
    assert supports_pipelined_conv_scan_norm(
        heads=128,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        conv_width=4,
        norm_group_size=1024,
        activation="silu",
        dtype=torch.bfloat16,
    )
    # Rejects fp32, non-silu, conv_width != 4, misaligned norm group size, initial/final states, oversized chunk/dstate.
    assert not supports_pipelined_scan(
        heads=64, head_dim=64, state_size=128, groups=8, chunk_size=128, fast_bf16=False, dtype=torch.bfloat16
    )
    assert not supports_pipelined_scan(
        heads=64, head_dim=64, state_size=128, groups=8, chunk_size=128, fast_bf16=True, dtype=torch.float32
    )
    assert not supports_pipelined_scan(
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        fast_bf16=True,
        dtype=torch.bfloat16,
        has_initial_states=True,
    )
    assert not supports_pipelined_scan(
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        fast_bf16=True,
        dtype=torch.bfloat16,
        return_final_states=True,
    )
    assert not supports_pipelined_scan(
        heads=64, head_dim=64, state_size=256, groups=8, chunk_size=128, fast_bf16=True, dtype=torch.bfloat16
    )
    assert not supports_pipelined_conv_scan_norm(
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        conv_width=3,
        norm_group_size=512,
        activation="silu",
        dtype=torch.bfloat16,
    )
    assert not supports_pipelined_conv_scan_norm(
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        conv_width=4,
        norm_group_size=256,
        activation="silu",
        dtype=torch.bfloat16,
    )


@pytest.mark.parametrize(
    ("chunk_limit", "seq_idx"),
    [
        (128, None),
        (97, None),
        (64, None),
        (37, None),
        (128, [0] * 30 + [1] * 45 + [2] * 53),
        (97, [0] * 17 + [1] * 1 + [2] * 46 + [3] * 33),
    ],
)
def test_1d_algebraic_dda_identity_matches_2d_cumsum(chunk_limit: int, seq_idx: list[int] | None):
    """Exactness proof of the 1D algebraic ``ddA_col`` identity on diagonal and strictly lower 64x64 tiles."""
    torch.manual_seed(7)
    bm = 64
    raw = torch.randn((128, 128), dtype=torch.float64)
    seq = torch.tensor(seq_idx, dtype=torch.int64) if seq_idx is not None else None

    for pid_m in range(2):
        for pid_n in range(pid_m + 1):
            offs_m = pid_m * bm + torch.arange(bm)
            offs_n = pid_n * bm + torch.arange(bm)
            m_mask = offs_m < chunk_limit
            n_mask = offs_n < chunk_limit
            strict_valid = m_mask[:, None] & n_mask[None, :] & (offs_m[:, None] > offs_n[None, :])
            if seq is not None:
                sm = torch.where(m_mask, seq[offs_m.clamp(max=chunk_limit - 1)], torch.tensor(-1))
                sn = torch.where(n_mask, seq[offs_n.clamp(max=chunk_limit - 1)], torch.tensor(-2))
                strict_valid = strict_valid & (sm[:, None] == sn[None, :])

            w_tile = torch.where(strict_valid, raw[pid_m * bm : (pid_m + 1) * bm, pid_n * bm : (pid_n + 1) * bm], 0.0)
            # Reference 2D cumsum as in backward.py:
            ref_col = torch.where(strict_valid, torch.cumsum(w_tile, dim=1), 0.0).sum(dim=0)
            # Our 1D algebraic identity:
            w_col = w_tile.sum(dim=0)
            w_row = w_tile.sum(dim=1)
            is_lower = pid_m * bm >= (pid_n + 1) * bm
            got_col = torch.cumsum(w_col, dim=0) if is_lower else torch.cumsum(w_col - w_row, dim=0)
            assert torch.allclose(got_col, ref_col, atol=1e-11, rtol=1e-11), (
                f"mismatch at chunk_limit={chunk_limit} tile=({pid_m},{pid_n}) max_abs={(got_col - ref_col).abs().max()}"
            )


def test_planner_accounts_for_bf16_states_and_zero_cb():
    """Enabling ``HALO_MAMBA2_SCAN_PIPELINED=1`` reduces planned Mamba Tier-0 activation bytes by exact BF16 state
    + zero-cb delta while ``0`` preserves exact baseline accounting."""
    cfg = NemotronHConfig(
        vocab_size=8192,
        hidden_size=2688,
        intermediate_size=1856,
        moe_intermediate_size=1856,
        moe_shared_expert_intermediate_size=3712,
        moe_latent_size=None,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=6,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        num_hidden_layers=4,
        layers_block_type=["mamba", "moe", "mamba", "attention"],
        mamba_num_heads=64,
        mamba_head_dim=64,
        ssm_state_size=128,
        n_groups=8,
        chunk_size=128,
        conv_kernel=4,
        mamba_hidden_act="silu",
        mamba_proj_bias=False,
        use_conv_bias=True,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        attention_bias=False,
        mlp_bias=False,
        mlp_hidden_act="relu2",
        use_bias=False,
        tie_word_embeddings=False,
        use_cache=False,
        dtype=torch.bfloat16,
    )
    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)
    backbone = model.model

    class _MockEP(nn.Module):
        def __init__(self):
            super().__init__()
            self.ep_size = 1
            self.num_experts = 16
            self.experts_per_rank = 16
            self.top_k = 6
            self.n_group = 1
            self.topk_group = 1
            self._use_grouped_mm = True
            self.expert_tp_size = 1
            self._lowp = None
            self._forced_topk_indices = None
            self._expert_lora_attrs = ()
            self.ep_config = SimpleNamespace(experts_fsdp_managed=False, stage_world_size=1)
            self.gate = nn.Module()
            self.gate.weight = nn.Parameter(torch.empty(16, 2688, dtype=torch.bfloat16, device="meta"))
            self.up_proj = nn.Parameter(torch.empty(16, 2688, 1856, dtype=torch.bfloat16, device="meta"))
            self.down_proj = nn.Parameter(torch.empty(16, 1856, 2688, dtype=torch.bfloat16, device="meta"))
            self.act_fn = type("ReLU2Activation", (), {})()
            self.fc1_latent_proj = nn.Identity()
            self.fc2_latent_proj = nn.Identity()
            self.shared_experts = nn.Module()
            self.shared_experts.up_proj = nn.Linear(2688, 3712, bias=False, dtype=torch.bfloat16, device="meta")
            self.shared_experts.down_proj = nn.Linear(3712, 2688, bias=False, dtype=torch.bfloat16, device="meta")
            self.shared_experts.act_fn = self.act_fn

    _MockEP.__name__ = "EPNemotronHMoELayer"
    for layer in backbone.layers:
        if layer.block_type == "moe":
            layer.mixer = _MockEP()

    tokens = 16384
    nchunks = tokens // 128
    # Per Mamba layer delta: old (4*64*64*128 + 2*8*128*128) - new (2*64*64*128) = 2*64*64*128 + 2*8*128*128 per chunk.
    expected_per_layer_saved = nchunks * (
        4 * 64 * 64 * 128 + 2 * 8 * 128 * 128
    ) - estimate_pipelined_mamba_state_bytes(64, 64, 128, nchunks)
    cap = 100 * 1024**3
    with (
        env_pinned("HALO_NEMOTRON_COMPACT_SINGLE_PASS", "1"),
        env_pinned("HALO_NEMOTRON_FP8_SAVED_MOE", "0"),
        env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "0"),
    ):
        plan_off = build_compact_single_pass_plan(backbone, tokens, 2688, torch.device("cpu"), total_memory_bytes=cap)
    with (
        env_pinned("HALO_NEMOTRON_COMPACT_SINGLE_PASS", "1"),
        env_pinned("HALO_NEMOTRON_FP8_SAVED_MOE", "0"),
        env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "1"),
    ):
        plan_on = build_compact_single_pass_plan(backbone, tokens, 2688, torch.device("cpu"), total_memory_bytes=cap)

    assert plan_off.tier == 0 and plan_on.tier == 0
    # 2 Mamba layers in the 4-layer proxy:
    assert plan_off.planned_bytes - plan_on.planned_bytes == 2 * expected_per_layer_saved
    reset_pipelined_mamba2_stats()
    assert all(v == 0 for v in get_pipelined_mamba2_stats().values())
