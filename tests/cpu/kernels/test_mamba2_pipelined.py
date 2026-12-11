"""CPU tests for ``HALO_MAMBA2_SCAN_PIPELINED``: default-off switch, geometry eligibility, algebraic 1D ``ddA``
identity (including multi-doc ``seq_idx`` and partial last chunks), single-pass memory accounting, and switch-off
invariance on ``nemotron_fast``."""

from __future__ import annotations

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.env import env_pinned
from halo.kernels.mamba2_scan.pipelined import (
    MAMBA2_SCAN_PIPELINED_ENV,
    PIPELINED_SCAN_MIN_TOKENS,
    estimate_pipelined_mamba_state_bytes,
    get_pipelined_mamba2_stats,
    mamba2_scan_pipelined_enabled,
    pipelined_chunk_scan_backward,
    reset_pipelined_mamba2_stats,
    supports_pipelined_conv_scan_norm,
    supports_pipelined_scan,
)
from halo.models.families import nemotron_fast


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
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        fast_bf16=False,
        dtype=torch.bfloat16,
    )
    assert not supports_pipelined_scan(
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        fast_bf16=True,
        dtype=torch.float32,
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
    assert not supports_pipelined_conv_scan_norm(
        heads=64,
        head_dim=64,
        state_size=128,
        groups=8,
        chunk_size=128,
        conv_width=4,
        norm_group_size=512,
        activation="gelu",
        dtype=torch.bfloat16,
    )


@pytest.mark.parametrize("chunk_limit", [17, 64, 95, 128])
@pytest.mark.parametrize("seq_idx", [None, "split"])
def test_1d_algebraic_dda_identity_matches_2d_cumsum(chunk_limit: int, seq_idx: str | None):
    """Verify the 1D algebraic ``ddA_diag`` identity matches the 2D lower-triangular sum over all strict pairs
    ``m > n`` (including partial chunks ``<= 64`` and ``> 64`` and multi-document ``seq_idx`` resets)."""
    gen = torch.Generator().manual_seed(42 + chunk_limit)
    q = 128
    bm = 64
    w_full = torch.randn((q, q), generator=gen, dtype=torch.float64)
    rows = torch.arange(q)[:, None]
    cols = torch.arange(q)[None, :]
    valid = (rows < chunk_limit) & (cols < chunk_limit) & (rows > cols)
    if seq_idx == "split":
        s = torch.zeros(q, dtype=torch.int64)
        s[chunk_limit // 3 : 2 * chunk_limit // 3] = 1
        s[2 * chunk_limit // 3 :] = 2
        valid = valid & (s[:, None] == s[None, :])
    w = torch.where(valid, w_full, 0.0)

    # Reference 2D definition: ddA[k] = sum_{m >= k, n < k} W[m, n].
    ref = torch.zeros(chunk_limit, dtype=torch.float64)
    for k in range(1, chunk_limit):
        ref[k] = w[k:chunk_limit, :k].sum()

    # Tiled 1D algebraic decomposition matching _pipelined_bwd_dcb_ddA_kernel + _chunk_cumsum_bwd_kernel.
    ddA_col_ws = torch.zeros((2, q), dtype=torch.float64)
    ddA_row_ws = torch.zeros((1, q), dtype=torch.float64)
    for pm, pn in ((0, 0), (1, 0), (1, 1)):
        if pm * bm >= chunk_limit or pn * bm >= chunk_limit:
            continue
        r0, r1 = pm * bm, (pm + 1) * bm
        c0, c1 = pn * bm, (pn + 1) * bm
        tile = w[r0:r1, c0:c1]
        w_col = tile.sum(dim=0)
        w_row = tile.sum(dim=1)
        if pm > pn:
            ddA_row_ws[pn, r0:r1] = w_row
            ddA_col = torch.cumsum(w_col, dim=0)
        else:
            ddA_col = torch.cumsum(w_col - w_row, dim=0)
        for j in range(bm):
            col_idx = c0 + j
            if col_idx < chunk_limit - 1:
                ddA_col_ws[pm, col_idx + 1] = ddA_col[j]

    out = torch.zeros(chunk_limit, dtype=torch.float64)
    for t in range(2):
        if t * bm < chunk_limit:
            col_upper = (t + 1) * bm
            for k in range(1, min(chunk_limit, col_upper + 1)):
                out[k] += ddA_col_ws[t, k]
    r_slice = ddA_row_ws[0, :chunk_limit].clone()
    r_slice[:bm] = 0.0
    r_rev = torch.flip(torch.cumsum(torch.flip(r_slice, dims=[0]), dim=0), dims=[0])
    if chunk_limit > bm + 1:
        out[bm + 1 :] += r_rev[bm + 1 :]

    torch.testing.assert_close(out, ref, atol=1e-11, rtol=1e-11)


def test_estimate_mamba_layer_bytes_accounts_for_bf16_states_and_zero_cb():
    """Enabling ``HALO_MAMBA2_SCAN_PIPELINED=1`` reduces ``_estimate_mamba_layer_bytes`` by the exact BF16-state +
    zero-``cb`` delta at ``tokens >= PIPELINED_SCAN_MIN_TOKENS``, while off and short shapes keep base accounting."""
    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=2688,
        intermediate_size=1856,
        num_hidden_layers=1,
        layers_block_type=["mamba"],
        mamba_num_heads=64,
        mamba_head_dim=64,
        ssm_state_size=128,
        n_groups=8,
        chunk_size=128,
    )
    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)
    plan = nemotron_fast._build_block_plan(model.model.layers[0])

    tokens = 6112
    nchunks = (tokens + 127) // 128
    baseline_bytes = nchunks * (4 * 64 * 64 * 128 + 2 * 8 * 128 * 128)
    expected_delta = baseline_bytes - estimate_pipelined_mamba_state_bytes(64, 64, 128, nchunks)

    with env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "0"):
        bytes_off = nemotron_fast._estimate_mamba_layer_bytes(plan, tokens)
    with env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "1"):
        bytes_on = nemotron_fast._estimate_mamba_layer_bytes(plan, tokens)

    assert bytes_off - bytes_on == expected_delta
    assert bytes_on < bytes_off

    # Below PIPELINED_SCAN_MIN_TOKENS (when causal_conv1d is available), accounting stays identical to base.
    short_tokens = 1024
    if nemotron_fast._cuda_causal_conv1d_fn is not None:
        with env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "0"):
            short_off = nemotron_fast._estimate_mamba_layer_bytes(plan, short_tokens)
        with env_pinned(MAMBA2_SCAN_PIPELINED_ENV, "1"):
            short_on = nemotron_fast._estimate_mamba_layer_bytes(plan, short_tokens)
        assert short_on == short_off

    reset_pipelined_mamba2_stats()
    assert all(v == 0 for v in get_pipelined_mamba2_stats().values())


def test_empty_backward_respects_param_grad_flags():
    """Frozen parameter flags skip emitting ``dA``, ``dD``, ``ddt_bias`` while active flags emit them."""
    x = torch.empty((1, 0, 8, 64), dtype=torch.bfloat16)
    dout = torch.empty_like(x)
    dt = torch.empty((1, 0, 8), dtype=torch.bfloat16)
    A = -torch.ones(8, dtype=torch.float32)
    B = torch.empty((1, 0, 1, 64), dtype=torch.bfloat16)
    C = torch.empty_like(B)
    D = torch.ones(8, dtype=torch.bfloat16)
    dt_bias = torch.zeros(8, dtype=torch.bfloat16)

    dx, ddt, dA, dB, dC, dD, ddt_bias = pipelined_chunk_scan_backward(
        dout,
        x,
        dt,
        A,
        B,
        C,
        64,
        D,
        dt_bias,
        True,
        (0.0, float("inf")),
        need_dA=False,
        need_dD=False,
        need_ddt_bias=False,
    )
    assert dx.shape == x.shape and ddt.shape == dt.shape and dB.shape == B.shape and dC.shape == C.shape
    assert dA is None and dD is None and ddt_bias is None

    _, _, dA2, _, _, dD2, ddt_bias2 = pipelined_chunk_scan_backward(
        dout,
        x,
        dt,
        A,
        B,
        C,
        64,
        D,
        dt_bias,
        True,
        (0.0, float("inf")),
        need_dA=True,
        need_dD=True,
        need_ddt_bias=True,
    )
    assert dA2 is not None and dD2 is not None and ddt_bias2 is not None


def test_pipelined_min_tokens_gate_constant():
    """Small-token gate (1024x1 -> old path; >=2048 tokens -> pipelined) stays pinned at 2048."""
    assert PIPELINED_SCAN_MIN_TOKENS == 2048


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
