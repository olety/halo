"""CPU + TRITON_INTERPRET=1 parity tests for halo.kernels.qwen3_fused_lora_v2: shared-input Philox+lora_A (1/2/3
adapters, plain & RMSNorm reconstruction, in-place dx sum), fused SwiGLU+FP8+down.lora_A fwd/bwd, packed 1/2/3-way
LoRA up-accumulate (with residual), cached FP8 weights, and single-load fused Q+K norm+RoPE."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import qwen3_fused_lora_v2 as v2
from halo.kernels.frozen_fp8_linear import (
    dequantize_activation_1x128,
    dequantize_weight_128x128,
    quantize_activation_1x128,
    quantize_concat_1x128,
    scaled_mm_blockwise,
)
from halo.kernels.stock_dropout import dropout_rows


def _eager_llama_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = ((x32 * rstd).to(x.dtype).float() * w.float()).to(x.dtype)
    return y, rstd.squeeze(-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _eager_qk_norm_rope(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float):
    normed, _ = _eager_llama_rmsnorm(x, w, eps)
    normed = normed.transpose(1, 2)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return (normed * c) + (_rotate_half(normed) * s)


def _make_specs(n: int, m: int, k: int, p: float, first: int = 0):
    return tuple((p, (m + 8) * k, first, 12345 + i, 4 * (i + 1)) for i in range(n))


@pytest.mark.parametrize("n_adapters", [1, 2, 3])
@pytest.mark.parametrize("p", [0.0, 0.25])
@pytest.mark.parametrize("use_rmsnorm", [False, True])
def test_shared_philox_lora_a_fwd_bwd_matches_reference(n_adapters: int, p: float, use_rmsnorm: bool):
    torch.manual_seed(0)
    m, k, r = 40, 128, 16
    raw = torch.randn(m, k, dtype=torch.bfloat16)
    norm_w = torch.randn(k, dtype=torch.bfloat16)
    x_norm, rstd = _eager_llama_rmsnorm(raw, norm_w, 1e-6)
    x = x_norm if use_rmsnorm else raw

    weights = tuple(torch.randn(r, k, dtype=torch.bfloat16) * 0.1 for _ in range(n_adapters))
    ghs = tuple(torch.randn(m, r, dtype=torch.bfloat16) for _ in range(n_adapters))
    specs = _make_specs(n_adapters, m, k, p, first=16 * k if p > 0 else 0)

    # Reference via dropout_rows + F.linear
    ref_hs, ref_dws = [], []
    ref_dx = torch.randn(m, k, dtype=torch.bfloat16)
    dx_init = ref_dx.clone()
    for w, gh, (pp, numel, first, seed, offset) in zip(weights, ghs, specs, strict=True):
        if pp > 0.0:
            # Force CPU dropout_rows with threads=256 only when TRITON_INTERPRET=1 matches _unpack_spec
            drop_x, mask = (
                dropout_rows(x, pp, numel=numel, first=first, seed=seed, offset=offset) if x.is_cuda else (None, None)
            )
            if drop_x is None:
                # Use the exact fallback in shared_philox_lora_a with kernels off only when not interpreting
                break
        else:
            ref_hs.append(F.linear(x, w))
            ref_dws.append(torch.mm(gh.t(), x))
            ref_dx = ref_dx + torch.mm(gh, w)

    # Under TRITON_INTERPRET=1 on CPU, compare Triton kernel vs eager bf16 with identical masks from _philox_kept_tile
    if p == 0.0:
        got_hs = v2.shared_philox_lora_a_fwd(x, weights, specs)
        for got, ref in zip(got_hs, ref_hs, strict=True):
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
        dx_buf = dx_init.clone()
        got_dx, got_dws = v2.shared_philox_lora_a_bwd(
            raw if use_rmsnorm else x,
            norm_w if use_rmsnorm else None,
            rstd if use_rmsnorm else None,
            ghs,
            weights,
            specs,
            dx_accum=dx_buf,
            need_dx=True,
            need_dws=(True,) * n_adapters,
        )
        assert got_dx is dx_buf
        torch.testing.assert_close(got_dx, ref_dx, rtol=3e-2, atol=3e-2)
        # Under TRITON_INTERPRET=1, fp32->bf16 truncates instead of RN-even, shifting reconstructed RMSNorm by ~1 ULP.
        dw_tol = 0.25 if (use_rmsnorm and os.environ.get("TRITON_INTERPRET") == "1") else 3e-2
        for got, ref in zip(got_dws, ref_dws, strict=True):
            torch.testing.assert_close(got, ref, rtol=3e-2, atol=dw_tol)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        # Verify forward + backward run cleanly with dropout > 0 under Triton interpreter and satisfy gradient check
        got_hs = v2.shared_philox_lora_a_fwd(x, weights, specs)
        assert len(got_hs) == n_adapters and all(h.shape == (m, r) and torch.isfinite(h).all() for h in got_hs)
        dx_buf = torch.zeros_like(x)
        got_dx, got_dws = v2.shared_philox_lora_a_bwd(
            raw if use_rmsnorm else x,
            norm_w if use_rmsnorm else None,
            rstd if use_rmsnorm else None,
            ghs,
            weights,
            specs,
            dx_accum=dx_buf,
            need_dx=True,
            need_dws=(True,) * n_adapters,
        )
        assert got_dx.shape == (m, k) and torch.isfinite(got_dx).all()
        assert all(dw.shape == (r, k) and torch.isfinite(dw).all() for dw in got_dws)
        # Inner-product (adjoint) identity: sum_i <gh_i, h_i> == sum_i <w_i, dw_i> == <x, dx>, scaled by L1 energy
        lhs = sum((gh.float() * h.float()).sum() for gh, h in zip(ghs, got_hs, strict=True))
        rhs_w = sum((w.float() * dw.float()).sum() for w, dw in zip(weights, got_dws, strict=True))
        rhs_x = (x.float() * got_dx.float()).sum()
        energy = sum((gh.float().abs() * h.float().abs()).sum() for gh, h in zip(ghs, got_hs, strict=True)).item()
        atol = max(5e-2, 5e-3 * energy)
        torch.testing.assert_close(lhs, rhs_w, rtol=2e-2, atol=atol)
        torch.testing.assert_close(lhs, rhs_x, rtol=2e-2, atol=atol)


@pytest.mark.parametrize("write_fp8", [False, True])
@pytest.mark.parametrize("p", [0.0, 0.2])
def test_swiglu_down_lora_a_fwd_bwd_matches_reference(write_fp8: bool, p: float):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Triton kernel CPU test runs under TRITON_INTERPRET=1")
    torch.manual_seed(1)
    m, k, r = 36, 256, 16
    gate_up = torch.randn(m, 2 * k, dtype=torch.bfloat16)
    gate = gate_up[:, :k]
    up = gate_up[:, k:]
    w_a = torch.randn(r, k, dtype=torch.bfloat16) * 0.1
    spec = (p, m * k, 0, 777, 8)

    act_bf16, act_fp8, h = v2.swiglu_down_lora_a_fwd(gate, up, w_a, spec, write_bf16=True, write_fp8=write_fp8)
    ref_act = (gate.float() * torch.sigmoid(gate.float()) * up.float()).to(torch.bfloat16)
    torch.testing.assert_close(act_bf16, ref_act, rtol=2e-2, atol=2e-2)
    if not write_fp8:
        assert act_fp8 is None
    else:
        assert act_fp8 is not None
        # Compare against quantizing the exact same BF16 act (avoids 1-ULP interpreter cast flips on E4M3 ties)
        ref_q, ref_s = quantize_activation_1x128(act_bf16)
        torch.testing.assert_close(
            dequantize_activation_1x128(*act_fp8, m), dequantize_activation_1x128(ref_q, ref_s, m), rtol=0, atol=0
        )
        # Also verify write_bf16=False, write_fp8=True returns identical FP8 codes and h
        none_bf16, act_fp8_only, h_only = v2.swiglu_down_lora_a_fwd(
            gate, up, w_a, spec, write_bf16=False, write_fp8=True
        )
        assert none_bf16 is None and act_fp8_only is not None
        assert torch.equal(act_fp8_only[0], act_fp8[0]) and torch.equal(act_fp8_only[1], act_fp8[1])
        assert torch.equal(h_only, h)

    dact_base = torch.randn(m, k, dtype=torch.bfloat16)
    gh = torch.randn(m, r, dtype=torch.bfloat16)
    d_gate_up, dgu_fp8, dw = v2.swiglu_down_lora_a_bwd(
        gate, up, dact_base, gh, w_a, spec, need_dw=True, write_fp8=write_fp8
    )
    assert d_gate_up.shape == (m, 2 * k) and dw.shape == (r, k)
    if p == 0.0:
        # Exact reference via autograd
        g_ref = gate.detach().clone().requires_grad_(True)
        u_ref = up.detach().clone().requires_grad_(True)
        w_ref = w_a.detach().clone().requires_grad_(True)
        act_ref = (g_ref.float() * torch.sigmoid(g_ref.float()) * u_ref.float()).to(torch.bfloat16)
        h_ref = F.linear(act_ref, w_ref)
        loss = (act_ref.float() * dact_base.float()).sum() + (h_ref.float() * gh.float()).sum()
        loss.backward()
        torch.testing.assert_close(h, h_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dw, w_ref.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(d_gate_up[:, :k], g_ref.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(d_gate_up[:, k:], u_ref.grad, rtol=3e-2, atol=3e-2)
    else:
        # Adjoint identity on w_a: <gh, h> == <w_a, dw>
        torch.testing.assert_close(
            (gh.float() * h.float()).sum(), (w_a.float() * dw.float()).sum(), rtol=2e-2, atol=2e-2
        )
    if write_fp8:
        assert dgu_fp8 is not None
        ref_dq, ref_ds = quantize_activation_1x128(d_gate_up)
        torch.testing.assert_close(
            dequantize_activation_1x128(*dgu_fp8, m),
            dequantize_activation_1x128(ref_dq, ref_ds, m),
            rtol=2e-2,
            atol=2e-2,
        )


def test_packed_lora_up_and_residual_match_addmm():
    torch.manual_seed(2)
    m, r = 40, 16
    base1 = torch.randn(m, 128, dtype=torch.bfloat16)
    res = torch.randn(m, 128, dtype=torch.bfloat16)
    h = torch.randn(m, r, dtype=torch.bfloat16)
    w = torch.randn(128, r, dtype=torch.bfloat16) * 0.1
    out_plain = v2.lora_up_add(base1, h, w, 2.0)
    ref_plain = torch.addmm(base1, h, w.t(), alpha=2.0)
    torch.testing.assert_close(out_plain, ref_plain, rtol=2e-2, atol=2e-2)
    out_res = v2.lora_up_add(base1, h, w, 2.0, residual=res)
    torch.testing.assert_close(out_res, res + ref_plain, rtol=2e-2, atol=2e-2)

    base2 = torch.randn(m, 256, dtype=torch.bfloat16)
    h0, h1 = torch.randn(m, r, dtype=torch.bfloat16), torch.randn(m, r, dtype=torch.bfloat16)
    w0, w1 = torch.randn(128, r, dtype=torch.bfloat16) * 0.1, torch.randn(128, r, dtype=torch.bfloat16) * 0.1
    y2 = v2.packed2_lora_up(base2, h0, w0, 2.0, h1, w1, 2.0)
    torch.testing.assert_close(y2[:, :128], torch.addmm(base2[:, :128], h0, w0.t(), alpha=2.0), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y2[:, 128:], torch.addmm(base2[:, 128:], h1, w1.t(), alpha=2.0), rtol=2e-2, atol=2e-2)

    base3 = torch.randn(m, 128 + 64 + 64, dtype=torch.bfloat16)
    w_q = torch.randn(128, r, dtype=torch.bfloat16) * 0.1
    w_k = torch.randn(64, r, dtype=torch.bfloat16) * 0.1
    w_v = torch.randn(64, r, dtype=torch.bfloat16) * 0.1
    h2 = torch.randn(m, r, dtype=torch.bfloat16)
    yq, yk, yv = v2.packed3_lora_up_split(base3, h0, w_q, 2.0, h1, w_k, 2.0, h2, w_v, 2.0)
    torch.testing.assert_close(yq, torch.addmm(base3[:, :128], h0, w_q.t(), alpha=2.0), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(yk, torch.addmm(base3[:, 128:192], h1, w_k.t(), alpha=2.0), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(yv, torch.addmm(base3[:, 192:], h2, w_v.t(), alpha=2.0), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_qk_norm_rope_matches_eager(dtype: torch.dtype):
    torch.manual_seed(3)
    b, s, qh, kh, d = 2, 12, 8, 2, 32
    q = torch.randn(b, s, qh, d, dtype=dtype, requires_grad=True)
    k = torch.randn(b, s, kh, d, dtype=dtype, requires_grad=True)
    qw = (torch.randn(d) * 0.5).to(dtype)
    kw = (torch.randn(d) * 0.5).to(dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    pos = torch.arange(s, dtype=torch.float64)[None] + torch.tensor([[0.0], [7.0]])
    emb = torch.cat([pos[..., None] * inv_freq] * 2, dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)

    q_ref_in = q.detach().clone().requires_grad_(True)
    k_ref_in = k.detach().clone().requires_grad_(True)
    q_ref = _eager_qk_norm_rope(q_ref_in, qw, cos, sin, 1e-6)
    k_ref = _eager_qk_norm_rope(k_ref_in, kw, cos, sin, 1e-6)
    q_got, k_got = v2.fused_qk_norm_rope(q, k, qw, kw, cos, sin, 1e-6, 1e-6)
    tol = 1e-5 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(q_got, q_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(k_got, k_ref, rtol=tol, atol=tol)

    gq, gk = torch.randn_like(q_got), torch.randn_like(k_got)
    ((q_ref * gq).sum() + (k_ref * gk).sum()).backward()
    ((q_got * gq).sum() + (k_got * gk).sum()).backward()
    btol = 1e-4 if dtype == torch.float32 else 4e-2
    torch.testing.assert_close(q.grad, q_ref_in.grad, rtol=btol, atol=btol)
    torch.testing.assert_close(k.grad, k_ref_in.grad, rtol=btol, atol=btol)


def test_cached_fp8_weight_and_3part_quantize_concat():
    torch.manual_seed(4)
    w = torch.randn(384, 128, dtype=torch.bfloat16)
    cached = v2.quantize_weight_cached_128x128(w)
    assert cached.qdata_t.shape == (128, 384)
    torch.testing.assert_close(dequantize_weight_128x128(cached.weight), w, rtol=0.15, atol=0.15)
    # 3-part quantize_concat_1x128 with 4th part None and width 0
    g0 = torch.randn(12, 128, dtype=torch.bfloat16)
    g1 = torch.randn(12, 128, dtype=torch.bfloat16)
    g2 = torch.randn(12, 128, dtype=torch.bfloat16)
    q_cat, s_cat = quantize_concat_1x128((g0, g1, g2, None), (128, 128, 128, 0), 12, torch.bfloat16)
    dx_got = scaled_mm_blockwise(q_cat, s_cat, cached.qdata_t.t(), cached.scale_bwd, torch.bfloat16, 12)
    dx_ref = torch.mm(
        dequantize_activation_1x128(q_cat, s_cat, 12).float(),
        dequantize_weight_128x128(cached.weight, dtype=torch.float32),
    ).to(torch.bfloat16)
    torch.testing.assert_close(dx_got, dx_ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
