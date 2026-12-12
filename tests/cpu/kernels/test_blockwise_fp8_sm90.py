"""CPU unit tests for the shared SM90 1x128/128x128 blockwise FP8 GEMM module."""

from __future__ import annotations

import logging

import pytest
import torch
import torch.nn.functional as F

import halo.kernels.blockwise_fp8_sm90 as fp8_mod
from halo.kernels.blockwise_fp8_sm90 import (
    dequantize_1x128_eager,
    dequantize_128x128_eager,
    fp8_fused_linear_cross_entropy,
    fp8_grouped_mm,
    fp8_linear,
    parse_blockwise_fp8_mode,
    quantize_1x128_eager,
    quantize_1x128_t_eager,
    quantize_128x128_eager,
    resolve_effective_fp8_mode,
    sm90_blockwise_fp8_refusal,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def test_parse_blockwise_fp8_mode_and_warn_once(monkeypatch, caplog):
    env_name = "HALO_TEST_FP8_MODE"
    monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setattr(fp8_mod, "_warned_invalid_envs", set())
    assert parse_blockwise_fp8_mode(env_name) == "off"

    for raw, expected in (
        ("0", "off"),
        ("false", "off"),
        ("off", "off"),
        ("1", "native"),
        ("true", "native"),
        ("NATIVE", "native"),
        ("emulate", "emulate"),
        (" EMULATE ", "emulate"),
    ):
        monkeypatch.setenv(env_name, raw)
        assert parse_blockwise_fp8_mode(env_name) == expected

    monkeypatch.setenv(env_name, "bogus")
    with caplog.at_level(logging.WARNING, logger=fp8_mod.__name__):
        assert parse_blockwise_fp8_mode(env_name) == "off"
        assert parse_blockwise_fp8_mode(env_name) == "off"
    assert len(caplog.records) == 1
    assert "HALO_TEST_FP8_MODE" in caplog.records[0].getMessage()


def test_cpu_capability_refusal_and_effective_mode(monkeypatch):
    monkeypatch.setattr(fp8_mod, "_warned_refusals", set())
    cpu = torch.device("cpu")
    assert sm90_blockwise_fp8_refusal(cpu, mode="off") is not None
    assert sm90_blockwise_fp8_refusal(cpu, mode="emulate") is None
    native_refusal = sm90_blockwise_fp8_refusal(cpu, mode="native")
    assert native_refusal is not None and "SM90" in native_refusal

    assert resolve_effective_fp8_mode(cpu, "off") == 0
    assert resolve_effective_fp8_mode(cpu, "native") == 0
    assert resolve_effective_fp8_mode(cpu, "emulate") == 2


@pytest.mark.parametrize(("m", "k"), [(67, 192), (128, 704), (17, 2112)])
def test_quantize_1x128_and_transposed_layouts_and_roundtrip(m: int, k: int):
    torch.manual_seed(0)
    x = torch.randn(m, k, dtype=torch.bfloat16)
    x[0, :128] = 0.0
    x[1, :128] = 1e-25

    q, s = quantize_1x128_eager(x)
    m_pad = ((m + 3) // 4) * 4
    kb = (k + 127) // 128
    assert q.shape == (m_pad, k)
    assert q.dtype == torch.float8_e4m3fn
    assert s.shape == (m_pad, kb)
    assert s.dtype == torch.float32
    assert s.stride() == (1, m_pad)
    assert torch.isfinite(s).all()

    rec = dequantize_1x128_eager(q, s, m)
    assert torch.isfinite(rec).all()
    assert (rec[0, :128] == 0.0).all()
    assert _cos_sim(rec, x) > 0.998

    qt, st = quantize_1x128_t_eager(x)
    t_pad = ((m + 15) // 16) * 16
    tb = (t_pad + 127) // 128
    assert qt.shape == (k, t_pad)
    assert st.shape == (k, tb)
    assert st.stride() == (1, k)
    if t_pad > m:
        assert (qt[:, m:].float() == 0.0).all()
    rec_t = dequantize_1x128_eager(qt, st, k)[:, :m]
    assert _cos_sim(rec_t, x.t()) > 0.998


@pytest.mark.parametrize(("n", "k"), [(256, 704), (704, 2816), (2112, 2816)])
def test_quantize_128x128_layouts_and_roundtrip(n: int, k: int):
    torch.manual_seed(1)
    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.05
    nb, kb = (n + 127) // 128, (k + 127) // 128
    nb4, kb4 = ((nb + 3) // 4) * 4, ((kb + 3) // 4) * 4

    q_fwd, s_fwd = quantize_128x128_eager(w, transpose_out=False)
    assert q_fwd.shape == (n, k)
    assert s_fwd.shape == (kb4, nb)
    assert s_fwd.stride() == (1, kb4)
    assert _cos_sim(dequantize_128x128_eager(q_fwd, s_fwd), w) > 0.997

    q_bwd, s_bwd = quantize_128x128_eager(w, transpose_out=True)
    assert q_bwd.shape == (k, n)
    assert s_bwd.shape == (nb4, kb)
    assert s_bwd.stride() == (1, nb4)
    assert _cos_sim(dequantize_128x128_eager(q_bwd, s_bwd), w.t()) > 0.997


def test_fp8_linear_exact_fallback_and_emulate_gradients():
    torch.manual_seed(2)
    x_ref = torch.randn(67, 704, dtype=torch.bfloat16, requires_grad=True)
    w_ref = (torch.randn(256, 704, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    b_ref = (torch.randn(256, dtype=torch.bfloat16) * 0.01).requires_grad_(True)
    dy = torch.randn(67, 256, dtype=torch.bfloat16)

    y_ref = F.linear(x_ref, w_ref, b_ref)
    y_ref.backward(dy)

    # Both mode="off" and mode="native" on CPU must be bit-identical to BF16 F.linear.
    for mode in ("off", "native"):
        x = x_ref.detach().clone().requires_grad_(True)
        w = w_ref.detach().clone().requires_grad_(True)
        b = b_ref.detach().clone().requires_grad_(True)
        y = fp8_linear(x, w, b, mode=mode)
        y.backward(dy)
        assert torch.equal(y, y_ref)
        assert torch.equal(x.grad, x_ref.grad)
        assert torch.equal(w.grad, w_ref.grad)
        assert torch.equal(b.grad, b_ref.grad)

    # mode="emulate" quantizes 1x128/128x128 in fwd, dgrad, wgrad with high fidelity.
    x_em = x_ref.detach().clone().requires_grad_(True)
    w_em = w_ref.detach().clone().requires_grad_(True)
    b_em = b_ref.detach().clone().requires_grad_(True)
    y_em = fp8_linear(x_em, w_em, b_em, mode="emulate")
    y_em.backward(dy)
    assert _cos_sim(y_em, y_ref) > 0.998
    assert _cos_sim(x_em.grad, x_ref.grad) > 0.998
    assert _cos_sim(w_em.grad, w_ref.grad) > 0.998
    assert torch.equal(b_em.grad, b_ref.grad)


def test_fp8_grouped_mm_ragged_empty_expert_fallback_and_emulate():
    torch.manual_seed(3)
    e_cnt, k_dim, n_dim = 4, 704, 256
    offs = torch.tensor([67, 67, 195, 256], dtype=torch.int32)
    a_ref = torch.randn(256, k_dim, dtype=torch.bfloat16, requires_grad=True)
    w_ref = (torch.randn(e_cnt, k_dim, n_dim, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    dy = torch.randn(256, n_dim, dtype=torch.bfloat16)

    y_ref = fp8_grouped_mm(a_ref, w_ref, offs, offs_cpu=offs, mode="off")
    y_ref.backward(dy)
    assert (w_ref.grad[1] == 0.0).all()

    a_nat = a_ref.detach().clone().requires_grad_(True)
    w_nat = w_ref.detach().clone().requires_grad_(True)
    y_nat = fp8_grouped_mm(a_nat, w_nat, offs, offs_cpu=offs, mode="native")
    y_nat.backward(dy)
    assert torch.equal(y_nat, y_ref)
    assert torch.equal(a_nat.grad, a_ref.grad)
    assert torch.equal(w_nat.grad, w_ref.grad)

    a_em = a_ref.detach().clone().requires_grad_(True)
    w_em = w_ref.detach().clone().requires_grad_(True)
    y_em = fp8_grouped_mm(a_em, w_em, offs, offs_cpu=offs, mode="emulate")
    y_em.backward(dy)
    assert _cos_sim(y_em, y_ref) > 0.998
    assert _cos_sim(a_em.grad, a_ref.grad) > 0.998
    assert _cos_sim(w_em.grad, w_ref.grad) > 0.998
    assert (w_em.grad[1] == 0.0).all()


def test_fp8_fused_linear_ce_returns_none_on_cpu_or_off():
    hidden = torch.randn(8, 32, dtype=torch.bfloat16)
    weight = torch.randn(64, 32, dtype=torch.bfloat16)
    target = torch.zeros(8, dtype=torch.long)
    assert fp8_fused_linear_cross_entropy(hidden, weight, target, mode="off") is None
    assert fp8_fused_linear_cross_entropy(hidden, weight, target, mode="native") is None
    assert fp8_fused_linear_cross_entropy(hidden, weight, target, mode="emulate") is None


def test_cuda_source_uses_scaled_mm_v2_and_transposed_wgrad_scale():
    src = fp8_mod.SM90_BLOCKWISE_FP8_CUDA_SRC
    assert "#include <ATen/ops/_scaled_mm_v2.h>" in src
    assert "#include <ATen/ops/_scaled_mm.h>" not in src
    assert "at::_scaled_mm_v2(" in src
    assert "at::_scaled_mm_v2_out(" in src
    assert "at::_scaled_mm(" not in src
    assert "at::_scaled_mm_out(" not in src
    assert "kScalingBlockWise1x128 = 4" in src
    assert "kScalingBlockWise128x128 = 5" in src
    assert "b_s.t()" in src
    assert "record_stream(" in src
    assert fp8_mod.get_sm90_runtime_caps(torch.device("cpu")) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
