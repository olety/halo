#!/usr/bin/env python
"""CPU unit tests for ``HALO_TUNABLE_GEMM`` (2D cuBLASLt, strided/alpha/beta helpers, and Qwen3 full-SFT co-install)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import TUNABLE_GEMM_FIXED_SHAPES_ONLY_ENV, tunable_gemm_fixed_shapes_only_enabled
from halo.kernels import exact_chunked_ce as ec
from halo.kernels import tunable_gemm as tg
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.tunable_gemm import (
    MIN_TUNABLE_LINEAR_DIM,
    bucket_coarse_dim,
    bucket_dynamic_dim,
    reset_tunable_gemm_caches,
    tunable_addmm_,
    tunable_addmm_raw,
    tunable_gemm_enabled,
    tunable_gemm_entries_2d,
    tunable_gemm_fixed_shapes_only,
    tunable_gemm_stats,
    tunable_linear,
    tunable_mm,
    tunable_mm_out,
    tunable_mm_raw,
    tunable_split_mm,
)
from halo.models import exact_chunked_head_loss as echl
from halo.models.families import qwen3 as q3
from halo.models.tunable_gemm import install_tunable_gemm, is_tunable_gemm_forward


def test_switch_defaults_off():
    assert not tunable_gemm_enabled()
    assert not tunable_gemm_fixed_shapes_only()
    assert not tunable_gemm_fixed_shapes_only_enabled()
    assert tunable_gemm_entries_2d() == []


def test_bucket_dims_monotonic():
    prev = 0
    for n in (1, 17, 32, 33, 64, 129, 512, 1025, 4096, 16384, 50000):
        b = bucket_dynamic_dim(n)
        assert b >= prev
        if n <= 32768:
            assert b >= n
        else:
            assert b == 32768
        prev = b
    assert bucket_coarse_dim(1) == 1024
    assert bucket_coarse_dim(650) == 1024
    assert bucket_coarse_dim(1024) == 1024
    assert bucket_coarse_dim(1500) == 2048
    assert bucket_coarse_dim(2048) == 2048
    assert bucket_coarse_dim(3000) == 4096


def test_unwrap_2d_operand_handles_contiguous_transposed_and_column_slices():
    base = torch.randn(32, 128, dtype=torch.bfloat16)
    u0 = tg._unwrap_2d_operand(base)
    assert u0 is not None and u0[1] == 0 and u0[2] == 128
    u1 = tg._unwrap_2d_operand(base.t())
    assert u1 is not None and u1[1] == 1 and u1[2] == 128
    # Column-sliced 2D view (e.g. gate half of packed [M, 2*I]) and its transpose.
    col_slice = base[:, :64]
    u2 = tg._unwrap_2d_operand(col_slice)
    assert u2 is not None and u2[0].data_ptr() == col_slice.data_ptr() and u2[1] == 0 and u2[2] == 128
    u3 = tg._unwrap_2d_operand(col_slice.t())
    assert u3 is not None and u3[0].data_ptr() == col_slice.data_ptr() and u3[1] == 1 and u3[2] == 128
    # Non-unit-strided on both axes must be rejected cleanly.
    assert tg._unwrap_2d_operand(base[::2, ::2]) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_tunable_linear_and_mm_cpu_parity(monkeypatch, dtype, with_bias):
    monkeypatch.setattr(tg, "_tunable_gemm_enabled", True)
    torch.manual_seed(7)
    x = torch.randn(4, 5, 32, dtype=dtype, requires_grad=True)
    w = torch.randn(48, 32, dtype=dtype, requires_grad=True)
    b = torch.randn(48, dtype=dtype, requires_grad=True) if with_bias else None

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True) if b is not None else None

    out = tunable_linear(x, w, b)
    out_ref = nn.functional.linear(x_ref, w_ref, b_ref)
    torch.testing.assert_close(out, out_ref)

    go = torch.randn_like(out)
    out.backward(go)
    out_ref.backward(go)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)
    if with_bias:
        torch.testing.assert_close(b.grad, b_ref.grad)

    # Raw, strided-out, alpha-scaled, and in-place beta=1 accumulation parity.
    a_full = torch.randn(16, 64, dtype=dtype)
    a = a_full[:, :32]
    mat_b = torch.randn(48, 32, dtype=dtype)
    torch.testing.assert_close(tunable_mm_raw(a, mat_b.t()), torch.mm(a, mat_b.t()))
    torch.testing.assert_close(tunable_addmm_raw(a, mat_b.t(), alpha=2.0), torch.mm(a, mat_b.t()) * 2.0)
    torch.testing.assert_close(
        tunable_addmm_raw(a.t(), a_full[:, 32:], alpha=2.0), torch.mm(a.t(), a_full[:, 32:]) * 2.0
    )

    buf = torch.zeros(16, 64, dtype=dtype)
    buf_ref = torch.zeros(16, 64, dtype=dtype)
    tunable_mm_out(a, mat_b.t(), buf[:, :48], coarse_m=True)
    torch.mm(a, mat_b.t(), out=buf_ref[:, :48])
    torch.testing.assert_close(buf, buf_ref)

    acc = torch.randn(16, 48, dtype=dtype)
    acc_ref = acc.clone()
    tunable_addmm_(acc, a, mat_b.t(), alpha=1.5, beta=1.0)
    acc_ref.addmm_(a, mat_b.t(), alpha=1.5, beta=1.0)
    torch.testing.assert_close(acc, acc_ref)

    # Autograd tunable_mm parity.
    a_g = a.contiguous().detach().clone().requires_grad_(True)
    b_g = mat_b.t().contiguous().detach().clone().requires_grad_(True)
    a_r = a_g.detach().clone().requires_grad_(True)
    b_r = b_g.detach().clone().requires_grad_(True)
    y = tunable_mm(a_g, b_g)
    y_r = torch.mm(a_r, b_r)
    torch.testing.assert_close(y, y_r)
    gy = torch.randn_like(y)
    y.backward(gy)
    y_r.backward(gy)
    torch.testing.assert_close(a_g.grad, a_r.grad)
    torch.testing.assert_close(b_g.grad, b_r.grad)


def test_tunable_split_mm_cpu_parity_with_empty_experts(monkeypatch):
    monkeypatch.setattr(tg, "_tunable_gemm_enabled", True)
    torch.manual_seed(13)
    counts = (0, 5, 0, 7)
    x = torch.randn(sum(counts), 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 32, 48, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(4, 48, dtype=torch.bfloat16, requires_grad=True)

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)

    out = tunable_split_mm(x, w, b, counts)
    parts = []
    pos = 0
    for e, c in enumerate(counts):
        if c > 0:
            parts.append(torch.addmm(b_ref[e], x_ref[pos : pos + c], w_ref[e]))
            pos += c
    out_ref = torch.cat(parts, dim=0)
    torch.testing.assert_close(out, out_ref)

    go = torch.randn_like(out)
    out.backward(go)
    out_ref.backward(go)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)
    torch.testing.assert_close(b.grad, b_ref.grad)


def test_install_tunable_gemm_switch_and_idempotency(monkeypatch):
    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(MIN_TUNABLE_LINEAR_DIM, 32, bias=False)
            self.proj = nn.Linear(MIN_TUNABLE_LINEAR_DIM, MIN_TUNABLE_LINEAR_DIM, bias=True)

    m = _Toy()
    monkeypatch.setattr(tg, "_tunable_gemm_enabled", False)
    assert install_tunable_gemm(m) == 0
    assert not is_tunable_gemm_forward(m.proj.forward)

    monkeypatch.setattr(tg, "_tunable_gemm_enabled", True)
    assert install_tunable_gemm(m) == 1
    assert is_tunable_gemm_forward(m.proj.forward)
    assert install_tunable_gemm(m) == 0
    assert type(m.proj) is nn.Linear
    assert set(m.state_dict()) == {"router.weight", "proj.weight", "proj.bias"}

    reset_tunable_gemm_caches()
    assert tunable_gemm_stats()["total_2d"] == 0


def _cpu_ce_inplace(logits: torch.Tensor, targets: torch.Tensor, denom: torch.Tensor):
    logits_f = logits.float()
    loss_1d = torch.nn.functional.cross_entropy(logits_f, targets, reduction="none")
    probs = torch.softmax(logits_f, dim=-1)
    probs[torch.arange(targets.numel()), targets] -= 1.0
    logits.copy_((probs / denom.float()).to(logits.dtype))
    return loss_1d, None


def test_install_tunable_gemm_coinstalls_with_qwen3_full_sft_stack(monkeypatch):
    """Installing ``install_tunable_gemm`` at load co-installs cleanly with Qwen3 full-SFT fast path and exact chunked
    head loss, and routes chunked CE GEMMs through ``tunable_mm_out`` only when enabled."""
    monkeypatch.setenv(q3.QWEN3_FAST_PATH_ENV, "1")
    monkeypatch.setenv(echl.EXACT_CHUNKED_HEAD_LOSS_ENV, "1")

    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_cache=False,
        attn_implementation="eager",
    )

    torch.manual_seed(0)
    ref_model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).train()
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).train()

    monkeypatch.setattr(tg, "_tunable_gemm_enabled", True)
    assert q3.apply_qwen3_fast_path(model, cfg, "eager")
    assert echl.install_exact_chunked_head_loss(model)
    assert install_tunable_gemm(model) > 0
    assert echl._is_plain_linear_head(model.lm_head)

    ids = torch.randint(1, 256, (2, 8), generator=torch.Generator().manual_seed(9))
    labels = ids.clone()
    labels[:, :2] = LABEL_IGNORE_INDEX

    ref_out = ref_model(input_ids=ids, labels=labels, use_cache=False)
    ref_out.loss.backward()

    out = model(input_ids=ids, labels=labels, use_cache=False)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    torch.testing.assert_close(out.loss, ref_out.loss, atol=2e-2, rtol=2e-2)
    for (name, p_ref), (_, p_got) in zip(ref_model.named_parameters(), model.named_parameters(), strict=True):
        assert p_got.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p_got.grad).all(), f"non-finite grad for {name}"
        torch.testing.assert_close(p_got.grad, p_ref.grad, atol=5e-2, rtol=5e-2)

    # Verify exact_chunked_ce routes through tunable_mm_out when enabled and bypasses it when disabled.
    calls: list[bool] = []
    orig_mm_out = ec.tunable_mm_out

    def spy_mm_out(a, b, out_t, *, dynamic_m: bool = False, coarse_m: bool = False):
        calls.append(coarse_m)
        return orig_mm_out(a, b, out_t, dynamic_m=dynamic_m, coarse_m=coarse_m)

    monkeypatch.setattr(ec, "tunable_mm_out", spy_mm_out)
    monkeypatch.setattr(
        ec, "exact_chunked_ce_inplace", lambda logits, targets, denom, **kw: _cpu_ce_inplace(logits, targets, denom)
    )

    h = torch.randn(1, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 128, dtype=torch.bfloat16, requires_grad=True)
    lbl = torch.tensor([[LABEL_IGNORE_INDEX, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    h_shift = h[:, :-1].reshape(-1, 128)
    t_shift = lbl[:, 1:].reshape(-1)

    ce_args = (
        h_shift,
        w,
        None,
        t_shift,
        None,
        7,
        7,
        LABEL_IGNORE_INDEX,
        None,
        None,
        None,
        None,
        False,
        ec.MAX_LOGIT_CHUNK_BYTES,
        None,
        None,
        True,
        True,
        None,
    )
    monkeypatch.setattr(tg, "_tunable_gemm_enabled", False)
    loss_off, _ = ec._ExactChunkedLinearCEFunction.apply(*ce_args)
    assert torch.isfinite(loss_off)
    assert calls == []

    monkeypatch.setattr(tg, "_tunable_gemm_enabled", True)
    loss_on, _ = ec._ExactChunkedLinearCEFunction.apply(*ce_args)
    assert torch.isfinite(loss_on)
    # Single-chunk bf16 calls tunable_mm_out 3 times: logits fwd, dgrad, wgrad (all with coarse_m=True).
    assert calls == [True, True, True]

    # With HALO_TUNABLE_GEMM_FIXED_SHAPES_ONLY=1, exact_chunked_ce bypasses tunable_mm_out while matching loss.
    calls.clear()
    monkeypatch.setattr(tg, "_tunable_gemm_fixed_shapes_only", True)
    loss_fixed_only, _ = ec._ExactChunkedLinearCEFunction.apply(*ce_args)
    assert torch.isfinite(loss_fixed_only)
    assert calls == []
    torch.testing.assert_close(loss_fixed_only, loss_off)


def test_fixed_shapes_only_env_and_variable_gemm_bypass(monkeypatch):
    """``HALO_TUNABLE_GEMM_FIXED_SHAPES_ONLY`` routes coarse/dynamic-M GEMMs to native torch while keeping fixed-shape
    GEMMs on the tunable extension path."""
    monkeypatch.delenv(TUNABLE_GEMM_FIXED_SHAPES_ONLY_ENV, raising=False)
    assert not tunable_gemm_fixed_shapes_only_enabled()
    monkeypatch.setenv(TUNABLE_GEMM_FIXED_SHAPES_ONLY_ENV, "1")
    assert tunable_gemm_fixed_shapes_only_enabled()

    ext_calls = 0

    def spy_load_ext():
        nonlocal ext_calls
        ext_calls += 1
        return None

    monkeypatch.setattr(tg, "_tunable_gemm_enabled", True)
    monkeypatch.setattr(tg, "_tunable_gemm_fixed_shapes_only", True)
    monkeypatch.setattr(tg, "_is_plain_tunable_2d_cuda", lambda _t: True)
    monkeypatch.setattr(tg, "_load_extension", spy_load_ext)

    torch.manual_seed(5)
    a = torch.randn(256, 256, dtype=torch.bfloat16)
    b = torch.randn(256, 256, dtype=torch.bfloat16)
    out = torch.empty(256, 256, dtype=torch.bfloat16)
    acc = torch.randn(256, 256, dtype=torch.bfloat16)
    acc_ref = acc.clone()

    # Coarse/dynamic shapes must short-circuit before touching the extension.
    torch.testing.assert_close(tunable_mm_raw(a, b, coarse_m=True), torch.mm(a, b))
    torch.testing.assert_close(tunable_mm_raw(a, b, dynamic_m=True), torch.mm(a, b))
    torch.testing.assert_close(tunable_addmm_raw(a, b, alpha=2.0, coarse_m=True), torch.mm(a, b) * 2.0)
    torch.testing.assert_close(tunable_mm_out(a, b, out, coarse_m=True), torch.mm(a, b))
    torch.testing.assert_close(tunable_mm_out(a, b, out, dynamic_m=True), torch.mm(a, b))
    torch.testing.assert_close(
        tunable_addmm_(acc, a, b, alpha=1.5, beta=1.0, dynamic_m=True),
        acc_ref.addmm_(a, b, alpha=1.5, beta=1.0),
    )
    assert ext_calls == 0

    # Fixed shapes must still reach the extension loader.
    tunable_mm_out(a, b, out, coarse_m=False, dynamic_m=False)
    tunable_mm_raw(a, b, coarse_m=False, dynamic_m=False)
    assert ext_calls == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
