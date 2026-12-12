"""CPU tests for ``HALO_NEMOTRON_TUNABLE_GEMM`` (I-284): default-off identity, Nemotron 3*2^k bucketing,
CPU exact fallbacks for 2D/addmm/QKV/grouped/int32-sort, and zero-copy packed FA3 grad recovery."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import nemotron_tunable_gemm as tg
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_h_moe import compact_adjoint_moe
from halo.models.attention.nemotron_fast_attention import _alloc_fa3_dense_grads
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

_SEED = 284


def test_switch_defaults_off_and_respects_env(monkeypatch):
    monkeypatch.delenv(tg.NEMOTRON_TUNABLE_GEMM_ENV, raising=False)
    assert not tg.nemotron_tunable_gemm_enabled()
    monkeypatch.setenv(tg.NEMOTRON_TUNABLE_GEMM_ENV, "1")
    assert tg.nemotron_tunable_gemm_enabled()
    monkeypatch.setenv(tg.NEMOTRON_TUNABLE_GEMM_ENV, "0")
    assert not tg.nemotron_tunable_gemm_enabled()


def test_nemotron_dynamic_buckets_absorb_routing_skew_across_all_11_points():
    # Nemotron EP8 uniform avg_m = 6 * T / 16 = 0.375 * T across 1024..32768.
    centers = (384, 768, 1536, 3072, 6144, 12288)
    for center in centers:
        b_center = tg.bucket_nemotron_dynamic_dim(center)
        assert tg.bucket_nemotron_dynamic_dim(int(center * 0.72)) == b_center
        assert tg.bucket_nemotron_dynamic_dim(int(center * 1.38)) == b_center
    assert tg.bucket_nemotron_dynamic_dim(100000) == 65536


def test_build_host_offs_from_counts():
    assert tg.build_host_offs_from_counts(None) is None
    assert tg.build_host_offs_from_counts(()) is None
    offs = tg.build_host_offs_from_counts((0, 5, 0, 11, 2))
    assert offs is not None
    assert offs.dtype == torch.int32
    assert offs.tolist() == [0, 5, 5, 16, 18]


def test_tuned_linear_and_residual_cpu_parity():
    torch.manual_seed(_SEED)
    x = torch.randn(2, 16, 32, requires_grad=True)
    w = torch.randn(48, 32, requires_grad=True)
    res = torch.randn(2, 16, 48, requires_grad=True)
    grad = torch.randn(2, 16, 48)

    ref_lin = F.linear(x, w)
    ref_gx, ref_gw = torch.autograd.grad(ref_lin, (x, w), grad)
    got_lin = tg.tuned_linear_2d(x, w)
    got_gx, got_gw = torch.autograd.grad(got_lin, (x, w), grad)
    torch.testing.assert_close(got_lin, ref_lin, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_gx, ref_gx, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_gw, ref_gw, rtol=1e-5, atol=1e-5)

    ref_res = res + F.linear(x, w)
    ref_rx, ref_rw, ref_rr = torch.autograd.grad(ref_res, (x, w, res), grad)
    got_res = tg.tuned_linear_add_residual(x, w, res)
    got_rx, got_rw, got_rr = torch.autograd.grad(got_res, (x, w, res), grad)
    torch.testing.assert_close(got_res, ref_res, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_rx, ref_rx, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_rw, ref_rw, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_rr, ref_rr, rtol=1e-5, atol=1e-5)


def test_fused_qkv_linear_cpu_parity_and_zero_copy_packed_grad_recovery():
    torch.manual_seed(_SEED)
    bs, slen, hidden = 2, 12, 32
    nh, nkv, hd = 4, 2, 8
    x = torch.randn(bs, slen, hidden, requires_grad=True)
    wq = torch.randn(nh * hd, hidden, requires_grad=True)
    wk = torch.randn(nkv * hd, hidden, requires_grad=True)
    wv = torch.randn(nkv * hd, hidden, requires_grad=True)
    gq = torch.randn(bs, slen, nh, hd)
    gk = torch.randn(bs, slen, nkv, hd)
    gv = torch.randn(bs, slen, nkv, hd)

    q_ref = F.linear(x, wq).view(bs, slen, nh, hd)
    k_ref = F.linear(x, wk).view(bs, slen, nkv, hd)
    v_ref = F.linear(x, wv).view(bs, slen, nkv, hd)
    refs = torch.autograd.grad((q_ref * gq).sum() + (k_ref * gk).sum() + (v_ref * gv).sum(), (x, wq, wk, wv))

    q_got, k_got, v_got = tg.fused_qkv_linear(x, wq, wk, wv, num_heads=nh, num_kv_heads=nkv, head_dim=hd)
    torch.testing.assert_close(q_got, q_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_got, k_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_got, v_ref, rtol=1e-5, atol=1e-5)

    # Verify packed FA3 grad allocator returns views of one contiguous dqkv buffer recovered with zero copy.
    dq_p, dk_p, dv_p = _alloc_fa3_dense_grads(q_got, k_got, v_got)
    dq_p.copy_(gq)
    dk_p.copy_(gk)
    dv_p.copy_(gv)
    recovered = tg._try_recover_packed_dqkv(dq_p, dk_p, dv_p, bs * slen, nh * hd, nkv * hd, nkv * hd)
    assert recovered is not None
    assert recovered.data_ptr() == dq_p.data_ptr()

    gots = torch.autograd.grad(
        (q_got, k_got, v_got),
        (x, wq, wk, wv),
        grad_outputs=(dq_p, dk_p, dv_p),
    )
    for got, ref in zip(gots, refs, strict=True):
        assert got.is_contiguous()
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("with_nonlocal", [False, True])
def test_nemotron_sort_routing_i32_cpu_matches_reference(with_nonlocal):
    torch.manual_seed(_SEED)
    n_rows, top_k, n_local = 17, 6, 8
    experts = torch.randint(0, n_local, (n_rows, top_k), dtype=torch.long)
    if with_nonlocal:
        # Leave expert 3 empty and mark several slots non-local (-1).
        experts[experts == 3] = -1
        experts[0, :] = -1
        counts = tuple(int((experts == e).sum().item()) for e in range(n_local))
    else:
        counts = None
    w_ref = torch.rand(n_rows, top_k, dtype=torch.float32, requires_grad=True)
    w_got = w_ref.detach().clone().requires_grad_(True)

    s_tok_r, s_w_r, _, offs_r, inv_r = sort_routing_by_expert(experts, w_ref, n_local, counts)
    s_tok_g, s_w_g, offs_g, inv_g = tg.nemotron_sort_routing_i32(experts, w_got, n_local, counts)

    assert s_tok_g.dtype == torch.int32
    assert inv_g.dtype == torch.int32
    assert torch.equal(s_tok_g.long(), s_tok_r)
    assert torch.equal(offs_g, offs_r)
    assert torch.equal(inv_g.long(), inv_r)
    torch.testing.assert_close(s_w_g, s_w_r, rtol=0.0, atol=0.0)

    grad_s = torch.randn_like(s_w_r)
    s_w_r.backward(grad_s)
    s_w_g.backward(grad_s)
    torch.testing.assert_close(w_got.grad, w_ref.grad, rtol=0.0, atol=0.0)


def test_compact_adjoint_moe_with_tunable_gemm_cpu_parity(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(_SEED)
    recv_x = torch.randn(8, 16)
    weights = torch.rand(16)
    up_proj = torch.randn(4, 16, 24) * 0.2
    down_proj = torch.randn(4, 24, 16) * 0.2
    experts = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [0, 3], [1, 2], [0, 1], [2, 3]], dtype=torch.long)
    s_tok_r, s_w_r, _, offs_r, inv_r = sort_routing_by_expert(experts, weights.view(8, 2), 4, None)
    s_tok_g, s_w_g, offs_g, inv_g = tg.nemotron_sort_routing_i32(experts, weights.view(8, 2), 4, None)
    grad_out = torch.randn(8, 16)

    inp_a = [
        recv_x.clone().requires_grad_(True),
        s_w_r.clone().requires_grad_(True),
        up_proj.clone().requires_grad_(True),
        down_proj.clone().requires_grad_(True),
    ]
    out_a = compact_adjoint_moe(*inp_a, s_tok_r, inv_r, offs_r, readonly_h=True, use_tunable_gemm=False)
    out_a.backward(grad_out)

    inp_b = [
        recv_x.clone().requires_grad_(True),
        s_w_g.clone().requires_grad_(True),
        up_proj.clone().requires_grad_(True),
        down_proj.clone().requires_grad_(True),
    ]
    out_b = compact_adjoint_moe(*inp_b, s_tok_g, inv_g, offs_g, readonly_h=True, use_tunable_gemm=True)
    out_b.backward(grad_out)

    torch.testing.assert_close(out_b, out_a, rtol=1e-6, atol=1e-6)
    for a, b in zip(inp_a, inp_b, strict=True):
        torch.testing.assert_close(b.grad, a.grad, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
