"""CPU tests for opt-in Nemotron-H async DeepEP + shared-expert overlap (``HALO_NEMOTRON_EP_OVERLAP``)."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.kernels.moe_permute import padded_gather_reduce
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_ep_wire import (
    chunk_epilogue_add,
    gather_reduce_rows_padded,
    pad_wire_bf16,
    unsort_weight_grad,
)
from halo.models.families import nemotron_fast
from halo.models.nemotron_ep_overlap import (
    _buffer_supports_async_overlap,
    _is_async_elastic_backend,
    get_nemotron_ep_overlap_stats,
    nemotron_ep_overlap_enabled,
    reset_nemotron_ep_overlap_stats,
    supports_nemotron_ep_overlap,
)
from tests.cpu.models.test_nemotron_exact_ep_plan import _MockLightning52LBackbone


def _probe_init_connections(overlap: str | None, initial_conn: str | None) -> str | None:
    env = os.environ.copy()
    if overlap is None:
        env.pop("HALO_NEMOTRON_EP_OVERLAP", None)
    else:
        env["HALO_NEMOTRON_EP_OVERLAP"] = overlap
    if initial_conn is None:
        env.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)
    else:
        env["CUDA_DEVICE_MAX_CONNECTIONS"] = initial_conn
    code = "import os, halo; print(os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS', '<UNSET>'))"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    line = proc.stdout.strip().splitlines()[-1]
    return None if line == "<UNSET>" else line


def test_overlap_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_EP_OVERLAP", raising=False)
    assert nemotron_ep_overlap_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_EP_OVERLAP", "0")
    assert nemotron_ep_overlap_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_EP_OVERLAP", "1")
    assert nemotron_ep_overlap_enabled() is True


def test_init_unlocks_max_connections_only_when_opt_in_and_image_default():
    assert _probe_init_connections(None, "1") == "1"
    assert _probe_init_connections("0", "1") == "1"
    assert _probe_init_connections("1", "1") == "8"
    assert _probe_init_connections("1", "4") == "4"
    assert _probe_init_connections("1", None) is None


def test_wire_pad_cpu_fallback_parity():
    x = torch.randn(17, 2688, dtype=torch.bfloat16)
    padded = pad_wire_bf16(x, 2816)
    assert padded.shape == (17, 2816)
    assert torch.equal(padded[:, :2688], x)
    assert torch.equal(padded[:, 2688:], torch.zeros(17, 128, dtype=torch.bfloat16))
    # No-op when already aligned.
    same = pad_wire_bf16(x, 2688)
    assert torch.equal(same, x)
    # Empty input.
    empty = pad_wire_bf16(torch.empty(0, 2688, dtype=torch.bfloat16), 2816)
    assert empty.shape == (0, 2816)


def test_gather_reduce_rows_padded_cpu_fallback_weighted_and_unweighted():
    torch.manual_seed(0)
    n_rows, top_k, hidden, padded_hidden = 11, 6, 48, 64
    n_valid = 37
    src = torch.randn(n_valid, hidden, dtype=torch.bfloat16)
    weights = torch.rand(n_valid, dtype=torch.float32)
    inv_map = torch.full((n_rows, top_k), n_valid, dtype=torch.long)
    cursor = 0
    for r in range(n_rows):
        for k in range(top_k):
            if (r + k) % 2 == 0 and cursor < n_valid:
                inv_map[r, k] = cursor
                cursor += 1
    inv_map[0, :] = n_valid  # Row with zero local hits.

    got_w = gather_reduce_rows_padded(src, inv_map, weights.to(torch.bfloat16), padded_hidden)
    got_u = gather_reduce_rows_padded(src, inv_map, None, padded_hidden)
    assert got_w.shape == (n_rows, padded_hidden)
    assert got_u.shape == (n_rows, padded_hidden)
    assert torch.equal(got_w[:, hidden:], torch.zeros(n_rows, padded_hidden - hidden, dtype=torch.bfloat16))
    assert torch.equal(got_u[:, hidden:], torch.zeros(n_rows, padded_hidden - hidden, dtype=torch.bfloat16))

    ref_w = torch.zeros(n_rows, hidden, dtype=torch.float32)
    ref_u = torch.zeros(n_rows, hidden, dtype=torch.float32)
    for r in range(n_rows):
        for k in range(top_k):
            slot = int(inv_map[r, k].item())
            if 0 <= slot < n_valid:
                ref_w[r] += src[slot].float() * weights[slot].to(torch.bfloat16).float()
                ref_u[r] += src[slot].float()
    ref_w_bf16 = padded_gather_reduce(src, inv_map, weights.to(torch.bfloat16))
    ref_u_bf16 = padded_gather_reduce(src, inv_map, None)
    torch.testing.assert_close(got_w[:, :hidden], ref_w_bf16, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got_u[:, :hidden], ref_u_bf16, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got_w[:, :hidden], ref_w.to(torch.bfloat16), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(got_u[:, :hidden], ref_u.to(torch.bfloat16), rtol=2e-2, atol=2e-2)


def test_chunk_epilogue_add_cpu_fallback():
    torch.manual_seed(1)
    hidden, pad = 40, 64
    a = torch.randn(7, pad, dtype=torch.bfloat16)
    b = torch.randn(9, pad, dtype=torch.bfloat16)
    sh = torch.randn(16, hidden, dtype=torch.bfloat16)
    res = torch.randn(16, hidden, dtype=torch.bfloat16)

    out2 = chunk_epilogue_add(a, b, sh, res, hidden)
    ref2 = (torch.cat([a[:, :hidden], b[:, :hidden]], dim=0).float() + sh.float() + res.float()).to(torch.bfloat16)
    torch.testing.assert_close(out2, ref2, rtol=0.0, atol=0.0)

    out1 = chunk_epilogue_add(a, None, sh[:7], None, hidden)
    ref1 = (a[:, :hidden].float() + sh[:7].float()).to(torch.bfloat16)
    torch.testing.assert_close(out1, ref1, rtol=0.0, atol=0.0)

    out_only = chunk_epilogue_add(a, b, None, None, hidden)
    torch.testing.assert_close(out_only, torch.cat([a[:, :hidden], b[:, :hidden]], dim=0), rtol=0.0, atol=0.0)


def test_unsort_weight_grad_cpu_matches_counting_sort_backward():
    torch.manual_seed(2)
    n_rows, top_k, n_local = 13, 6, 8
    idx = torch.randint(-1, n_local, (n_rows, top_k), dtype=torch.long)
    idx[0, :] = -1  # empty row
    idx[1, :3] = 2  # duplicate local expert IDs on one row
    w = torch.rand((n_rows, top_k), dtype=torch.float32, requires_grad=True)
    valid_ids = idx[(idx >= 0) & (idx < n_local)]
    counts = tuple(int(c) for c in torch.bincount(valid_ids, minlength=n_local).tolist())
    _, s_w, s_exp, _, inv_map = sort_routing_by_expert(idx, w, n_local, counts)
    dw = torch.randn_like(s_w)
    (ref_gw,) = torch.autograd.grad(s_w, w, dw)
    got_gw = unsort_weight_grad(dw, s_exp, inv_map, idx, n_local)
    torch.testing.assert_close(got_gw, ref_gw, rtol=0.0, atol=0.0)


def test_supports_nemotron_ep_overlap_gates(monkeypatch):
    class _FakeShared(nn.Module):
        def __init__(self, dtype=torch.bfloat16):
            super().__init__()
            self.up_proj = nn.Linear(16, 32, bias=False, dtype=dtype)
            self.down_proj = nn.Linear(32, 16, bias=False, dtype=dtype)

    class _FakeMixer(nn.Module):
        def __init__(self, dtype=torch.bfloat16):
            super().__init__()
            self._use_grouped_mm = True
            self.expert_tp_size = 1
            self.up_proj = nn.Parameter(torch.zeros(2, 16, 32, dtype=dtype))
            self.down_proj = nn.Parameter(torch.zeros(2, 32, 16, dtype=dtype))
            self.shared_experts = _FakeShared(dtype=dtype)

    mixer = _FakeMixer()
    x_cpu = torch.zeros(4, 16, dtype=torch.bfloat16)
    monkeypatch.setenv("HALO_NEMOTRON_EP_OVERLAP", "0")
    assert supports_nemotron_ep_overlap(mixer, x_cpu, identity_latent=True, shared_plain_relu2=True) is False
    monkeypatch.setenv("HALO_NEMOTRON_EP_OVERLAP", "1")
    # CPU tensor is always rejected.
    assert supports_nemotron_ep_overlap(mixer, x_cpu, identity_latent=True, shared_plain_relu2=True) is False


def test_duck_typed_backend_and_stats():
    reset_nemotron_ep_overlap_stats()
    stats = get_nemotron_ep_overlap_stats()
    assert all(v == 0 for v in stats.values())

    good_buf = SimpleNamespace(
        capture=lambda: None,
        get_comm_stream=lambda: None,
        dispatch=lambda *a, **k: None,
        combine=lambda *a, **k: None,
    )
    good_backend = SimpleNamespace(_padded_hidden=2816, _resolved_num_sms=16, _arena=SimpleNamespace(capacity=1536))
    good_disp = SimpleNamespace(backend=good_backend, _ensure_buffer=lambda n, k: None)
    assert _is_async_elastic_backend(good_disp) is True
    assert _buffer_supports_async_overlap(good_buf) is True
    assert _is_async_elastic_backend(SimpleNamespace(backend=None)) is False
    assert _buffer_supports_async_overlap(SimpleNamespace(capture=lambda: None)) is False


def test_compact_single_pass_planner_keeps_bf16_moe_accounting_under_ep_overlap(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FP8_GEMM", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_TUNABLE_GEMM", raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    monkeypatch.setenv("HALO_NEMOTRON_FP8_SAVED_MOE", "1")
    monkeypatch.setattr(nemotron_fast, "_cuda_causal_conv1d_fn", object())

    model = _MockLightning52LBackbone(ep_size=8)
    dev = torch.device("cpu")
    h200_bytes = int(140.4 * (1 << 30))

    monkeypatch.delenv("HALO_NEMOTRON_EP_OVERLAP", raising=False)
    plan_off = nemotron_fast.build_compact_single_pass_plan(model, 32768, 2688, dev, total_memory_bytes=h200_bytes)
    assert plan_off.fp8_saved_r is True
    assert plan_off.spilled_layers == 0

    monkeypatch.setenv("HALO_NEMOTRON_EP_OVERLAP", "1")
    plan_on = nemotron_fast.build_compact_single_pass_plan(model, 32768, 2688, dev, total_memory_bytes=h200_bytes)
    assert plan_on.fp8_saved_r is False
    assert plan_on.fp8_saved_x is False
    assert plan_on.tier == nemotron_fast.COMPACT_TIER_EXACT_CONV
    assert plan_on.planned_bytes <= plan_on.budget_bytes
    # 1k..24k still fit 0/52 spill when EP_OVERLAP=1.
    plan_24k = nemotron_fast.build_compact_single_pass_plan(model, 24576, 2688, dev, total_memory_bytes=h200_bytes)
    assert plan_24k.spilled_layers == 0
    assert plan_24k.fp8_saved_r is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
