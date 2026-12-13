#!/usr/bin/env python
"""Unit tests for Nemotron-H's direct causal attention helpers: backend resolution, direct causal attention,
and RecomputeScope (out, lse) replay."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.models.attention import nemotron_fast_attention as nfa
from halo.models.gradient_checkpointing import RecomputeScope


def _ref_causal_sdpa_fwd(backend, q, k, v, scale, *, needs_lse):
    """Exact fp32 math forward returning (out_bshd, lse_bhs, extra) for CPU unit tests."""
    qt, kt, vt = q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
    group = qt.shape[1] // kt.shape[1]
    if group > 1:
        kt = kt.repeat_interleave(group, dim=1)
        vt = vt.repeat_interleave(group, dim=1)
    scores = torch.matmul(qt, kt.transpose(-2, -1)) * scale
    seq = scores.shape[-1]
    mask = torch.ones(seq, seq, dtype=torch.bool, device=q.device).triu(1)
    scores = scores.masked_fill(mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vt).to(q.dtype).transpose(1, 2).contiguous()
    return out, lse, (None, None, torch.zeros(2, dtype=torch.uint8)), (seq, seq)


def _ref_causal_sdpa_bwd(backend, dout, q, k, v, out, lse, extra_tensors, extra_scalars, scale, deterministic):
    """Exact fp32 math backward matching _ref_causal_sdpa_fwd."""
    cu_q, cu_k, rng_state = extra_tensors
    assert cu_q is None and cu_k is None and rng_state.dtype == torch.uint8
    assert extra_scalars == (q.shape[1], k.shape[1])
    with torch.enable_grad():
        qt = q.detach().transpose(1, 2).float().requires_grad_(True)
        kt = k.detach().transpose(1, 2).float().requires_grad_(True)
        vt = v.detach().transpose(1, 2).float().requires_grad_(True)
        group = qt.shape[1] // kt.shape[1]
        k_rep = kt.repeat_interleave(group, dim=1) if group > 1 else kt
        v_rep = vt.repeat_interleave(group, dim=1) if group > 1 else vt
        scores = torch.matmul(qt, k_rep.transpose(-2, -1)) * scale
        seq = scores.shape[-1]
        mask = torch.ones(seq, seq, dtype=torch.bool, device=q.device).triu(1)
        probs = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        o = torch.matmul(probs, v_rep)
        dq, dk, dv = torch.autograd.grad(o, (qt, kt, vt), dout.transpose(1, 2).float())
    return dq.to(q.dtype).transpose(1, 2), dk.to(k.dtype).transpose(1, 2), dv.to(v.dtype).transpose(1, 2)


def test_replay_runs_attention_forward_once_and_matches_direct_gradients(monkeypatch):
    counts = {"fwd": 0, "bwd": 0}

    def counted_fwd(*args, **kwargs):
        counts["fwd"] += 1
        return _ref_causal_sdpa_fwd(*args, **kwargs)

    def counted_bwd(*args, **kwargs):
        counts["bwd"] += 1
        return _ref_causal_sdpa_bwd(*args, **kwargs)

    monkeypatch.setattr(nfa, "_run_forward_kernel", counted_fwd)
    monkeypatch.setattr(nfa, "_run_backward_kernel", counted_bwd)

    torch.manual_seed(7)
    q = torch.randn(2, 16, 4, 8)
    k = torch.randn(2, 16, 2, 8)
    v = torch.randn(2, 16, 2, 8)
    go = torch.randn(2, 16, 4, 8)
    scale = 8**-0.5

    # Direct single-pass reference
    qd, kd, vd = (t.clone().requires_grad_(True) for t in (q, k, v))
    owner = nn.Module()
    out_d = nfa.run_fast_causal_attention(
        owner, qd, kd, vd, backend="flash_sdpa", scaling=scale, deterministic=False, use_replay=False
    )
    out_d.backward(go)

    # RecomputeScope replay: Pass 1 (no_grad) runs kernel once and caches (out, lse); Pass 2 replays without kernel.
    counts["fwd"] = 0
    counts["bwd"] = 0
    qr, kr, vr = (t.clone().requires_grad_(True) for t in (q, k, v))
    scope = RecomputeScope()
    with scope, torch.no_grad():
        out_p1 = nfa.run_fast_causal_attention(
            owner, qr, kr, vr, backend="flash_sdpa", scaling=scale, deterministic=False, use_replay=True
        )
    with scope:
        out_p2 = nfa.run_fast_causal_attention(
            owner, qr, kr, vr, backend="flash_sdpa", scaling=scale, deterministic=False, use_replay=True
        )
        out_p2.backward(go)

    assert counts == {"fwd": 1, "bwd": 1}
    torch.testing.assert_close(out_p1, out_d, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_p2, out_d, rtol=1e-5, atol=1e-5)
    for a, b in zip((qr, kr, vr), (qd, kd, vd), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
