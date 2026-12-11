#!/usr/bin/env python
"""Unit tests for Nemotron-H's opt-in fast attention path (HALO_NEMOTRON_FAST_ATTENTION): policy parsing,
guards, rank-uniform single-pass sizing, RecomputeScope (out, lse) replay, and fallback safety."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.models.attention import nemotron_fast_attention as nfa
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import RecomputeScope, enable_scoped_gradient_checkpointing
from tests.common.models import TINY_NEMOTRON_H_CONFIG

_STOCK_ATTN_FWD = nemotron_modeling.NemotronHAttention.forward
_STOCK_MODEL_FWD = nemotron_modeling.NemotronHModel.forward


@pytest.fixture
def clean_patch(monkeypatch):
    monkeypatch.setattr(nemotron_modeling.NemotronHAttention, "forward", _STOCK_ATTN_FWD)
    monkeypatch.setattr(nemotron_modeling.NemotronHModel, "forward", _STOCK_MODEL_FWD)
    monkeypatch.setattr(nfa, "_patched_flag", False)
    monkeypatch.delenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, raising=False)


def _tiny_model(*, attn_impl: str = "eager") -> NemotronHForCausalLM:
    torch.manual_seed(0)
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg._attn_implementation = attn_impl
    return NemotronHForCausalLM(cfg).train()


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
    # Include leading None entries in extra_tensors (matching ATen dense flash SDPA's cu_q/cu_k=None)
    # so tests catch any positional reordering between None slots and tensors across autograd save/restore.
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


@pytest.mark.parametrize("raw", [None, "", "0", "off", "false", "no", "FALSE"])
def test_default_and_false_values_leave_stock_untouched(clean_patch, monkeypatch, raw):
    if raw is not None:
        monkeypatch.setenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, raw)
    assert nfa.resolve_nemotron_fast_attention_policy() == nfa.NemotronFastAttentionPolicy(enabled=False)
    assert nfa.apply_nemotron_fast_attention_patches() is False
    assert nemotron_modeling.NemotronHAttention.forward is _STOCK_ATTN_FWD
    assert nemotron_modeling.NemotronHModel.forward is _STOCK_MODEL_FWD


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", nfa.NemotronFastAttentionPolicy(True, "auto", "auto")),
        ("auto", nfa.NemotronFastAttentionPolicy(True, "auto", "auto")),
        ("cudnn+replay", nfa.NemotronFastAttentionPolicy(True, "cudnn", "replay")),
        ("fa3_dense_pack+single_pass", nfa.NemotronFastAttentionPolicy(True, "fa3_dense_pack", "single_pass")),
        ("fa3_pack_cudnn_bwd+gc", nfa.NemotronFastAttentionPolicy(True, "fa3_pack_cudnn_bwd", "gc")),
        ("replay", nfa.NemotronFastAttentionPolicy(True, "auto", "replay")),
        ("single_pass", nfa.NemotronFastAttentionPolicy(True, "auto", "single_pass")),
        ("fa3_varlen_pack", nfa.NemotronFastAttentionPolicy(True, "fa3_varlen_pack", "auto")),
    ],
)
def test_policy_parses_every_valid_mode(clean_patch, monkeypatch, raw, expected):
    monkeypatch.setenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, raw)
    assert nfa.resolve_nemotron_fast_attention_policy() == expected


def test_invalid_policy_warns_and_disables(clean_patch, monkeypatch):
    monkeypatch.setenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, "not_a_real_mode")
    assert nfa.resolve_nemotron_fast_attention_policy().enabled is False


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("fa3_dense", (False, None, 1)),
        ("fa3_dense_pack", (False, True, 1)),
        ("fa3_dense_nopack", (False, False, 1)),
        ("fa3_dense_split", (False, None, 0)),
        ("fa3_dense_pack_split", (False, True, 0)),
        ("fa3_varlen", (True, None, 1)),
        ("fa3_varlen_pack", (True, True, 1)),
        ("fa3_varlen_nopack", (True, False, 1)),
    ],
)
def test_fa3_options_decode_all_variants(backend, expected):
    assert nfa._fa3_options(backend) == expected


@pytest.mark.parametrize(
    ("recompute", "attn_layers", "vram_gib", "expected"),
    [
        ("auto", 6, 141.0, True),
        ("auto", 6, 80.0, True),
        ("auto", 6, 24.0, False),
        ("auto", 1, 24.0, True),
        ("auto", 2, 24.0, True),
        ("auto", 1, 12.0, False),
        ("single_pass", 6, 24.0, True),
        ("replay", 6, 141.0, False),
        ("gc", 6, 141.0, False),
    ],
)
def test_rank_uniform_single_pass_rule(recompute, attn_layers, vram_gib, expected):
    props = SimpleNamespace(total_memory=int(vram_gib * 1024**3))
    with mock.patch.object(torch.cuda, "get_device_properties", return_value=props):
        assert nfa._should_use_single_pass(recompute, attn_layers, torch.device("cuda", 0)) is expected


def test_single_document_unpadded_guard():
    mono = torch.arange(8).unsqueeze(0)
    setattr(mono, nfa._MONOTONIC_POSITIONS_ATTR, True)
    caller_pos = torch.cat([torch.arange(4), torch.arange(4)]).unsqueeze(0)
    mask = torch.ones(1, 8, dtype=torch.long)

    assert nfa._is_single_document_unpadded(1, None, {"position_ids": mono}) is True
    assert nfa._is_single_document_unpadded(1, None, {"position_ids": None}) is True
    assert (
        nfa._is_single_document_unpadded(1, None, {"cu_seq_lens_q": torch.tensor([0, 8], dtype=torch.int32)}) is True
    )
    assert nfa._is_single_document_unpadded(2, None, {"position_ids": caller_pos}) is True

    assert nfa._is_single_document_unpadded(1, mask, {}) is False
    assert nfa._is_single_document_unpadded(1, None, {"seq_idx": torch.zeros(1, 8, dtype=torch.int32)}) is False
    assert (
        nfa._is_single_document_unpadded(1, None, {"cu_seq_lens_q": torch.tensor([0, 4, 8], dtype=torch.int32)})
        is False
    )
    assert nfa._is_single_document_unpadded(1, None, {"position_ids": caller_pos}) is False


def test_replay_mode_runs_attention_forward_once_and_matches_stock_gradients(clean_patch, monkeypatch):
    """Under reentrant GC with replay, pass 2 skips the attention forward kernel and matches stock gradients."""
    ids = torch.randint(0, TINY_NEMOTRON_H_CONFIG["vocab_size"], (2, 16), generator=torch.Generator().manual_seed(7))

    ref_model = _tiny_model(attn_impl="eager")
    enable_scoped_gradient_checkpointing(ref_model, gradient_checkpointing_kwargs={"use_reentrant": True})
    ref_logits = ref_model(input_ids=ids, use_cache=False).logits
    ref_loss = F.cross_entropy(ref_logits.view(-1, ref_model.config.vocab_size), ids.view(-1))
    ref_loss.backward()
    ref_grads = {name: p.grad.detach().clone() for name, p in ref_model.named_parameters() if p.grad is not None}

    counts = {"fwd": 0, "bwd": 0}

    def counted_fwd(*args, **kwargs):
        counts["fwd"] += 1
        return _ref_causal_sdpa_fwd(*args, **kwargs)

    def counted_bwd(*args, **kwargs):
        counts["bwd"] += 1
        return _ref_causal_sdpa_bwd(*args, **kwargs)

    monkeypatch.setenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, "flash_sdpa+replay")
    monkeypatch.setattr(nfa, "_can_use_fast_attention", lambda *a, **kw: True)
    monkeypatch.setattr(nfa, "_run_forward_kernel", counted_fwd)
    monkeypatch.setattr(nfa, "_run_backward_kernel", counted_bwd)
    assert nfa.apply_nemotron_fast_attention_patches() is True

    fast_model = _tiny_model(attn_impl="eager")
    enable_scoped_gradient_checkpointing(fast_model, gradient_checkpointing_kwargs={"use_reentrant": True})
    fast_logits = fast_model(input_ids=ids, use_cache=False).logits
    fast_loss = F.cross_entropy(fast_logits.view(-1, fast_model.config.vocab_size), ids.view(-1))
    fast_loss.backward()

    num_attn = sum(1 for layer in fast_model.model.layers if layer.block_type == "full_attention")
    assert num_attn >= 1
    assert counts["fwd"] == num_attn, f"expected 1 fwd per attention layer (no recompute), got {counts}"
    assert counts["bwd"] == num_attn, f"expected 1 bwd per attention layer, got {counts}"
    assert torch.allclose(fast_loss.detach(), ref_loss.detach(), rtol=1e-5, atol=1e-5)
    for name, param in fast_model.named_parameters():
        if name in ref_grads:
            assert torch.allclose(param.grad, ref_grads[name], rtol=1e-4, atol=1e-4), name


def test_single_pass_mode_skips_attention_block_recompute_and_restores_gc_flag(clean_patch, monkeypatch):
    """In single_pass mode, attention blocks run once (no GC recompute), Mamba/MoE blocks still checkpoint twice,
    and gradient_checkpointing flags are restored after forward."""
    ids = torch.randint(0, TINY_NEMOTRON_H_CONFIG["vocab_size"], (2, 16), generator=torch.Generator().manual_seed(9))

    ref_model = _tiny_model(attn_impl="eager")
    enable_scoped_gradient_checkpointing(ref_model, gradient_checkpointing_kwargs={"use_reentrant": True})
    ref_loss = ref_model(input_ids=ids, labels=ids, use_cache=False).loss
    ref_loss.backward()
    ref_grads = {name: p.grad.detach().clone() for name, p in ref_model.named_parameters() if p.grad is not None}

    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "0")
    monkeypatch.setenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, "flash_sdpa+single_pass")
    monkeypatch.setattr(nfa, "_can_use_fast_attention", lambda *a, **kw: True)
    monkeypatch.setattr(nfa, "_should_use_single_pass", lambda *a, **kw: True)
    monkeypatch.setattr(nfa, "_run_forward_kernel", _ref_causal_sdpa_fwd)
    monkeypatch.setattr(nfa, "_run_backward_kernel", _ref_causal_sdpa_bwd)
    assert nfa.apply_nemotron_fast_attention_patches() is True

    fast_model = _tiny_model(attn_impl="eager")
    enable_scoped_gradient_checkpointing(fast_model, gradient_checkpointing_kwargs={"use_reentrant": True})
    block_calls = {idx: 0 for idx in range(len(fast_model.model.layers))}
    for idx, layer in enumerate(fast_model.model.layers):
        layer.mixer.register_forward_pre_hook(lambda *_a, i=idx: block_calls.__setitem__(i, block_calls[i] + 1))

    fast_loss = fast_model(input_ids=ids, labels=ids, use_cache=False).loss
    assert all(layer.gradient_checkpointing for layer in fast_model.model.layers), "GC flags must restore"
    fast_loss.backward()

    for idx, layer in enumerate(fast_model.model.layers):
        expected = 1 if layer.block_type == "full_attention" else 2
        assert block_calls[idx] == expected, f"layer {idx} ({layer.block_type}) ran {block_calls[idx]} times"
    assert torch.allclose(fast_loss.detach(), ref_loss.detach(), rtol=1e-5, atol=1e-5)
    for name, param in fast_model.named_parameters():
        if name in ref_grads:
            assert torch.allclose(param.grad, ref_grads[name], rtol=1e-4, atol=1e-4), name


def test_replay_mode_under_single_pass_block_keeps_attention_gradients(clean_patch, monkeypatch):
    """When NemotronHBlock's single-pass wrapper enables grad in pass 1, replay mode must attach autograd instead of
    saving a detached kernel output (which would sever q/k/v gradients)."""
    apply_nemotron_h_patches()
    ids = torch.randint(0, TINY_NEMOTRON_H_CONFIG["vocab_size"], (2, 16), generator=torch.Generator().manual_seed(13))

    ref_model = _tiny_model(attn_impl="eager")
    enable_scoped_gradient_checkpointing(ref_model, gradient_checkpointing_kwargs={"use_reentrant": True})
    ref_loss = ref_model(input_ids=ids, labels=ids, use_cache=False).loss
    ref_loss.backward()
    ref_grads = {name: p.grad.detach().clone() for name, p in ref_model.named_parameters() if p.grad is not None}

    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    monkeypatch.setenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, "flash_sdpa+replay")
    monkeypatch.setattr(nfa, "_can_use_fast_attention", lambda *a, **kw: True)
    monkeypatch.setattr(nfa, "_run_forward_kernel", _ref_causal_sdpa_fwd)
    monkeypatch.setattr(nfa, "_run_backward_kernel", _ref_causal_sdpa_bwd)
    assert nfa.apply_nemotron_fast_attention_patches() is True

    fast_model = _tiny_model(attn_impl="eager")
    enable_scoped_gradient_checkpointing(fast_model, gradient_checkpointing_kwargs={"use_reentrant": True})
    fast_loss = fast_model(input_ids=ids, labels=ids, use_cache=False).loss
    fast_loss.backward()

    assert torch.allclose(fast_loss.detach(), ref_loss.detach(), rtol=1e-5, atol=1e-5)
    attn_checked = 0
    for name, param in fast_model.named_parameters():
        if name in ref_grads:
            assert param.grad is not None, f"missing grad for {name}"
            assert torch.allclose(param.grad, ref_grads[name], rtol=1e-4, atol=1e-4), name
            if any(proj in name for proj in ("q_proj", "k_proj", "v_proj", "o_proj")):
                attn_checked += 1
    assert attn_checked >= 4


def test_patch_applies_idempotently(clean_patch, monkeypatch):
    monkeypatch.setenv(nfa.NEMOTRON_FAST_ATTENTION_ENV, "1")
    assert nfa.apply_nemotron_fast_attention_patches() is True
    first = (nemotron_modeling.NemotronHAttention.forward, nemotron_modeling.NemotronHModel.forward)
    assert nfa.apply_nemotron_fast_attention_patches() is True
    assert (nemotron_modeling.NemotronHAttention.forward, nemotron_modeling.NemotronHModel.forward) == first


def _ref_varlen_causal_fwd(q, k, v, cu_seqlens, max_seqlen, scale, pack_gqa, num_splits):
    outs, lses = [], []
    group = q.shape[1] // k.shape[1]
    for s0, s1 in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True):
        qs = q[s0:s1].transpose(0, 1).float()  # [Hq, L, D]
        ks = k[s0:s1].transpose(0, 1).float().repeat_interleave(group, dim=0)
        vs = v[s0:s1].transpose(0, 1).float().repeat_interleave(group, dim=0)
        scores = torch.matmul(qs, ks.transpose(-2, -1)) * scale
        length = s1 - s0
        scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), float("-inf"))
        lses.append(torch.logsumexp(scores, dim=-1))
        outs.append(torch.matmul(torch.softmax(scores, dim=-1), vs).to(q.dtype).transpose(0, 1))
    return torch.cat(outs, dim=0), torch.cat(lses, dim=1)


def _ref_varlen_causal_bwd(dout, q, k, v, out, lse, cu_seqlens, max_seqlen, scale, deterministic):
    dqs, dks, dvs = [], [], []
    group = q.shape[1] // k.shape[1]
    for s0, s1 in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True):
        with torch.enable_grad():
            qs = q[s0:s1].detach().transpose(0, 1).float().requires_grad_(True)
            ks = k[s0:s1].detach().transpose(0, 1).float().requires_grad_(True)
            vs = v[s0:s1].detach().transpose(0, 1).float().requires_grad_(True)
            k_rep = ks.repeat_interleave(group, dim=0)
            v_rep = vs.repeat_interleave(group, dim=0)
            scores = torch.matmul(qs, k_rep.transpose(-2, -1)) * scale
            length = s1 - s0
            scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), float("-inf"))
            o = torch.matmul(torch.softmax(scores, dim=-1), v_rep)
            dq, dk, dv = torch.autograd.grad(o, (qs, ks, vs), dout[s0:s1].transpose(0, 1).float())
        dqs.append(dq.to(q.dtype).transpose(0, 1))
        dks.append(dk.to(k.dtype).transpose(0, 1))
        dvs.append(dv.to(v.dtype).transpose(0, 1))
    return torch.cat(dqs, dim=0), torch.cat(dks, dim=0), torch.cat(dvs, dim=0)


def test_varlen_fa3_direct_and_replay_autograd_exact(monkeypatch):
    torch.manual_seed(17)
    cu = torch.tensor([0, 5, 11, 14], dtype=torch.int32)
    q = torch.randn(14, 8, 16, requires_grad=True)
    k = torch.randn(14, 2, 16, requires_grad=True)
    v = torch.randn(14, 2, 16, requires_grad=True)
    grad_out = torch.randn(14, 8, 16)
    scale = 16**-0.5

    # Reference output & gradients.
    ref_out, ref_lse = _ref_varlen_causal_fwd(q.detach(), k.detach(), v.detach(), cu, 6, scale, None, 1)
    ref_dq, ref_dk, ref_dv = _ref_varlen_causal_bwd(
        grad_out, q.detach(), k.detach(), v.detach(), ref_out, ref_lse, cu, 6, scale, False
    )

    counts = {"fwd": 0, "bwd": 0}

    def counted_fwd(*args):
        counts["fwd"] += 1
        return _ref_varlen_causal_fwd(*args)

    def counted_bwd(*args):
        counts["bwd"] += 1
        return _ref_varlen_causal_bwd(*args)

    monkeypatch.setattr(nfa, "_run_fa3_varlen_forward", counted_fwd)
    monkeypatch.setattr(nfa, "_run_fa3_varlen_backward", counted_bwd)

    owner = torch.nn.Identity()
    out = nfa.run_fast_varlen_causal_attention(
        owner, q, k, v, cu, 6, backend="fa3_varlen", scaling=scale, deterministic=False, use_replay=False
    )
    out.backward(grad_out)
    assert counts == {"fwd": 1, "bwd": 1}
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.grad, ref_dq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k.grad, ref_dk, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v.grad, ref_dv, rtol=1e-5, atol=1e-5)

    # Replay mode inside a RecomputeScope: pass 1 runs forward once under no_grad, pass 2 replays (out, lse).
    counts["fwd"] = 0
    counts["bwd"] = 0
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    rscope = RecomputeScope()
    with rscope, torch.no_grad():
        out_p1 = nfa.run_fast_varlen_causal_attention(
            owner, q2, k2, v2, cu, 6, backend="fa3_varlen", scaling=scale, deterministic=False, use_replay=True
        )
    assert counts == {"fwd": 1, "bwd": 0}
    torch.testing.assert_close(out_p1, ref_out, rtol=1e-5, atol=1e-5)
    with rscope:
        out_p2 = nfa.run_fast_varlen_causal_attention(
            owner, q2, k2, v2, cu, 6, backend="fa3_varlen", scaling=scale, deterministic=False, use_replay=True
        )
    out_p2.backward(grad_out)
    assert counts == {"fwd": 1, "bwd": 1}
    torch.testing.assert_close(q2.grad, ref_dq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k2.grad, ref_dk, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v2.grad, ref_dv, rtol=1e-5, atol=1e-5)


def test_varlen_aten_direct_and_replay_autograd_exact(monkeypatch):
    torch.manual_seed(19)
    cu = torch.tensor([0, 4, 10, 13], dtype=torch.int32)
    q = torch.randn(13, 8, 16, requires_grad=True)
    k = torch.randn(13, 2, 16, requires_grad=True)
    v = torch.randn(13, 2, 16, requires_grad=True)
    grad_out = torch.randn(13, 8, 16)
    scale = 16**-0.5

    ref_out, ref_lse = _ref_varlen_causal_fwd(q.detach(), k.detach(), v.detach(), cu, 6, scale, None, 1)
    ref_dq, ref_dk, ref_dv = _ref_varlen_causal_bwd(
        grad_out, q.detach(), k.detach(), v.detach(), ref_out, ref_lse, cu, 6, scale, False
    )

    counts = {"fwd": 0, "bwd": 0}

    def counted_fwd(q_, k_, v_, cu_, max_s, sc):
        counts["fwd"] += 1
        out, lse = _ref_varlen_causal_fwd(q_, k_, v_, cu_, max_s, sc, None, 1)
        return out, lse, torch.empty(0), torch.empty(0)

    def counted_bwd(dout, q_, k_, v_, out, lse, cu_, max_s, _rng, _unused, sc):
        counts["bwd"] += 1
        return _ref_varlen_causal_bwd(dout, q_, k_, v_, out, lse, cu_, max_s, sc, False)

    monkeypatch.setattr(nfa, "_run_aten_varlen_forward", counted_fwd)
    monkeypatch.setattr(nfa, "_run_aten_varlen_backward", counted_bwd)

    owner = torch.nn.Identity()
    out = nfa.run_fast_varlen_causal_attention(
        owner, q, k, v, cu, 6, backend="aten_varlen", scaling=scale, deterministic=False, use_replay=False
    )
    out.backward(grad_out)
    assert counts == {"fwd": 1, "bwd": 1}
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.grad, ref_dq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k.grad, ref_dk, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v.grad, ref_dv, rtol=1e-5, atol=1e-5)

    counts["fwd"] = 0
    counts["bwd"] = 0
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    rscope = RecomputeScope()
    with rscope, torch.no_grad():
        out_p1 = nfa.run_fast_varlen_causal_attention(
            owner, q2, k2, v2, cu, 6, backend="aten_varlen", scaling=scale, deterministic=False, use_replay=True
        )
    assert counts == {"fwd": 1, "bwd": 0}
    torch.testing.assert_close(out_p1, ref_out, rtol=1e-5, atol=1e-5)
    with rscope:
        out_p2 = nfa.run_fast_varlen_causal_attention(
            owner, q2, k2, v2, cu, 6, backend="aten_varlen", scaling=scale, deterministic=False, use_replay=True
        )
    out_p2.backward(grad_out)
    assert counts == {"fwd": 1, "bwd": 1}
    torch.testing.assert_close(q2.grad, ref_dq, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k2.grad, ref_dk, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v2.grad, ref_dv, rtol=1e-5, atol=1e-5)


def test_resolve_fast_varlen_attention_backend(monkeypatch):
    monkeypatch.setattr(nfa, "_varlen_kernel_cache", {})
    assert nfa.resolve_fast_varlen_attention_backend("stock") == "none"
    with (
        mock.patch.object(nfa, "is_hopper_gpu", return_value=True),
        mock.patch.object(nfa, "_fa3_module", return_value=object()),
    ):
        assert nfa.resolve_fast_varlen_attention_backend("auto") == "fa3_varlen"
    with (
        mock.patch.object(nfa, "is_hopper_gpu", return_value=False),
        mock.patch.object(nfa, "is_blackwell_gpu", return_value=False),
        mock.patch.object(nfa, "_has_aten_varlen_flash", return_value=True),
        mock.patch.object(nfa, "flash_attention_deterministic", return_value=False),
    ):
        assert nfa.resolve_fast_varlen_attention_backend("auto") == "aten_varlen"
    with (
        mock.patch.object(nfa, "is_hopper_gpu", return_value=False),
        mock.patch.object(nfa, "is_blackwell_gpu", return_value=False),
        mock.patch.object(nfa, "_has_aten_varlen_flash", return_value=False),
        mock.patch.object(
            nfa, "_cached_varlen_kernel", side_effect=lambda k: object() if k == "flash_attention_2" else None
        ),
    ):
        assert nfa.resolve_fast_varlen_attention_backend("auto") == "fa2_varlen"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
