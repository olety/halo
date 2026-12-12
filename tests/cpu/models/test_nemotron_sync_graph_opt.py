#!/usr/bin/env python
"""Unit tests for ``HALO_NEMOTRON_SYNC_GRAPH_OPT``: default-OFF invariance, sync-free exact chunked CE routing and
parity, CPU ``halo_all_attended`` collator tagging without leaks, single-doc ``cu_seq_lens_q`` acceptance, Hopper FA3
``pack_gqa`` promotion, step-plan caching, and Mamba CUDA Graph eligibility guards."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM

from halo.data.collators.factory import select_data_collator
from halo.data.collators.padded import (
    DataCollatorForCompletionOnlyLM,
    DataCollatorForLanguageModelingWithAllAttended,
    DataCollatorForLanguageModelingWithVarlen,
)
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models import nemotron_block_graph as nbg
from halo.models.attention import nemotron_fast_attention as nfa
from halo.models.families import nemotron_fast as nf
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.models import TINY_ALTERNATING_SLIDING_CONFIG, TINY_NEMOTRON_H_CONFIG


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    padding_side = "right"
    model_input_names = ["input_ids", "attention_mask"]
    added_tokens_decoder: dict = {}
    all_special_ids = [0, 2]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [11, 12]}

    def encode(self, text, add_special_tokens=False):
        return [11, 12]

    def pad(self, examples, padding=True, pad_to_multiple_of=None, return_tensors="pt"):
        max_len = max(len(ex["input_ids"]) for ex in examples)
        if pad_to_multiple_of:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        ids = []
        masks = []
        for ex in examples:
            row = list(ex["input_ids"])
            pad_n = max_len - len(row)
            ids.append(row + [self.pad_token_id] * pad_n)
            masks.append([1] * len(row) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def _tiny_fused_nemotron(**overrides) -> NemotronHForCausalLM:
    torch.manual_seed(0)
    model = NemotronHForCausalLM(NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "nemotron_h" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    return model


def _sample_batch(vocab_size: int, bsz: int = 2, seqlen: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(42)
    input_ids = torch.randint(0, vocab_size, (bsz, seqlen), generator=gen)
    labels = input_ids.clone()
    labels[:, :4] = -100
    return input_ids, labels


@pytest.mark.parametrize("raw", [None, "", "0", "false", "off", "no"])
def test_switch_defaults_off_and_leaves_paths_untouched(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, raising=False)
    else:
        monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, raw)
    assert nbg.nemotron_sync_graph_opt_enabled() is False

    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg._attn_implementation = "flash_attention_3"
    collator = select_data_collator(
        _FakeTokenizer(),
        train_on_completions_only=False,
        model_config=cfg,
        emit_varlen_one_document=True,
    )
    assert isinstance(collator, DataCollatorForLanguageModelingWithVarlen)
    assert collator.emit_all_attended_flag is False
    batch = collator([{"input_ids": [3, 4, 5, 6]}])
    assert "halo_all_attended" not in batch


@pytest.mark.parametrize("mode", ["num_items", "mean", "sum", "all_ignored", "all_supervised"])
def test_exact_chunked_ce_routing_matches_native_loss_acc_and_grads(monkeypatch, mode):
    apply_nemotron_h_patches()
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "1")
    monkeypatch.delenv("HALO_NEMOTRON_FP8_GEMM", raising=False)

    model = _tiny_fused_nemotron()
    input_ids, labels = _sample_batch(model.config.vocab_size)
    extra_kwargs: dict = {"use_cache": False}
    if mode == "num_items":
        extra_kwargs["num_items_in_batch"] = torch.tensor(14)
        extra_kwargs["return_token_accuracy"] = True
    elif mode == "mean":
        extra_kwargs["return_token_accuracy"] = True
    elif mode == "sum":
        extra_kwargs["reduction"] = "sum"
    elif mode == "all_ignored":
        labels = torch.full_like(labels, -100)
        extra_kwargs["num_items_in_batch"] = torch.tensor(1)
        extra_kwargs["return_token_accuracy"] = True
    elif mode == "all_supervised":
        extra_kwargs["shift_labels"] = input_ids.clone()
        extra_kwargs["return_token_accuracy"] = True

    calls = {"exact": 0}
    orig_exact = cross_entropy.exact_chunked_linear_ce

    def spy_exact(*args, **kwargs):
        calls["exact"] += 1
        return orig_exact(*args, **kwargs)

    def fail_liger(*args, **kwargs):
        raise AssertionError("LigerForCausalLMLoss should not run when exact_chunked_ce is eligible")

    monkeypatch.setattr(cross_entropy, "exact_chunked_linear_ce", spy_exact)
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", fail_liger)

    # Native reference forward & backward (manual logits to match all reduction/shift modes).
    native_out = type(model).forward(
        model,
        input_ids=input_ids,
        use_cache=False,
    )
    shift_targets = (
        extra_kwargs["shift_labels"].reshape(-1)
        if "shift_labels" in extra_kwargs
        else cross_entropy.shift_causal_labels(labels).reshape(-1)
    )
    logits = native_out.logits.reshape(-1, model.config.vocab_size).float()
    valid = shift_targets != -100
    if int(valid.sum().item()) == 0:
        ref_loss = (logits.sum() * 0.0).float()
        ref_acc = torch.zeros(())
    else:
        loss_sum = torch.nn.functional.cross_entropy(logits[valid], shift_targets[valid], reduction="sum")
        if mode == "num_items":
            ref_loss = loss_sum / float(extra_kwargs["num_items_in_batch"].item())
        elif mode == "sum":
            ref_loss = loss_sum
        else:
            ref_loss = loss_sum / float(valid.sum().item())
        ref_acc = (logits[valid].argmax(dim=-1) == shift_targets[valid]).float().mean()
    ref_loss.backward()
    ref_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    call_labels = None if "shift_labels" in extra_kwargs else labels
    fused_out = model(input_ids=input_ids, labels=call_labels, **extra_kwargs)
    fused_out.loss.backward()

    assert calls["exact"] == 1
    assert fused_out.logits is None
    torch.testing.assert_close(fused_out.loss.detach(), ref_loss.detach(), rtol=1e-4, atol=1e-4)
    if extra_kwargs.get("return_token_accuracy"):
        assert fused_out.token_accuracy is not None
        torch.testing.assert_close(fused_out.token_accuracy.detach(), ref_acc.detach(), rtol=1e-5, atol=1e-5)
    else:
        assert fused_out.token_accuracy is None
    for name, p in model.named_parameters():
        if name in ref_grads:
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, ref_grads[name], rtol=1e-4, atol=1e-4, msg=name)


def test_exact_chunked_ce_stays_off_for_non_nemotron_and_nonstandard_ce(monkeypatch):
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "1")
    monkeypatch.delenv("HALO_NEMOTRON_FP8_GEMM", raising=False)

    # Non-Nemotron model must stay on Liger path.
    cohere = Cohere2ForCausalLM(Cohere2Config(**TINY_ALTERNATING_SLIDING_CONFIG)).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "cohere2" in spec.model_types)
    apply_fused_modules_to_model(cohere, spec, {"fused_linear_cross_entropy": True})

    seen = {"liger": 0, "exact": 0}

    def fake_liger(*args, **kwargs):
        seen["liger"] += 1
        return torch.zeros((), requires_grad=True)

    def fail_exact(*args, **kwargs):
        seen["exact"] += 1
        raise AssertionError("exact_chunked_linear_ce must not run here")

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", fake_liger)
    monkeypatch.setattr(cross_entropy, "exact_chunked_linear_ce", fail_exact)

    ids, labels = _sample_batch(cohere.config.vocab_size)
    cohere(input_ids=ids, labels=labels, use_cache=False)
    assert seen == {"liger": 1, "exact": 0}

    # Non-standard CE (label_smoothing > 0) on Nemotron must fall back cleanly to Liger without leaking halo_all_attended.
    nemotron = _tiny_fused_nemotron()
    n_ids, n_labels = _sample_batch(nemotron.config.vocab_size)
    nemotron(
        input_ids=n_ids,
        labels=n_labels,
        use_cache=False,
        label_smoothing=0.1,
        halo_all_attended=True,
    )
    assert seen == {"liger": 2, "exact": 0}


def test_collators_emit_cpu_all_attended_flag_and_model_skips_mask_sync(monkeypatch):
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "1")
    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    tok = _FakeTokenizer()

    # 1. Varlen collator (FA3) emits True for equal-length rows and False for padded rows.
    cfg_fa = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg_fa._attn_implementation = "flash_attention_3"
    varlen_col = select_data_collator(
        tok, train_on_completions_only=False, model_config=cfg_fa, emit_varlen_one_document=True
    )
    assert isinstance(varlen_col, DataCollatorForLanguageModelingWithVarlen)
    assert varlen_col([{"input_ids": [3, 4, 5, 6]}])["halo_all_attended"] is True
    assert varlen_col([{"input_ids": [3, 4, 5, 6]}, {"input_ids": [3, 4]}])["halo_all_attended"] is False

    # 2. Non-varlen SDPA collator returns DataCollatorForLanguageModelingWithAllAttended.
    cfg_sdpa = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg_sdpa._attn_implementation = "sdpa"
    sdpa_col = select_data_collator(
        tok, train_on_completions_only=False, model_config=cfg_sdpa, emit_varlen_one_document=True
    )
    assert isinstance(sdpa_col, DataCollatorForLanguageModelingWithAllAttended)
    assert sdpa_col([{"input_ids": [3, 4]}, {"input_ids": [5, 6]}])["halo_all_attended"] is True
    assert sdpa_col([{"input_ids": [3, 4, 5]}, {"input_ids": [5]}])["halo_all_attended"] is False

    # 3. Completion-only collator emits the same flag.
    comp_col = select_data_collator(
        tok,
        train_on_completions_only=True,
        assistant_message_template="<assistant>",
        model_config=cfg_fa,
        emit_varlen_one_document=True,
    )
    assert isinstance(comp_col, DataCollatorForCompletionOnlyLM)
    assert comp_col.emit_all_attended_flag is True

    # 4. _all_attended_mask uses halo_all_attended without calling tensor.all().
    class _PoisonMask(torch.Tensor):
        def all(self, *args, **kwargs):
            raise AssertionError("attention_mask.all() must not be called when halo_all_attended is provided")

    poison = torch.ones((2, 8), dtype=torch.long).as_subclass(_PoisonMask)
    assert nf._all_attended_mask(poison, True) is True
    assert nf._all_attended_mask(poison, False) is False
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "0")
    with pytest.raises(AssertionError, match="must not be called"):
        nf._all_attended_mask(poison, True)


def test_single_doc_varlen_kwargs_acceptance_and_rejection():
    cu_one = torch.tensor([0, 16], dtype=torch.int32)
    cu_two = torch.tensor([0, 8, 16], dtype=torch.int32)

    assert (
        nf._is_single_doc_varlen_kwargs(
            1, 16, {"cu_seq_lens_q": cu_one, "cu_seq_lens_k": cu_one, "max_length_q": 16, "max_length_k": 16}
        )
        is True
    )
    assert nf._is_single_doc_varlen_kwargs(1, 16, {"cu_seq_lens_q": cu_one, "max_length_q": 16}) is True

    # Reject multi-doc, truncated/padded, seq_idx, B > 1, missing max_length_q, or alt key.
    assert nf._is_single_doc_varlen_kwargs(1, 16, {"cu_seq_lens_q": cu_two, "max_length_q": 16}) is False
    assert nf._is_single_doc_varlen_kwargs(1, 16, {"cu_seq_lens_q": cu_one, "max_length_q": 12}) is False
    assert (
        nf._is_single_doc_varlen_kwargs(1, 16, {"cu_seq_lens_q": cu_one, "max_length_q": 16, "max_length_k": 12})
        is False
    )
    assert (
        nf._is_single_doc_varlen_kwargs(
            1, 16, {"cu_seq_lens_q": cu_one, "max_length_q": 16, "seq_idx": torch.zeros((1, 16), dtype=torch.int32)}
        )
        is False
    )
    assert nf._is_single_doc_varlen_kwargs(2, 16, {"cu_seq_lens_q": cu_one, "max_length_q": 16}) is False
    assert nf._is_single_doc_varlen_kwargs(1, 16, {"cu_seq_lens_q": cu_one}) is False
    assert (
        nf._is_single_doc_varlen_kwargs(1, 16, {"cu_seq_lens_q": cu_one, "cu_seqlens_q": cu_one, "max_length_q": 16})
        is False
    )


def test_fa3_pack_gqa_promotion_respects_switch_ratio_and_nopack(monkeypatch):
    recorded: list[bool | None] = []

    def fake_fa3_forward(q, *args, pack_gqa=None, **kwargs):
        recorded.append(pack_gqa)
        return torch.zeros_like(q), torch.zeros((q.shape[0], q.shape[2], q.shape[1]))

    fake_mod = SimpleNamespace(_flash_attn_forward=fake_fa3_forward)
    monkeypatch.setattr(nfa, "_fa3_module", lambda: fake_mod)

    q16 = torch.zeros((1, 8, 32, 128), dtype=torch.bfloat16)
    kv2 = torch.zeros((1, 8, 2, 128), dtype=torch.bfloat16)
    q4 = torch.zeros((1, 8, 4, 128), dtype=torch.bfloat16)

    # Switch OFF: pack_gqa remains None on fa3_dense.
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "0")
    nfa._run_forward_kernel("fa3_dense", q16, kv2, kv2, 0.1, needs_lse=False)
    assert recorded[-1] is None

    # Switch ON + 16:1 GQA on fa3_dense: promoted to True.
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "1")
    nfa._run_forward_kernel("fa3_dense", q16, kv2, kv2, 0.1, needs_lse=False)
    assert recorded[-1] is True

    # Switch ON + 2:1 GQA (< 4:1): stays None.
    nfa._run_forward_kernel("fa3_dense", q4, kv2, kv2, 0.1, needs_lse=False)
    assert recorded[-1] is None

    # Explicit nopack override is honored even at 16:1 GQA.
    nfa._run_forward_kernel("fa3_dense_nopack", q16, kv2, kv2, 0.1, needs_lse=False)
    assert recorded[-1] is False


def test_compact_plan_cache_hits_and_invalidates_on_shape_or_flag_change(monkeypatch):
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).model.train()
    nf._compact_plan_cache.clear()
    calls = {"count": 0}
    orig_build = nf.build_compact_single_pass_plan

    def spy_build(*args, **kwargs):
        calls["count"] += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(nf, "build_compact_single_pass_plan", spy_build)
    dev = torch.device("cpu")
    p1 = nf._cached_compact_single_pass_plan(model, 1024, 64, dev, attn_single_pass_requested=True)
    p2 = nf._cached_compact_single_pass_plan(model, 1024, 64, dev, attn_single_pass_requested=True)
    assert p1 is p2
    assert calls["count"] == 1

    # Changing token count invalidates cache.
    nf._cached_compact_single_pass_plan(model, 2048, 64, dev, attn_single_pass_requested=True)
    assert calls["count"] == 2

    # Changing env flag invalidates cache.
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "0")
    nf._cached_compact_single_pass_plan(model, 2048, 64, dev, attn_single_pass_requested=True)
    assert calls["count"] == 3


def test_mamba_graph_eligibility_guards(monkeypatch):
    block = SimpleNamespace(training=True, gradient_checkpointing=False)
    cpu_proj = torch.zeros((1, 1024, 64), dtype=torch.bfloat16)

    # Switch OFF rejects everything.
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "0")
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            cpu_proj,
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is False
    )

    # Switch ON still rejects CPU tensor.
    monkeypatch.setenv(nbg.NEMOTRON_SYNC_GRAPH_OPT_ENV, "1")
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            cpu_proj,
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is False
    )

    # Default token cap is 0 (gated off for E2E25 after ablation), then test full guard matrix with cap=2048.
    fake_cuda = mock.MagicMock(is_cuda=True, shape=(1, 1024, 64))
    assert nbg.mamba_graph_capture_enabled() is False
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            fake_cuda,
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is False
    )
    monkeypatch.setattr(nbg, "_MAMBA_GRAPH_MAX_TOKENS", 2048)
    assert nbg.mamba_graph_capture_enabled() is True
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            fake_cuda,
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is True
    )
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            mock.MagicMock(is_cuda=True, shape=(1, 4096, 64)),
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is False
    )
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            fake_cuda,
            seq_idx=torch.zeros((1, 1024), dtype=torch.int32),
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is False
    )
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            fake_cuda,
            seq_idx=None,
            drop_states=True,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is False
    )
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            fake_cuda,
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=True,
            in_recompute_scope=False,
        )
        is False
    )
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            SimpleNamespace(training=True, gradient_checkpointing=True),
            fake_cuda,
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=False,
        )
        is False
    )
    assert (
        nbg.can_use_mamba_conv_scan_graph(
            block,
            fake_cuda,
            seq_idx=None,
            drop_states=False,
            drop_conv=False,
            fuse_out_proj=False,
            in_recompute_scope=True,
        )
        is False
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
