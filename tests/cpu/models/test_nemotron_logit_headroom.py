"""CPU tests for ``HALO_NEMOTRON_LOGIT_HEADROOM``: default-off invariance, deferred bf16 logit casting parity
through chunked log-probs, pre-check spill preventing build-then-discard, and 52L EP8 physical HBM headroom
across materialized-logit preference shapes and fused-CE SFT shapes."""

from __future__ import annotations

import types

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.env import NEMOTRON_LOGIT_HEADROOM_ENV
from halo.kernels.logprobs import next_token_logprobs
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models import nemotron_logit_headroom as nlh
from halo.models.families import nemotron_fast, nemotron_h
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.trainers.preference.smpo_objective import masked_logit_mean
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.cpu.models.test_nemotron_exact_ep_plan import _MockLightning52LBackbone

_GIB = float(1 << 30)
_H200_TOTAL_BYTES = int(139.80 * _GIB)


def _tiny_bf16_nemotron(*, with_lce: bool = True) -> NemotronHForCausalLM:
    torch.manual_seed(7)
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg._attn_implementation = "eager"
    model = NemotronHForCausalLM(cfg).to(torch.bfloat16).train()
    if with_lce:
        spec = next(spec for spec in LIGER_FAMILY_SPECS if "nemotron_h" in spec.model_types)
        apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    return model


def _sample_smpo_inputs(vocab_size: int, batch_pairs: int = 2, seq_len: int = 16):
    g = torch.Generator().manual_seed(11)
    n_seq = 2 * batch_pairs
    input_ids = torch.randint(4, vocab_size, (n_seq, seq_len), generator=g)
    attention_mask = torch.ones((n_seq, seq_len), dtype=torch.long)
    attention_mask[1, seq_len - 4 :] = 0
    attention_mask[3, seq_len - 6 :] = 0
    labels = input_ids.clone()
    labels[:, : seq_len // 2] = -100
    labels[attention_mask == 0] = -100
    return input_ids, attention_mask, labels


def test_default_off_keeps_fp32_logits_and_zero_reserve(monkeypatch):
    monkeypatch.delenv(NEMOTRON_LOGIT_HEADROOM_ENV, raising=False)
    model = _tiny_bf16_nemotron(with_lce=True)
    input_ids, attention_mask, _ = _sample_smpo_inputs(model.config.vocab_size)
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    assert out.logits.dtype == torch.float32
    assert nlh.resolve_active_logits_reserve_bytes(16384) == 0


@pytest.mark.parametrize("with_lce", [True, False], ids=["lce_forward", "upstream_forward"])
def test_deferred_bf16_logits_exact_parity_through_next_token_logprobs(monkeypatch, with_lce):
    nemotron_h.apply_nemotron_h_patches()
    if not with_lce:
        nlh.install_nemotron_logit_headroom()

    # Reference run with switch OFF (fp32 logits).
    monkeypatch.setenv(NEMOTRON_LOGIT_HEADROOM_ENV, "0")
    ref_model = _tiny_bf16_nemotron(with_lce=with_lce)
    input_ids, attention_mask, labels = _sample_smpo_inputs(ref_model.config.vocab_size)
    ref_out = ref_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    assert ref_out.logits.dtype == torch.float32
    ref_logps, ref_mask = next_token_logprobs(ref_out.logits, labels, 0)
    ref_mean_logits = masked_logit_mean(ref_out.logits, ref_mask)
    ref_loss = -(ref_logps * ref_mask).sum() / ref_mask.sum().clamp(min=1)
    ref_loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref_model.named_parameters() if p.grad is not None}

    # Switch ON run (deferred bf16 logits, upcast per chunk in next_token_logprobs).
    monkeypatch.setenv(NEMOTRON_LOGIT_HEADROOM_ENV, "1")
    nlh.reset_nemotron_logit_headroom_stats()
    test_model = _tiny_bf16_nemotron(with_lce=with_lce)
    test_out = test_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    assert test_out.logits.dtype == torch.bfloat16
    assert nlh.get_nemotron_logit_headroom_stats()["bf16_logits_kept"] == 1
    test_logps, test_mask = next_token_logprobs(test_out.logits, labels, 0)
    test_mean_logits = masked_logit_mean(test_out.logits, test_mask)
    test_loss = -(test_logps * test_mask).sum() / test_mask.sum().clamp(min=1)
    test_loss.backward()

    assert torch.equal(test_mask, ref_mask)
    assert torch.equal(test_logps, ref_logps)
    assert torch.equal(test_loss, ref_loss)
    torch.testing.assert_close(test_mean_logits, ref_mean_logits, rtol=1e-6, atol=1e-6)
    for name, param in test_model.named_parameters():
        if name in ref_grads:
            assert param.grad is not None, name
            assert torch.equal(param.grad, ref_grads[name]), f"grad mismatch at {name}"


@pytest.mark.parametrize("with_lce", [True, False], ids=["lce_forward", "upstream_forward"])
def test_fp32_logits_preserved_for_eval_nograd_labels_and_fp32_weights(monkeypatch, with_lce):
    monkeypatch.setenv(NEMOTRON_LOGIT_HEADROOM_ENV, "1")
    if not with_lce:
        nlh.install_nemotron_logit_headroom()

    model = _tiny_bf16_nemotron(with_lce=with_lce)
    input_ids, attention_mask, labels = _sample_smpo_inputs(model.config.vocab_size)

    # 1. no_grad stays fp32.
    with torch.no_grad():
        assert model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.dtype == torch.float32

    # 2. eval stays fp32.
    model.eval()
    assert model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.dtype == torch.float32
    model.train()

    # 3. labels provided (unfused loss) stays fp32.
    if with_lce:
        out = model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels, skip_logits=False, use_cache=False
        )
    else:
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
    assert out.logits.dtype == torch.float32

    # 4. fp32 model weights stay fp32.
    fp32_model = model.float()
    assert (
        fp32_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.dtype == torch.float32
    )


def test_precheck_spills_without_building_graph_under_tight_budget(monkeypatch):
    """When allocated memory + estimated mixer graph exceeds the per-layer cap, _run_once_per_step must run the
    mixer directly under no_grad (no build-then-discard autograd graph)."""
    nemotron_h.apply_nemotron_h_patches()
    monkeypatch.setenv(NEMOTRON_LOGIT_HEADROOM_ENV, "1")
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS", "1")
    nlh.reset_nemotron_logit_headroom_stats()

    torch.manual_seed(3)
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg._attn_implementation = "eager"
    model = NemotronHForCausalLM(cfg).to(torch.bfloat16).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})

    # Record grad-enabled flag during each Mamba mixer forward pass.
    grad_flags: list[bool] = []
    mamba_mixer = next(m for m in model.modules() if isinstance(m, nemotron_modeling.NemotronHMamba2Mixer))
    orig_fwd = mamba_mixer.forward

    def spy_fwd(*args, **kwargs):
        grad_flags.append(torch.is_grad_enabled())
        return orig_fwd(*args, **kwargs)

    mamba_mixer.forward = spy_fwd

    # Force a tight budget where pre-check rejects retention (allocated > cap).
    tight = nlh.HeadroomBudget(
        total_bytes=10 * 1024**3,
        non_torch_bytes=1 * 1024**3,
        workspace_bytes=1 * 1024**3,
        logits_reserve_bytes=4 * 1024**3,
        backbone_end_cap_bytes=100,
        downstream_spilled_by_id={id(mamba_mixer): 0},
    )
    nlh._budget_stack().append(tight)
    monkeypatch.setattr(
        nemotron_h,
        "has_headroom_for_mixer",
        lambda mixer, hidden, *, include_estimate: nlh.has_headroom_for_mixer(
            mixer, hidden, include_estimate=include_estimate, allocated_bytes=1024**3
        ),
    )
    try:
        input_ids, attention_mask, labels = _sample_smpo_inputs(model.config.vocab_size)
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logps, lmask = next_token_logprobs(out.logits, labels, 0)
        loss = -(logps * lmask).sum() / lmask.sum().clamp(min=1)
        loss.backward()
    finally:
        nlh._budget_stack().pop()

    # Pass 1 ran under no_grad (False), Pass 2 recompute ran under enable_grad (True): no build-then-discard!
    assert grad_flags == [False, True], f"expected [False, True] (spilled Pass 1 + recompute Pass 2), got {grad_flags}"
    assert nlh.get_nemotron_logit_headroom_stats()["precheck_spilled"] >= 1


def test_52l_ep8_h200_physical_headroom_across_smpo_lengths_and_sft(monkeypatch):
    """52L Lightning EP8 on 139.8 GiB H200: materialized-logit SMPO keeps >=40 GiB physical headroom from L=1024
    through L=4096 (T=32768) and T=49152, retains all 29 Mamba+Attn on typical short steps, and leaves SFT unchanged."""
    monkeypatch.setenv(NEMOTRON_LOGIT_HEADROOM_ENV, "1")
    monkeypatch.setenv("HALO_NEMOTRON_EXACT_EP_PLAN", "1")
    monkeypatch.setenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", "0.6")

    backbone = _MockLightning52LBackbone(ep_size=8)
    non_torch = int(3.67 * _GIB)
    static_gib = 36.0

    # 1. Materialized bf16 logits across L=1024, 2048, 3072, 4096 (batch 4 pairs = 8 seqs) and T=49152.
    for tokens in (8192, 16384, 24576, 32768, 49152):
        spec = nlh.LogitMaterialization(
            materializes_logits=True, vocab_size=131072, logit_elem_bytes=2, kept_tokens=tokens
        )
        budget = nlh.build_headroom_budget(
            backbone,
            tokens,
            2688,
            torch.device("cpu"),
            total_memory_bytes=_H200_TOTAL_BYTES,
            non_torch_bytes=non_torch,
            memory_fraction=0.6,
            logit_spec=spec,
        )
        logit_plane_gib = tokens * 131072 * 2 / _GIB
        # Peak live physical HBM = backbone_end_cap + 2 * logit_plane (grad_rows + UnbindBackward0) + non_torch.
        peak_live_gib = budget.backbone_end_cap_bytes / _GIB + 2.0 * logit_plane_gib + non_torch / _GIB
        headroom_gib = _H200_TOTAL_BYTES / _GIB - peak_live_gib
        assert headroom_gib >= 40.0, (
            f"T={tokens}: backbone_end_cap={budget.backbone_end_cap_bytes / _GIB:.2f} GiB, "
            f"peak_live={peak_live_gib:.2f} GiB, headroom={headroom_gib:.2f} GiB < 40 GiB"
        )

        # Typical short step (T=8192, L=1024): plenty of room above static + spilled floor for all Mamba+Attn single-pass.
        if tokens == 8192:
            assert budget.backbone_end_cap_bytes / _GIB > static_gib + 30.0

    # 2. Exact EP plan respects materialized-logit reserve deterministically (rank-symmetric) and leaves SFT unchanged.
    nlh._logit_stack().append(
        nlh.LogitMaterialization(materializes_logits=False, vocab_size=131072, logit_elem_bytes=2, kept_tokens=32768)
    )
    try:
        sft_plan = nemotron_fast.build_ep_single_pass_plan(
            backbone, 32768, 2688, torch.device("cpu"), total_memory_bytes=_H200_TOTAL_BYTES
        )
    finally:
        nlh._logit_stack().pop()

    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS_MEMORY", raising=False)
    nlh._logit_stack().append(
        nlh.LogitMaterialization(materializes_logits=True, vocab_size=131072, logit_elem_bytes=2, kept_tokens=32768)
    )
    try:
        smpo_plan_a = nemotron_fast.build_ep_single_pass_plan(
            backbone, 32768, 2688, torch.device("cpu"), total_memory_bytes=_H200_TOTAL_BYTES
        )
        smpo_plan_b = nemotron_fast.build_ep_single_pass_plan(
            backbone, 32768, 2688, torch.device("cpu"), total_memory_bytes=_H200_TOTAL_BYTES
        )
    finally:
        nlh._logit_stack().pop()

    assert sft_plan is not None and smpo_plan_a is not None and smpo_plan_b is not None
    # Rank symmetry: two independent ranks produce identical retention plans.
    assert smpo_plan_a.moe_keep == smpo_plan_b.moe_keep
    assert smpo_plan_a.mamba_keep == smpo_plan_b.mamba_keep
    assert smpo_plan_a.attn_keep == smpo_plan_b.attn_keep
    # Materialized-logit reserve tightens default-0.86 budget strictly below physical cap.
    assert smpo_plan_a.budget_bytes / _GIB < 85.0
    assert smpo_plan_a.planned_bytes <= smpo_plan_a.budget_bytes

    # 3. SFT skip_logits=True produces zero logit reserve.
    nlh._logit_stack().append(
        nlh.LogitMaterialization(materializes_logits=False, vocab_size=131072, logit_elem_bytes=2, kept_tokens=32768)
    )
    try:
        assert nlh.resolve_active_logits_reserve_bytes(32768) == 0
    finally:
        nlh._logit_stack().pop()

    # 4. logits_to_keep shrinks reserve proportionally.
    nlh._logit_stack().append(
        nlh.LogitMaterialization(materializes_logits=True, vocab_size=131072, logit_elem_bytes=2, kept_tokens=1024)
    )
    try:
        kept_res = nlh.resolve_active_logits_reserve_bytes(32768)
        full_res = nlh.estimate_materialized_logits_reserve_bytes(32768, 131072, 2)
        assert 0 < kept_res < full_res / 10
    finally:
        nlh._logit_stack().pop()


def test_lce_forward_sets_marker_and_respects_skip_logits(monkeypatch):
    monkeypatch.setenv(NEMOTRON_LOGIT_HEADROOM_ENV, "1")
    fn = cross_entropy.build_lce_forward(router_aux_loss_in_head=False, fp32_logits=True)
    assert getattr(fn, "_halo_lce_forward", False) is True

    seen_specs: list[nlh.LogitMaterialization | None] = []
    model = _tiny_bf16_nemotron(with_lce=True)
    orig_backbone = model.model.forward

    def spy_backbone(*args, **kwargs):
        seen_specs.append(nlh.get_active_logit_materialization())
        return orig_backbone(*args, **kwargs)

    model.model.forward = types.MethodType(lambda _self, *a, **k: spy_backbone(*a, **k), model.model)
    input_ids, attention_mask, labels = _sample_smpo_inputs(model.config.vocab_size)
    # Raw logits forward (SMPO-like): materializes_logits=True, bf16 (2 bytes).
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    assert out.logits.dtype == torch.bfloat16
    assert seen_specs[-1] is not None
    assert seen_specs[-1].materializes_logits is True
    assert seen_specs[-1].logit_elem_bytes == 2

    # Fused SFT forward (labels provided): materializes_logits=False.
    monkeypatch.setattr(
        cross_entropy,
        "LigerForCausalLMLoss",
        lambda hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kw: (
            (hidden_states.float().sum() * 0.0),
            None,
            None,
            None,
        ),
    )
    out_sft = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
    assert out_sft.logits is None
    assert seen_specs[-1] is not None
    assert seen_specs[-1].materializes_logits is False
    # Clean stack after forward exits.
    assert nlh.get_active_logit_materialization() is None
    assert nlh.get_active_headroom_budget() is None
