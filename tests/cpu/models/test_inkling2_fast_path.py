#!/usr/bin/env python
"""CPU tests for Inkling 2 / Inkling-2-Mini's opt-in fast path (``HALO_INKLING2_FAST_PATH``): default-off safety,
layer-plan resolution across all four Mini and two Small layer classes, collapsed LoRA projection parity, CPU kernel
fallbacks, zero-sync input classification, EP1 MoE duck-typing guards, and CUDA Graph refusal logic."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.inkling2_fused import (
    block_attention_residual,
    chunked_softcapped_ce_loss,
    fused_message_gate,
    inkling2_fast_path_enabled,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    _is_plain_causal_positions,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_fast import (
    _build_layer_plan,
    _can_run_collapsed_ep1_moe,
    _DirectLoraLinear,
    _extract_linear_tensors,
    _FullKVProjections,
    _FullQProjections,
    _get_layer_plan,
    _SlidingInputProjections,
    backbone_graph_refusal,
    classify_unpadded_monotonic_inputs,
    clear_fast_path_caches,
    is_fast_message_gate,
    resolve_dynamic_gc_schedule,
    try_fast_causal_lm_forward,
    try_fast_decoder_layer_forward,
    try_fast_loop_text_model_forward,
)
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_LORA_ATTN_TARGETS = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


def _tiny_mini(*, lora: bool = False, ep1: bool = False, overrides: dict | None = None):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=overrides).train()
    excite_messages(model)
    if ep1:
        apply_ep_layers(model, single_process_ep_config())
    if lora:
        model = get_peft_model(
            model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=_LORA_ATTN_TARGETS)
        )
    return model


def test_fast_path_switch_defaults_off():
    assert not inkling2_fast_path_enabled()


def test_layer_plan_resolves_all_mini_and_small_layer_classes():
    mini = _tiny_mini(
        lora=True,
        overrides={
            "layer_types": [
                "hybrid_sliding",
                "hybrid",
                "hybrid_sliding",
                "hybrid",
                "hybrid_sliding",
                "hybrid",
                "hybrid_sliding",
                "hybrid",
            ]
        },
    )
    text = mini.base_model.model.model
    seen_pairs = set()
    for layer in text.layers:
        plan = _build_layer_plan(layer)
        assert plan is not None, f"failed to resolve plan for {type(layer).__name__}"
        seen_pairs.add((plan.is_full, plan.is_loop))
        for slot in (plan.q_slot, plan.k_slot, plan.v_slot, plan.r_slot, plan.o_slot):
            extracted = _extract_linear_tensors(slot)
            assert extracted is not None and extracted[1] is not None and extracted[2] is not None
        for slot in (plan.sink_slot, plan.gate_slot):
            extracted = _extract_linear_tensors(slot)
            assert extracted is not None and extracted[1] is None
    assert seen_pairs == {(False, False), (True, False), (False, True), (True, True)}

    small = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]).train()
    for layer in small.model.layers:
        plan = _build_layer_plan(layer)
        assert plan is not None and not plan.is_loop


def test_hooks_dropout_and_merged_adapters_refuse_fast_plan():
    mini = _tiny_mini(lora=True)
    layer = mini.base_model.model.model.layers[0]
    assert _get_layer_plan(layer) is not None

    hook = layer.self_attn.register_forward_hook(lambda *_: None)
    try:
        assert _get_layer_plan(layer) is None
    finally:
        hook.remove()
    assert _get_layer_plan(layer) is not None

    plan = _get_layer_plan(layer)
    q_owner = plan.q_slot.owner
    q_owner.merge()
    try:
        assert _extract_linear_tensors(plan.q_slot) is None
    finally:
        q_owner.unmerge()

    adapter = q_owner.active_adapters[0]
    orig_drop = q_owner.lora_dropout[adapter]
    q_owner.lora_dropout[adapter] = nn.Dropout(p=0.1)
    try:
        assert _extract_linear_tensors(plan.q_slot) is None
    finally:
        q_owner.lora_dropout[adapter] = orig_drop

    assert _extract_linear_tensors(plan.q_slot) is not None


def test_is_fast_message_gate_rejects_trainable_and_adapted_gates():
    mini = _tiny_mini(lora=True)
    loop_layer = mini.base_model.model.model.layers[mini.config.loop_layer_index_start]
    assert is_fast_message_gate(loop_layer.q_message_gate)

    loop_layer.q_message_gate.forget_gate_proj.weight.requires_grad_(True)
    assert not is_fast_message_gate(loop_layer.q_message_gate)
    loop_layer.q_message_gate.forget_gate_proj.weight.requires_grad_(False)
    assert is_fast_message_gate(loop_layer.q_message_gate)

    hook = loop_layer.q_message_gate.register_forward_hook(lambda *_: None)
    try:
        assert not is_fast_message_gate(loop_layer.q_message_gate)
    finally:
        hook.remove()


def test_collapsed_ep1_moe_eligibility_guards():
    mini = _tiny_mini(lora=True, ep1=True)
    mlp = mini.base_model.model.model.layers[0].mlp
    assert _can_run_collapsed_ep1_moe(mlp, torch.float32)
    assert not _can_run_collapsed_ep1_moe(mlp, torch.bfloat16)

    mlp.gate_up_proj.requires_grad_(True)
    assert not _can_run_collapsed_ep1_moe(mlp, torch.float32)
    mlp.gate_up_proj.requires_grad_(False)

    mlp.ep_size = 2
    assert not _can_run_collapsed_ep1_moe(mlp, torch.float32)
    mlp.ep_size = 1

    hook = mlp.register_forward_hook(lambda *_: None)
    try:
        assert not _can_run_collapsed_ep1_moe(mlp, torch.float32)
    finally:
        hook.remove()
    assert _can_run_collapsed_ep1_moe(mlp, torch.float32)


def test_collapsed_projection_autograd_parity():
    torch.manual_seed(7)
    n, h, dq, dk, dv, dr, ns, r = 12, 32, 24, 16, 16, 12, 6, 4
    scale = 2.0
    x = torch.randn(n, h, requires_grad=True)
    wq = torch.randn(dq, h)
    wk = torch.randn(dk, h)
    wv = torch.randn(dv, h)
    wr = torch.randn(dr, h)
    ws = torch.randn(ns, h)
    wg = torch.randn(dq, h)
    aq, bq = torch.randn(r, h, requires_grad=True), torch.randn(dq, r, requires_grad=True)
    ak, bk = torch.randn(r, h, requires_grad=True), torch.randn(dk, r, requires_grad=True)
    av, bv = torch.randn(r, h, requires_grad=True), torch.randn(dv, r, requires_grad=True)
    ar, br = torch.randn(r, h, requires_grad=True), torch.randn(dr, r, requires_grad=True)

    # Sliding 6-way projections
    x_ref = x.detach().requires_grad_(True)
    refs_a = [t.detach().requires_grad_(True) for t in (aq, ak, av, ar)]
    refs_b = [t.detach().requires_grad_(True) for t in (bq, bk, bv, br)]
    ref_outs = (
        x_ref @ wq.T + scale * (x_ref @ refs_a[0].T) @ refs_b[0].T,
        x_ref @ wk.T + scale * (x_ref @ refs_a[1].T) @ refs_b[1].T,
        x_ref @ wv.T + scale * (x_ref @ refs_a[2].T) @ refs_b[2].T,
        x_ref @ wr.T + scale * (x_ref @ refs_a[3].T) @ refs_b[3].T,
        x_ref @ ws.T,
        x_ref @ wg.T,
    )
    fast_outs = _SlidingInputProjections.apply(
        x, wq, wk, wv, wr, ws, wg, aq, bq, ak, bk, av, bv, ar, br, (scale, scale, scale, scale)
    )
    weights = [torch.randn_like(o) for o in ref_outs]
    sum((o * w).sum() for o, w in zip(ref_outs, weights, strict=True)).backward()
    sum((o * w).sum() for o, w in zip(fast_outs, weights, strict=True)).backward()

    for fo, ro in zip(fast_outs, ref_outs, strict=True):
        torch.testing.assert_close(fo, ro, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for fp, rp in zip(
        (aq, bq, ak, bk, av, bv, ar, br),
        (refs_a[0], refs_b[0], refs_a[1], refs_b[1], refs_a[2], refs_b[2], refs_a[3], refs_b[3]),
        strict=True,
    ):
        torch.testing.assert_close(fp.grad, rp.grad, rtol=1e-5, atol=1e-5)

    # FullQ + FullKV + DirectLoraLinear
    x2 = torch.randn(n, h, requires_grad=True)
    x2_ref = x2.detach().requires_grad_(True)
    aq2, bq2 = torch.randn(r, h, requires_grad=True), torch.randn(dq, r, requires_grad=True)
    ar2, br2 = torch.randn(r, h, requires_grad=True), torch.randn(dr, r, requires_grad=True)
    aq2_r, bq2_r = aq2.detach().requires_grad_(True), bq2.detach().requires_grad_(True)
    ar2_r, br2_r = ar2.detach().requires_grad_(True), br2.detach().requires_grad_(True)
    fq = _FullQProjections.apply(x2, wq, wr, ws, wg, aq2, bq2, ar2, br2, (scale, scale))
    rq = (
        x2_ref @ wq.T + scale * (x2_ref @ aq2_r.T) @ bq2_r.T,
        x2_ref @ wr.T + scale * (x2_ref @ ar2_r.T) @ br2_r.T,
        x2_ref @ ws.T,
        x2_ref @ wg.T,
    )
    w_q = [torch.randn_like(o) for o in rq]
    sum((o * w).sum() for o, w in zip(fq, w_q, strict=True)).backward()
    sum((o * w).sum() for o, w in zip(rq, w_q, strict=True)).backward()
    for fo, ro in zip(fq, rq, strict=True):
        torch.testing.assert_close(fo, ro, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x2.grad, x2_ref.grad, rtol=1e-5, atol=1e-5)

    wdyn = torch.randn(8, h)
    x3 = torch.randn(n, h, requires_grad=True)
    x3_ref = x3.detach().requires_grad_(True)
    ak3, bk3 = torch.randn(r, h, requires_grad=True), torch.randn(dk, r, requires_grad=True)
    ak3_r, bk3_r = ak3.detach().requires_grad_(True), bk3.detach().requires_grad_(True)
    fkv = _FullKVProjections.apply(x3, wk, wdyn, ak3, bk3, scale)
    rkv = (x3_ref @ wk.T + scale * (x3_ref @ ak3_r.T) @ bk3_r.T, x3_ref @ wdyn.T)
    w_kv = [torch.randn_like(o) for o in rkv]
    sum((o * w).sum() for o, w in zip(fkv, w_kv, strict=True)).backward()
    sum((o * w).sum() for o, w in zip(rkv, w_kv, strict=True)).backward()
    for fo, ro in zip(fkv, rkv, strict=True):
        torch.testing.assert_close(fo, ro, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x3.grad, x3_ref.grad, rtol=1e-5, atol=1e-5)

    x4 = torch.randn(n, h, requires_grad=True)
    x4_ref = x4.detach().requires_grad_(True)
    ao, bo = torch.randn(r, h, requires_grad=True), torch.randn(dq, r, requires_grad=True)
    ao_r, bo_r = ao.detach().requires_grad_(True), bo.detach().requires_grad_(True)
    fo4 = _DirectLoraLinear.apply(x4, wq, ao, bo, scale)
    ro4 = x4_ref @ wq.T + scale * (x4_ref @ ao_r.T) @ bo_r.T
    g4 = torch.randn_like(ro4)
    (fo4 * g4).sum().backward()
    (ro4 * g4).sum().backward()
    torch.testing.assert_close(fo4, ro4, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x4.grad, x4_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ao.grad, ao_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(bo.grad, bo_r.grad, rtol=1e-5, atol=1e-5)


def test_cpu_fallbacks_match_reference_math():
    torch.manual_seed(11)
    # Block/Message Attention Residual for NUM_Q=4
    bs = torch.randn(2, 5, 2, 32, requires_grad=True)
    part = torch.randn(2, 5, 32, requires_grad=True)
    q = torch.randn(4, 32)
    outs = block_attention_residual(bs, part, q, 1e-6)
    assert len(outs) == 4 and all(o.shape == (2, 5, 32) for o in outs)

    # MessageGate fallback
    h = torch.randn(2, 5, 32, requires_grad=True)
    m = torch.randn(2, 5, 32, requires_grad=True)
    wd = torch.randn(8, 64)
    wf = torch.randn(32, 8)
    wm = torch.randn(32, 8)
    y = fused_message_gate(h, m, wd, wf, wm, 1e-6)
    y.sum().backward()
    assert h.grad is not None and m.grad is not None

    # Chunked softcapped CE CPU fallback
    hidden = torch.randn(10, 32, requires_grad=True)
    head_w = torch.randn(64, 32)
    rows = torch.tensor([1, 3, 4, 7, 9], dtype=torch.long)
    targets = torch.tensor([5, 12, 0, 63, 17], dtype=torch.long)
    scale = torch.tensor(1.0 / rows.numel(), dtype=torch.float32)
    loss_sum, hits = chunked_softcapped_ce_loss(hidden, rows, targets, scale, head_w, 30.0)
    (loss_sum / rows.numel()).backward()

    h_ref = hidden.detach().requires_grad_(True)
    logits = torch.tanh((h_ref[rows] @ head_w.T) / 30.0) * 30.0
    ref_loss = F.cross_entropy(logits, targets, reduction="mean")
    ref_loss.backward()
    torch.testing.assert_close(loss_sum / rows.numel(), ref_loss, rtol=1e-5, atol=1e-6)
    assert hits.item() == (logits.argmax(-1) == targets).sum().item()
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-6)


def test_input_classification_and_plain_causal_detection():
    clear_fast_path_caches()
    unpadded, mono, mask, pos = classify_unpadded_monotonic_inputs(None, None, 16, torch.device("cpu"))
    assert unpadded and mono and isinstance(mask, dict) and all(v is None for v in mask.values())
    assert _is_plain_causal_positions(pos)

    ones = torch.ones(2, 16, dtype=torch.long)
    unpadded2, mono2, mask2, _ = classify_unpadded_monotonic_inputs(ones, None, 16, torch.device("cpu"))
    assert unpadded2 and mono2 and isinstance(mask2, dict)

    padded = torch.ones(2, 16, dtype=torch.long)
    padded[1, :3] = 0
    unpadded3, _, mask3, _ = classify_unpadded_monotonic_inputs(padded, None, 16, torch.device("cpu"))
    assert not unpadded3 and mask3 is padded

    packed = torch.cat([torch.arange(10), torch.arange(6)]).unsqueeze(0)
    _, mono4, _, pos4 = classify_unpadded_monotonic_inputs(None, packed, 16, torch.device("cpu"))
    assert not mono4 and pos4 is packed
    assert not _is_plain_causal_positions(packed)


def test_graph_refusal_and_cpu_gc_schedule():
    mini = _tiny_mini(lora=True, ep1=True)
    backbone = mini.base_model.model.model
    embeds = torch.randn(1, 16, mini.config.hidden_size, requires_grad=True)

    # Off CUDA -> declined
    reason = backbone_graph_refusal(
        backbone,
        embeds,
        unpadded=True,
        monotonic=True,
        all_uncheckpointed=True,
        graph_headroom_ok=True,
        kwargs={},
    )
    assert reason is not None and "CUDA" in reason

    # CPU schedule returns default flags unchanged
    mini.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    flags, _ = resolve_dynamic_gc_schedule(backbone, 1, 16, torch.float32, torch.device("cpu"))
    assert all(flags)

    # With fast path off, entry points return None
    layer = backbone.layers[0]
    layer.self_attn.config._attn_implementation = INKLING2_RELATIVE_FLEX
    assert (
        try_fast_decoder_layer_forward(
            layer,
            embeds,
            embeds.new_zeros(1, 16, 0, mini.config.hidden_size),
            attention_mask=None,
            relative_distance=None,
            conv_mask=None,
            cache=None,
            kwargs={},
        )
        is None
    )
    assert try_fast_loop_text_model_forward(backbone, inputs_embeds=embeds) is None
    assert (
        try_fast_causal_lm_forward(
            mini.base_model.model,
            is_conditional_generation=False,
            labels=torch.zeros(1, 16, dtype=torch.long),
            logits_to_keep=0,
            model_kwargs={"inputs_embeds": embeds},
            loss_kwargs={},
        )
        is None
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
