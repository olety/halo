#!/usr/bin/env python
"""Compact single-pass Nemotron-H MoE: off-by-default invariance, exact linear-adjoint / ReLU^2 MLP / TC router
forward and backward parity, reentrant single-pass replay with immediate graph release, and non-reentrant / budget
fallbacks."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMLP, NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.nemotron_h_moe import (
    compact_adjoint_moe,
    compact_relu2_mlp,
    compact_rmsnorm,
    compact_tc_router_topk,
    tc_router_linear,
)
from halo.models import nemotron_h_compact_moe as compact_mod
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.nemotron_h_compact_moe import (
    install_nemotron_h_compact_moe,
    is_nemotron_compact_moe_enabled,
    run_compact_nemotron_moe,
    supports_compact_nemotron_moe,
)
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import fill_release_scale_bias
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

_E = TINY_NEMOTRON_H_CONFIG["n_routed_experts"]
_H = TINY_NEMOTRON_H_CONFIG["hidden_size"]
_M = TINY_NEMOTRON_H_CONFIG["moe_intermediate_size"]
_M_SH = TINY_NEMOTRON_H_CONFIG["moe_shared_expert_intermediate_size"]


@pytest.fixture
def restore_block_forward(monkeypatch):
    saved = nemotron_modeling.NemotronHBlock.forward
    yield saved
    monkeypatch.setattr(nemotron_modeling.NemotronHBlock, "forward", saved)


def _tiny_config(**overrides) -> NemotronHConfig:
    return NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "layers_block_type": ["moe"], **overrides})


def _build_ep_model(*, latent: int | None = None, dtype: torch.dtype = torch.float32) -> NemotronHForCausalLM:
    torch.manual_seed(7)
    cfg = _tiny_config(moe_latent_size=latent)
    model = NemotronHForCausalLM(cfg).to(dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                nn.init.normal_(param, std=0.15)
        fill_release_scale_bias(model)
    ep_cfg = single_process_ep_config(_E, use_grouped_gemm=False, experts_fsdp_managed=False)
    apply_ep_layers(model, ep_cfg)
    for module in model.modules():
        if isinstance(module, EPNemotronHMoELayer):
            module._use_grouped_mm = True
    return model


def test_switch_off_leaves_block_forward_untouched(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_COMPACT_MOE", raising=False)
    assert not is_nemotron_compact_moe_enabled()
    apply_nemotron_h_patches()
    after_base_patch = nemotron_modeling.NemotronHBlock.forward
    assert not getattr(after_base_patch, compact_mod._PATCHED_ATTR, False)
    apply_nemotron_h_patches()
    assert nemotron_modeling.NemotronHBlock.forward is after_base_patch


def test_switch_on_installs_idempotently(restore_block_forward, monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_COMPACT_MOE", "1")
    assert is_nemotron_compact_moe_enabled()
    install_nemotron_h_compact_moe()
    installed = nemotron_modeling.NemotronHBlock.forward
    assert installed is not restore_block_forward
    assert getattr(installed, compact_mod._PATCHED_ATTR, False)
    install_nemotron_h_compact_moe()
    assert nemotron_modeling.NemotronHBlock.forward is installed


def test_compact_rmsnorm_matches_nemotron_rmsnorm_forward_and_backward():
    torch.manual_seed(23)
    norm = nemotron_modeling.NemotronHRMSNorm(_H, eps=1e-5)
    with torch.no_grad():
        nn.init.normal_(norm.weight, mean=1.0, std=0.2)
    ref_norm = copy.deepcopy(norm)
    x_ref = torch.randn(2, 16, _H, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)
    go = torch.randn_like(x_ref)

    y_ref = ref_norm(x_ref)
    y_cmp = compact_rmsnorm(x_cmp, norm.weight, norm.variance_epsilon)
    torch.testing.assert_close(y_cmp, y_ref, rtol=1e-5, atol=1e-5)
    y_ref.backward(go)
    y_cmp.backward(go)
    torch.testing.assert_close(x_cmp.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(norm.weight.grad, ref_norm.weight.grad, rtol=1e-5, atol=1e-5)


def test_compact_relu2_mlp_matches_nemotron_mlp_forward_and_backward():
    torch.manual_seed(11)
    mlp = NemotronHMLP(_tiny_config(), intermediate_size=_M_SH)
    with torch.no_grad():
        nn.init.normal_(mlp.up_proj.weight, std=0.2)
        nn.init.normal_(mlp.down_proj.weight, std=0.2)
    ref_mlp = copy.deepcopy(mlp)

    x_ref = torch.randn(2, 16, _H, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 16, _H)

    y_ref = ref_mlp(x_ref)
    y_cmp = compact_relu2_mlp(x_cmp, mlp.up_proj.weight, mlp.down_proj.weight)
    torch.testing.assert_close(y_cmp, y_ref, rtol=1e-5, atol=1e-5)

    y_ref.backward(grad_out)
    y_cmp.backward(grad_out)
    torch.testing.assert_close(x_cmp.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mlp.up_proj.weight.grad, ref_mlp.up_proj.weight.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mlp.down_proj.weight.grad, ref_mlp.down_proj.weight.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("norm_topk", [True, False])
def test_compact_tc_router_topk_matches_ep_router_and_sparse_backward(norm_topk):
    torch.manual_seed(19)
    cfg = _tiny_config(norm_topk_prob=norm_topk, n_group=1, topk_group=1)
    block = NemotronHMoE(cfg, layer_idx=0)
    with torch.no_grad():
        for p in block.parameters():
            nn.init.normal_(p, std=0.2)
        fill_release_scale_bias(block)
    ep_layer = EPNemotronHMoELayer(block, single_process_ep_config(_E, experts_fsdp_managed=False)).cpu()
    ref_layer = copy.deepcopy(ep_layer)

    flat_ref = torch.randn(24, _H, requires_grad=True)
    flat_cmp = flat_ref.detach().clone().requires_grad_(True)
    grad_w = torch.randn(24, ep_layer.top_k)

    idx_ref, w_ref = ref_layer._route_hidden_states(flat_ref)
    idx_cmp, w_cmp = compact_tc_router_topk(
        flat_cmp,
        ep_layer.gate.weight,
        ep_layer.gate.e_score_correction_bias,
        top_k=ep_layer.top_k,
        norm_topk_prob=norm_topk,
        routed_scaling_factor=ep_layer.routed_scaling_factor,
    )
    assert torch.equal(idx_cmp.sort(dim=-1).values, idx_ref.sort(dim=-1).values)
    torch.testing.assert_close(w_cmp.sort(dim=-1).values, w_ref.sort(dim=-1).values, rtol=1e-5, atol=1e-5)

    # Align order if unsorted topk tied identically; here indices match elementwise with distinct biases.
    assert torch.equal(idx_cmp, idx_ref)
    w_ref.backward(grad_w)
    w_cmp.backward(grad_w)
    torch.testing.assert_close(flat_cmp.grad, flat_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ep_layer.gate.weight.grad, ref_layer.gate.weight.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("latent", [None, 16], ids=["lightning_no_latent", "supervl_latent"])
def test_compact_moe_matches_stock_ep_layer_forward_and_all_grads(latent, monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    model = _build_ep_model(latent=latent, dtype=torch.float32)
    ref_model = copy.deepcopy(model)
    mixer = model.model.layers[0].mixer
    ref_mixer = ref_model.model.layers[0].mixer

    x_ref = torch.randn(2, 16, _H, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 16, _H)

    y_ref = ref_mixer(x_ref)
    y_cmp = run_compact_nemotron_moe(mixer, x_cmp)
    torch.testing.assert_close(y_cmp, y_ref, rtol=1e-4, atol=1e-4)

    y_ref.backward(grad_out)
    y_cmp.backward(grad_out)
    torch.testing.assert_close(x_cmp.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    for (name, p_cmp), (_, p_ref) in zip(mixer.named_parameters(), ref_mixer.named_parameters(), strict=True):
        assert p_cmp.grad is not None and p_ref.grad is not None, name
        torch.testing.assert_close(p_cmp.grad, p_ref.grad, rtol=1e-4, atol=1e-4, msg=name)


def test_compact_adjoint_moe_handles_empty_receive(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    recv_x = torch.randn(4, _H, requires_grad=True)
    sorted_weights = torch.empty(0, requires_grad=True)
    up_proj = torch.randn(_E, _H, _M, requires_grad=True)
    down_proj = torch.randn(_E, _M, _H, requires_grad=True)
    sorted_token_idx = torch.empty(0, dtype=torch.long)
    inv_map = torch.zeros((4, 3), dtype=torch.long)
    offs = torch.zeros(_E, dtype=torch.int32)

    out = compact_adjoint_moe(recv_x, sorted_weights, up_proj, down_proj, sorted_token_idx, inv_map, offs)
    assert out.shape == (4, _H) and torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert torch.equal(recv_x.grad, torch.zeros_like(recv_x))
    assert torch.equal(up_proj.grad, torch.zeros_like(up_proj))
    assert torch.equal(down_proj.grad, torch.zeros_like(down_proj))


@pytest.mark.parametrize(
    ("use_reentrant", "fits_budget", "expected_calls"),
    [
        (True, True, 1),
        (True, False, 2),
        (False, True, 2),
    ],
    ids=["reentrant_single_pass", "reentrant_budget_fallback", "non_reentrant_recompute"],
)
def test_block_single_pass_replay_and_fallbacks(
    restore_block_forward, monkeypatch, use_reentrant, fits_budget, expected_calls
):
    """Reentrant + fits runs MoE forward ONCE with exact grads and once-counted load; tight budget or non-reentrant
    recomputes cleanly with identical gradients."""
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    model_ref = _build_ep_model(latent=None, dtype=torch.float32)
    model_ref.train()

    install_nemotron_h_compact_moe()
    model_cmp = copy.deepcopy(model_ref)
    model_cmp.train()

    # Enable bias balancing on both to verify expert_load_counter counts once per step in all modes.
    model_ref.model.layers[0].mixer.enable_bias_balancing()
    model_cmp.model.layers[0].mixer.enable_bias_balancing()

    enable_scoped_gradient_checkpointing(model_ref, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    enable_scoped_gradient_checkpointing(model_cmp, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})

    # Admit CPU fp32 model through eligibility gate for deterministic CPU verification of the replay state machine.
    monkeypatch.setattr(compact_mod, "supports_compact_nemotron_moe", lambda _m, _h: True)
    monkeypatch.setattr(compact_mod, "_fits_single_pass_budget", lambda _m, _n, budget_fraction=None: fits_budget)

    calls = {"count": 0}
    orig_run = compact_mod.run_compact_nemotron_moe

    def counted_run(mixer, hidden):
        calls["count"] += 1
        return orig_run(mixer, hidden)

    monkeypatch.setattr(compact_mod, "run_compact_nemotron_moe", counted_run)

    x_ref = torch.randn(2, 16, _H, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 16, _H)

    # Stock reference runs without the compact patch on its forward by calling _STOCK_BLOCK_FORWARD directly via block.
    block_ref = model_ref.model.layers[0]
    block_cmp = model_cmp.model.layers[0]

    # Run reference unpatched: temporarily disable supports_compact_nemotron_moe for ref forward+backward.
    monkeypatch.setattr(compact_mod, "supports_compact_nemotron_moe", lambda m, _h: m is block_cmp.mixer)

    y_ref = block_ref(x_ref)
    y_ref.backward(grad_out)

    y_cmp = block_cmp(x_cmp)
    y_cmp.backward(grad_out)

    assert calls["count"] == expected_calls
    torch.testing.assert_close(y_cmp, y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_cmp.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    for (name, p_cmp), (_, p_ref) in zip(block_cmp.named_parameters(), block_ref.named_parameters(), strict=True):
        assert p_cmp.grad is not None and p_ref.grad is not None, name
        torch.testing.assert_close(p_cmp.grad, p_ref.grad, rtol=1e-4, atol=1e-4, msg=name)
    assert torch.equal(block_cmp.mixer.expert_load_counter, block_ref.mixer.expert_load_counter)


def test_eligibility_rejects_unsupported_modes():
    model = _build_ep_model(latent=None, dtype=torch.bfloat16)
    mixer = model.model.layers[0].mixer
    cpu_bf16 = torch.randn(1, 8, _H, dtype=torch.bfloat16)
    # Off CUDA -> rejected.
    assert not supports_compact_nemotron_moe(mixer, cpu_bf16)


def test_tc_router_linear_cpu_fallback_matches_fp32_linear():
    torch.manual_seed(3)
    flat = torch.randn(16, _H, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(_E, _H, dtype=torch.bfloat16, requires_grad=True)
    flat_ref = flat.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)

    out = tc_router_linear(flat, weight)
    ref = F.linear(flat_ref.float(), weight_ref.float())
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    g = torch.randn_like(out)
    out.backward(g)
    ref.backward(g)
    torch.testing.assert_close(flat.grad, flat_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(weight.grad, weight_ref.grad, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
