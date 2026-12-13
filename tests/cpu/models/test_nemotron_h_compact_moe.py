#!/usr/bin/env python
"""Compact Nemotron-H MoE kernels and single-pass replay: forward/backward parity for ``compact_adjoint_moe``,
``fused_nemotron_router``, ``collapsed_shared_mlp_add``, empty-receive safety, and ``SinglePassReplay``."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMLP, NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_h_moe import compact_adjoint_moe
from halo.kernels.nemotron_mamba_scan import collapsed_shared_mlp_add, fused_nemotron_router
from halo.models.nemotron_h_compact_moe import SinglePassReplay
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import fill_release_scale_bias
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

_E = TINY_NEMOTRON_H_CONFIG["n_routed_experts"]
_H = TINY_NEMOTRON_H_CONFIG["hidden_size"]
_M = TINY_NEMOTRON_H_CONFIG["moe_intermediate_size"]
_M_SH = TINY_NEMOTRON_H_CONFIG["moe_shared_expert_intermediate_size"]


def _tiny_config(**overrides) -> NemotronHConfig:
    return NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "layers_block_type": ["moe"], **overrides})


def test_collapsed_shared_mlp_add_matches_nemotron_mlp_forward_and_backward():
    torch.manual_seed(11)
    mlp = NemotronHMLP(_tiny_config(), intermediate_size=_M_SH)
    with torch.no_grad():
        nn.init.normal_(mlp.up_proj.weight, std=0.2)
        nn.init.normal_(mlp.down_proj.weight, std=0.2)
    ref_mlp = copy.deepcopy(mlp)

    x_ref = torch.randn(2, 16, _H, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)
    res_ref = torch.randn(2, 16, _H, requires_grad=True)
    res_cmp = res_ref.detach().clone().requires_grad_(True)
    routed_ref = torch.randn(2, 16, _H, requires_grad=True)
    routed_cmp = routed_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 16, _H)

    y_ref = ref_mlp(x_ref) + res_ref + routed_ref
    y_cmp = collapsed_shared_mlp_add(x_cmp, mlp.up_proj.weight, mlp.down_proj.weight, res_cmp, routed_cmp)
    torch.testing.assert_close(y_cmp, y_ref, rtol=1e-5, atol=1e-5)

    y_ref.backward(grad_out)
    y_cmp.backward(grad_out)
    torch.testing.assert_close(x_cmp.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(res_cmp.grad, res_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(routed_cmp.grad, routed_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mlp.up_proj.weight.grad, ref_mlp.up_proj.weight.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mlp.down_proj.weight.grad, ref_mlp.down_proj.weight.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("norm_topk", [True, False])
def test_fused_nemotron_router_matches_ep_router_and_sparse_backward(norm_topk):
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
    idx_cmp, w_cmp = fused_nemotron_router(
        flat_cmp,
        ep_layer.gate.weight,
        ep_layer.gate.e_score_correction_bias,
        top_k=ep_layer.top_k,
        norm_topk_prob=norm_topk,
        routed_scaling_factor=ep_layer.routed_scaling_factor,
    )
    assert torch.equal(idx_cmp, idx_ref)
    torch.testing.assert_close(w_cmp, w_ref, rtol=1e-5, atol=1e-5)

    w_ref.backward(grad_w)
    w_cmp.backward(grad_w)
    torch.testing.assert_close(flat_cmp.grad, flat_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ep_layer.gate.weight.grad, ref_layer.gate.weight.grad, rtol=1e-5, atol=1e-5)


def test_compact_adjoint_moe_matches_stock_ep_experts_and_handles_empty(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(7)
    recv_x = torch.randn(12, _H)
    up_proj = torch.randn(_E, _H, _M) * 0.15
    down_proj = torch.randn(_E, _M, _H) * 0.15
    topk_idx = torch.randint(0, _E, (12, 2))
    topk_w = torch.rand(12, 2)
    grad_out = torch.randn(12, _H)

    # Reference eager expert compute
    rx_ref = recv_x.clone().requires_grad_(True)
    tw_ref = topk_w.clone().requires_grad_(True)
    up_ref = up_proj.clone().requires_grad_(True)
    dn_ref = down_proj.clone().requires_grad_(True)
    y_ref = torch.zeros_like(rx_ref)
    for e in range(_E):
        pos = topk_idx == e
        if pos.any():
            rows, cols = pos.nonzero(as_tuple=True)
            h = rx_ref[rows] @ up_ref[e]
            a = torch.relu(h).square()
            o = a @ dn_ref[e]
            y_ref = y_ref.index_add(0, rows, o * tw_ref[rows, cols].unsqueeze(-1))
    y_ref.backward(grad_out)

    rx_cmp = recv_x.clone().requires_grad_(True)
    tw_cmp = topk_w.clone().requires_grad_(True)
    up_cmp = up_proj.clone().requires_grad_(True)
    dn_cmp = down_proj.clone().requires_grad_(True)
    s_idx, s_w, _, offs, inv_map = sort_routing_by_expert(topk_idx, tw_cmp, _E, None)
    y_cmp = compact_adjoint_moe(rx_cmp, s_w, up_cmp, dn_cmp, s_idx, inv_map, offs)
    y_cmp.backward(grad_out)

    torch.testing.assert_close(y_cmp, y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(rx_cmp.grad, rx_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(tw_cmp.grad, tw_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(up_cmp.grad, up_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dn_cmp.grad, dn_ref.grad, rtol=1e-4, atol=1e-4)

    # Empty receive returns zero output and zero grads cleanly.
    ex = torch.randn(4, _H, requires_grad=True)
    ew = torch.empty(0, requires_grad=True)
    eu = torch.randn(_E, _H, _M, requires_grad=True)
    ed = torch.randn(_E, _M, _H, requires_grad=True)
    out = compact_adjoint_moe(
        ex,
        ew,
        eu,
        ed,
        torch.empty(0, dtype=torch.long),
        torch.zeros((4, 2), dtype=torch.long),
        torch.zeros(_E, dtype=torch.int32),
    )
    assert out.shape == (4, _H) and torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert torch.equal(ex.grad, torch.zeros_like(ex))
    assert torch.equal(eu.grad, torch.zeros_like(eu))
    assert torch.equal(ed.grad, torch.zeros_like(ed))


def test_single_pass_replay_forwards_grad_and_clears_box():
    w = nn.Parameter(torch.randn(4, 4))
    x = torch.randn(2, 4, requires_grad=True)
    leaf = x.detach().requires_grad_(True)
    mixed = leaf @ w
    box = [leaf, mixed]
    out = SinglePassReplay.apply(x, box)
    out.sum().backward()
    assert box == []
    assert x.grad is not None and w.grad is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
