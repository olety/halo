#!/usr/bin/env python
"""Fused EP1 frozen-expert adjoint MoE (``halo/kernels/inkling2_frozen_moe.py``): Triton interpreter parity against
eager/grouped HF Inkling2LoopExperts, guard refusals, switch-off invariance, and SM89/SM90/SM100/SM103 compilation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
import triton
from peft import LoraConfig, get_peft_model
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import inkling2_frozen_moe
from halo.kernels.inkling2_frozen_moe import (
    can_use_frozen_moe_ep_layer,
    can_use_frozen_moe_hf_experts,
    inkling2_frozen_moe_enabled,
)
from halo.models.families.inkling2 import apply_inkling2_patches, install_inkling2_frozen_moe
from tests.common.inkling2 import tiny_inkling2_loop_config
from tests.common.parallelism import single_process_ep_config
from tests.common.repo import probe_findings

_MARKER = "INKLING2_FROZEN_MOE_FINDINGS:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (89, 90, 100, 103))

_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels import inkling2_frozen_moe as m
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

# Shrink block slots so small test tensors exercise multi-block histogram/scan/place paths.
m._BLOCK_SLOTS = 64
m._LANE_BITS = (m._BLOCK_SLOTS - 1).bit_length()
m._SCAN_TILE = 2

def _ref_grouped_mm(mat_a, mat_b, offs=None):
    assert mat_a.dtype == mat_b.dtype
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    parts = [mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(zip(starts, ends, strict=True))]
    return torch.cat(parts, dim=0)

F.grouped_mm = _ref_grouped_mm

def _eager_reference(tokens, experts, weights, w1, w2, g_cap, u_cap, transposed):
    n_tokens, hidden = tokens.shape
    num_experts = w1.shape[0]
    w1_l = w1.transpose(-2, -1) if transposed else w1
    w2_l = w2.transpose(-2, -1) if transposed else w2
    out = torch.zeros((n_tokens, hidden), dtype=torch.float32)
    for e in range(num_experts):
        pos = torch.where(experts == e)
        tok_idx, k_idx = pos[0], pos[1]
        if tok_idx.numel() == 0:
            continue
        x = tokens[tok_idx]
        gu = F.linear(x, w1_l[e])
        g, u = gu.chunk(2, dim=-1)
        gf, uf = g.float(), u.float()
        act = (torch.tanh(gf / g_cap) * g_cap * torch.sigmoid(gf) * torch.tanh(uf / u_cap) * u_cap).to(x.dtype)
        y = F.linear(act, w2_l[e])
        out.index_add_(0, tok_idx, (y.float() * weights[tok_idx, k_idx, None].float()))
    return out.to(tokens.dtype)

findings = []
cases = [
    # (T, H, I, E, K, dtype, transposed, req_x, req_w, broadcast_grad)
    (19, 32, 24, 8, 2, torch.float32, True, True, True, False),
    (25, 32, 24, 6, 3, torch.float32, False, True, True, False),
    (17, 32, 24, 8, 2, torch.bfloat16, True, True, True, False),
    (13, 32, 24, 8, 2, torch.float32, True, True, False, False),
    (13, 32, 24, 8, 2, torch.float32, True, False, True, False),
    (11, 32, 24, 8, 2, torch.float32, True, True, True, True),
    (0, 32, 24, 8, 2, torch.float32, True, True, True, False),
]
for idx, (t, h, inter, e, k, dtype, transposed, req_x, req_w, bcast) in enumerate(cases):
    gen = torch.Generator().manual_seed(100 + idx)
    tokens_ref = torch.randn((t, h), generator=gen, dtype=dtype)
    # Distinct expert picks per token (matches topk without replacement).
    scores = torch.randn((t, e), generator=gen)
    experts = torch.topk(scores, k, dim=-1, sorted=False).indices if t else torch.empty((0, k), dtype=torch.long)
    weights_ref = torch.rand((t, k), generator=gen, dtype=torch.float32) * 2.0
    if transposed:
        w1 = torch.randn((e, h, 2 * inter), generator=gen, dtype=dtype) * 0.2
        w2 = torch.randn((e, inter, h), generator=gen, dtype=dtype) * 0.2
    else:
        w1 = torch.randn((e, 2 * inter, h), generator=gen, dtype=dtype) * 0.2
        w2 = torch.randn((e, h, inter), generator=gen, dtype=dtype) * 0.2

    g_cap, u_cap = 4.0, 25.0
    x1 = tokens_ref.clone().requires_grad_(req_x)
    w1_in = weights_ref.clone().requires_grad_(req_w)
    out_ref = _eager_reference(x1, experts, w1_in, w1, w2, g_cap, u_cap, transposed)

    x2 = tokens_ref.clone().requires_grad_(req_x)
    w2_in = weights_ref.clone().requires_grad_(req_w)
    out_fused = m.fused_frozen_adjoint_moe(
        x2, experts, w2_in, w1, w2, gate_softcap=g_cap, up_softcap=u_cap, weights_transposed=transposed
    )

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    if not torch.allclose(out_fused, out_ref, atol=atol, rtol=rtol):
        diff = (out_fused.float() - out_ref.float()).abs().max().item() if t else 0.0
        findings.append(f"case{{idx}}_fwd:max_diff={{diff}}")

    # Verify nograd path matches too.
    with torch.no_grad():
        out_ng = m.fused_frozen_adjoint_moe(
            tokens_ref, experts, weights_ref, w1, w2, gate_softcap=g_cap, up_softcap=u_cap, weights_transposed=transposed
        )
    if not torch.allclose(out_ng, out_ref.detach(), atol=atol, rtol=rtol):
        findings.append(f"case{{idx}}_nograd_mismatch")

    if t == 0:
        out_fused.sum().backward()
        if (x2.grad is None) != (not req_x) or (w2_in.grad is None) != (not req_w):
            findings.append(f"case{{idx}}_empty_grad_presence")
        continue

    if bcast:
        out_ref.sum().backward()
        out_fused.sum().backward()
    else:
        grad_out = torch.randn((t, h), generator=gen, dtype=dtype)
        out_ref.backward(grad_out)
        out_fused.backward(grad_out)

    if req_x:
        if x2.grad is None or not torch.allclose(x2.grad, x1.grad, atol=atol, rtol=rtol):
            diff = (x2.grad.float() - x1.grad.float()).abs().max().item() if x2.grad is not None else -1.0
            findings.append(f"case{{idx}}_dx:max_diff={{diff}}")
    elif x2.grad is not None:
        findings.append(f"case{{idx}}_unexpected_dx")

    if req_w:
        # bf16 dot product over width=24 can drift slightly due to matmul rounding order.
        w_tol = 1e-4 if dtype == torch.float32 else 5e-2
        if w2_in.grad is None or not torch.allclose(w2_in.grad, w1_in.grad, atol=w_tol, rtol=w_tol):
            diff = (w2_in.grad - w1_in.grad).abs().max().item() if w2_in.grad is not None else -1.0
            findings.append(f"case{{idx}}_dw:max_diff={{diff}}")
    elif w2_in.grad is not None:
        findings.append(f"case{{idx}}_unexpected_dw")

    # Stage B (skip_output) and Stage C (RecomputeScope cache_slot) must produce bit-identical grads and 0 GEMMs in Pass 2.
    if not bcast:
        slot = {{}}
        with torch.no_grad():
            out_p1 = m.fused_frozen_adjoint_moe(
                tokens_ref, experts, weights_ref, w1, w2, gate_softcap=g_cap, up_softcap=u_cap,
                weights_transposed=transposed, cache_slot=slot,
            )
        if "state" not in slot:
            findings.append(f"case{{idx}}_cache_not_populated")
        if not torch.equal(out_p1, out_fused.detach()):
            findings.append(f"case{{idx}}_cache_p1_output_drift")
        x3 = tokens_ref.clone().requires_grad_(req_x)
        w3_in = weights_ref.clone().requires_grad_(req_w)
        gemm_calls = [0]
        orig_gmm = F.grouped_mm
        def _counting_gmm(*a, **kw):
            gemm_calls[0] += 1
            return orig_gmm(*a, **kw)
        F.grouped_mm = _counting_gmm
        try:
            out_p2 = m.fused_frozen_adjoint_moe(
                x3, experts, w3_in, w1, w2, gate_softcap=g_cap, up_softcap=u_cap,
                weights_transposed=transposed, skip_output=True, cache_slot=slot,
            )
            p2_fwd_gemms = gemm_calls[0]
            out_p2.backward(grad_out)
        finally:
            F.grouped_mm = orig_gmm
        if p2_fwd_gemms != 0:
            findings.append(f"case{{idx}}_cache_p2_ran_{{p2_fwd_gemms}}_gemms")
        if "state" in slot:
            findings.append(f"case{{idx}}_cache_not_popped")
        if req_x and not torch.equal(x3.grad, x2.grad):
            findings.append(f"case{{idx}}_cache_dx_not_bit_exact")
        if req_w and not torch.equal(w3_in.grad, w2_in.grad):
            findings.append(f"case{{idx}}_cache_dw_not_bit_exact")

print({_MARKER!r} + "|".join(findings))
"""

_FULL_LOOPED_GC_PROBE = f"""
import copy
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_INKLING2_FROZEN_MOE"] = "1"
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import inkling2_frozen_moe as m
from halo.models.families import inkling2 as ink_fam
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.inkling2 import tiny_inkling2_loop_config
from tests.common.parallelism import single_process_ep_config

m._BLOCK_SLOTS = 64
m._LANE_BITS = (m._BLOCK_SLOTS - 1).bit_length()
m._SCAN_TILE = 2

gemm_calls = [0]
def _ref_grouped_mm(mat_a, mat_b, offs=None):
    gemm_calls[0] += 1
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(zip(starts, ends, strict=True))], dim=0)

F.grouped_mm = _ref_grouped_mm

def _cpu_can_use(layer, tokens, experts, output_dtype, recv_counts):
    if output_dtype != tokens.dtype or tokens.dtype not in (torch.bfloat16, torch.float32):
        return False
    if layer.ep_size != 1 or layer.expert_tp_size != 1 or recv_counts is not None:
        return False
    w1, w2 = layer.gate_up_proj, layer.down_proj
    return not (w1.requires_grad or w2.requires_grad)

m.can_use_frozen_moe_ep_layer = _cpu_can_use
ink_fam.can_use_frozen_moe_ep_layer = _cpu_can_use

ink_fam.apply_inkling2_patches()
findings = []

for dtype, use_reentrant in ((torch.float32, True), (torch.bfloat16, True), (torch.bfloat16, False)):
    torch.manual_seed(7)
    hf_raw = loop_modeling.Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()).to(dtype)
    ep_raw = copy.deepcopy(hf_raw)
    ep_raw = apply_ep_layers(ep_raw, single_process_ep_config())
    lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0,
        target_modules=r".*language_model\\.layers\\.\\d+\\.self_attn\\.(q_proj|o_proj)\\.linear",
    )
    for raw in (hf_raw, ep_raw):
        for p in raw.parameters():
            p.requires_grad = False
    torch.manual_seed(11)
    hf_model = get_peft_model(hf_raw, lora_cfg).to(dtype)
    torch.manual_seed(11)
    ep_model = get_peft_model(ep_raw, lora_cfg).to(dtype)
    enable_scoped_gradient_checkpointing(hf_model, gradient_checkpointing_kwargs={{"use_reentrant": use_reentrant}})
    enable_scoped_gradient_checkpointing(ep_model, gradient_checkpointing_kwargs={{"use_reentrant": use_reentrant}})
    ink_fam.install_inkling2_frozen_moe(ep_model)
    input_ids = torch.randint(0, 200, (1, 12))

    # Reference: stock HF Inkling2LoopExperts (fp32 weighted accumulation, matching H200 grouped path)
    m._FROZEN_MOE_ENABLED = False
    for p in hf_model.parameters():
        p.grad = None
    loss_ref = hf_model(input_ids=input_ids, labels=input_ids).loss
    loss_ref.backward()
    grads_ref = {{n: p.grad.detach().clone() for n, p in hf_model.named_parameters() if p.requires_grad}}

    # Stage A only (no tail skip, no recompute cache)
    orig_skip = ink_fam._can_skip_mlp_output_on_recompute
    orig_cache = m._can_cache_recompute_state
    m._FROZEN_MOE_ENABLED = True
    ink_fam._can_skip_mlp_output_on_recompute = lambda *a, **k: False
    m._can_cache_recompute_state = lambda *a, **k: False
    for p in ep_model.parameters():
        p.grad = None
    gemm_calls[0] = 0
    loss_a = ep_model(input_ids=input_ids, labels=input_ids).loss
    loss_a.backward()
    gemms_a = gemm_calls[0]
    grads_a = {{n: p.grad.detach().clone() for n, p in ep_model.named_parameters() if p.requires_grad}}

    # Full Stage A + B + C (tail skip + RecomputeScope cache on reentrant; tail skip on non-reentrant)
    ink_fam._can_skip_mlp_output_on_recompute = orig_skip
    m._can_cache_recompute_state = orig_cache
    for p in ep_model.parameters():
        p.grad = None
    gemm_calls[0] = 0
    loss_abc = ep_model(input_ids=input_ids, labels=input_ids).loss
    loss_abc.backward()
    gemms_abc = gemm_calls[0]
    grads_abc = {{n: p.grad.detach().clone() for n, p in ep_model.named_parameters() if p.requires_grad}}

    tag = f"{{dtype}}_reentrant={{use_reentrant}}"
    # Reentrant Stage C cuts 6 GEMMs/call -> 4 GEMMs/call; non-reentrant Stage B cuts 6 -> 5 GEMMs/call.
    expected_gemms = (gemms_a * 4) // 6 if use_reentrant else (gemms_a * 5) // 6
    if gemms_abc != expected_gemms:
        findings.append(f"{{tag}}_gemms={{gemms_abc}}_expected={{expected_gemms}}")
    if loss_abc.item() != loss_a.item():
        findings.append(f"{{tag}}_abc_vs_a_loss_drift")
    for n, ga in grads_a.items():
        if not torch.equal(grads_abc[n], ga):
            findings.append(f"{{tag}}_abc_vs_a_not_bit_exact_{{n}}")
    l_tol = 1e-4 if dtype == torch.float32 else 5e-3
    l_rel = abs(loss_abc.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    if l_rel > l_tol:
        findings.append(f"{{tag}}_loss_rel={{l_rel:.2e}}")
    cos_min = 0.99999 if dtype == torch.float32 else 0.98
    rel_max = 1e-3 if dtype == torch.float32 else 0.25
    for n, gr in grads_ref.items():
        if gr.abs().sum() == 0:
            continue
        gf = grads_abc[n]
        cos = F.cosine_similarity(gf.float().reshape(1, -1), gr.float().reshape(1, -1)).item()
        rel = ((gf.float() - gr.float()).norm() / gr.float().norm().clamp(min=1e-4)).item()
        if cos < cos_min or rel > rel_max:
            findings.append(f"{{tag}}_grad_{{n}}=rel:{{rel:.2e}},cos:{{cos:.6f}}")

print({_MARKER!r} + "|".join(findings))
"""


def test_switch_is_off_by_default_and_leaves_models_untouched():
    assert not inkling2_frozen_moe_enabled()
    orig_experts_fwd = loop_modeling.Inkling2LoopExperts.forward
    apply_inkling2_patches()
    assert loop_modeling.Inkling2LoopExperts.forward is orig_experts_fwd

    model = loop_modeling.Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()).to(torch.bfloat16)
    model = apply_ep_layers(model, single_process_ep_config())
    mlp = model.model.language_model.layers[0].mlp
    orig_compute = mlp._compute_experts
    assert install_inkling2_frozen_moe(model) == 0
    assert "_compute_experts" not in mlp.__dict__
    assert mlp._compute_experts == orig_compute


def test_triton_interpreter_forward_and_adjoint_backward_match_eager():
    assert probe_findings(_INTERPRET_PROBE, _MARKER) == []


def test_full_looped_gc_recompute_cache_and_tail_skip_match_base():
    assert probe_findings(_FULL_LOOPED_GC_PROBE, _MARKER) == []


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _fake_cuda(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_subclass(_FakeCudaTensor)


def _dummy_ep_layer(*, w1_req_grad=False, w2_req_grad=False, ep_size=1, etp_size=1, use_gg=True, lora=frozenset()):
    act_fn = SimpleNamespace(gate_softcap=SimpleNamespace(softcap=4.0), up_softcap=SimpleNamespace(softcap=25.0))
    return SimpleNamespace(
        ep_size=ep_size,
        expert_tp_size=etp_size,
        ep_config=SimpleNamespace(use_grouped_gemm=use_gg),
        _lowp=None,
        has_frozen_banks=False,
        _expert_lora_attrs=lora,
        _expert_adapters_enabled=True,
        gate_up_proj=torch.nn.Parameter(torch.zeros((8, 64, 64), dtype=torch.bfloat16), requires_grad=w1_req_grad),
        down_proj=torch.nn.Parameter(torch.zeros((8, 32, 64), dtype=torch.bfloat16), requires_grad=w2_req_grad),
        act_fn=act_fn,
    )


def test_ep_layer_guards_reject_unsupported_configurations(monkeypatch):
    monkeypatch.setattr(inkling2_frozen_moe, "supports_cuda_grouped_mm", lambda _dev: True)
    toks = _fake_cuda(torch.zeros((4, 64), dtype=torch.bfloat16))
    exps = torch.zeros((4, 2), dtype=torch.long)

    ok = _dummy_ep_layer()
    assert can_use_frozen_moe_ep_layer(ok, toks, exps, torch.bfloat16, None)

    # Every refusal condition must return False.
    assert not can_use_frozen_moe_ep_layer(ok, torch.zeros((4, 64), dtype=torch.bfloat16), exps, torch.bfloat16, None)
    assert not can_use_frozen_moe_ep_layer(ok, toks, exps, torch.float32, None)
    assert not can_use_frozen_moe_ep_layer(_dummy_ep_layer(w1_req_grad=True), toks, exps, torch.bfloat16, None)
    assert not can_use_frozen_moe_ep_layer(_dummy_ep_layer(w2_req_grad=True), toks, exps, torch.bfloat16, None)
    assert not can_use_frozen_moe_ep_layer(_dummy_ep_layer(ep_size=2), toks, exps, torch.bfloat16, None)
    assert not can_use_frozen_moe_ep_layer(_dummy_ep_layer(etp_size=2), toks, exps, torch.bfloat16, None)
    assert not can_use_frozen_moe_ep_layer(_dummy_ep_layer(use_gg=False), toks, exps, torch.bfloat16, None)
    assert not can_use_frozen_moe_ep_layer(
        _dummy_ep_layer(lora=frozenset({"down_proj"})), toks, exps, torch.bfloat16, None
    )
    assert not can_use_frozen_moe_ep_layer(ok, toks, exps, torch.bfloat16, (1,) * 8)

    bad_width = _dummy_ep_layer()
    bad_width.gate_up_proj = torch.nn.Parameter(torch.zeros((8, 60, 64), dtype=torch.bfloat16), requires_grad=False)
    assert not can_use_frozen_moe_ep_layer(
        bad_width, _fake_cuda(torch.zeros((4, 60), dtype=torch.bfloat16)), exps, torch.bfloat16, None
    )


def test_hf_experts_guards_reject_unsupported_configurations(monkeypatch):
    monkeypatch.setattr(inkling2_frozen_moe, "supports_cuda_grouped_mm", lambda _dev: True)
    toks = _fake_cuda(torch.zeros((4, 64), dtype=torch.bfloat16))
    exps = torch.zeros((4, 2), dtype=torch.long)

    def _hf_mod(**overrides):
        base = {
            "_is_expert_parallel": False,
            "has_bias": False,
            "has_post_expert_norm": False,
            "has_gate": True,
            "is_concatenated": True,
            "is_transposed": False,
            "gate_up_proj": torch.nn.Parameter(torch.zeros((8, 64, 64), dtype=torch.bfloat16), requires_grad=False),
            "down_proj": torch.nn.Parameter(torch.zeros((8, 64, 32), dtype=torch.bfloat16), requires_grad=False),
            "act_fn": SimpleNamespace(
                gate_softcap=SimpleNamespace(softcap=4.0), up_softcap=SimpleNamespace(softcap=25.0)
            ),
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    assert can_use_frozen_moe_hf_experts(_hf_mod(), toks, exps)
    assert not can_use_frozen_moe_hf_experts(_hf_mod(_is_expert_parallel=True), toks, exps)
    assert not can_use_frozen_moe_hf_experts(_hf_mod(has_bias=True), toks, exps)
    assert not can_use_frozen_moe_hf_experts(
        _hf_mod(gate_up_proj=torch.nn.Parameter(torch.zeros((8, 64, 64), dtype=torch.bfloat16), requires_grad=True)),
        toks,
        exps,
    )


def test_install_on_ep_model_is_idempotent_and_runs_fallback_on_cpu(monkeypatch):
    monkeypatch.setattr(inkling2_frozen_moe, "_FROZEN_MOE_ENABLED", True)
    apply_inkling2_patches()
    model = loop_modeling.Inkling2LoopForConditionalGeneration(tiny_inkling2_loop_config()).to(torch.bfloat16)
    model = apply_ep_layers(model, single_process_ep_config())
    for p in model.parameters():
        p.requires_grad = False
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|o_proj)\.linear",
    )
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    n_layers = tiny_inkling2_loop_config().text_config.num_hidden_layers
    assert install_inkling2_frozen_moe(model) == n_layers
    assert install_inkling2_frozen_moe(model) == 0

    input_ids = torch.randint(0, 500, (1, 16))
    loss = model(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)


def test_recompute_cache_headroom_guard_caps_large_token_counts(monkeypatch):
    # Simulate a 141 GiB H200 holding 49 GiB of weights: 1k-8k cache freely, 32k declines so eager head never OOMs.
    h200_bytes = 141 * 2**30
    weights_bytes = 49 * 2**30
    monkeypatch.setitem(inkling2_frozen_moe._device_total_mem_bytes, 0, h200_bytes)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx=0: weights_bytes)

    class _FakeCudaDeviceTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

    small_gu = torch.empty((1024 * 8, 2304), dtype=torch.bfloat16).as_subclass(_FakeCudaDeviceTensor)
    huge_gu = torch.empty((1, 1), dtype=torch.bfloat16).as_subclass(_FakeCudaDeviceTensor)
    assert inkling2_frozen_moe._can_cache_recompute_state(small_gu, 1024)
    assert inkling2_frozen_moe._can_cache_recompute_state(small_gu, 8192)
    assert not inkling2_frozen_moe._can_cache_recompute_state(huge_gu, 20480)
    assert not inkling2_frozen_moe._can_cache_recompute_state(huge_gu, 32768)


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
def test_all_triton_kernels_compile_for_sm89_sm90_sm100_sm103(target):
    top_k, e_pad = 8, 128
    k_pad = triton.next_power_of_2(top_k)
    rows = inkling2_frozen_moe._BLOCK_SLOTS // k_pad
    route_block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}

    specs = (
        (
            inkling2_frozen_moe._route_histogram_kernel,
            {"experts_ptr": "*i64", "hist_ptr": "*i32", "n_rows": "i32", "n_local": "i32"},
            route_block,
        ),
        (
            inkling2_frozen_moe._route_scan_kernel,
            {"hist_ptr": "*i32", "offs_ptr": "*i32", "shift_ptr": "*i32", "n_blocks": "i32", "n_local": "i32"},
            {"E_PAD": e_pad, "CHUNK": max(1, inkling2_frozen_moe._SCAN_TILE // e_pad)},
        ),
        (
            inkling2_frozen_moe._route_place_kernel,
            {
                "experts_ptr": "*i64",
                "weights_ptr": "*fp32",
                "shift_ptr": "*i32",
                "sorted_weight_ptr": "*fp32",
                "sorted_slot_ptr": "*i32",
                "inv_map_ptr": "*i32",
                "n_rows": "i32",
                "n_local": "i32",
                "n_valid": "i32",
            },
            {**route_block, "LANE_BITS": inkling2_frozen_moe._LANE_BITS},
        ),
        (
            inkling2_frozen_moe._gather_rows_kernel,
            {
                "src_ptr": "*bf16",
                "sorted_slot_ptr": "*i32",
                "out_ptr": "*bf16",
                "n_rows": "i32",
                "hidden": "i32",
                "stride_src_row": "i32",
            },
            {"TOP_K": top_k, "BLOCK_H": inkling2_frozen_moe._GATHER_BLOCK_H, "ROWS": inkling2_frozen_moe._GATHER_ROWS},
        ),
        (
            inkling2_frozen_moe._softcapped_swiglu_fwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "out_ptr": "*bf16",
                "n_rows": "i32",
                "width": "i32",
                "stride_gu": "i32",
                "g_cap": "fp32",
                "u_cap": "fp32",
            },
            {"BLOCK_N": inkling2_frozen_moe._SWIGLU_FWD_BLOCK_N, "ROWS": inkling2_frozen_moe._SWIGLU_FWD_ROWS},
        ),
        (
            inkling2_frozen_moe._unpermute_reduce_kernel,
            {
                "src_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "inv_map_ptr": "*i32",
                "out_ptr": "*bf16",
                "n_src": "i32",
                "hidden": "i32",
            },
            {"TOP_K": top_k, "HAS_WEIGHT": True, "BLOCK_H": inkling2_frozen_moe._REDUCE_BLOCK_H},
        ),
        (
            inkling2_frozen_moe._adjoint_softcapped_swiglu_bwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "u_ptr": "*bf16",
                "weights_ptr": "*fp32",
                "sorted_slot_ptr": "*i32",
                "dgate_up_ptr": "*bf16",
                "grad_weights_ptr": "*fp32",
                "n_rows": "i32",
                "width": "i32",
                "stride_gu": "i32",
                "g_cap": "fp32",
                "u_cap": "fp32",
            },
            {
                "COMPUTE_XGRAD": True,
                "COMPUTE_WGRAD": True,
                "ROUND_ACT_BF16": True,
                "BLOCK_N": inkling2_frozen_moe._SWIGLU_BWD_BLOCK_N,
            },
        ),
    )
    for kernel, sig, constexprs in specs:
        full_sig = {name: ("constexpr" if name in constexprs else sig[name]) for name in kernel.arg_names}
        asm = triton.compile(ASTSource(fn=kernel, signature=full_sig, constexprs=constexprs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} failed to compile for sm_{target.arch}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
