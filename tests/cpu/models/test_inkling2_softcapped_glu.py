"""Inkling 2's softcapped SwiGLU kernel (halo/kernels/softcapped_glu.py), off CUDA: the resolver takes each family's
module with its caps and nothing that computes otherwise, the eager form is the module's bit for bit, and a patched
model's experts latch the combine when they are built and run upstream's activation unchanged on CPU."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.softcapped_glu import SoftcappedGlu, resolve_softcapped_glu, softcapped_silu_mul_eager
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Inkling-2-Mini's caps (config.json at fcd43a42).
CAPS = SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
SWIGLU_CLASSES = (inkling2_modeling.Inkling2SoftcappedSwiGLU, inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU)
EXPERTS_CLASSES = (inkling2_modeling.Inkling2Experts, inkling2_loop_modeling.Inkling2LoopExperts)


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()


@pytest.mark.parametrize("swiglu", SWIGLU_CLASSES, ids=["inkling2", "inkling2_loop"])
def test_the_resolver_takes_each_familys_module_with_its_caps(swiglu):
    combine = resolve_softcapped_glu(swiglu(CAPS))
    assert combine == SoftcappedGlu(4.0, 25.0)
    # torch divides by a Python number on CUDA as a product with its fp32 reciprocal; 1/25 is inexact in fp32.
    assert combine.up_inv == float(np.float32(1.0) / np.float32(25.0)) != 1 / 25
    assert combine.gate_inv == 0.25


def test_the_resolver_refuses_what_computes_otherwise():
    class Scaled(inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU):
        def forward(self, gate, up):
            return super().forward(gate, up) * 1.001

    class Broken(inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU):
        def forward(self, gate, up):
            raise RuntimeError("no forward")

    assert resolve_softcapped_glu(Scaled(CAPS)) is None
    assert resolve_softcapped_glu(Broken(CAPS)) is None
    assert resolve_softcapped_glu(nn.SiLU()) is None
    uncapped = SimpleNamespace(mlp_gate_softcap=0.0, mlp_up_softcap=25.0)
    assert resolve_softcapped_glu(inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU(uncapped)) is None


def test_the_eager_form_is_the_modules_bit_for_bit_in_every_dtype():
    module = inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU(CAPS)
    generator = torch.Generator().manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16, torch.float64):
        gate, up = (torch.randn(64, 48, generator=generator).to(dtype) * 30 for _ in range(2))
        assert torch.equal(softcapped_silu_mul_eager(gate, up, 4.0, 25.0), module(gate, up)), dtype


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_each_experts_module_latches_the_combine_and_runs_upstream_off_cuda(family):
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    experts = [module for module in model.modules() if isinstance(module, EXPERTS_CLASSES)]
    assert experts, "premise: the tiny model has routed experts"
    generator = torch.Generator().manual_seed(1)
    for module in experts:
        caps = (module.act_fn.gate_softcap.softcap, module.act_fn.up_softcap.softcap)
        assert module._halo_softcapped_glu_combine == SoftcappedGlu(*caps)
        gate_up = torch.randn(5, 2 * module.intermediate_dim, generator=generator) * 8
        upstream = type(module)._apply_gate.__wrapped_upstream__(module, gate_up)
        assert torch.equal(module._apply_gate(gate_up), upstream)
        assert torch.equal(upstream, softcapped_silu_mul_eager(*gate_up.chunk(2, dim=-1), *caps))


def test_an_experts_module_without_a_latch_runs_upstream():
    """A module built before the patch holds no latch: upstream's activation, no error."""
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    module = next(module for module in model.modules() if isinstance(module, EXPERTS_CLASSES))
    del module.__dict__["_halo_softcapped_glu_combine"]
    gate_up = torch.randn(3, 2 * module.intermediate_dim)
    assert torch.equal(module._apply_gate(gate_up), type(module)._apply_gate.__wrapped_upstream__(module, gate_up))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
