#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU kernel against the module it replaces: the forward bit for bit in fp32 and bf16, under
and past both caps; the input gradient against autograd through the module; a patched Mini's experts reaching the
kernel; ``HALO_FUSED_GLU=0`` reaching none; one binary for every row count."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import fused_glu, softcapped_glu
from halo.kernels.softcapped_glu import SoftcappedGlu, softcapped_silu_mul_eager
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Inkling-2-Mini's caps and expert width (config.json at fcd43a42: mlp_gate_softcap 4.0, mlp_up_softcap 25.0, whose fp32
# reciprocal is inexact, so a kernel dividing instead of multiplying by it shows).
GATE_SOFTCAP, UP_SOFTCAP, WIDTH = 4.0, 25.0, 1152
COMBINE = SoftcappedGlu(GATE_SOFTCAP, UP_SOFTCAP)
# Rows, and a scale that puts both halves past their caps.
CASES = ((1, 1.0), (333, 8.0), (4096, 40.0))


def _module():
    config = SimpleNamespace(mlp_gate_softcap=GATE_SOFTCAP, mlp_up_softcap=UP_SOFTCAP)
    return inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU(config)


def _gate_up(n: int, scale: float, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(n)
    return torch.randn(n, 2 * WIDTH, generator=generator, device="cuda", dtype=dtype) * scale


def _bit_report(got: torch.Tensor, expected: torch.Tensor) -> str:
    differ = got != expected
    gap = (got.float() - expected.float()).abs().max().item()
    return f"{int(differ.sum())} of {differ.numel()} elements differ, max gap {gap:.3e}"


def test_the_forward_is_the_modules_bit_for_bit(dtype):
    module = _module()
    for n, scale in CASES:
        gate_up = _gate_up(n, scale, dtype)
        with torch.no_grad():
            expected = module(*gate_up.chunk(2, dim=-1))
            got = COMBINE.packed(gate_up)
            leading = COMBINE.packed(gate_up.view(1, n, 2 * WIDTH))
        assert torch.equal(got, expected), f"n={n} {dtype}: {_bit_report(got, expected)}"
        assert leading.shape == (1, n, WIDTH) and torch.equal(leading[0], expected)
        assert torch.equal(softcapped_silu_mul_eager(*gate_up.chunk(2, dim=-1), GATE_SOFTCAP, UP_SOFTCAP), expected)


def test_the_gradient_matches_autograd_through_the_module(dtype, tol):
    module = _module()
    for n, scale in CASES:
        base = _gate_up(n, scale, dtype)
        weight = torch.randn(n, WIDTH, device="cuda", dtype=torch.float32)
        fused, eager = base.clone().requires_grad_(True), base.clone().requires_grad_(True)
        (COMBINE.packed(fused).float() * weight).sum().backward()
        (module(*eager.chunk(2, dim=-1)).float() * weight).sum().backward()
        rel = max_abs_rel_err(fused.grad, eager.grad)
        log(f"softcapped glu grad n={n} {dtype}: rel {rel:.3e}, {_bit_report(fused.grad, eager.grad)}")
        assert rel < tol, f"n={n} {dtype}: rel {rel:.3e}"


def test_the_mini_experts_run_the_kernel_on_cuda():
    """A patched Mini's experts reach the kernel once per ``_apply_gate`` and return upstream's output."""
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to("cuda", torch.bfloat16)
    module = next(m for m in model.modules() if type(m).__name__ == "Inkling2LoopExperts")
    gate_up = torch.randn(7, 2 * module.intermediate_dim, device="cuda", dtype=torch.bfloat16) * 8
    calls = []
    apply = softcapped_glu._SoftcappedGluFunction.apply

    def counted(*args):
        calls.append(len(args))
        return apply(*args)

    with patch.object(softcapped_glu._SoftcappedGluFunction, "apply", counted):
        out = module._apply_gate(gate_up)
    assert len(calls) == 1
    assert torch.equal(out, type(module)._apply_gate.__wrapped_upstream__(module, gate_up))


def test_the_switch_runs_the_eager_form_on_cuda():
    gate_up = _gate_up(8, 8.0, torch.bfloat16)

    def no_kernel(*_args):
        raise AssertionError("the combine reached the kernel with HALO_FUSED_GLU=0")

    with (
        patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
        patch.object(softcapped_glu._SoftcappedGluFunction, "apply", no_kernel),
    ):
        assert torch.equal(COMBINE.packed(gate_up), COMBINE.eager(*gate_up.chunk(2, dim=-1)))


def test_one_compile_serves_every_row_count():
    kernels = (softcapped_glu._softcapped_glu_fwd_kernel, softcapped_glu._softcapped_glu_bwd_kernel)

    def run(rows: int) -> None:
        gate_up = torch.randn(rows, 2 * WIDTH, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        COMBINE.packed(gate_up).float().sum().backward()

    def binaries() -> list[int]:
        return [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels]

    for kernel in kernels:
        kernel.device_caches.clear()
    run(16)
    warm = binaries()
    for rows in (1, 17, 33, 48, 1025):
        run(rows)
    assert binaries() == warm, "a row count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="softcapped_glu", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
        record_check(
            checks,
            f"the_forward_is_the_modules_bit_for_bit[{dtype}]",
            lambda: test_the_forward_is_the_modules_bit_for_bit(dtype),
        )
        record_check(
            checks,
            f"the_gradient_matches_autograd_through_the_module[{dtype}]",
            lambda: test_the_gradient_matches_autograd_through_the_module(dtype, tol),
        )
    record_check(checks, "the_mini_experts_run_the_kernel_on_cuda", test_the_mini_experts_run_the_kernel_on_cuda)
    record_check(checks, "the_switch_runs_the_eager_form_on_cuda", test_the_switch_runs_the_eager_form_on_cuda)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
