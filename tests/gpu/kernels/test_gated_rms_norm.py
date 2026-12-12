#!/usr/bin/env python
"""The fused gated RMS norm against transformers' eager NemotronHRMSNormGated at the release's Mamba width: output and
the gradients of x, the gate and the weight, with the gate a strided view of ``in_proj``'s output as the mixer splits
it, both output dtypes, the patched route, negative controls the comparison must catch, bitwise repeats, and no
compile after the warm-up in the release's Mamba block. The block norm (NemotronHRMSNorm, the weight in fp32) against
its eager forward at the release's and Lightning's hidden widths, and its patched route."""

import functools
import math
import os
from unittest import mock

import torch
import triton
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import gated_rms_norm as norm_module
from halo.kernels.gated_rms_norm import gated_rms_norm
from halo.models.families import nemotron_h
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
_EAGER_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
_EAGER_BLOCK_FORWARD = nemotron_modeling.NemotronHRMSNorm.forward
# fp32 against fp32: the kernel and eager sum the same squares in a different order.
_FP32_TOL = 1e-5
# A bf16 output or gradient: one bf16 rounding of an fp32 value that differs in its last bits can flip a tie.
_BF16_TOL = 1e-3
_BF16_GRAD_TOL = 1e-2
# What a wrong norm must miss the same bound by.
_CONTROL_MARGIN = 10.0
_DOCUMENTS = (300, 37, 128, 572)


def _width() -> tuple[int, int, list[int]]:
    """The norm's width, its group, and the split of ``in_proj``'s output into gate, conv input and dt."""
    config = NEMOTRON_H_RELEASE_TEXT_CONFIG
    width = config["mamba_num_heads"] * config["mamba_head_dim"]
    conv = width + 2 * config["n_groups"] * config["ssm_state_size"]
    return width, width // config["n_groups"], [width, conv, config["mamba_num_heads"]]


def _inputs(batch: int, length: int, weight_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """The scan's fp32 output, ``in_proj``'s bf16 output the gate is split from, and the norm's weight."""
    width, _, split = _width()
    generator = torch.Generator(device="cuda").manual_seed(_SEED)
    return {
        "hidden_states": torch.randn(batch, length, width, device="cuda", generator=generator),
        "projected": torch.randn(batch, length, sum(split), device="cuda", generator=generator).bfloat16(),
        "weight": (1.0 + 0.1 * torch.randn(width, device="cuda", generator=generator)).to(weight_dtype),
    }


def _eager(hidden_states, gate, weight, out_dtype):
    width, group, _ = _width()
    norm = nemotron_modeling.NemotronHRMSNormGated(width, group_size=group, eps=_eps())
    norm.weight = weight
    out = _EAGER_FORWARD(norm, hidden_states, gate)
    return out if out_dtype is None else out.to(out_dtype)


def _fused(hidden_states, gate, weight, out_dtype, eps=None, group_size=None):
    _, group, _ = _width()
    return gated_rms_norm(
        hidden_states,
        weight,
        gate,
        group_size=group if group_size is None else group_size,
        eps=_eps() if eps is None else eps,
        out_dtype=out_dtype,
    )


def _eps() -> float:
    return NEMOTRON_H_RELEASE_TEXT_CONFIG.get("layer_norm_epsilon", 1e-5)


def _vjp(norm, tensors: dict, out_dtype) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    _, _, split = _width()
    leaves = {name: tensor.detach().clone().requires_grad_(True) for name, tensor in tensors.items()}
    gate = leaves["projected"].split(split, dim=-1)[0]
    weight = torch.nn.Parameter(leaves["weight"]) if norm is _eager else leaves["weight"]
    out = norm(leaves["hidden_states"], gate, weight, out_dtype)
    grad_out = torch.randn(out.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(_SEED))
    targets = [leaves["hidden_states"], leaves["projected"], weight]
    grads = torch.autograd.grad(out, targets, grad_out.to(out.dtype))
    return out.detach(), dict(zip(("hidden_states", "projected", "weight"), grads, strict=True))


def _excess(value: torch.Tensor, reference: torch.Tensor, tolerance: float) -> float:
    """The error over its tolerance; a non-finite error counts as infinite, so a NaN cannot slip past a max."""
    error = fro_rel_err(value.float(), reference.float())
    return error / tolerance if math.isfinite(error) else math.inf


def _worst_excess(tensors: dict, out_dtype, fused) -> float:
    out, grads = _vjp(fused, tensors, out_dtype)
    ref_out, ref_grads = _vjp(_eager, tensors, out_dtype)
    excess = _excess(out, ref_out, _FP32_TOL if out.dtype == torch.float32 else _BF16_TOL)
    for name, grad in grads.items():
        tolerance = _FP32_TOL if grad.dtype == torch.float32 else _BF16_GRAD_TOL
        excess = max(excess, _excess(grad, ref_grads[name], tolerance))
    return excess


def test_the_fused_norm_matches_eager(batch: int, length: int, weight_dtype: torch.dtype, out_dtype) -> None:
    excess = _worst_excess(_inputs(batch, length, weight_dtype), out_dtype, _fused)
    log(f"  b{batch} L{length} weight {weight_dtype} out {out_dtype}: worst error / tolerance {excess:.3f}")
    assert excess <= 1.0, f"an output or gradient exceeded its tolerance {excess:.2f}x"


def test_the_patched_norm_runs_the_kernel_in_the_gates_dtype() -> None:
    """What the patched mixer calls: the fused kernel for a CUDA row, its output in the gate's dtype and equal to
    eager's output cast there, as the mixer casts it for ``out_proj``."""
    nemotron_h.apply_nemotron_h_patches()
    width, group, split = _width()
    tensors = _inputs(1, 1037, torch.bfloat16)
    norm = nemotron_modeling.NemotronHRMSNormGated(width, group_size=group, eps=_eps()).cuda().bfloat16()
    gate = tensors["projected"].split(split, dim=-1)[0]
    with mock.patch.object(nemotron_h, "gated_rms_norm", wraps=gated_rms_norm) as kernel, torch.no_grad():
        out = norm(tensors["hidden_states"], gate)
        eager = _EAGER_FORWARD(norm, tensors["hidden_states"], gate).to(gate.dtype)
    assert kernel.call_count == 1
    assert out.dtype == gate.dtype, out.dtype
    assert _excess(out, eager, _BF16_TOL) <= 1.0


def test_negative_controls_fail_the_comparison() -> None:
    _, group, _ = _width()
    tensors = _inputs(1, 1037, torch.float32)
    for name, fused in (
        ("eps x100", functools.partial(_fused, eps=_eps() * 100)),
        ("group of the whole width", functools.partial(_fused, group_size=group * 8)),
    ):
        wrong = _worst_excess(tensors, None, lambda h, g, w, o, fused=fused: fused(h, g, w, o))
        assert wrong > _CONTROL_MARGIN, f"{name} scored {wrong:.2f}x its tolerance"


def test_runs_repeat_bitwise_and_no_grad_matches() -> None:
    tensors = _inputs(2, 1037, torch.bfloat16)
    first = _vjp(_fused, tensors, torch.bfloat16)
    second = _vjp(_fused, tensors, torch.bfloat16)
    assert torch.equal(first[0], second[0])
    assert all(torch.equal(first[1][name], second[1][name]) for name in first[1])
    _, _, split = _width()
    with torch.no_grad():
        plain = _fused(tensors["hidden_states"], tensors["projected"].split(split, dim=-1)[0], tensors["weight"], None)
    with_grad, _ = _vjp(_fused, tensors, None)
    assert torch.equal(plain, with_grad), "the no_grad forward differs from the forward autograd records"


def _block_norm_vjp(fused: bool, hidden_states, weight, grad_out) -> tuple[torch.Tensor, ...]:
    hidden_states = hidden_states.detach().clone().requires_grad_(True)
    weight = torch.nn.Parameter(weight.detach().clone())
    if fused:
        width = hidden_states.shape[-1]
        out = gated_rms_norm(
            hidden_states, weight, group_size=width, eps=_eps(), out_dtype=hidden_states.dtype, weight_in_fp32=True
        )
    else:
        norm = nemotron_modeling.NemotronHRMSNorm(hidden_states.shape[-1], eps=_eps())
        norm.weight = weight
        out = _EAGER_BLOCK_FORWARD(norm, hidden_states)
    return (out.detach(), *torch.autograd.grad(out, (hidden_states, weight), grad_out))


def test_the_fused_block_norm_matches_eager(width: int, input_dtype: torch.dtype, weight_dtype: torch.dtype) -> None:
    """``NemotronHRMSNorm`` as the block calls it: the input in the weight's dtype or bf16, the product in fp32."""
    generator = torch.Generator(device="cuda").manual_seed(_SEED)
    hidden_states = (4.0 * torch.randn(2, 1037, width, device="cuda", generator=generator)).to(input_dtype)
    weight = (1.0 + 0.1 * torch.randn(width, device="cuda", generator=generator)).to(weight_dtype)
    grad_out = torch.randn(2, 1037, width, device="cuda", generator=generator).to(input_dtype)
    fused = _block_norm_vjp(True, hidden_states, weight, grad_out)
    eager = _block_norm_vjp(False, hidden_states, weight, grad_out)
    excess = 0.0
    for kind, value, reference in zip(("out", "dx", "dw"), fused, eager, strict=True):
        assert value.dtype == reference.dtype, f"{kind}: {value.dtype} against eager's {reference.dtype}"
        bf16_tolerance = _BF16_TOL if kind == "out" else _BF16_GRAD_TOL
        excess = max(excess, _excess(value, reference, _FP32_TOL if value.dtype == torch.float32 else bf16_tolerance))
    log(f"  block norm width {width} in {input_dtype} weight {weight_dtype}: worst error / tolerance {excess:.3f}")
    assert excess <= 1.0, f"an output or gradient exceeded its tolerance {excess:.2f}x"


def test_the_patched_block_norm_runs_the_kernel() -> None:
    nemotron_h.apply_nemotron_h_patches()
    width = nemotron_h_lightning_config()["hidden_size"]
    norm = nemotron_modeling.NemotronHRMSNorm(width, eps=_eps()).cuda().bfloat16()
    hidden_states = torch.randn(1, 1037, width, device="cuda", dtype=torch.bfloat16)
    with mock.patch.object(nemotron_h, "gated_rms_norm", wraps=gated_rms_norm) as kernel, torch.no_grad():
        out = norm(hidden_states)
        eager = _EAGER_BLOCK_FORWARD(norm, hidden_states)
    assert kernel.call_count == 1
    assert out.dtype == hidden_states.dtype, out.dtype
    assert _excess(out, eager, _BF16_TOL) <= 1.0


def test_the_block_norm_switch_off_runs_upstreams_norm() -> None:
    nemotron_h.apply_nemotron_h_patches()
    width = nemotron_h_lightning_config()["hidden_size"]
    norm = nemotron_modeling.NemotronHRMSNorm(width, eps=_eps()).cuda().bfloat16()
    hidden_states = torch.randn(1, 1037, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with (
        mock.patch.dict(os.environ, {"HALO_NEMOTRON_FUSED_BLOCK_NORM": "0"}),
        mock.patch.object(nemotron_h, "gated_rms_norm", wraps=gated_rms_norm) as kernel,
    ):
        out = norm(hidden_states)
        (grad,) = torch.autograd.grad(out.float().square().sum(), hidden_states)
    eager = _EAGER_BLOCK_FORWARD(norm, hidden_states)
    (eager_grad,) = torch.autograd.grad(eager.float().square().sum(), hidden_states)
    assert kernel.call_count == 0
    assert torch.equal(out, eager) and torch.equal(grad, eager_grad)


_NORM_FUNCTIONS = tuple(
    value for value in vars(norm_module).values() if isinstance(value, triton.runtime.jit.JITFunction)
)


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _NORM_FUNCTIONS if device in fn.device_caches)


def test_a_mixer_step_compiles_no_norm_kernel_after_the_model_warm_up() -> None:
    """The release's Mamba block as training runs it, after the warm-up the patch registers: reentrant checkpointing,
    rows of one document and packed, batch 1 and 2, bf16 weights, and fp32 weights under bf16 autocast."""
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    for weight_dtype in (torch.bfloat16, torch.float32):
        torch.manual_seed(_SEED)
        block = nemotron_modeling.NemotronHBlock(config, layer_idx=0).to(device="cuda", dtype=weight_dtype).train()
        block.gradient_checkpointing = True
        block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
        for fn in _NORM_FUNCTIONS:
            fn.device_caches.clear()
        nemotron_h.warm_mamba_scan_kernels(block)
        nemotron_h.warm_gated_norm_kernels(block)
        nemotron_h.warm_block_norm_kernels(block)
        warm = _compiled_binaries()
        assert warm > 0, "the warm-up compiled no norm kernel"
        for batch, length in ((1, 1037), (2, 8192)):
            lengths = (*_DOCUMENTS, length - sum(_DOCUMENTS)) if length > sum(_DOCUMENTS) else _DOCUMENTS
            row = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).to(torch.int32)
            for seq_idx in (None, row.expand(batch, -1).contiguous().cuda()):
                hidden = torch.randn(batch, length, config.hidden_size, device="cuda", dtype=weight_dtype)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=weight_dtype == torch.float32):
                    output = block(hidden.requires_grad_(True), seq_idx=seq_idx)
                output.float().pow(2).mean().backward()
        compiled = _compiled_binaries() - warm
        assert compiled == 0, f"{compiled} norm binaries compiled in mixer steps with {weight_dtype} weights"


@gpu_test_main(exact_world_size=1, prefix="gated_rms_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for batch, length in ((1, 1037), (2, 8192)):
        for weight_dtype in (torch.float32, torch.bfloat16):
            for out_dtype in (None, torch.bfloat16):
                record_check(
                    checks,
                    f"matches_eager[b{batch}-L{length}-{str(weight_dtype)[6:]}-out={str(out_dtype)[6:]}]",
                    functools.partial(test_the_fused_norm_matches_eager, batch, length, weight_dtype, out_dtype),
                )
    widths = (NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"], nemotron_h_lightning_config()["hidden_size"])
    for width in widths:
        for input_dtype in (torch.float32, torch.bfloat16):
            for weight_dtype in (torch.float32, torch.bfloat16):
                record_check(
                    checks,
                    f"block_norm_matches_eager[{width}-in={str(input_dtype)[6:]}-weight={str(weight_dtype)[6:]}]",
                    functools.partial(test_the_fused_block_norm_matches_eager, width, input_dtype, weight_dtype),
                )
    record_check(checks, "patched_norm_runs_the_kernel", test_the_patched_norm_runs_the_kernel_in_the_gates_dtype)
    record_check(checks, "patched_block_norm_runs_the_kernel", test_the_patched_block_norm_runs_the_kernel)
    record_check(checks, "block_norm_switch_off_runs_upstream", test_the_block_norm_switch_off_runs_upstreams_norm)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise_and_no_grad_matches)
    record_check(
        checks, "no_compile_in_mixer_steps", test_a_mixer_step_compiles_no_norm_kernel_after_the_model_warm_up
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
