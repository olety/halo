#!/usr/bin/env python
"""The Triton Mamba-2 chunk scan against Halo's per-group torch body at the release's Mamba shape: output, final state
and every gradient, documents reset by ``seq_idx``, the refusals, negative controls the comparison must catch, bitwise
repeats, the patched scan's route, state and clamp, and no compile after the warm-up for any length, batch or document
layout, in the kernel alone and in the release's Mamba block."""

import functools
import math
from unittest import mock

import torch
import torch.nn.functional as F
import triton
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.mamba2_scan import backward, chunk_scan, forward
from halo.kernels.mamba2_scan.chunk_scan import mamba2_chunk_scan, warm_mamba2_chunk_scan
from halo.models.families import nemotron_h
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
_DT_LIMIT = (0.0, math.inf)
_GRAD_NAMES = ("hidden_states", "dt", "A", "B", "C", "D", "dt_bias")
_PROMOTED = ("hidden_states", "B", "C")
# The kernel's fp32 output against the fp32 body; its dots split fp32 operands into bf16 pairs.
_OUTPUT_TOL = 1e-5
_GRAD_TOL = 1e-4
# A gradient that passes through bf16 in the body itself: dt and dt_bias (dt arrives in bf16), and any bf16 leaf.
_BF16_GRAD_TOL = 1e-2
# What a wrongly computed scan must miss the same bound by.
_CONTROL_MARGIN = 10.0
_DOCUMENTS = (300, 37, 128, 572)
# Softplus of the inputs' dt spans about 5e-5 to 1: this clamp binds at both ends.
_BINDING_DT_LIMIT = (3e-3, 3e-2)
# Triton specializes an integer on divisibility by 16: 128-multiples, odd lengths and a partial last chunk.
_SHAPES = ((1, 1), (1, 127), (1, 128), (2, 129), (3, 1037), (1, 4096), (1, 8229))


def _geometry() -> dict[str, int]:
    config = NEMOTRON_H_RELEASE_TEXT_CONFIG
    return {
        "heads": config["mamba_num_heads"],
        "head_dim": config["mamba_head_dim"],
        "state_size": config["ssm_state_size"],
        "groups": config["n_groups"],
        "chunk_size": config["chunk_size"],
    }


def _inputs(batch: int, length: int, param_dtype: torch.dtype = torch.float32, seed: int = _SEED) -> dict:
    """bf16 activations as the mixer's in_proj and conv hand them over, the release's parameter ranges."""
    g = _geometry()
    gen = torch.Generator().manual_seed(seed)
    heads, head_dim, groups, state = g["heads"], g["head_dim"], g["groups"], g["state_size"]
    dt_init = torch.exp(torch.empty(heads).uniform_(math.log(1e-3), math.log(1e-1), generator=gen))
    tensors = {
        "hidden_states": F.silu(torch.randn(batch, length, heads, head_dim, generator=gen)).bfloat16(),
        "dt": torch.randn(batch, length, heads, generator=gen).bfloat16(),
        "A": -torch.exp(torch.empty(heads).uniform_(0.0, math.log(16.0), generator=gen)),
        "B": F.silu(torch.randn(batch, length, groups, state, generator=gen)).bfloat16(),
        "C": F.silu(torch.randn(batch, length, groups, state, generator=gen)).bfloat16(),
        "D": (1.0 + 0.1 * torch.randn(heads, generator=gen)).to(param_dtype),
        "dt_bias": (dt_init + torch.log(-torch.expm1(-dt_init))).to(param_dtype),
        "grad_out": torch.randn(batch, length, heads, head_dim, generator=gen),
    }
    return {name: tensor.cuda() for name, tensor in tensors.items()}


def _seq_idx(lengths: tuple[int, ...], batch: int) -> torch.Tensor:
    row = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).to(torch.int32)
    return row.expand(batch, -1).contiguous().cuda()


def _leaves(tensors: dict, promote: bool) -> dict[str, torch.Tensor]:
    """With ``promote``, hidden_states, B and C as fp32 leaves holding their bf16 values, so their gradients keep what
    the scan computed; dt stays bf16 either way, as the body adds its bias in dt's dtype."""
    return {
        name: (tensors[name].float() if promote and name in _PROMOTED else tensors[name])
        .detach()
        .clone()
        .requires_grad_(True)
        for name in _GRAD_NAMES
    }


def _kernel(leaves: dict, seq_idx: torch.Tensor | None = None) -> torch.Tensor:
    return mamba2_chunk_scan(
        leaves["hidden_states"],
        leaves["dt"],
        leaves["A"],
        leaves["B"],
        leaves["C"],
        _geometry()["chunk_size"],
        D=leaves["D"],
        dt_bias=leaves["dt_bias"],
        dt_softplus=True,
        dt_limit=_DT_LIMIT,
        seq_idx=seq_idx,
    )


def _body(leaves: dict, lengths: tuple[int, ...] | None = None) -> torch.Tensor:
    """Halo's per-group torch body, each document alone from a zero state."""
    spans = [(0, leaves["hidden_states"].shape[1])] if lengths is None else _spans(lengths)
    outputs = [
        nemotron_h._grouped_chunk_scan(
            leaves["hidden_states"][:, start:stop],
            leaves["dt"][:, start:stop],
            leaves["A"],
            leaves["B"][:, start:stop],
            leaves["C"][:, start:stop],
            _geometry()["chunk_size"],
            leaves["D"],
            leaves["dt_bias"],
            None,
            True,
            _DT_LIMIT,
        )[0]
        for start, stop in spans
    ]
    return torch.cat(outputs, dim=1)


def _spans(lengths: tuple[int, ...]) -> list[tuple[int, int]]:
    edges = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    return list(zip(edges[:-1], edges[1:], strict=False))


def _vjp(function, leaves: dict, grad_out: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    output = function(leaves)
    grads = torch.autograd.grad(output, [leaves[name] for name in _GRAD_NAMES], grad_out)
    return output.detach(), list(grads)


def _gradient_tol(name: str, promote: bool, param_dtype: torch.dtype) -> float:
    through_bf16 = name in ("dt", "dt_bias") or (name == "D" and param_dtype == torch.bfloat16)
    return _GRAD_TOL if (promote or name not in _PROMOTED) and not through_bf16 else _BF16_GRAD_TOL


def _excess(value: torch.Tensor, reference: torch.Tensor, tolerance: float) -> float:
    """The error over its tolerance; a non-finite error counts as infinite, so a NaN cannot slip past a max."""
    error = fro_rel_err(value.float(), reference.float())
    return error / tolerance if math.isfinite(error) else math.inf


def _worst_excess(tensors: dict, kernel, body, promote: bool) -> float:
    """The largest error over the output and gradients, each divided by its own tolerance: above 1 fails."""
    out, grads = _vjp(kernel, _leaves(tensors, promote), tensors["grad_out"])
    ref_out, ref_grads = _vjp(body, _leaves(tensors, True), tensors["grad_out"])
    excess = _excess(out, ref_out, _OUTPUT_TOL)
    for name, grad, ref in zip(_GRAD_NAMES, grads, ref_grads, strict=True):
        excess = max(excess, _excess(grad, ref, _gradient_tol(name, promote, tensors["D"].dtype)))
    return excess


def test_one_document_matches_the_body(batch: int, length: int, param_dtype: torch.dtype, promote: bool) -> None:
    tensors = _inputs(batch, length, param_dtype)
    excess = _worst_excess(tensors, _kernel, _body, promote)
    log(f"  b{batch} L{length} params {param_dtype} promoted {promote}: worst error / tolerance {excess:.3f}")
    assert excess <= 1.0, f"an output or gradient exceeded its tolerance {excess:.2f}x"


def test_the_final_state_matches_the_body() -> None:
    tensors = _inputs(2, 1037)
    g = _geometry()
    with torch.no_grad():
        _, state = mamba2_chunk_scan(
            tensors["hidden_states"].float(),
            tensors["dt"],
            tensors["A"],
            tensors["B"].float(),
            tensors["C"].float(),
            g["chunk_size"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            dt_limit=_DT_LIMIT,
            return_final_states=True,
        )
        ref_inputs = {name: tensors[name].float() if name in _PROMOTED else tensors[name] for name in _GRAD_NAMES}
        _, ref_state = nemotron_h._grouped_chunk_scan(
            ref_inputs["hidden_states"],
            ref_inputs["dt"],
            ref_inputs["A"],
            ref_inputs["B"],
            ref_inputs["C"],
            g["chunk_size"],
            ref_inputs["D"],
            ref_inputs["dt_bias"],
            None,
            True,
            _DT_LIMIT,
        )
    assert fro_rel_err(state, ref_state) <= _OUTPUT_TOL


def test_documents_reset_at_their_boundaries() -> None:
    tensors = _inputs(2, sum(_DOCUMENTS))
    seq_idx = _seq_idx(_DOCUMENTS, 2)
    excess = _worst_excess(
        tensors, functools.partial(_kernel, seq_idx=seq_idx), functools.partial(_body, lengths=_DOCUMENTS), True
    )
    assert excess <= 1.0, f"a packed row exceeded its tolerance {excess:.2f}x"
    # A later document moves no earlier one, to the bit.
    moved = dict(tensors)
    start = _DOCUMENTS[0]
    moved["hidden_states"] = tensors["hidden_states"].clone()
    moved["hidden_states"][:, start:] *= 3
    with torch.no_grad():
        base = _kernel(_leaves(tensors, False), seq_idx)
        after = _kernel(_leaves(moved, False), seq_idx)
    assert torch.equal(base[:, :start], after[:, :start]), "a later document reached into the first"
    assert not torch.equal(base[:, start:], after[:, start:]), "the perturbation moved nothing"


def test_a_state_across_documents_is_refused() -> None:
    tensors = _inputs(1, sum(_DOCUMENTS))
    seq_idx = _seq_idx(_DOCUMENTS, 1)
    g = _geometry()
    initial = torch.zeros(1, g["heads"], g["head_dim"], g["state_size"], device="cuda")
    for kwargs in ({"return_final_states": True}, {"initial_states": initial}):
        try:
            mamba2_chunk_scan(
                tensors["hidden_states"],
                tensors["dt"],
                tensors["A"],
                tensors["B"],
                tensors["C"],
                g["chunk_size"],
                D=tensors["D"],
                dt_bias=tensors["dt_bias"],
                dt_softplus=True,
                dt_limit=_DT_LIMIT,
                seq_idx=seq_idx,
                **kwargs,
            )
        except ValueError as error:
            assert "several documents" in str(error), error
        else:
            raise AssertionError(f"a row of several documents took {sorted(kwargs)}")


def test_negative_controls_fail_the_comparison() -> None:
    tensors = _inputs(2, sum(_DOCUMENTS))
    crossed = _worst_excess(tensors, _kernel, functools.partial(_body, lengths=_DOCUMENTS), True)
    assert crossed > _CONTROL_MARGIN, f"a scan that ignores the documents scored {crossed:.2f}x its tolerance"

    def dropped_dB(*args, **kwargs):
        grads = list(original(*args, **kwargs))
        grads[3] = torch.zeros_like(grads[3])
        return tuple(grads)

    def nan_dD(*args, **kwargs):
        grads = list(original(*args, **kwargs))
        grads[5] = torch.full_like(grads[5], math.nan)
        return tuple(grads)

    original = chunk_scan.chunk_scan_backward
    with mock.patch.object(chunk_scan, "chunk_scan_backward", dropped_dB):
        lost = _worst_excess(_inputs(1, 1037), _kernel, _body, True)
    assert lost > _CONTROL_MARGIN, f"a lost B gradient scored {lost:.2f}x its tolerance"
    with mock.patch.object(chunk_scan, "chunk_scan_backward", nan_dD):
        poisoned = _worst_excess(_inputs(1, 1037), _kernel, _body, True)
    assert poisoned > _CONTROL_MARGIN, f"a NaN D gradient scored {poisoned:.2f}x its tolerance"


def test_runs_repeat_bitwise() -> None:
    tensors = _inputs(2, 1037)
    first = _vjp(_kernel, _leaves(tensors, False), tensors["grad_out"])
    second = _vjp(_kernel, _leaves(tensors, False), tensors["grad_out"])
    assert torch.equal(first[0], second[0])
    assert all(torch.equal(a, b) for a, b in zip(first[1], second[1], strict=True))


_KERNEL_FUNCTIONS = tuple(
    value
    for module in (forward, backward)
    for value in vars(module).values()
    if isinstance(value, triton.runtime.jit.JITFunction)
)


def test_the_patched_scan_runs_the_kernel_on_cuda() -> None:
    """What the patched mixer calls: the kernel for a CUDA row, never the per-group body."""
    nemotron_h.apply_nemotron_h_patches()
    leaves = _leaves(_inputs(1, 256), False)
    body = mock.Mock(side_effect=AssertionError("a CUDA row ran the per-group body"))
    with (
        mock.patch.object(nemotron_h, "mamba2_chunk_scan", wraps=mamba2_chunk_scan) as kernel,
        mock.patch.object(nemotron_h, "_document_chunk_scan", body),
    ):
        nemotron_modeling.mamba2_chunk_scan(
            leaves["hidden_states"],
            leaves["dt"],
            leaves["A"],
            leaves["B"],
            leaves["C"],
            _geometry()["chunk_size"],
            leaves["D"],
            leaves["dt_bias"],
            None,
            True,
            _DT_LIMIT,
            False,
        )
    assert kernel.call_count == 1


def test_the_patched_scan_carries_state_and_clamp_like_the_body() -> None:
    """The patched scan on CUDA against the body as a cached prefill runs it: a nonzero initial state in, the final
    state and its gradient out, and a time-step clamp that binds at both ends."""
    nemotron_h.apply_nemotron_h_patches()
    g = _geometry()
    tensors = _inputs(2, 1037)
    generator = torch.Generator(device="cuda").manual_seed(_SEED)
    state_shape = (2, g["heads"], g["head_dim"], g["state_size"])
    start = torch.randn(state_shape, device="cuda", generator=generator)
    grad_state = torch.randn(state_shape, device="cuda", generator=generator)
    results = []
    for scan in (nemotron_modeling.mamba2_chunk_scan, nemotron_h._document_chunk_scan):
        leaves = _leaves(tensors, True)
        initial = start.clone().requires_grad_(True)
        out, state = scan(
            leaves["hidden_states"],
            leaves["dt"],
            leaves["A"],
            leaves["B"],
            leaves["C"],
            g["chunk_size"],
            leaves["D"],
            leaves["dt_bias"],
            initial,
            True,
            _BINDING_DT_LIMIT,
            True,
        )
        names = [*_GRAD_NAMES, "initial_states"]
        grads = torch.autograd.grad(
            (out, state), [*(leaves[name] for name in _GRAD_NAMES), initial], (tensors["grad_out"], grad_state)
        )
        results.append((out.detach(), state.detach(), dict(zip(names, grads, strict=True))))
    (out, state, grads), (ref_out, ref_state, ref_grads) = results
    excess = max(_excess(out, ref_out, _OUTPUT_TOL), _excess(state, ref_state, _OUTPUT_TOL))
    for name, grad in grads.items():
        excess = max(excess, _excess(grad, ref_grads[name], _gradient_tol(name, True, tensors["D"].dtype)))
    log(f"  cached prefill with a binding clamp: worst error / tolerance {excess:.3f}")
    assert excess <= 1.0, f"the patched scan's state or clamp exceeded its tolerance {excess:.2f}x"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS if device in fn.device_caches)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _training_steps(param_dtype: torch.dtype) -> None:
    for batch, length in _SHAPES:
        tensors = _inputs(batch, length, param_dtype)
        _vjp(_kernel, _leaves(tensors, False), tensors["grad_out"])
        if length >= sum(_DOCUMENTS):
            lengths = (*_DOCUMENTS, length - sum(_DOCUMENTS)) if length > sum(_DOCUMENTS) else _DOCUMENTS
            _vjp(
                functools.partial(_kernel, seq_idx=_seq_idx(lengths, batch)),
                _leaves(tensors, False),
                tensors["grad_out"],
            )


def test_no_compile_after_the_warm_up() -> None:
    _clear_kernel_caches()
    warm_mamba2_chunk_scan(torch.device("cuda", torch.cuda.current_device()), **_geometry(), dtypes=(torch.bfloat16,))
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for param_dtype in (torch.float32, torch.bfloat16):
        _training_steps(param_dtype)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def test_a_mixer_step_compiles_nothing_after_the_model_warm_up() -> None:
    """The release's Mamba block as training runs it, after the warm-up the patch registers: reentrant checkpointing,
    rows of one document and packed, batch 1 and 2, bf16 weights, fp32 weights under bf16 autocast, and fp32 weights
    cast to bf16 after the warm-up, as FSDP2's bf16 policy computes over fp32 masters."""
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    for load_dtype, weight_dtype in ((torch.bfloat16,) * 2, (torch.float32,) * 2, (torch.float32, torch.bfloat16)):
        torch.manual_seed(_SEED)
        block = nemotron_modeling.NemotronHBlock(config, layer_idx=0).to(device="cuda", dtype=load_dtype).train()
        block.gradient_checkpointing = True
        block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
        _clear_kernel_caches()
        nemotron_h.warm_mamba_scan_kernels(block)
        warm = _compiled_binaries()
        block.to(weight_dtype)
        for batch, length in ((1, 1037), (2, 8192)):
            lengths = (*_DOCUMENTS, length - sum(_DOCUMENTS)) if length > sum(_DOCUMENTS) else _DOCUMENTS
            for seq_idx in (None, _seq_idx(lengths, batch)):
                hidden = torch.randn(batch, length, config.hidden_size, device="cuda", dtype=weight_dtype)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=weight_dtype == torch.float32):
                    output = block(hidden.requires_grad_(True), seq_idx=seq_idx)
                output.float().pow(2).mean().backward()
        compiled = _compiled_binaries() - warm
        assert compiled == 0, (
            f"{compiled} binaries compiled in steps with {weight_dtype} weights loaded in {load_dtype}"
        )


def test_a_removed_warm_up_is_caught_by_the_count() -> None:
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    _clear_kernel_caches()
    tensors = _inputs(1, 1037)
    _vjp(_kernel, _leaves(tensors, False), tensors["grad_out"])
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="mamba2_chunk_scan", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for batch, length in ((1, 1037), (2, 8192)):
        for param_dtype in (torch.float32, torch.bfloat16):
            for promote in (True, False):
                record_check(
                    checks,
                    f"one_document[b{batch}-L{length}-{str(param_dtype)[6:]}-promoted={promote}]",
                    functools.partial(test_one_document_matches_the_body, batch, length, param_dtype, promote),
                )
    record_check(checks, "final_state", test_the_final_state_matches_the_body)
    record_check(checks, "documents_reset", test_documents_reset_at_their_boundaries)
    record_check(checks, "state_across_documents_refused", test_a_state_across_documents_is_refused)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "patched_scan_runs_the_kernel", test_the_patched_scan_runs_the_kernel_on_cuda)
    record_check(checks, "patched_scan_state_and_clamp", test_the_patched_scan_carries_state_and_clamp_like_the_body)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up)
    record_check(checks, "no_compile_in_mixer_steps", test_a_mixer_step_compiles_nothing_after_the_model_warm_up)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
