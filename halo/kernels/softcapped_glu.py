"""Inkling 2's softcapped SwiGLU, ``softcap(gate) * sigmoid(gate) * softcap(up)`` in fp32, as one Triton kernel each way
over the experts' packed ``[gate | up]`` projection: the halves read in place, the gradient written as one buffer, and
only the projection saved for the backward. The forward equals the module's bit for bit (:func:`_softcapped_terms`).
``HALO_FUSED_GLU=0`` runs it eagerly, as it does Halo's other fused GLU combines."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp, tanh

from halo.kernels.fused_glu import fused_glu_enabled

logger = logging.getLogger(__name__)

# Both saturating tails, both signs, zero and near-zero, as the fused GLU's activation probe.
_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def softcapped_silu_mul_eager(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """Inkling 2's ``SoftcappedSwiGLU``: the sigmoid sees the raw gate, the softcaps bound the linear gate factor and
    ``up``; in fp32, rounded once to the input dtype."""
    gate32, up32 = gate.float(), up.float()
    capped_gate = torch.tanh(gate32 / gate_softcap) * gate_softcap
    capped_up = torch.tanh(up32 / up_softcap) * up_softcap
    return (capped_gate * torch.sigmoid(gate32) * capped_up).to(gate.dtype)


def _fp32_reciprocal(value: float) -> float:
    return float(np.float32(1.0) / np.float32(value))


@triton.jit
def _softcapped_terms(gate, up, gate_cap, gate_inv, up_cap, up_inv):
    """The module's fp32 operations in its order, each ``tanh`` too for the backward: ``tanh(x * (1 / cap)) * cap``, as
    torch multiplies by the fp32 reciprocal when it divides a CUDA tensor by a Python number, and ``1 / (1 + exp(-x))``
    with an IEEE division, torch's sigmoid."""
    gate_tanh = tanh(gate * gate_inv)
    up_tanh = tanh(up * up_inv)
    sigmoid = tl.math.div_rn(1.0, 1.0 + exp(-gate))
    return gate_tanh * gate_cap, sigmoid, up_tanh * up_cap, gate_tanh, up_tanh


# ``n_rows`` changes every step (the tokens routed to the experts); specialized, a new class of it would compile anew.
@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_glu_fwd_kernel(
    gate_up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_row,
    gate_cap,
    gate_inv,
    up_cap,
    up_inv,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_up_ptr + row * stride_row + cols, mask=mask).to(tl.float32)
        up = tl.load(gate_up_ptr + row * stride_row + width + cols, mask=mask).to(tl.float32)
        capped_gate, sigmoid, capped_up, _, _ = _softcapped_terms(gate, up, gate_cap, gate_inv, up_cap, up_inv)
        tl.store(out_ptr + row * width + cols, capped_gate * sigmoid * capped_up, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_glu_bwd_kernel(
    gate_up_ptr,
    dout_ptr,
    dgate_up_ptr,
    n_rows,
    width,
    stride_row,
    gate_cap,
    gate_inv,
    up_cap,
    up_inv,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_up_ptr + row * stride_row + cols, mask=mask).to(tl.float32)
        up = tl.load(gate_up_ptr + row * stride_row + width + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        capped_gate, sigmoid, capped_up, gate_tanh, up_tanh = _softcapped_terms(
            gate, up, gate_cap, gate_inv, up_cap, up_inv
        )
        # Autograd's chain through the module, term for term: out = (capped_gate * sigmoid) * capped_up.
        dproduct = dout * capped_up
        dgate = (dproduct * sigmoid * gate_cap) * (1.0 - gate_tanh * gate_tanh) * gate_inv
        dgate = dgate + (dproduct * capped_gate) * (1.0 - sigmoid) * sigmoid
        dup = (dout * (capped_gate * sigmoid) * up_cap) * (1.0 - up_tanh * up_tanh) * up_inv
        tl.store(dgate_up_ptr + row * 2 * width + cols, dgate, mask=mask)
        tl.store(dgate_up_ptr + row * 2 * width + width + cols, dup, mask=mask)


def _launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """The fused GLU's tiles: keyed on the width alone, so one binary serves every row count."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


class _SoftcappedGluFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: SoftcappedGlu) -> torch.Tensor:
        shape = gate_up.shape
        rows = gate_up if gate_up.stride(-1) == 1 else gate_up.contiguous()
        rows = rows.reshape(-1, shape[-1])
        n_rows, width = rows.shape[0], shape[-1] // 2
        out = torch.empty((n_rows, width), device=rows.device, dtype=rows.dtype)
        grid, tile = _launch(n_rows, width)
        _softcapped_glu_fwd_kernel[grid](rows, out, n_rows, width, rows.stride(0), *combine.kernel_scalars, **tile)
        ctx.save_for_backward(rows)
        ctx.combine, ctx.shape = combine, shape
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows,) = ctx.saved_tensors
        n_rows, width = rows.shape[0], rows.shape[1] // 2
        grad = torch.empty((n_rows, 2 * width), device=rows.device, dtype=rows.dtype)
        grid, tile = _launch(n_rows, width)
        dout = grad_out.contiguous().view(n_rows, width)
        _softcapped_glu_bwd_kernel[grid](
            rows, dout, grad, n_rows, width, rows.stride(0), *ctx.combine.kernel_scalars, **tile
        )
        return grad.view(ctx.shape), None


@dataclass(frozen=True)
class SoftcappedGlu:
    """One module's caps, and their fp32 reciprocals as torch takes them."""

    gate_softcap: float
    up_softcap: float
    gate_inv: float = field(init=False, compare=False)
    up_inv: float = field(init=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "gate_inv", _fp32_reciprocal(self.gate_softcap))
        object.__setattr__(self, "up_inv", _fp32_reciprocal(self.up_softcap))

    @property
    def kernel_scalars(self) -> tuple[float, float, float, float]:
        return self.gate_softcap, self.gate_inv, self.up_softcap, self.up_inv

    def eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return softcapped_silu_mul_eager(gate, up, self.gate_softcap, self.up_softcap)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Over a ``[..., 2M]`` ``[gate | up]`` projection: the kernel on CUDA, the eager form elsewhere or under
        ``HALO_FUSED_GLU=0``."""
        if gate_up.is_cuda and fused_glu_enabled():
            return _SoftcappedGluFunction.apply(gate_up, self)
        return self.eager(*gate_up.chunk(2, dim=-1))


def resolve_softcapped_glu(act_fn: object) -> SoftcappedGlu | None:
    """The combine of an Inkling 2 softcapped SwiGLU module (``act_fn(gate, up)``, its caps read off ``gate_softcap``
    and ``up_softcap``), or None where the module's output on the probe pairs differs from the combine's eager form,
    bit for bit."""
    caps = [getattr(getattr(act_fn, name, None), "softcap", None) for name in ("gate_softcap", "up_softcap")]
    if not callable(act_fn) or not all(isinstance(cap, (int, float)) and cap > 0 for cap in caps):
        return None
    combine = SoftcappedGlu(float(caps[0]), float(caps[1]))
    try:
        gate = torch.tensor(_PROBE_INPUT, dtype=torch.float32, device="cpu")
        up = gate.flip(0)
        with torch.no_grad():
            out = act_fn(gate, up)
            expected = combine.eager(gate, up)
        exact = isinstance(out, torch.Tensor) and out.dtype == expected.dtype and torch.equal(out, expected)
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against the softcapped SwiGLU; keeping it eager.")
        return None
    return combine if exact else None
