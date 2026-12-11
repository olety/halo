"""The differentiable Mamba-2 grouped SSD chunk scan with exact ``seq_idx`` document resets, over the Triton forward
and backward, and its warm-up. Adapted from the autograd structure of ``MambaChunkScanCombinedFn`` (ssd_combined) in
state-spaces/mamba (Tri Dao, Albert Gu; Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa)."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.mamba2_scan.backward import chunk_scan_backward, warm_backward_kernels
from halo.kernels.mamba2_scan.forward import chunk_scan_forward, warm_forward_kernels
from halo.kernels.mamba2_scan.pipelined import (
    PIPELINED_SCAN_MIN_TOKENS,
    mamba2_scan_pipelined_enabled,
    pipelined_mamba2_chunk_scan,
    supports_pipelined_scan,
    warm_pipelined_mamba2_kernels,
)


class _ChunkScan(torch.autograd.Function):
    """The chunk scan as one autograd node, run with autocast off. The forward saves ``dt_out``, ``dA_cumsum``,
    ``states`` and ``cb``, so the backward runs no forward kernel again."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit: tuple[float, float] | None,
        seq_idx: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        return_final_states: bool,
        fast_bf16: bool,
        save_states_cb: bool,
    ):
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            out, final_state, dt_out, dA_cumsum, states, cb = chunk_scan_forward(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size,
                D,
                dt_bias,
                dt_softplus,
                dt_limit,
                seq_idx=seq_idx,
                initial_states=initial_states,
                return_final_states=return_final_states,
                raise_on_multi_doc_final_state=True,
                fast_bf16=fast_bf16,
            )

        ctx.save_for_backward(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            initial_states,
            dt_out,
            dA_cumsum,
            states if save_states_cb else None,
            cb if save_states_cb else None,
        )
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = bool(dt_softplus)
        ctx.dt_limit = dt_limit
        ctx.return_final_states = bool(return_final_states)
        ctx.fast_bf16 = bool(fast_bf16)

        if return_final_states:
            return out, final_state
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        (
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            initial_states,
            dt_out,
            dA_cumsum,
            states,
            cb,
        ) = ctx.saved_tensors

        dout = grad_outputs[0]
        dfinal_states = grad_outputs[1] if ctx.return_final_states else None
        if dout is None and dfinal_states is None:
            return (None,) * 15

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            if dout is None:
                dout_dtype = (
                    torch.bfloat16 if (ctx.fast_bf16 and hidden_states.dtype == torch.bfloat16) else torch.float32
                )
                dout = torch.zeros(hidden_states.shape, device=hidden_states.device, dtype=dout_dtype)

            need_dinit = bool(ctx.needs_input_grad[11]) and (initial_states is not None)
            dx, ddt, dA, dB, dC, dD, ddt_bias, dinitial_states = chunk_scan_backward(
                dout,
                hidden_states,
                dt,
                A,
                B,
                C,
                ctx.chunk_size,
                D,
                dt_bias,
                ctx.dt_softplus,
                ctx.dt_limit,
                seq_idx=seq_idx,
                initial_states=initial_states,
                dfinal_states=dfinal_states,
                dt_out=dt_out,
                dA_cumsum=dA_cumsum,
                states=states,
                cb=cb,
                compute_dinitial_states=need_dinit,
                fast_bf16=ctx.fast_bf16,
            )

        return (
            dx if ctx.needs_input_grad[0] else None,
            ddt if ctx.needs_input_grad[1] else None,
            dA if ctx.needs_input_grad[2] else None,
            dB if ctx.needs_input_grad[3] else None,
            dC if ctx.needs_input_grad[4] else None,
            None,  # chunk_size
            dD if (D is not None and ctx.needs_input_grad[6]) else None,
            ddt_bias if (dt_bias is not None and ctx.needs_input_grad[7]) else None,
            None,  # dt_softplus
            None,  # dt_limit
            None,  # seq_idx
            dinitial_states if need_dinit else None,
            None,  # return_final_states
            None,  # fast_bf16
            None,  # save_states_cb
        )


def mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    *,
    fast_bf16: bool = False,
    save_states_cb: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """The Mamba-2 grouped SSD chunk scan on CUDA, differentiable, with the state reset at each document start of
    ``seq_idx``; autocast off. Returns the fp32 output ``[batch, length, heads, head_dim]``, or ``(output,
    final_state)`` with the fp32 ``[batch, heads, head_dim, state_size]`` final state when ``return_final_states``.

    ``hidden_states`` is ``[batch, length, heads, head_dim]``, ``dt`` ``[batch, length, heads]``, ``B`` and ``C``
    ``[batch, length, groups, state_size]`` (bf16 or fp32); ``A``, ``D`` and ``dt_bias`` are ``[heads]``, ``dt_limit``
    clamps ``dt`` (``(0.0, inf)`` when ``None``), ``seq_idx`` is the ``[batch, length]`` document index of each token,
    and ``initial_states`` is ``[batch, heads, head_dim, state_size]``. The kernels run a dot of fp32 operands as
    split-bf16 tensor-core dots. Raises ``ValueError`` on ``initial_states`` or ``return_final_states`` when
    ``seq_idx`` marks several documents in a row, which has no one state to carry. ``seq_idx`` numbers a row's
    documents in nondecreasing order; they stay apart while the row holds finite values.
    """
    if (
        mamba2_scan_pipelined_enabled()
        and hidden_states.is_cuda
        and hidden_states.ndim == 4
        and hidden_states.shape[0] * hidden_states.shape[1] >= PIPELINED_SCAN_MIN_TOKENS
        and B.ndim == 4
        and C.ndim == 4
        and B.dtype == torch.bfloat16
        and C.dtype == torch.bfloat16
        and supports_pipelined_scan(
            heads=hidden_states.shape[2],
            head_dim=hidden_states.shape[3],
            state_size=B.shape[3],
            groups=B.shape[2],
            chunk_size=chunk_size,
            fast_bf16=fast_bf16,
            dtype=hidden_states.dtype,
            has_initial_states=initial_states is not None,
            return_final_states=return_final_states,
        )
    ):
        return pipelined_mamba2_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            seq_idx=seq_idx,
            save_states=save_states_cb,
        )

    # Without a gradient to compute (no_grad, the first forward of reentrant checkpointing) the scan builds no autograd
    # node, so nothing holds its intermediates past this call.
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (hidden_states, dt, A, B, C, D, dt_bias, initial_states)
    )
    if not need_grad:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            out, final_state = chunk_scan_forward(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size,
                D,
                dt_bias,
                dt_softplus,
                dt_limit,
                seq_idx=seq_idx,
                initial_states=initial_states,
                return_final_states=return_final_states,
                raise_on_multi_doc_final_state=True,
                fast_bf16=fast_bf16,
            )[:2]
        return (out, final_state) if return_final_states else out

    return _ChunkScan.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D,
        dt_bias,
        dt_softplus,
        dt_limit,
        seq_idx,
        initial_states,
        return_final_states,
        fast_bf16,
        save_states_cb,
    )


def warm_mamba2_chunk_scan(
    device: torch.device | str,
    *,
    heads: int,
    head_dim: int,
    state_size: int,
    groups: int,
    chunk_size: int,
    dtypes: tuple[torch.dtype, ...],
    param_dtypes: tuple[torch.dtype, ...] = (),
    include_initial_states: bool = True,
    fast_bf16: bool = False,
) -> None:
    """Compile every forward and backward kernel specialization ``mamba2_chunk_scan`` launches for this geometry and
    these activation dtypes, with ``D`` and ``dt_bias`` in each of ``param_dtypes`` (by default in the activation
    dtype, bf16 and fp32), so no training step compiles one. ``include_initial_states=False`` leaves out a carried-in
    state and its gradients, which no training step passes. An
    initial state in another dtype than the activations and ``dt_softplus=False`` are left to compile on first use:
    neither is a training path."""
    warm_forward_kernels(
        device,
        heads=heads,
        head_dim=head_dim,
        state_size=state_size,
        groups=groups,
        chunk_size=chunk_size,
        dtypes=dtypes,
        param_dtypes=param_dtypes,
        include_initial_states=include_initial_states,
        fast_bf16=fast_bf16,
    )
    warm_backward_kernels(
        device,
        heads=heads,
        head_dim=head_dim,
        state_size=state_size,
        groups=groups,
        chunk_size=chunk_size,
        dtypes=dtypes,
        param_dtypes=param_dtypes,
        include_initial_states=include_initial_states,
        fast_bf16=fast_bf16,
    )
    if mamba2_scan_pipelined_enabled() and fast_bf16 and torch.bfloat16 in dtypes:
        warm_pipelined_mamba2_kernels(
            device,
            heads=heads,
            head_dim=head_dim,
            state_size=state_size,
            groups=groups,
            chunk_size=chunk_size,
            param_dtypes=param_dtypes or (torch.bfloat16, torch.float32),
        )
