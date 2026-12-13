"""Dense causal attention for paired eager or CUDA Graph passes.

The caller owns the per-layer context until backward. For direct FA3 capture
set fa3_graph so the custom op, not its caller, owns the output in the graph pool.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, Protocol

import torch
import torch.nn.functional as F

from halo.models.attention.selection import flash_attention_deterministic, flash_kernel


class DenseCausalPlan(Protocol):
    """Attention-only view of a dense decoder; no dependency on layer or weight layout."""

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    scale: float
    attn_backend: str
    attn_handles: Any
    adaptive_attn_runner: Any
    fa3_pack_gqa: bool | None
    fa3_num_splits: int

    @property
    def q_dim(self) -> int: ...

    @property
    def fa3_graph(self) -> bool: ...


def resolve_dense_attention(backend: str) -> Any:
    if backend == "flash_attention_3":
        import flash_attn_interface as fa3  # noqa: PLC0415

        return (fa3._flash_attn_forward, fa3._flash_attn_backward)
    if backend == "flash_attention_2":
        import flash_attn.flash_attn_interface as fa2  # noqa: PLC0415

        return (fa2._wrapped_flash_attn_forward, fa2._wrapped_flash_attn_backward)
    if backend == "flash_attention_4":
        fn = flash_kernel("flash_attention_4", varlen=False)
        sig_params = set(inspect.signature(fn).parameters)
        return (fn, "deterministic" in sig_params)
    return None


def dense_causal_forward(
    plan: DenseCausalPlan,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    *,
    out_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, Any]:
    """Run causal GQA attention in native BSHD (FA2/FA3/FA4) or zero-copy BHSD view (SDPA).
    Returns ``(attn_out_2d [T, Dq], attn_ctx)``."""
    bsz, seq_len, hq, head_dim = q_rot.shape
    t_len = bsz * seq_len
    if plan.adaptive_attn_runner is not None:
        q_leaf = q_rot.detach().requires_grad_(True)
        k_leaf = k_rot.detach().requires_grad_(True)
        v_leaf = v.detach().requires_grad_(True)
        deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
        with torch.enable_grad():
            out = plan.adaptive_attn_runner(q_leaf, k_leaf, v_leaf, plan.scale, deterministic)
        out_det = out.detach()
        if not out_det.is_contiguous():
            out_det = out_det.contiguous()
        return out_det.view(t_len, plan.q_dim), (out, q_leaf, k_leaf, v_leaf)

    backend = plan.attn_backend

    if backend == "flash_attention_3":
        fa3_fwd, _ = plan.attn_handles
        # The FA3 custom op returns its output and forbids input aliases. Neither a preallocation nor
        # the preceding warm-up result may be passed back as out_. Keep its graph-pool tensor for dW/dQKV.
        out_4d = out_buf.view(bsz, seq_len, hq, head_dim) if out_buf is not None and not plan.fa3_graph else None
        out, lse, *_ = fa3_fwd(
            q_rot,
            k_rot,
            v,
            None,
            None,
            None,
            out_4d,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            plan.scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            attention_chunk=0,
            softcap=0.0,
            num_splits=plan.fa3_num_splits,
            pack_gqa=plan.fa3_pack_gqa,
            sm_margin=0,
        )
        return out.view(t_len, plan.q_dim), (q_rot, k_rot, v, out, lse)

    if backend == "flash_attention_2":
        fa2_fwd, _ = plan.attn_handles
        out, lse, _, rng_state = fa2_fwd(
            q_rot,
            k_rot,
            v,
            0.0,
            plan.scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
        return out.view(t_len, plan.q_dim), (q_rot, k_rot, v, out, lse, rng_state)

    if backend == "flash_attention_4":
        fa4_fn, has_det = plan.attn_handles
        q_leaf = q_rot.detach().requires_grad_(True)
        k_leaf = k_rot.detach().requires_grad_(True)
        v_leaf = v.detach().requires_grad_(True)
        kwargs: dict[str, Any] = {"softmax_scale": plan.scale, "causal": True}
        if has_det:
            kwargs["deterministic"] = flash_attention_deterministic()
        with torch.enable_grad():
            res = fa4_fn(q_leaf, k_leaf, v_leaf, **kwargs)
            out = res[0] if isinstance(res, tuple) else res
        out_det = out.detach()
        if not out_det.is_contiguous():
            out_det = out_det.contiguous()
        return out_det.view(t_len, plan.q_dim), (out, q_leaf, k_leaf, v_leaf)

    # SDPA: zero-copy BSHD <-> BHSD views; Flash SDP emits contiguous BSHD strides under transpose(1, 2).
    q_leaf = q_rot.detach().requires_grad_(True)
    k_leaf = k_rot.detach().requires_grad_(True)
    v_leaf = v.detach().requires_grad_(True)
    with torch.enable_grad():
        out_bhsd = F.scaled_dot_product_attention(
            q_leaf.transpose(1, 2),
            k_leaf.transpose(1, 2),
            v_leaf.transpose(1, 2),
            is_causal=True,
            scale=plan.scale,
            enable_gqa=(plan.num_q_heads != plan.num_kv_heads),
        )
    out_bshd = out_bhsd.detach().transpose(1, 2)
    if not out_bshd.is_contiguous():
        out_bshd = out_bshd.contiguous()
    return out_bshd.view(t_len, plan.q_dim), (out_bhsd, q_leaf, k_leaf, v_leaf)


def dense_causal_backward(
    plan: DenseCausalPlan,
    d_attn_2d: torch.Tensor,
    attn_ctx: Any,
    bsz: int,
    seq_len: int,
    *,
    dq_buf: torch.Tensor | None = None,
    dk_buf: torch.Tensor | None = None,
    dv_buf: torch.Tensor | None = None,
    retain_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attention backward returning 4D ``[B, S, H, D]`` gradients with unit trailing stride."""
    backend = plan.attn_backend
    d_attn_4d = d_attn_2d.view(bsz, seq_len, plan.num_q_heads, plan.head_dim)

    if plan.adaptive_attn_runner is not None or backend == "flash_attention_4":
        out, q_leaf, k_leaf, v_leaf = attn_ctx
        with torch.enable_grad():
            dq, dk, dv = torch.autograd.grad(out, (q_leaf, k_leaf, v_leaf), d_attn_4d, retain_graph=retain_graph)
        return dq, dk, dv

    if backend == "flash_attention_3":
        _, fa3_bwd = plan.attn_handles
        q_rot, k_rot, v, out, lse = attn_ctx
        dq = dq_buf if dq_buf is not None else torch.empty_like(q_rot)
        dk = dk_buf if dk_buf is not None else torch.empty_like(k_rot)
        dv = dv_buf if dv_buf is not None else torch.empty_like(k_rot)
        fa3_bwd(
            d_attn_4d,
            q_rot,
            k_rot,
            v,
            out,
            lse,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            plan.scale,
            True,
            -1,
            -1,
            0.0,
            flash_attention_deterministic(),
            0,
        )
        return dq, dk, dv

    if backend == "flash_attention_2":
        _, fa2_bwd = plan.attn_handles
        q_rot, k_rot, v, out, lse, rng_state = attn_ctx
        dq = dq_buf if dq_buf is not None else torch.empty_like(q_rot)
        dk = dk_buf if dk_buf is not None else torch.empty_like(k_rot)
        dv = dv_buf if dv_buf is not None else torch.empty_like(k_rot)
        fa2_bwd(
            d_attn_4d,
            q_rot,
            k_rot,
            v,
            out,
            lse,
            dq,
            dk,
            dv,
            0.0,
            plan.scale,
            True,
            -1,
            -1,
            0.0,
            None,
            flash_attention_deterministic(),
            rng_state=rng_state,
        )
        return dq, dk, dv

    out_bhsd, q_leaf, k_leaf, v_leaf = attn_ctx
    d_attn_bhsd = d_attn_4d.transpose(1, 2)
    with torch.enable_grad():
        dq, dk, dv = torch.autograd.grad(out_bhsd, (q_leaf, k_leaf, v_leaf), d_attn_bhsd, retain_graph=retain_graph)
    return dq, dk, dv


def capture_dense_pair(
    device: torch.device,
    saved_outputs: list[torch.Tensor | None],
    *,
    graph_owned: bool,
    forward: Callable[[list[Any]], None],
    backward: Callable[[list[Any], bool], None],
) -> tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, list[Any]]:
    """Warm a dense trunk on a side stream and capture paired passes in one pool.

    Each forward saves one attention context per layer. The backward needs to
    retain its graph only during capture, not during the disposable warm-up.
    """
    pool = torch.cuda.graph_pool_handle()
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    warm_ctx: list[Any] = [None] * len(saved_outputs)
    with torch.cuda.stream(side):
        forward(warm_ctx)
        backward(warm_ctx, False)
    del warm_ctx
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize(device)

    if graph_owned:
        # Release warm outputs before FA3 allocates their replacements in the graph pool.
        saved_outputs[:] = [None] * len(saved_outputs)
    ctx: list[Any] = [None] * len(saved_outputs)
    fwd_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd_graph, pool=pool):
        forward(ctx)
    bwd_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(bwd_graph, pool=pool):
        backward(ctx, True)
    return fwd_graph, bwd_graph, ctx
