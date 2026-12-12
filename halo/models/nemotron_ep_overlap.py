"""Opt-in dual-stream shared-expert and 2-chunk A/B async DeepEP overlap for Nemotron-H MoE
(``HALO_NEMOTRON_EP_OVERLAP``). Owns both routed and shared paths in one autograd function so DP-average hooks fire in
deterministic rank-uniform order after all DeepEP collectives finish."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag, nemotron_async_precompile_enabled, nemotron_cold_step1_opt_enabled
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_ep_wire import (
    chunk_epilogue_add,
    gather_reduce_rows_padded,
    pad_wire_bf16,
    unsort_weight_grad,
    warm_nemotron_ep_wire_kernels,
)
from halo.kernels.nemotron_h_moe import (
    compact_adjoint_moe,
    relu2_adjoint_backward,
    relu2_mlp_backward,
    relu2_square_readonly,
    warm_nemotron_moe_kernels,
    warm_nemotron_moe_readonly_kernels,
)
from halo.kernels.nemotron_precompile import (
    warm_nemotron_ep_overlap_grouped_mm_only,
    warm_nemotron_expert_kernels_once,
)
from halo.models.gradient_checkpointing import active_recompute_scope

_AB_MIN_TOKENS = 2048

# Lowercase mutable module state (conventions: UPPER_SNAKE is immutable only).
_side_streams: dict[int, torch.cuda.Stream] = {}
_overlap_stats: dict[str, int] = {
    "ep1_overlapped": 0,
    "elastic_1chunk": 0,
    "elastic_2chunk_ab": 0,
    "legacy_overlapped": 0,
    "replay_hits": 0,
    "fallback": 0,
}


@dataclass
class _ChunkState:
    empty: bool
    n_recv: int
    w_shape: tuple[int, ...]
    experts_per_rank: int = 0
    recv_x: torch.Tensor | None = None
    r: torch.Tensor | None = None
    recv_topk_idx: torch.Tensor | None = None
    sorted_weights: torch.Tensor | None = None
    sorted_expert_ids: torch.Tensor | None = None
    sorted_token_idx: torch.Tensor | None = None
    inv_map: torch.Tensor | None = None
    offs_i32: torch.Tensor | None = None


def nemotron_ep_overlap_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_EP_OVERLAP`` enables async DeepEP + shared-expert overlap (off by default)."""
    return env_flag("HALO_NEMOTRON_EP_OVERLAP", False)


def get_nemotron_ep_overlap_stats() -> dict[str, int]:
    """Snapshot of EP-overlap execution counters."""
    return dict(_overlap_stats)


def reset_nemotron_ep_overlap_stats() -> None:
    """Reset EP-overlap execution counters to zero."""
    for key in _overlap_stats:
        _overlap_stats[key] = 0


def _get_side_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _side_streams.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _side_streams[dev_idx] = stream
    return stream


def _record_stream_if_cuda(tensor: torch.Tensor | None, stream: torch.cuda.Stream) -> None:
    if tensor is not None and tensor.is_cuda:
        tensor.record_stream(stream)


def _normalize_grad_2d(grad_out: torch.Tensor, hidden: int, dtype: torch.dtype) -> torch.Tensor:
    do_2d = grad_out.reshape(-1, hidden)
    if do_2d.dtype != dtype:
        do_2d = do_2d.to(dtype)
    if any(s == 0 for s in do_2d.stride()) or not do_2d.is_contiguous():
        do_2d = do_2d.contiguous()
    return do_2d


def _shared_forward_up(x_2d: torch.Tensor, up_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    uw = up_w if up_w.dtype == x_2d.dtype else up_w.to(x_2d.dtype)
    up_out = F.linear(x_2d, uw)
    return relu2_square_readonly(up_out)


def _shared_forward_down(act_sh: torch.Tensor, down_w: torch.Tensor, residual_2d: torch.Tensor | None) -> torch.Tensor:
    dw = down_w if down_w.dtype == act_sh.dtype else down_w.to(act_sh.dtype)
    if residual_2d is not None:
        res = residual_2d if residual_2d.dtype == act_sh.dtype else residual_2d.to(act_sh.dtype)
        return torch.addmm(res, act_sh, dw.t())
    return F.linear(act_sh, dw)


def _shared_backward_part1(
    do_2d: torch.Tensor,
    saved_h: torch.Tensor | None,
    down_w: torch.Tensor | None,
    *,
    needs_x: bool,
    needs_sh_up: bool,
    needs_sh_down: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if saved_h is None or down_w is None:
        return None, None
    dtype = do_2d.dtype
    dw = down_w if down_w.dtype == dtype else down_w.to(dtype)
    if needs_x or needs_sh_up:
        da = torch.mm(do_2d, dw)
        du, act = relu2_mlp_backward(saved_h, da, need_a=needs_sh_down, apply_relu=True)
        d_sh_down = torch.mm(do_2d.t(), act) if needs_sh_down else None
        del act
    elif needs_sh_down:
        _, act = relu2_square_readonly(saved_h)
        du = None
        d_sh_down = torch.mm(do_2d.t(), act)
        del act
    else:
        return None, None
    if d_sh_down is not None and d_sh_down.dtype != down_w.dtype:
        d_sh_down = d_sh_down.to(down_w.dtype)
    return du, d_sh_down


def _shared_backward_part2(
    du: torch.Tensor | None,
    x_2d: torch.Tensor,
    up_w: torch.Tensor | None,
    *,
    needs_x: bool,
    needs_sh_up: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if du is None or up_w is None:
        return None, None
    uw = up_w if up_w.dtype == du.dtype else up_w.to(du.dtype)
    dx_sh = torch.mm(du, uw) if needs_x else None
    d_sh_up = torch.mm(du.t(), x_2d) if needs_sh_up else None
    if d_sh_up is not None and d_sh_up.dtype != up_w.dtype:
        d_sh_up = d_sh_up.to(up_w.dtype)
    return dx_sh, d_sh_up


def _routed_chunk_forward(
    recv_x_pad: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    recv_counts: tuple[int, ...] | None,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    experts_per_rank: int,
    hidden: int,
    padded_hidden: int,
    *,
    skip_down_output: bool = False,
) -> tuple[torch.Tensor | None, _ChunkState]:
    n_recv = recv_x_pad.shape[0]
    dtype = recv_x_pad.dtype
    w_shape = tuple(recv_topk_weights.shape)
    if n_recv == 0 or (recv_counts is not None and sum(recv_counts) == 0):
        out_pad = (
            None if skip_down_output else torch.zeros((n_recv, padded_hidden), device=recv_x_pad.device, dtype=dtype)
        )
        return out_pad, _ChunkState(empty=True, n_recv=n_recv, w_shape=w_shape, experts_per_rank=experts_per_rank)

    recv_x = recv_x_pad[:, :hidden] if recv_x_pad.shape[-1] != hidden else recv_x_pad
    sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
        recv_topk_idx, recv_topk_weights.detach(), experts_per_rank, recv_counts
    )
    if sorted_token_idx.shape[0] == 0:
        out_pad = (
            None if skip_down_output else torch.zeros((n_recv, padded_hidden), device=recv_x_pad.device, dtype=dtype)
        )
        return out_pad, _ChunkState(empty=True, n_recv=n_recv, w_shape=w_shape, experts_per_rank=experts_per_rank)

    offs_i32 = offs.to(torch.int32)
    up_w = up_proj if up_proj.dtype == dtype else up_proj.to(dtype)

    sorted_tokens = recv_x.index_select(0, sorted_token_idx)
    h = F.grouped_mm(sorted_tokens, up_w, offs=offs_i32)
    del sorted_tokens

    if skip_down_output:
        r = h.contiguous()
        out_pad = None
    else:
        down_w = down_proj if down_proj.dtype == dtype else down_proj.to(dtype)
        r, a = relu2_square_readonly(h)
        expert_out = F.grouped_mm(a, down_w, offs=offs_i32)
        del a
        w_out = sorted_weights.detach()
        if w_out.dtype != dtype:
            w_out = w_out.to(dtype)
        out_pad = gather_reduce_rows_padded(expert_out, inv_map, w_out, padded_hidden)
        del expert_out

    return out_pad, _ChunkState(
        empty=False,
        n_recv=n_recv,
        w_shape=w_shape,
        experts_per_rank=experts_per_rank,
        recv_x=recv_x,
        r=r,
        recv_topk_idx=recv_topk_idx.detach(),
        sorted_weights=sorted_weights.detach(),
        sorted_expert_ids=sorted_expert_ids.detach(),
        sorted_token_idx=sorted_token_idx.detach(),
        inv_map=inv_map.detach(),
        offs_i32=offs_i32,
    )


def _routed_chunk_backward_dgrad(
    state: _ChunkState,
    grad_out_pad: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    hidden: int,
    padded_hidden: int,
    needs_x: bool,
    needs_w: bool,
    needs_up: bool,
    needs_down: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if state.empty:
        grad_recv_pad = (
            torch.zeros((state.n_recv, padded_hidden), device=grad_out_pad.device, dtype=grad_out_pad.dtype)
            if needs_x
            else None
        )
        grad_recv_w = torch.zeros(state.w_shape, device=grad_out_pad.device, dtype=torch.float32) if needs_w else None
        grad_down = torch.zeros_like(down_proj) if needs_down else None
        return grad_recv_pad, grad_recv_w, grad_down, None

    assert state.recv_x is not None and state.r is not None and state.sorted_weights is not None
    assert state.sorted_token_idx is not None and state.inv_map is not None and state.offs_i32 is not None

    dtype = state.recv_x.dtype
    grad_out = grad_out_pad[:, :hidden] if grad_out_pad.shape[-1] != hidden else grad_out_pad
    if grad_out.stride(-1) != 1 or any(s == 0 for s in grad_out.stride()):
        grad_out = grad_out.contiguous()
    if grad_out.dtype != dtype:
        grad_out = grad_out.to(dtype)

    up_w = up_proj if up_proj.dtype == dtype else up_proj.to(dtype)
    down_w = down_proj if down_proj.dtype == dtype else down_proj.to(dtype)

    g_sorted = grad_out.index_select(0, state.sorted_token_idx)
    need_dh = needs_x or needs_up
    need_u = need_dh or needs_w
    u = F.grouped_mm(g_sorted, down_w.transpose(-2, -1), offs=state.offs_i32) if need_u else torch.empty_like(state.r)

    dh, wa, dw = relu2_adjoint_backward(
        state.r,
        u,
        state.sorted_weights.detach(),
        need_dh=need_dh,
        need_wa=needs_down,
        need_dw=needs_w,
        apply_relu=True,
    )
    del u

    grad_down = None
    if needs_down and wa is not None:
        grad_down = F.grouped_mm(wa.transpose(-2, -1), g_sorted, offs=state.offs_i32)
        if grad_down.dtype != down_proj.dtype:
            grad_down = grad_down.to(down_proj.dtype)
    del wa, g_sorted

    grad_recv_pad = None
    if needs_x and dh is not None:
        dx_sorted = F.grouped_mm(dh, up_w.transpose(-2, -1), offs=state.offs_i32)
        grad_recv_pad = gather_reduce_rows_padded(dx_sorted, state.inv_map, None, padded_hidden)
        del dx_sorted

    grad_recv_w = None
    if needs_w and dw is not None:
        assert state.sorted_expert_ids is not None and state.recv_topk_idx is not None
        grad_recv_w = unsort_weight_grad(
            dw, state.sorted_expert_ids, state.inv_map, state.recv_topk_idx, state.experts_per_rank
        )

    return grad_recv_pad, grad_recv_w, grad_down, (dh if needs_up else None)


def _routed_chunk_backward_wgrad_up(
    state: _ChunkState, dh: torch.Tensor | None, up_proj: torch.Tensor, *, needs_up: bool
) -> torch.Tensor | None:
    if not needs_up:
        return None
    if state.empty or dh is None:
        return torch.zeros_like(up_proj)
    assert state.recv_x is not None and state.sorted_token_idx is not None and state.offs_i32 is not None
    x_sorted = state.recv_x.index_select(0, state.sorted_token_idx)
    grad_up = F.grouped_mm(x_sorted.transpose(-2, -1), dh, offs=state.offs_i32)
    del x_sorted
    if grad_up.dtype != up_proj.dtype:
        grad_up = grad_up.to(up_proj.dtype)
    return grad_up


def _is_async_elastic_backend(dispatcher: object) -> bool:
    backend = getattr(dispatcher, "backend", None)
    if backend is None:
        return False
    return (
        hasattr(backend, "_padded_hidden")
        and hasattr(backend, "_resolved_num_sms")
        and hasattr(backend, "_arena")
        and hasattr(dispatcher, "_ensure_buffer")
    )


def _buffer_supports_async_overlap(buf: object) -> bool:
    return (
        buf is not None
        and callable(getattr(buf, "capture", None))
        and callable(getattr(buf, "get_comm_stream", None))
        and callable(getattr(buf, "dispatch", None))
        and callable(getattr(buf, "combine", None))
    )


class _OverlappedEP1Function(torch.autograd.Function):
    """Single-GPU / ep_size=1 dual-stream shared-expert + compact-adjoint routed MoE in one autograd node."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        res_2d: torch.Tensor | None,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sh_up_w: torch.Tensor | None,
        sh_down_w: torch.Tensor | None,
        experts_per_rank: int,
    ) -> torch.Tensor:
        hidden = flat.shape[-1]
        has_shared = sh_up_w is not None and sh_down_w is not None
        main = torch.cuda.current_stream(flat.device)

        saved_h = None
        shared_out = None
        if has_shared:
            side = _get_side_stream(flat.device)
            side.wait_stream(main)
            flat.record_stream(side)
            _record_stream_if_cuda(res_2d, side)
            _record_stream_if_cuda(sh_up_w, side)
            _record_stream_if_cuda(sh_down_w, side)
            with torch.cuda.stream(side):
                saved_h, act_sh = _shared_forward_up(flat, sh_up_w)
                shared_out = _shared_forward_down(act_sh, sh_down_w, res_2d)
                del act_sh

        routed_out, state = _routed_chunk_forward(
            flat,
            topk_idx,
            topk_weights,
            None,
            up_proj,
            down_proj,
            experts_per_rank,
            hidden,
            hidden,
        )
        assert routed_out is not None

        if has_shared:
            main.wait_stream(side)
            _record_stream_if_cuda(saved_h, main)
            _record_stream_if_cuda(shared_out, main)
            out = chunk_epilogue_add(routed_out, None, shared_out, None, hidden)
        else:
            out = chunk_epilogue_add(routed_out, None, None, res_2d, hidden)

        ctx.chunk_state = state
        ctx.hidden = hidden
        ctx.has_shared = has_shared
        ctx.res_dtype = res_2d.dtype if res_2d is not None else flat.dtype
        ctx.w_dtype = topk_weights.dtype
        ctx.save_for_backward(flat, up_proj, down_proj, sh_up_w, sh_down_w, saved_h)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        flat, up_proj, down_proj, sh_up_w, sh_down_w, saved_h = ctx.saved_tensors
        state: _ChunkState = ctx.chunk_state
        ctx.chunk_state = None
        hidden = ctx.hidden
        needs_x, needs_res, _, needs_w, needs_up, needs_down, needs_sh_up, needs_sh_down = ctx.needs_input_grad[:8]
        do_2d = _normalize_grad_2d(grad_output, hidden, flat.dtype)
        main = torch.cuda.current_stream(do_2d.device)

        dx_sh = None
        d_sh_up = None
        d_sh_down = None
        if ctx.has_shared:
            side = _get_side_stream(do_2d.device)
            side.wait_stream(main)
            do_2d.record_stream(side)
            flat.record_stream(side)
            _record_stream_if_cuda(saved_h, side)
            _record_stream_if_cuda(sh_up_w, side)
            _record_stream_if_cuda(sh_down_w, side)
            with torch.cuda.stream(side):
                du_sh, d_sh_down = _shared_backward_part1(
                    do_2d,
                    saved_h,
                    sh_down_w,
                    needs_x=needs_x,
                    needs_sh_up=needs_sh_up,
                    needs_sh_down=needs_sh_down,
                )
                dx_sh, d_sh_up = _shared_backward_part2(du_sh, flat, sh_up_w, needs_x=needs_x, needs_sh_up=needs_sh_up)
                del du_sh

        grad_x_routed, grad_w, grad_down, dh = _routed_chunk_backward_dgrad(
            state,
            do_2d,
            up_proj,
            down_proj,
            hidden=hidden,
            padded_hidden=hidden,
            needs_x=needs_x,
            needs_w=needs_w,
            needs_up=needs_up,
            needs_down=needs_down,
        )
        grad_up = _routed_chunk_backward_wgrad_up(state, dh, up_proj, needs_up=needs_up)
        del dh

        if ctx.has_shared:
            main.wait_stream(side)
            _record_stream_if_cuda(dx_sh, main)
            _record_stream_if_cuda(d_sh_up, main)
            _record_stream_if_cuda(d_sh_down, main)

        grad_flat = None
        if needs_x:
            if grad_x_routed is not None:
                grad_flat = chunk_epilogue_add(grad_x_routed, None, dx_sh, None, hidden)
            else:
                grad_flat = dx_sh
        grad_res = (
            (grad_output.to(ctx.res_dtype) if grad_output.dtype != ctx.res_dtype else grad_output)
            if needs_res
            else None
        )
        grad_topk_w = grad_w.to(ctx.w_dtype) if (needs_w and grad_w is not None) else None
        return grad_flat, grad_res, None, grad_topk_w, grad_up, grad_down, d_sh_up, d_sh_down, None


class _OverlappedElasticEPFunction(torch.autograd.Function):
    """Unified async DeepEP ElasticBuffer + shared-expert + optional 2-chunk A/B pipelined MoE autograd function."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        res_2d: torch.Tensor | None,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sh_up_w: torch.Tensor | None,
        sh_down_w: torch.Tensor | None,
        mixer: nn.Module,
        use_ab: bool,
        replay_slot: dict | None,
        is_recompute: bool,
    ) -> torch.Tensor:
        n_tokens, hidden = flat.shape
        dtype = flat.dtype
        dispatcher = mixer.dispatcher
        backend = dispatcher.backend
        experts_per_rank = int(mixer.experts_per_rank)
        padded_hidden = int(backend._padded_hidden)
        has_shared = sh_up_w is not None and sh_down_w is not None

        if is_recompute:
            assert replay_slot is not None
            _overlap_stats["replay_hits"] += 1
            chunks_cache = replay_slot.pop("chunks")
            combined_cache = replay_slot.pop("combined")
            split = replay_slot.pop("split")

            saved_h = None
            shared_out = None
            if has_shared:
                saved_h, act_sh = _shared_forward_up(flat, sh_up_w)
                shared_out = _shared_forward_down(act_sh, sh_down_w, res_2d)
                del act_sh

            chunks: list[_ChunkState] = []
            handles: list[object] = []
            for recv_x_pad, recv_idx, recv_w, handle, recv_counts in chunks_cache:
                _, st = _routed_chunk_forward(
                    recv_x_pad,
                    recv_idx,
                    recv_w,
                    recv_counts,
                    up_proj,
                    down_proj,
                    experts_per_rank,
                    hidden,
                    padded_hidden,
                    skip_down_output=True,
                )
                chunks.append(st)
                handles.append(handle)

            if len(combined_cache) == 1:
                out = chunk_epilogue_add(combined_cache[0], None, shared_out, None if has_shared else res_2d, hidden)
            else:
                out = chunk_epilogue_add(
                    combined_cache[0], combined_cache[1], shared_out, None if has_shared else res_2d, hidden
                )
        else:
            buf = backend.buffer
            comm_stream = buf.get_comm_stream()
            compute_stream = torch.cuda.current_stream(flat.device)
            arena_cap = int(backend._arena.capacity)
            num_sms = int(backend._resolved_num_sms)
            num_qps = int(backend._arena.num_qps)
            num_experts = int(dispatcher.num_experts)

            x_pad = pad_wire_bf16(flat, padded_hidden)
            idx_i64 = topk_idx.contiguous().to(torch.int64)
            w_f32 = topk_weights.detach().to(torch.float32).contiguous()
            x_pad.record_stream(comm_stream)
            idx_i64.record_stream(comm_stream)
            w_f32.record_stream(comm_stream)

            saved_h = None
            act_sh = None
            shared_out = None

            if not use_ab:
                _overlap_stats["elastic_1chunk"] += 1
                split = n_tokens
                evt_disp = buf.capture()
                if has_shared:
                    saved_h, act_sh = _shared_forward_up(flat, sh_up_w)

                with mixer._perf("ep.dispatch"):
                    recv_x_pad, recv_idx, recv_w, handle_a, evt_disp_done = buf.dispatch(
                        x_pad,
                        topk_idx=idx_i64,
                        topk_weights=w_f32,
                        num_experts=num_experts,
                        num_max_tokens_per_rank=arena_cap,
                        num_sms=num_sms,
                        num_qps=num_qps,
                        previous_event=evt_disp,
                        async_with_compute_stream=True,
                        allocate_on_comm_stream=True,
                    )
                counts_a = tuple(handle_a.num_recv_tokens_per_expert_list)
                evt_disp_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(recv_x_pad, compute_stream)
                _record_stream_if_cuda(recv_idx, compute_stream)
                _record_stream_if_cuda(recv_w, compute_stream)

                with mixer._perf("ep.expert_compute"):
                    out_pad_a, chunk_a = _routed_chunk_forward(
                        recv_x_pad,
                        recv_idx,
                        recv_w,
                        counts_a,
                        up_proj,
                        down_proj,
                        experts_per_rank,
                        hidden,
                        padded_hidden,
                    )
                assert out_pad_a is not None

                out_pad_a.record_stream(comm_stream)
                evt_comb = buf.capture()
                with mixer._perf("ep.combine"):
                    combined_a, _, evt_comb_done = buf.combine(
                        out_pad_a,
                        handle=handle_a,
                        topk_weights=None,
                        num_qps=num_qps,
                        previous_event=evt_comb,
                        async_with_compute_stream=True,
                        allocate_on_comm_stream=True,
                    )
                if has_shared and act_sh is not None:
                    shared_out = _shared_forward_down(act_sh, sh_down_w, res_2d)
                    del act_sh

                evt_comb_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(combined_a, compute_stream)
                out = chunk_epilogue_add(combined_a, None, shared_out, None if has_shared else res_2d, hidden)

                chunks = [chunk_a]
                handles = [handle_a]
                if replay_slot is not None:
                    replay_slot["split"] = split
                    replay_slot["chunks"] = [
                        (recv_x_pad.detach(), recv_idx.detach(), recv_w.detach(), handle_a, counts_a)
                    ]
                    replay_slot["combined"] = (combined_a.detach(),)
            else:
                _overlap_stats["elastic_2chunk_ab"] += 1
                split = n_tokens // 2
                x_pad_a, x_pad_b = x_pad[:split], x_pad[split:]
                idx_a, idx_b = idx_i64[:split], idx_i64[split:]
                w_a, w_b = w_f32[:split], w_f32[split:]

                # Capture both dispatch-ready events right after wire padding so dispatch(B) never waits on shared_up.
                evt_da = buf.capture()
                evt_db = buf.capture()
                if has_shared:
                    saved_h, act_sh = _shared_forward_up(flat, sh_up_w)

                # Phase F1: dispatch(A) on comm_stream || shared_up + relu2 on compute_stream.
                with mixer._perf("ep.dispatch"):
                    recv_x_a, recv_idx_a, recv_w_a, handle_a, evt_da_done = buf.dispatch(
                        x_pad_a,
                        topk_idx=idx_a,
                        topk_weights=w_a,
                        num_experts=num_experts,
                        num_max_tokens_per_rank=arena_cap,
                        num_sms=num_sms,
                        num_qps=num_qps,
                        previous_event=evt_da,
                        async_with_compute_stream=True,
                        allocate_on_comm_stream=True,
                    )
                counts_a = tuple(handle_a.num_recv_tokens_per_expert_list)
                evt_da_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(recv_x_a, compute_stream)
                _record_stream_if_cuda(recv_idx_a, compute_stream)
                _record_stream_if_cuda(recv_w_a, compute_stream)

                # Phase F2: routed_fwd(A) queued on compute_stream || dispatch(B) on comm_stream.
                with mixer._perf("ep.expert_compute"):
                    out_pad_a, chunk_a = _routed_chunk_forward(
                        recv_x_a,
                        recv_idx_a,
                        recv_w_a,
                        counts_a,
                        up_proj,
                        down_proj,
                        experts_per_rank,
                        hidden,
                        padded_hidden,
                    )
                assert out_pad_a is not None

                with mixer._perf("ep.dispatch"):
                    recv_x_b, recv_idx_b, recv_w_b, handle_b, evt_db_done = buf.dispatch(
                        x_pad_b,
                        topk_idx=idx_b,
                        topk_weights=w_b,
                        num_experts=num_experts,
                        num_max_tokens_per_rank=arena_cap,
                        num_sms=num_sms,
                        num_qps=num_qps,
                        previous_event=evt_db,
                        async_with_compute_stream=True,
                        allocate_on_comm_stream=True,
                    )
                counts_b = tuple(handle_b.num_recv_tokens_per_expert_list)

                # Phase F3: combine(A) on comm_stream (non-blocking) || routed_fwd(B) on compute_stream.
                out_pad_a.record_stream(comm_stream)
                evt_ca = buf.capture()
                with mixer._perf("ep.combine"):
                    combined_a, _, evt_ca_done = buf.combine(
                        out_pad_a,
                        handle=handle_a,
                        topk_weights=None,
                        num_qps=num_qps,
                        previous_event=evt_ca,
                        async_with_compute_stream=True,
                        allocate_on_comm_stream=True,
                    )

                evt_db_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(recv_x_b, compute_stream)
                _record_stream_if_cuda(recv_idx_b, compute_stream)
                _record_stream_if_cuda(recv_w_b, compute_stream)

                with mixer._perf("ep.expert_compute"):
                    out_pad_b, chunk_b = _routed_chunk_forward(
                        recv_x_b,
                        recv_idx_b,
                        recv_w_b,
                        counts_b,
                        up_proj,
                        down_proj,
                        experts_per_rank,
                        hidden,
                        padded_hidden,
                    )
                assert out_pad_b is not None

                # Phase F4: combine(B) on comm_stream (non-blocking) || shared_down on compute_stream.
                out_pad_b.record_stream(comm_stream)
                evt_cb = buf.capture()
                with mixer._perf("ep.combine"):
                    combined_b, _, evt_cb_done = buf.combine(
                        out_pad_b,
                        handle=handle_b,
                        topk_weights=None,
                        num_qps=num_qps,
                        previous_event=evt_cb,
                        async_with_compute_stream=True,
                        allocate_on_comm_stream=True,
                    )
                if has_shared and act_sh is not None:
                    shared_out = _shared_forward_down(act_sh, sh_down_w, res_2d)
                    del act_sh

                evt_ca_done.current_stream_wait(release_handle=True)
                evt_cb_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(combined_a, compute_stream)
                _record_stream_if_cuda(combined_b, compute_stream)
                out = chunk_epilogue_add(combined_a, combined_b, shared_out, None if has_shared else res_2d, hidden)

                chunks = [chunk_a, chunk_b]
                handles = [handle_a, handle_b]
                if replay_slot is not None:
                    replay_slot["split"] = split
                    replay_slot["chunks"] = [
                        (recv_x_a.detach(), recv_idx_a.detach(), recv_w_a.detach(), handle_a, counts_a),
                        (recv_x_b.detach(), recv_idx_b.detach(), recv_w_b.detach(), handle_b, counts_b),
                    ]
                    replay_slot["combined"] = (combined_a.detach(), combined_b.detach())

        ctx.chunks = chunks
        ctx.handles = handles
        ctx.split = split
        ctx.hidden = hidden
        ctx.padded_hidden = padded_hidden
        ctx.has_shared = has_shared
        ctx.backend = backend
        ctx.res_dtype = res_2d.dtype if res_2d is not None else dtype
        ctx.w_dtype = topk_weights.dtype
        ctx.save_for_backward(flat, up_proj, down_proj, sh_up_w, sh_down_w, saved_h)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        flat, up_proj, down_proj, sh_up_w, sh_down_w, saved_h = ctx.saved_tensors
        chunks: list[_ChunkState] = ctx.chunks
        handles: list[object] = ctx.handles
        backend = ctx.backend
        ctx.chunks = None
        ctx.handles = None
        ctx.backend = None

        hidden = ctx.hidden
        padded_hidden = ctx.padded_hidden
        dtype = flat.dtype
        needs_x, needs_res, _, needs_w, needs_up, needs_down, needs_sh_up, needs_sh_down = ctx.needs_input_grad[:8]
        do_2d = _normalize_grad_2d(grad_output, hidden, dtype)

        buf = backend.buffer
        comm_stream = buf.get_comm_stream()
        compute_stream = torch.cuda.current_stream(do_2d.device)
        num_sms = int(backend._resolved_num_sms)
        num_qps = int(backend._arena.num_qps)

        grad_pad = pad_wire_bf16(do_2d, padded_hidden)
        grad_pad.record_stream(comm_stream)

        need_comm_back = needs_x or needs_w

        if len(handles) == 1:
            chunk_a = chunks[0]
            handle_a = handles[0]

            # Phase B1: combine_bwd (handle-reusing dispatch, zero CPU sync) || shared_bwd_p1.
            evt_cb = buf.capture()
            grad_recv_a, _, _, _, evt_cb_done = buf.dispatch(
                grad_pad,
                handle=handle_a,
                num_sms=num_sms,
                num_qps=num_qps,
                previous_event=evt_cb,
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
            )
            du_sh, d_sh_down = _shared_backward_part1(
                do_2d,
                saved_h,
                sh_down_w,
                needs_x=needs_x,
                needs_sh_up=needs_sh_up,
                needs_sh_down=needs_sh_down,
            )
            evt_cb_done.current_stream_wait(release_handle=True)
            _record_stream_if_cuda(grad_recv_a, compute_stream)

            # Phase B2: routed dgrad + dW_down (defer dW_up to Phase B3 with zero extra peak VRAM).
            g_recv_in_a, g_recv_w_a, grad_down, dh_a = _routed_chunk_backward_dgrad(
                chunk_a,
                grad_recv_a,
                up_proj,
                down_proj,
                hidden=hidden,
                padded_hidden=padded_hidden,
                needs_x=needs_x,
                needs_w=needs_w,
                needs_up=needs_up,
                needs_down=needs_down,
            )

            # Phase B3: dispatch_bwd (combine, zero CPU sync) || dW_up + shared_bwd_p2.
            grad_x_a = None
            grad_w_a = None
            evt_db_done = None
            if need_comm_back:
                if g_recv_in_a is None:
                    g_recv_in_a = torch.zeros((chunk_a.n_recv, padded_hidden), device=do_2d.device, dtype=dtype)
                g_recv_in_a.record_stream(comm_stream)
                _record_stream_if_cuda(g_recv_w_a, comm_stream)
                evt_db = buf.capture()
                grad_x_a, grad_w_a, evt_db_done = buf.combine(
                    g_recv_in_a,
                    handle=handle_a,
                    topk_weights=g_recv_w_a,
                    num_qps=num_qps,
                    previous_event=evt_db,
                    async_with_compute_stream=True,
                    allocate_on_comm_stream=True,
                )

            grad_up = _routed_chunk_backward_wgrad_up(chunk_a, dh_a, up_proj, needs_up=needs_up)
            del dh_a
            dx_sh, d_sh_up = _shared_backward_part2(du_sh, flat, sh_up_w, needs_x=needs_x, needs_sh_up=needs_sh_up)
            del du_sh

            if evt_db_done is not None:
                evt_db_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(grad_x_a, compute_stream)
                _record_stream_if_cuda(grad_w_a, compute_stream)

            grad_flat = None
            if needs_x:
                grad_flat = chunk_epilogue_add(grad_x_a, None, dx_sh, None, hidden) if grad_x_a is not None else dx_sh
            grad_topk_w = grad_w_a.to(ctx.w_dtype) if (needs_w and grad_w_a is not None) else None
        else:
            chunk_a, chunk_b = chunks[0], chunks[1]
            handle_a, handle_b = handles[0], handles[1]
            split = ctx.split
            grad_pad_a, grad_pad_b = grad_pad[:split], grad_pad[split:]

            # Capture both combine_bwd events right after wire padding so combine_bwd(B) never waits on shared_bwd.
            evt_cba = buf.capture()
            evt_cbb = buf.capture()

            # Phase B1: combine_bwd(A) on comm_stream || shared_bwd_p1 on compute_stream.
            grad_recv_a, _, _, _, evt_cba_done = buf.dispatch(
                grad_pad_a,
                handle=handle_a,
                num_sms=num_sms,
                num_qps=num_qps,
                previous_event=evt_cba,
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
            )
            du_sh, d_sh_down = _shared_backward_part1(
                do_2d,
                saved_h,
                sh_down_w,
                needs_x=needs_x,
                needs_sh_up=needs_sh_up,
                needs_sh_down=needs_sh_down,
            )

            # Phase B2: combine_bwd(B) on comm_stream || full routed_bwd(A) on compute_stream.
            grad_recv_b, _, _, _, evt_cbb_done = buf.dispatch(
                grad_pad_b,
                handle=handle_b,
                num_sms=num_sms,
                num_qps=num_qps,
                previous_event=evt_cbb,
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
            )
            evt_cba_done.current_stream_wait(release_handle=True)
            _record_stream_if_cuda(grad_recv_a, compute_stream)

            g_recv_in_a, g_recv_w_a, grad_down, dh_a = _routed_chunk_backward_dgrad(
                chunk_a,
                grad_recv_a,
                up_proj,
                down_proj,
                hidden=hidden,
                padded_hidden=padded_hidden,
                needs_x=needs_x,
                needs_w=needs_w,
                needs_up=needs_up,
                needs_down=needs_down,
            )
            grad_up = _routed_chunk_backward_wgrad_up(chunk_a, dh_a, up_proj, needs_up=needs_up)
            del dh_a

            # Phase B3: dispatch_bwd(A) on comm_stream || routed_bwd_dgrad(B) + dW_down(B) on compute_stream.
            grad_x_a = None
            grad_w_a = None
            evt_dba_done = None
            if need_comm_back:
                if g_recv_in_a is None:
                    g_recv_in_a = torch.zeros((chunk_a.n_recv, padded_hidden), device=do_2d.device, dtype=dtype)
                g_recv_in_a.record_stream(comm_stream)
                _record_stream_if_cuda(g_recv_w_a, comm_stream)
                evt_dba = buf.capture()
                grad_x_a, grad_w_a, evt_dba_done = buf.combine(
                    g_recv_in_a,
                    handle=handle_a,
                    topk_weights=g_recv_w_a,
                    num_qps=num_qps,
                    previous_event=evt_dba,
                    async_with_compute_stream=True,
                    allocate_on_comm_stream=True,
                )

            evt_cbb_done.current_stream_wait(release_handle=True)
            _record_stream_if_cuda(grad_recv_b, compute_stream)

            g_recv_in_b, g_recv_w_b, grad_down_b, dh_b = _routed_chunk_backward_dgrad(
                chunk_b,
                grad_recv_b,
                up_proj,
                down_proj,
                hidden=hidden,
                padded_hidden=padded_hidden,
                needs_x=needs_x,
                needs_w=needs_w,
                needs_up=needs_up,
                needs_down=needs_down,
            )
            if grad_down is not None and grad_down_b is not None:
                grad_down.add_(grad_down_b)
                del grad_down_b

            # Phase B4: dispatch_bwd(B) on comm_stream || dW_up(B) + shared_bwd_p2 on compute_stream.
            grad_x_b = None
            grad_w_b = None
            evt_dbb_done = None
            if need_comm_back:
                if g_recv_in_b is None:
                    g_recv_in_b = torch.zeros((chunk_b.n_recv, padded_hidden), device=do_2d.device, dtype=dtype)
                g_recv_in_b.record_stream(comm_stream)
                _record_stream_if_cuda(g_recv_w_b, comm_stream)
                evt_dbb = buf.capture()
                grad_x_b, grad_w_b, evt_dbb_done = buf.combine(
                    g_recv_in_b,
                    handle=handle_b,
                    topk_weights=g_recv_w_b,
                    num_qps=num_qps,
                    previous_event=evt_dbb,
                    async_with_compute_stream=True,
                    allocate_on_comm_stream=True,
                )

            grad_up_b = _routed_chunk_backward_wgrad_up(chunk_b, dh_b, up_proj, needs_up=needs_up)
            del dh_b
            if grad_up is not None and grad_up_b is not None:
                grad_up.add_(grad_up_b)
                del grad_up_b

            dx_sh, d_sh_up = _shared_backward_part2(du_sh, flat, sh_up_w, needs_x=needs_x, needs_sh_up=needs_sh_up)
            del du_sh

            if evt_dba_done is not None:
                evt_dba_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(grad_x_a, compute_stream)
                _record_stream_if_cuda(grad_w_a, compute_stream)
            if evt_dbb_done is not None:
                evt_dbb_done.current_stream_wait(release_handle=True)
                _record_stream_if_cuda(grad_x_b, compute_stream)
                _record_stream_if_cuda(grad_w_b, compute_stream)

            grad_flat = None
            if needs_x:
                if grad_x_a is not None and grad_x_b is not None:
                    grad_flat = chunk_epilogue_add(grad_x_a, grad_x_b, dx_sh, None, hidden)
                else:
                    grad_flat = dx_sh
            grad_topk_w = (
                torch.cat([grad_w_a, grad_w_b], dim=0).to(ctx.w_dtype)
                if (needs_w and grad_w_a is not None and grad_w_b is not None)
                else None
            )

        grad_res = (
            (grad_output.to(ctx.res_dtype) if grad_output.dtype != ctx.res_dtype else grad_output)
            if needs_res
            else None
        )
        return grad_flat, grad_res, None, grad_topk_w, grad_up, grad_down, d_sh_up, d_sh_down, None, None, None, None


class _OverlappedLegacyEPFunction(torch.autograd.Function):
    """Fallback for non-elastic (V1 legacy) EP backends: overlaps shared MLP on a side stream with dispatcher calls
    inside one autograd node so DP-average hooks stay deterministically ordered."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        res_2d: torch.Tensor | None,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sh_up_w: torch.Tensor | None,
        sh_down_w: torch.Tensor | None,
        mixer: nn.Module,
    ) -> torch.Tensor:
        hidden = flat.shape[-1]
        has_shared = sh_up_w is not None and sh_down_w is not None
        main = torch.cuda.current_stream(flat.device)

        saved_h = None
        shared_out = None
        if has_shared:
            side = _get_side_stream(flat.device)
            side.wait_stream(main)
            flat.record_stream(side)
            _record_stream_if_cuda(res_2d, side)
            _record_stream_if_cuda(sh_up_w, side)
            _record_stream_if_cuda(sh_down_w, side)
            with torch.cuda.stream(side):
                saved_h, act_sh = _shared_forward_up(flat, sh_up_w)
                shared_out = _shared_forward_down(act_sh, sh_down_w, res_2d)
                del act_sh

        with torch.enable_grad():
            f_leaf = flat.detach().requires_grad_(True)
            w_leaf = topk_weights.detach().requires_grad_(True)
            up_leaf = up_proj.detach().requires_grad_(up_proj.requires_grad)
            dn_leaf = down_proj.detach().requires_grad_(down_proj.requires_grad)
            with mixer._perf("ep.dispatch"):
                recv_x, recv_idx, recv_w, handle, recv_counts = mixer.dispatcher.dispatch(
                    f_leaf, topk_idx, w_leaf, owner=mixer
                )
            with mixer._perf("ep.expert_compute"):
                if recv_x.shape[0] > 0:
                    counts = mixer._require_recv_counts(recv_counts) if mixer.ep_size > 1 else None
                    sorted_idx, sorted_w, _, offs, inv_map = sort_routing_by_expert(
                        recv_idx, recv_w, mixer.experts_per_rank, counts
                    )
                    output = compact_adjoint_moe(
                        recv_x, sorted_w, up_leaf, dn_leaf, sorted_idx, inv_map, offs, readonly_h=True
                    )
                else:
                    output = torch.zeros((0, recv_x.shape[-1]), device=recv_x.device, dtype=flat.dtype)
            with mixer._perf("ep.combine"):
                combined = mixer.dispatcher.combine(output, recv_w, handle, owner=mixer)

        if has_shared:
            main.wait_stream(side)
            _record_stream_if_cuda(saved_h, main)
            _record_stream_if_cuda(shared_out, main)
            out = chunk_epilogue_add(combined.detach(), None, shared_out, None, hidden)
        else:
            out = chunk_epilogue_add(combined.detach(), None, None, res_2d, hidden)

        ctx.routed_graph = (f_leaf, w_leaf, up_leaf, dn_leaf, combined)
        ctx.hidden = hidden
        ctx.has_shared = has_shared
        ctx.res_dtype = res_2d.dtype if res_2d is not None else flat.dtype
        ctx.save_for_backward(flat, sh_up_w, sh_down_w, saved_h)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        flat, sh_up_w, sh_down_w, saved_h = ctx.saved_tensors
        f_leaf, w_leaf, up_leaf, dn_leaf, combined = ctx.routed_graph
        ctx.routed_graph = None
        hidden = ctx.hidden
        needs_x, needs_res, _, needs_w, needs_up, needs_down, needs_sh_up, needs_sh_down = ctx.needs_input_grad[:8]
        do_2d = _normalize_grad_2d(grad_output, hidden, flat.dtype)
        main = torch.cuda.current_stream(do_2d.device)

        dx_sh = None
        d_sh_up = None
        d_sh_down = None
        if ctx.has_shared:
            side = _get_side_stream(do_2d.device)
            side.wait_stream(main)
            do_2d.record_stream(side)
            flat.record_stream(side)
            _record_stream_if_cuda(saved_h, side)
            _record_stream_if_cuda(sh_up_w, side)
            _record_stream_if_cuda(sh_down_w, side)
            with torch.cuda.stream(side):
                du_sh, d_sh_down = _shared_backward_part1(
                    do_2d,
                    saved_h,
                    sh_down_w,
                    needs_x=needs_x,
                    needs_sh_up=needs_sh_up,
                    needs_sh_down=needs_sh_down,
                )
                dx_sh, d_sh_up = _shared_backward_part2(du_sh, flat, sh_up_w, needs_x=needs_x, needs_sh_up=needs_sh_up)
                del du_sh

        with torch.enable_grad():
            torch.autograd.backward(combined, do_2d)

        if ctx.has_shared:
            main.wait_stream(side)
            _record_stream_if_cuda(dx_sh, main)
            _record_stream_if_cuda(d_sh_up, main)
            _record_stream_if_cuda(d_sh_down, main)

        grad_flat = None
        if needs_x:
            if f_leaf.grad is not None:
                grad_flat = chunk_epilogue_add(f_leaf.grad, None, dx_sh, None, hidden)
            else:
                grad_flat = dx_sh
        grad_res = (
            (grad_output.to(ctx.res_dtype) if grad_output.dtype != ctx.res_dtype else grad_output)
            if needs_res
            else None
        )
        grad_w = w_leaf.grad if needs_w else None
        grad_up = up_leaf.grad if needs_up else None
        grad_down = dn_leaf.grad if needs_down else None
        return grad_flat, grad_res, None, grad_w, grad_up, grad_down, d_sh_up, d_sh_down, None


def supports_nemotron_ep_overlap(
    mixer: nn.Module,
    x_norm: torch.Tensor,
    *,
    identity_latent: bool,
    shared_plain_relu2: bool,
) -> bool:
    """Whether ``mixer`` and ``x_norm`` qualify for the async DeepEP + shared-expert overlap path."""
    if not nemotron_ep_overlap_enabled():
        return False
    if not (x_norm.is_cuda and x_norm.dtype == torch.bfloat16 and identity_latent):
        return False
    if not getattr(mixer, "_use_grouped_mm", False):
        return False
    if getattr(mixer, "expert_tp_size", 1) != 1:
        return False
    if mixer.up_proj.dtype != torch.bfloat16 or mixer.down_proj.dtype != torch.bfloat16:
        return False
    shared_attr = getattr(mixer, "_shared_expert_attr", "shared_experts")
    shared = getattr(mixer, shared_attr, None)
    if shared is not None:
        if not shared_plain_relu2:
            return False
        if shared.up_proj.weight.dtype != torch.bfloat16 or shared.down_proj.weight.dtype != torch.bfloat16:
            return False
    return True


def run_overlapped_ep_moe(
    mixer: nn.Module,
    x_norm: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    residual: torch.Tensor | None,
    *,
    in_single_pass: bool = False,
    ab_min_tokens: int = _AB_MIN_TOKENS,
) -> torch.Tensor:
    """Execute one Nemotron-H EP MoE layer (routed + shared + optional residual) with overlapped DeepEP comms."""
    orig_shape = x_norm.shape
    hidden = orig_shape[-1]
    dtype = x_norm.dtype
    flat = x_norm.reshape(-1, hidden)
    n_tokens = flat.shape[0]
    res_2d = residual.reshape(-1, hidden) if residual is not None else None

    dispatcher = mixer.dispatcher
    backend = getattr(dispatcher, "backend", None)
    padded_hidden = int(getattr(backend, "_padded_hidden", hidden))

    # Warm every Triton kernel ahead of the first collective so no rank stalls inside DeepEP's barrier.
    if nemotron_async_precompile_enabled():
        if nemotron_cold_step1_opt_enabled():
            warm_nemotron_ep_overlap_grouped_mm_only(mixer, flat.device, dtype, hidden, topk_idx.shape[1])
        else:
            warm_nemotron_expert_kernels_once(mixer, flat.device, dtype, hidden, topk_idx.shape[1])
    else:
        mixer._warm_expert_kernels(flat.device, dtype, hidden, topk_idx.shape[1])
    warm_nemotron_moe_kernels(flat.device, int(mixer.top_k))
    warm_nemotron_moe_readonly_kernels(flat.device)
    warm_nemotron_ep_wire_kernels(flat.device, dtype, top_k=int(mixer.top_k), padded_hidden=padded_hidden)

    mixer._record_expert_load(topk_idx)
    if getattr(mixer, "_capture_routing", False):
        mixer._captured_routing_chunks.append(topk_idx.detach().to(torch.int16))

    flat_disp = mixer._rank_uniform_dispatch_input(flat, topk_weights)

    shared_attr = getattr(mixer, "_shared_expert_attr", "shared_experts")
    shared = getattr(mixer, shared_attr, None)
    sh_up_w = shared.up_proj.weight if shared is not None else None
    sh_down_w = shared.down_proj.weight if shared is not None else None

    if getattr(dispatcher, "_noop", False) or getattr(mixer, "ep_size", 1) <= 1:
        _overlap_stats["ep1_overlapped"] += 1
        out_2d = _OverlappedEP1Function.apply(
            flat_disp,
            res_2d,
            topk_idx,
            topk_weights,
            mixer.up_proj,
            mixer.down_proj,
            sh_up_w,
            sh_down_w,
            int(mixer.experts_per_rank),
        )
        return out_2d.view(*orig_shape)

    if _is_async_elastic_backend(dispatcher):
        scope = active_recompute_scope()
        replay_slot = None
        is_recompute = False
        if scope is not None and not in_single_pass:
            replay_slot = scope.slot(mixer, "ep_overlap_replay")
            is_recompute = scope.is_recompute
        if not is_recompute:
            dispatcher._ensure_buffer(n_tokens, topk_idx.shape[1])
        if _buffer_supports_async_overlap(backend.buffer):
            # Gate 2-chunk A/B on the rank-uniform arena capacity so every EP rank issues the same collective count.
            arena_cap = int(backend._arena.capacity)
            use_ab = arena_cap >= ab_min_tokens
            out_2d = _OverlappedElasticEPFunction.apply(
                flat_disp,
                res_2d,
                topk_idx,
                topk_weights,
                mixer.up_proj,
                mixer.down_proj,
                sh_up_w,
                sh_down_w,
                mixer,
                use_ab,
                replay_slot,
                is_recompute,
            )
            return out_2d.view(*orig_shape)

    _overlap_stats["legacy_overlapped"] += 1
    out_2d = _OverlappedLegacyEPFunction.apply(
        flat_disp,
        res_2d,
        topk_idx,
        topk_weights,
        mixer.up_proj,
        mixer.down_proj,
        sh_up_w,
        sh_down_w,
        mixer,
    )
    return out_2d.view(*orig_shape)


def warm_nemotron_ep_overlap_model(model: nn.Module) -> None:
    """Compile wire-pad, gather-reduce, epilogue, and readonly ReLU^2 kernels ahead of the first EP collective."""
    if not nemotron_ep_overlap_enabled():
        return
    seen: set[tuple[torch.device, torch.dtype, int, int]] = set()
    for module in model.modules():
        if not (hasattr(module, "top_k") and hasattr(module, "up_proj") and hasattr(module, "down_proj")):
            continue
        device = module.up_proj.device
        dtype = module.up_proj.dtype
        if device.type != "cuda" or dtype != torch.bfloat16:
            continue
        dispatcher = getattr(module, "dispatcher", None)
        backend = getattr(dispatcher, "backend", None)
        hidden = int(module.up_proj.shape[1])
        padded_hidden = int(getattr(backend, "_padded_hidden", hidden))
        seen.add((device, dtype, int(module.top_k), padded_hidden))
    for device, dtype, top_k, padded_hidden in seen:
        warm_nemotron_moe_kernels(device, top_k)
        warm_nemotron_moe_readonly_kernels(device)
        warm_nemotron_ep_wire_kernels(device, dtype, top_k=top_k, padded_hidden=padded_hidden)
