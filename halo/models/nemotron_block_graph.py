"""Shared-pool CUDA Graphs for Nemotron-H's non-comm Mamba conv+scan+norm sub-block and the single opt-in
``HALO_NEMOTRON_SYNC_GRAPH_OPT`` switch (default off = exact base behavior)."""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.mamba2_scan.pipelined import pipelined_mamba2_conv_scan_norm

logger = logging.getLogger(__name__)

NEMOTRON_SYNC_GRAPH_OPT_ENV = "HALO_NEMOTRON_SYNC_GRAPH_OPT"

# Default 0: empirical 25-step ablation (diag-ce-graphs-i287 / final-bench-i287-4090) showed pipelined Mamba +
# zero-sync already saturates the launch queue, so per-layer graph capture taxed E2E25 (+56-88 ms/4L) and VRAM
# (+220-440 MiB) while slightly trailing eager steady step (+0.16-0.41 ms) from static input D2D copies.
_MAMBA_GRAPH_MAX_TOKENS = 0
_DEFAULT_MAMBA_GRAPH_WARMUP_STEPS = 1
_MIN_GRAPH_HEADROOM_FRAC = 0.03
_MIN_GRAPH_HEADROOM_BYTES = 512 * 1024 * 1024

_graph_pools: weakref.WeakKeyDictionary[nn.Module, _NemotronMambaGraphPool] = weakref.WeakKeyDictionary()
_graph_stats: dict[str, int] = {
    "mamba_graphs_captured": 0,
    "mamba_graph_replays": 0,
    "mamba_graph_declined": 0,
}


def nemotron_sync_graph_opt_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_SYNC_GRAPH_OPT`` is enabled (default off = exact base behavior)."""
    return env_flag(NEMOTRON_SYNC_GRAPH_OPT_ENV, False)


def mamba_graph_capture_enabled() -> bool:
    """Whether Mamba conv+scan+norm CUDA Graph capture is active (requires switch ON and positive token cap)."""
    return _MAMBA_GRAPH_MAX_TOKENS > 0 and nemotron_sync_graph_opt_enabled()


def get_nemotron_graph_stats() -> dict[str, int]:
    """Snapshot of Mamba CUDA Graph capture/replay counters."""
    return dict(_graph_stats)


def reset_nemotron_graph_stats() -> None:
    """Reset Mamba CUDA Graph counters to zero."""
    for key in _graph_stats:
        _graph_stats[key] = 0


def _clone_static(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.detach().clone().requires_grad_(tensor.requires_grad)


def _copy_optional(dst: torch.Tensor | None, src: torch.Tensor | None) -> None:
    if dst is not None and src is not None:
        dst.detach().copy_(src.detach())


@dataclass(frozen=True)
class MambaGraphGeometry:
    """Static shape and kernel hyper-parameters identifying one Mamba conv+scan+norm sub-block."""

    in_split: tuple[int, int, int]
    conv_split: tuple[int, int, int]
    mamba_heads: int
    mamba_head_dim: int
    mamba_groups: int
    ssm_state_size: int
    chunk_size: int
    dt_limit: tuple[float, float] | None
    norm_eps: float


@dataclass
class _MambaGraphSlot:
    layer_key: int
    signature: tuple[Any, ...]
    owner: _NemotronMambaGraphPool
    warmup_seen: int = 0
    captured: bool = False
    fwd_graph: torch.cuda.CUDAGraph | None = None
    bwd_graph: torch.cuda.CUDAGraph | None = None
    static_proj: torch.Tensor | None = None
    static_params: tuple[torch.Tensor | None, ...] = ()
    static_out: torch.Tensor | None = None
    static_g_out: torch.Tensor | None = None
    target_indices: tuple[int, ...] = ()
    static_grads: tuple[torch.Tensor, ...] = ()
    capture_output: torch.Tensor | None = None
    capture_targets: tuple[torch.Tensor, ...] = ()


def _unpack_grads(slot: _MambaGraphSlot, n_inputs: int) -> tuple[torch.Tensor | None, ...]:
    """Return ``static_dproj.detach()`` zero-copy and cloned tiny param grads (~70 KB) so FSDP2 never aliases slots."""
    out: list[torch.Tensor | None] = [None] * n_inputs
    for pos, grad in zip(slot.target_indices, slot.static_grads, strict=True):
        # Index 0 is proj (consumed immediately by in_proj backward); indices >= 1 are tiny Mamba params.
        out[pos] = grad.detach() if pos == 0 else grad.detach().clone()
    return tuple(out)


class _MambaCaptureBwdFn(torch.autograd.Function):
    """Bridge Step-2 forward capture to Step-2 backward capture for one Mamba conv+scan+norm layer."""

    @staticmethod
    def forward(
        ctx,
        slot: _MambaGraphSlot,
        proj: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        a_log: torch.Tensor,
        d_param: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
    ) -> torch.Tensor:
        ctx.slot = slot
        ctx.n_inputs = 7
        assert slot.static_out is not None
        return slot.static_out.detach()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        slot: _MambaGraphSlot = ctx.slot
        n_inputs: int = ctx.n_inputs
        ctx.slot = None
        try:
            slot.owner._capture_and_replay_backward(slot, grad_out)
            return (None, *_unpack_grads(slot, n_inputs))
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            err_msg = str(exc)
            exc.__traceback__ = None
            output = slot.capture_output
            targets = slot.capture_targets
            slot.capture_output = None
            slot.capture_targets = ()
            assert output is not None
            raw = torch.autograd.grad(
                (output,), targets, (grad_out.contiguous(),), only_inputs=True, allow_unused=True
            )
            out: list[torch.Tensor | None] = [None] * n_inputs
            for pos, grad, target in zip(slot.target_indices, raw, targets, strict=True):
                out[pos] = grad if grad is not None else torch.zeros_like(target)
            slot.owner.decline_all(f"bwd Mamba CUDA Graph capture failed: {err_msg}")
            return (None, *out)


class _MambaReplayFn(torch.autograd.Function):
    """Steady-state paired ``(fwd_graph, bwd_graph)`` replay for one Mamba conv+scan+norm layer."""

    @staticmethod
    def forward(
        ctx,
        slot: _MambaGraphSlot,
        proj: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        a_log: torch.Tensor,
        d_param: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
    ) -> torch.Tensor:
        assert slot.static_proj is not None and slot.fwd_graph is not None and slot.static_out is not None
        slot.static_proj.detach().copy_(proj.detach())
        for dst, src in zip(slot.static_params, (conv_w, conv_b, a_log, d_param, dt_bias, norm_w), strict=True):
            _copy_optional(dst, src)
        slot.fwd_graph.replay()
        _graph_stats["mamba_graph_replays"] += 1
        ctx.slot = slot
        ctx.n_inputs = 7
        return slot.static_out.detach()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        slot: _MambaGraphSlot = ctx.slot
        n_inputs: int = ctx.n_inputs
        ctx.slot = None
        assert slot.static_g_out is not None and slot.bwd_graph is not None
        slot.static_g_out.copy_(grad_out)
        slot.bwd_graph.replay()
        return (None, *_unpack_grads(slot, n_inputs))


class _NemotronMambaGraphPool:
    """Shared LIFO CUDA Graph memory pool across all uncheckpointed Mamba layers of a Nemotron-H backbone."""

    def __init__(self, warmup_steps: int = _DEFAULT_MAMBA_GRAPH_WARMUP_STEPS) -> None:
        self.warmup_steps = warmup_steps
        self._slots: dict[int, _MambaGraphSlot] = {}
        self._declined_shapes: set[tuple[Any, ...]] = set()
        self._declined_all = False
        self._logged_reasons: set[str] = set()
        self._pool: Any = None
        self._stream: torch.cuda.Stream | None = None
        self._warmed_keys: set[tuple[Any, ...]] = set()

    def _log_once(self, reason: str) -> None:
        if reason not in self._logged_reasons:
            self._logged_reasons.add(reason)
            logger.info("Nemotron-H Mamba CUDA Graph declined (%s); running eager fast path.", reason)

    def release(self) -> None:
        self._slots.clear()
        self._pool = None
        self._stream = None
        self._warmed_keys.clear()

    def decline_all(self, reason: str) -> None:
        self._declined_all = True
        _graph_stats["mamba_graph_declined"] += 1
        self._log_once(reason)
        self.release()

    def _has_headroom(self, device: torch.device) -> bool:
        free_b, total_b = torch.cuda.mem_get_info(device)
        min_free = max(int(total_b * _MIN_GRAPH_HEADROOM_FRAC), _MIN_GRAPH_HEADROOM_BYTES)
        return free_b >= min_free

    def _ensure_pool_and_stream(self, device: torch.device) -> tuple[Any, torch.cuda.Stream]:
        if self._pool is None:
            self._pool = torch.cuda.graphs.graph_pool_handle()
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        return self._pool, self._stream

    def _run_eager(
        self,
        proj: torch.Tensor,
        params: tuple[torch.Tensor | None, ...],
        geometry: MambaGraphGeometry,
    ) -> torch.Tensor:
        conv_w, conv_b, a_log, d_param, dt_bias, norm_w = params
        return pipelined_mamba2_conv_scan_norm(
            proj,
            conv_w,
            conv_b,
            a_log,
            d_param,
            dt_bias,
            norm_w,
            None,
            in_split=geometry.in_split,
            conv_split=geometry.conv_split,
            mamba_heads=geometry.mamba_heads,
            mamba_head_dim=geometry.mamba_head_dim,
            mamba_groups=geometry.mamba_groups,
            ssm_state_size=geometry.ssm_state_size,
            chunk_size=geometry.chunk_size,
            dt_limit=geometry.dt_limit,
            norm_eps=geometry.norm_eps,
            drop_states=False,
            drop_conv=False,
            out_proj_w=None,
            residual=None,
            fp8_mode="off",
        )

    def run_mamba_conv_scan_norm(
        self,
        layer_key: int,
        proj: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        a_log: torch.Tensor,
        d_param: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
        geometry: MambaGraphGeometry,
    ) -> torch.Tensor:
        params = (conv_w, conv_b, a_log, d_param, dt_bias, norm_w)
        if self._declined_all:
            return self._run_eager(proj, params, geometry)

        tokens = proj.shape[0] * proj.shape[1]
        if tokens > _MAMBA_GRAPH_MAX_TOKENS or tokens <= 0:
            return self._run_eager(proj, params, geometry)

        shape_key = (tuple(proj.shape), proj.dtype, proj.device)
        if shape_key in self._declined_shapes:
            return self._run_eager(proj, params, geometry)

        signature = (
            layer_key,
            tuple(proj.shape),
            proj.dtype,
            proj.requires_grad,
            geometry,
            tuple(None if t is None else (tuple(t.shape), t.dtype, t.requires_grad) for t in params),
        )
        slot = self._slots.get(layer_key)
        if slot is None or slot.signature != signature:
            if slot is not None and slot.captured:
                self.release()
            slot = _MambaGraphSlot(layer_key=layer_key, signature=signature, owner=self)
            self._slots[layer_key] = slot

        if slot.captured:
            return _MambaReplayFn.apply(slot, proj, conv_w, conv_b, a_log, d_param, dt_bias, norm_w)

        if slot.warmup_seen < self.warmup_steps:
            slot.warmup_seen += 1
            return self._run_eager(proj, params, geometry)

        if not self._has_headroom(proj.device):
            self._declined_shapes.add(shape_key)
            self._log_once(f"insufficient VRAM headroom at {tuple(proj.shape)}")
            return self._run_eager(proj, params, geometry)

        return self._capture_and_replay_forward(slot, proj, params, geometry)

    def _capture_and_replay_forward(
        self,
        slot: _MambaGraphSlot,
        proj: torch.Tensor,
        params: tuple[torch.Tensor | None, ...],
        geometry: MambaGraphGeometry,
    ) -> torch.Tensor:
        device = proj.device
        pool, capture_stream = self._ensure_pool_and_stream(device)
        main_stream = torch.cuda.current_stream(device)

        warm_key = (tuple(proj.shape), proj.dtype, geometry)
        if warm_key not in self._warmed_keys:
            capture_stream.wait_stream(main_stream)
            with torch.cuda.stream(capture_stream):
                w_proj = _clone_static(proj)
                w_params = tuple(_clone_static(t) for t in params)
                w_out = self._run_eager(w_proj, w_params, geometry)
                w_targets = [t for t in (w_proj, *w_params) if t is not None and t.requires_grad]
                if w_targets:
                    torch.autograd.grad(
                        (w_out,), w_targets, (torch.ones_like(w_out),), only_inputs=True, allow_unused=True
                    )
                del w_proj, w_params, w_out, w_targets
            torch.cuda.synchronize(device)
            self._warmed_keys.add(warm_key)

        try:
            static_proj = _clone_static(proj)
            static_params = tuple(_clone_static(t) for t in params)
            all_static = (static_proj, *static_params)
            target_indices = tuple(i for i, t in enumerate(all_static) if t is not None and t.requires_grad)
            if not target_indices:
                return self._run_eager(proj, params, geometry)
            capture_targets = tuple(all_static[i] for i in target_indices)

            capture_stream.wait_stream(main_stream)
            fwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream):
                static_out = self._run_eager(static_proj, static_params, geometry)
            main_stream.wait_stream(capture_stream)

            fwd_graph.replay()

            slot.fwd_graph = fwd_graph
            slot.static_proj = static_proj
            slot.static_params = static_params
            slot.static_out = static_out.detach()
            slot.target_indices = target_indices
            slot.capture_output = static_out
            slot.capture_targets = capture_targets
            conv_w, conv_b, a_log, d_param, dt_bias, norm_w = params
            return _MambaCaptureBwdFn.apply(slot, proj, conv_w, conv_b, a_log, d_param, dt_bias, norm_w)
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            err = str(exc)
            exc.__traceback__ = None
            self.decline_all(f"fwd Mamba CUDA Graph capture failed: {err}")
            return self._run_eager(proj, params, geometry)

    def _capture_and_replay_backward(self, slot: _MambaGraphSlot, grad_out: torch.Tensor) -> None:
        device = grad_out.device
        pool, capture_stream = self._ensure_pool_and_stream(device)
        main_stream = torch.cuda.current_stream(device)
        assert slot.capture_output is not None

        static_g_out = grad_out.detach().contiguous().clone()
        output = slot.capture_output
        targets = slot.capture_targets

        capture_stream.wait_stream(main_stream)
        bwd_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream):
            raw_grads = torch.autograd.grad((output,), targets, (static_g_out,), only_inputs=True, allow_unused=True)
            static_grads = tuple(
                g if g is not None else torch.zeros_like(t) for g, t in zip(raw_grads, targets, strict=True)
            )
        main_stream.wait_stream(capture_stream)

        bwd_graph.replay()

        slot.capture_output = None
        slot.capture_targets = ()
        slot.bwd_graph = bwd_graph
        slot.static_g_out = static_g_out
        slot.static_grads = static_grads
        slot.captured = True
        _graph_stats["mamba_graphs_captured"] += 1


def get_nemotron_mamba_graph_pool(backbone: nn.Module) -> _NemotronMambaGraphPool:
    """Return or create the shared-pool Mamba CUDA Graph cache keyed weakly to ``backbone``."""
    pool = _graph_pools.get(backbone)
    if pool is None:
        pool = _NemotronMambaGraphPool()
        _graph_pools[backbone] = pool
    return pool


def release_nemotron_mamba_graph_pool(backbone: nn.Module) -> None:
    """Release any captured Mamba CUDA Graphs attached to ``backbone``."""
    pool = _graph_pools.pop(backbone, None)
    if pool is not None:
        pool.release()


def can_use_mamba_conv_scan_graph(
    block: nn.Module,
    proj: torch.Tensor,
    *,
    seq_idx: torch.Tensor | None,
    drop_states: bool,
    drop_conv: bool,
    fuse_out_proj: bool,
    in_recompute_scope: bool,
) -> bool:
    """Whether ``block``'s non-comm Mamba conv+scan+norm sub-block qualifies for shared-pool CUDA Graph capture."""
    if not nemotron_sync_graph_opt_enabled() or _MAMBA_GRAPH_MAX_TOKENS <= 0:
        return False
    if not proj.is_cuda or not block.training or not torch.is_grad_enabled():
        return False
    if torch.compiler.is_compiling() or in_recompute_scope:
        return False
    if getattr(block, "gradient_checkpointing", False):
        return False
    if seq_idx is not None or drop_states or drop_conv or fuse_out_proj:
        return False
    tokens = proj.shape[0] * proj.shape[1]
    return 0 < tokens <= _MAMBA_GRAPH_MAX_TOKENS
