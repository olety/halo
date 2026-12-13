"""Background CPU-only Triton ``ASTSource`` precompiler for Gemma 4 behind ``HALO_GEMMA4_ASYNC_PRECOMPILE``
(default off). Compiles stock ``AdamWBF16`` and EP MoE warmup Triton kernels on CPU worker threads into the shared
``TRITON_CACHE_DIR`` alongside dataset and model loading so EP8 ranks never duplicate Triton compiles on step 1."""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import triton
from triton.backends import backends as triton_backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, get_cache_key
from triton.runtime.cache import get_cache_manager
from triton.runtime.jit import create_function_from_signature, get_cache_invalidating_env_vars

from halo.env import gemma4_async_precompile_enabled
from halo.hardware import available_cpu_count
from halo.kernels.fused_glu import (
    GluCombine,
    _glu_bwd_kernel,
    _glu_fwd_kernel,
    _glu_launch,
    _kernel_args,
)
from halo.kernels.moe_permute import _BLOCK_H as _MOE_PERMUTE_BLOCK_H
from halo.kernels.moe_permute import _gather_reduce_kernel, _weighted_unpermute_bwd_kernel
from halo.kernels.moe_route_sort import _BLOCK_SLOTS as _MOE_SORT_BLOCK_SLOTS
from halo.kernels.moe_route_sort import _LANE_BITS as _MOE_SORT_LANE_BITS
from halo.kernels.moe_route_sort import _SCAN_TILE as _MOE_SORT_SCAN_TILE
from halo.kernels.moe_route_sort import _histogram_kernel, _place_kernel, _scan_kernel

logger = logging.getLogger(__name__)

_MAX_TRITON_WORKERS = 8


class AlignedPointerStub:
    """Zero-allocation tensor stub matching Triton's pointer specialization signature without a CUDA context."""

    def __init__(self, dtype: torch.dtype, ptr: int = 16) -> None:
        self.dtype = dtype
        self._ptr = int(ptr)

    def data_ptr(self) -> int:
        return self._ptr


@dataclass(frozen=True)
class KernelCompileSpec:
    """One offline CPU-only Triton ``ASTSource`` compilation job."""

    label: str
    jit_fn: Any
    signature: dict[str, str]
    constexprs: dict[Any, Any]
    attrs: dict[Any, Any]
    options_dict: dict[str, Any]
    cache_key: str
    sm: int


@dataclass(frozen=True)
class PrecompileStats:
    """Telemetry from :func:`wait_gemma4_precompile`."""

    cuda_built: bool
    cuda_wait_s: float
    triton_submitted: int
    triton_completed: int
    triton_failed: int
    triton_wait_s: float
    sharded: bool = False
    triton_skipped_cached: int = 0


def get_triton_cache_dir() -> str:
    """Resolve active Triton cache directory (explicit ``TRITON_CACHE_DIR`` overrides Triton's cached knob)."""
    env_dir = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if env_dir:
        return env_dir
    return str(triton.knobs.cache.dir)


def _sync_triton_cache_knob() -> str:
    cache_dir = get_triton_cache_dir()
    if str(triton.knobs.cache.dir) != cache_dir:
        triton.knobs.cache.dir = cache_dir
    return cache_dir


def build_spec_emitter(sm: int):
    """Create a deduplicating ``(emit, specs)`` pair for offline Triton ``ASTSource`` compilation on ``sm``."""
    target = GPUTarget("cuda", sm, 32)
    backend = triton_backends["nvidia"].compiler(target)
    env_vars = get_cache_invalidating_env_vars()
    binders: dict[int, Any] = {}
    seen_keys: set[str] = set()
    specs: list[KernelCompileSpec] = []

    def emit(label: str, jit_fn: Any, *args: Any, **kwargs: Any) -> None:
        fn_id = id(jit_fn)
        binder = binders.get(fn_id)
        if binder is None:
            binder = create_function_from_signature(jit_fn.signature, jit_fn.params, backend)
            binders[fn_id] = binder
        kw = dict(kwargs)
        kw.setdefault("debug", jit_fn.debug)
        kw.setdefault("instrumentation_mode", triton.knobs.compilation.instrumentation_mode)
        bound_args, specialization, options = binder(*args, **kw)
        options, signature, constexprs, attrs = jit_fn._pack_args(backend, kw, bound_args, specialization, options)
        src = ASTSource(jit_fn, signature, constexprs, attrs)
        key = get_cache_key(src, backend, options, env_vars)
        if key in seen_keys:
            return
        seen_keys.add(key)
        specs.append(
            KernelCompileSpec(
                label=label,
                jit_fn=jit_fn,
                signature=signature,
                constexprs=constexprs,
                attrs=attrs,
                options_dict=dict(options.__dict__),
                cache_key=key,
                sm=sm,
            )
        )

    return emit, specs


def compile_spec_offline(spec: KernelCompileSpec) -> None:
    """Compile one Triton ``ASTSource`` spec on CPU directly into ``TRITON_CACHE_DIR`` without a CUDA context."""
    _sync_triton_cache_knob()
    target = GPUTarget("cuda", spec.sm, 32)
    src = ASTSource(spec.jit_fn, spec.signature, spec.constexprs, spec.attrs)
    triton.compile(src, target=target, options=spec.options_dict)


def build_ep_moe_compile_specs(
    sm: int,
    *,
    dtype: torch.dtype,
    hidden_size: int,
    moe_intermediate_size: int,
    num_local_experts: int,
    top_k: int,
) -> list[KernelCompileSpec]:
    """Build exact offline Triton ``ASTSource`` specs for the MoE warmup kernels invoked by
    ``EPMoELayerBase._warm_expert_kernels`` (``moe_route_sort``, ``moe_permute``, and packed ``gelu_tanh``
    ``fused_glu``) so EP8 ranks never duplicate Triton compiles inside step 1."""
    if (
        hidden_size <= 0
        or moe_intermediate_size <= 0
        or num_local_experts <= 0
        or top_k <= 0
        or dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return []
    emit, specs = build_spec_emitter(sm)
    dt = AlignedPointerStub(dtype)
    fp32 = AlignedPointerStub(torch.float32)
    i32 = AlignedPointerStub(torch.int32)
    i64 = AlignedPointerStub(torch.int64)

    # 1. moe_route_sort: _histogram_kernel, _scan_kernel, _place_kernel
    k_pad = triton.next_power_of_2(top_k)
    sort_rows = max(1, _MOE_SORT_BLOCK_SLOTS // k_pad)
    e_pad = max(1, triton.next_power_of_2(num_local_experts))
    sort_block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": sort_rows, "E_PAD": e_pad}
    emit(
        f"moe_sort_hist_e{num_local_experts}_k{top_k}",
        _histogram_kernel,
        i64,
        i32,
        1,
        num_local_experts,
        **sort_block,
    )
    emit(
        f"moe_sort_scan_e{num_local_experts}",
        _scan_kernel,
        i32,
        i32,
        i32,
        i32,
        1,
        num_local_experts,
        top_k,
        E_PAD=e_pad,
        CHUNK=max(1, _MOE_SORT_SCAN_TILE // e_pad),
    )
    emit(
        f"moe_sort_place_e{num_local_experts}_k{top_k}",
        _place_kernel,
        i64,
        fp32,
        i32,
        i32,
        i64,
        fp32,
        i64,
        i64,
        1,
        num_local_experts,
        top_k,
        LANE_BITS=_MOE_SORT_LANE_BITS,
        **sort_block,
    )

    # 2. moe_permute: _gather_reduce_kernel (unweighted + weighted) and _weighted_unpermute_bwd_kernel
    n_sorted = 16 * top_k
    emit(
        f"moe_permute_gather_h{hidden_size}_k{top_k}_now",
        _gather_reduce_kernel,
        dt,
        dt,
        i64,
        dt,
        n_sorted,
        hidden_size,
        TOP_K=top_k,
        HAS_WEIGHT=False,
        BLOCK_H=_MOE_PERMUTE_BLOCK_H,
    )
    for w_dtype, w_tag in ((dtype, str(dtype).split(".")[-1]), (torch.float32, "float32")):
        w_stub = AlignedPointerStub(w_dtype)
        emit(
            f"moe_permute_gather_h{hidden_size}_k{top_k}_{w_tag}",
            _gather_reduce_kernel,
            dt,
            w_stub,
            i64,
            dt,
            n_sorted,
            hidden_size,
            TOP_K=top_k,
            HAS_WEIGHT=True,
            BLOCK_H=_MOE_PERMUTE_BLOCK_H,
        )
        emit(
            f"moe_permute_unperm_bwd_h{hidden_size}_{w_tag}",
            _weighted_unpermute_bwd_kernel,
            dt,
            dt,
            w_stub,
            i64,
            dt,
            fp32,
            hidden_size,
            hidden_size,
            1,
            BLOCK_H=_MOE_PERMUTE_BLOCK_H,
        )

    # 3. fused_glu: packed gelu_tanh forward & backward (Gemma 4 stores fused [gate | up])
    combine = GluCombine.gelu_tanh()
    _, tile = _glu_launch(16, moe_intermediate_size)
    packed_stride = 2 * moe_intermediate_size
    up_stub = AlignedPointerStub(dtype, ptr=16 + moe_intermediate_size * dtype.itemsize)
    glu_kw = {**_kernel_args(combine), **tile}
    emit(
        f"fused_glu_gelu_tanh_fwd_w{moe_intermediate_size}",
        _glu_fwd_kernel,
        dt,
        up_stub,
        dt,
        16,
        moe_intermediate_size,
        packed_stride,
        packed_stride,
        **glu_kw,
    )
    emit(
        f"fused_glu_gelu_tanh_bwd_w{moe_intermediate_size}",
        _glu_bwd_kernel,
        dt,
        up_stub,
        dt,
        dt,
        up_stub,
        16,
        moe_intermediate_size,
        packed_stride,
        packed_stride,
        packed_stride,
        packed_stride,
        **glu_kw,
    )
    return specs


def is_triton_spec_disk_cached(spec: KernelCompileSpec) -> bool:
    """Whether ``spec``'s Triton cache group manifest and all child artifacts (including a non-empty ``.cubin``)
    exist and are non-empty on disk."""
    if triton.knobs.compilation.always_compile:
        return False
    fn_name = getattr(spec.jit_fn, "__name__", None)
    if not fn_name:
        return False
    _sync_triton_cache_knob()
    digest = hashlib.sha256(spec.cache_key.encode("utf-8")).hexdigest()
    try:
        group = get_cache_manager(digest).get_group(f"{fn_name[:150]}.json") or {}
    except Exception:  # noqa: BLE001
        return False
    if not group or not any(k.endswith(".cubin") for k in group):
        return False
    for child_path in group.values():
        try:
            if os.path.getsize(child_path) <= 0:
                return False
        except OSError:
            return False
    return True


def _disk_cache_has_key(cache_dir: str, key: str, jit_fn: Any = None) -> bool:
    del cache_dir
    if triton.knobs.compilation.always_compile:
        return False
    _sync_triton_cache_knob()
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    mgr = get_cache_manager(digest)
    fn_name = getattr(jit_fn, "__name__", None)
    if fn_name:
        try:
            group = mgr.get_group(f"{fn_name[:150]}.json") or {}
        except Exception:  # noqa: BLE001
            return False
        if not group or not any(k.endswith(".cubin") for k in group):
            return False
        for child_path in group.values():
            try:
                if os.path.getsize(child_path) <= 0:
                    return False
            except OSError:
                return False
        return True
    entry_dir = getattr(mgr, "cache_dir", None)
    if not entry_dir or not os.path.isdir(entry_dir):
        return False
    try:
        entries = os.listdir(entry_dir)
        has_grp = any(name.startswith("__grp__") and name.endswith(".json") for name in entries)
        if not has_grp:
            return False
        cubins = [os.path.join(entry_dir, name) for name in entries if name.endswith(".cubin")]
        return bool(cubins) and all(os.path.getsize(p) > 0 for p in cubins)
    except OSError:
        return False


class _Gemma4BackgroundPrecompiler:
    """Coordinates parallel CPU-only Triton ``ASTSource`` builds alongside model loading."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._triton_queue: queue.Queue[KernelCompileSpec] = queue.Queue()
        self._triton_workers: list[threading.Thread] = []
        self._submitted_keys: set[tuple[str, int, str]] = set()
        self._triton_submitted = 0
        self._triton_completed = 0
        self._triton_failed = 0
        self._triton_pending = 0
        self._triton_skipped_cached = 0
        self._sharded = False
        self._early_precompile_active = False
        self._post_wait_hooks: list[Callable[[], None]] = []

    def _triton_worker_loop(self) -> None:
        while True:
            try:
                spec = self._triton_queue.get_nowait()
            except queue.Empty:
                return
            failed = False
            try:
                compile_spec_offline(spec)
            except Exception as exc:  # noqa: BLE001
                failed = True
                logger.warning("Gemma 4 offline Triton precompile failed for %s: %s", spec.label, exc)
            finally:
                with self._lock:
                    self._triton_pending -= 1
                    if failed:
                        self._triton_failed += 1
                    else:
                        self._triton_completed += 1
                self._triton_queue.task_done()

    def submit_triton_specs(
        self,
        specs: list[KernelCompileSpec],
        *,
        shard_rank: int = 0,
        shard_world: int = 1,
        max_workers: int | None = None,
    ) -> int:
        if not specs:
            return 0
        cache_dir = _sync_triton_cache_knob()
        to_enqueue: list[KernelCompileSpec] = []
        with self._lock:
            if shard_world > 1:
                self._sharded = True
            for idx, spec in enumerate(specs):
                if shard_world > 1 and (idx % shard_world) != shard_rank:
                    continue
                dedup_key = (cache_dir, spec.sm, spec.cache_key)
                if dedup_key in self._submitted_keys:
                    continue
                self._submitted_keys.add(dedup_key)
                cached = (
                    is_triton_spec_disk_cached(spec)
                    if spec.jit_fn is not None
                    else _disk_cache_has_key(cache_dir, spec.cache_key)
                )
                if cached:
                    self._triton_skipped_cached += 1
                    continue
                to_enqueue.append(spec)
            if not to_enqueue:
                return 0
            for spec in to_enqueue:
                self._triton_queue.put(spec)
            self._triton_submitted += len(to_enqueue)
            self._triton_pending += len(to_enqueue)
            alive = [t for t in self._triton_workers if t.is_alive()]
            cpus = max(2, available_cpu_count())
            per_rank_budget = max(1, cpus // max(1, shard_world)) if shard_world > 1 else cpus
            cap = max_workers if max_workers is not None else min(_MAX_TRITON_WORKERS, per_rank_budget)
            target_workers = max(1, min(self._triton_pending, cap))
            for i in range(max(0, target_workers - len(alive))):
                w = threading.Thread(
                    target=self._triton_worker_loop,
                    name=f"halo-gemma4-triton-{len(alive) + i}",
                    daemon=True,
                )
                w.start()
                alive.append(w)
            self._triton_workers = alive
        return len(to_enqueue)

    def set_early_active(self, active: bool) -> None:
        with self._lock:
            self._early_precompile_active = bool(active)

    def is_early_active(self) -> bool:
        with self._lock:
            return self._early_precompile_active

    def register_post_wait_hook(self, hook: Callable[[], None]) -> None:
        with self._lock:
            self._post_wait_hooks.append(hook)

    def run_post_wait_hooks(self) -> None:
        with self._lock:
            hooks = list(self._post_wait_hooks)
            self._post_wait_hooks.clear()
        for hook in hooks:
            hook()

    def wait_all(self, *, raise_cuda_errors: bool = False) -> PrecompileStats:
        del raise_cuda_errors
        t1 = time.perf_counter()
        self._triton_queue.join()
        with self._lock:
            workers = list(self._triton_workers)
        for w in workers:
            w.join()
        triton_wait = time.perf_counter() - t1

        with self._lock:
            self._triton_workers = [w for w in self._triton_workers if w.is_alive()]
            return PrecompileStats(
                cuda_built=False,
                cuda_wait_s=0.0,
                triton_submitted=self._triton_submitted,
                triton_completed=self._triton_completed,
                triton_failed=self._triton_failed,
                triton_wait_s=triton_wait,
                sharded=self._sharded,
                triton_skipped_cached=self._triton_skipped_cached,
            )

    def reset(self) -> None:
        self.wait_all()
        with self._lock:
            self._submitted_keys.clear()
            self._triton_submitted = 0
            self._triton_completed = 0
            self._triton_failed = 0
            self._triton_pending = 0
            self._triton_skipped_cached = 0
            self._sharded = False
            self._early_precompile_active = False
            self._post_wait_hooks.clear()


_precompiler = _Gemma4BackgroundPrecompiler()


def submit_extra_gemma4_compile_specs(
    specs: list[KernelCompileSpec],
    *,
    shard_rank: int = 0,
    shard_world: int = 1,
    max_workers: int | None = None,
) -> int:
    """Enqueue Triton ``ASTSource`` specs onto the Gemma 4 background precompiler."""
    return _precompiler.submit_triton_specs(
        specs,
        shard_rank=shard_rank,
        shard_world=shard_world,
        max_workers=max_workers,
    )


def set_early_precompile_active(active: bool) -> None:
    """Mark whether early async precompilation owns the post-load finalize barrier."""
    _precompiler.set_early_active(active)


def is_early_precompile_active() -> bool:
    """Whether early async precompilation is active."""
    return _precompiler.is_early_active()


def register_post_wait_hook(hook: Callable[[], None]) -> None:
    """Register a deferred warmup hook to run local-rank-0-first after background Triton builds finish."""
    _precompiler.register_post_wait_hook(hook)


def run_post_wait_hooks() -> None:
    """Run and clear all registered post-wait warmup hooks."""
    _precompiler.run_post_wait_hooks()


def wait_gemma4_precompile(*, raise_cuda_errors: bool = False) -> PrecompileStats:
    """Block until any active background Gemma 4 Triton builds finish and their threads exit."""
    return _precompiler.wait_all(raise_cuda_errors=raise_cuda_errors)


def reset_gemma4_precompile_state() -> None:
    """Join all active Gemma 4 background builds and clear process-local deduplication state."""
    _precompiler.reset()


__all__ = [
    "AlignedPointerStub",
    "KernelCompileSpec",
    "PrecompileStats",
    "build_ep_moe_compile_specs",
    "build_spec_emitter",
    "compile_spec_offline",
    "gemma4_async_precompile_enabled",
    "get_triton_cache_dir",
    "is_early_precompile_active",
    "is_triton_spec_disk_cached",
    "register_post_wait_hook",
    "reset_gemma4_precompile_state",
    "run_post_wait_hooks",
    "set_early_precompile_active",
    "submit_extra_gemma4_compile_specs",
    "wait_gemma4_precompile",
]
