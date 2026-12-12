"""Parallel background cold-start precompilation for GptOss behind ``HALO_GPTOSS_ASYNC_PRECOMPILE``
(default off). Launches the multi-TU GptOss CUDA extension build and CPU-only Triton ``ASTSource``
builds for Liger FLCE and ``AdamWBF16`` on daemon worker threads beside dataset and model loading."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import torch
import triton
from liger_kernel.ops.cross_entropy import element_mul_kernel, liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE
from triton.backends import backends as triton_backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, get_cache_key
from triton.runtime.jit import create_function_from_signature, get_cache_invalidating_env_vars

from halo.env import (
    adamw_bf16_fused_clip_enabled,
    adamw_bf16_multi_tensor_enabled,
    gptoss_async_precompile_enabled,
)
from halo.hardware import available_cpu_count
from halo.kernels.gpt_oss_aux_loss import gptoss_fused_aux_loss_enabled
from halo.kernels.gpt_oss_block import get_gptoss_cuda_sources
from halo.kernels.gpt_oss_cuda_build import (
    reset_gptoss_cuda_build_state,
    start_gptoss_cuda_build_async,
    wait_gptoss_cuda_build,
)
from halo.models.families.gpt_oss import gptoss_fast_path_enabled
from halo.models.introspection.config_access import get_config_field, model_type_matches
from halo.optimizers.adamw_bf16 import get_adamw_bf16_triton_kernels
from halo.optimizers.adamw_bf16_multi_tensor import get_adamw_bf16_multi_tensor_triton_kernels
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_MAX_TRITON_PRECOMPILE_WORKERS = 4


class _AlignedPointerStub:
    """Zero-allocation tensor stub matching Triton's 16-byte-aligned CUDA pointer specialization."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, dtype: torch.dtype, ptr: int = 16) -> None:
        self.dtype = dtype
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


@dataclass(frozen=True)
class GptOssTritonConfig:
    """Target architecture, model geometry, and active feature flags for offline GptOss Triton builds."""

    sm: int
    dtype: torch.dtype
    hidden_size: int
    vocab_size: int
    use_liger_kernel: bool = True
    use_adamw_bf16: bool = True
    use_multi_tensor_adamw: bool = False
    use_fused_clip: bool = False
    ep_size: int = 1


@dataclass(frozen=True)
class TritonCompileSpec:
    """One deduplicated Triton ``ASTSource`` compilation item targeting ``GPUTarget('cuda', sm, 32)``."""

    label: str
    jit_fn: Any
    signature: dict[str, str]
    constexprs: dict[Any, Any]
    attrs: dict[Any, Any]
    options_dict: dict[str, Any]
    cache_key: str
    sm: int


@dataclass(frozen=True)
class GptOssPrecompileStats:
    """Summary counters of completed background CUDA and Triton precompile work."""

    cuda_wait_s: float
    cuda_build_s: float
    cuda_warm_hit: bool
    triton_submitted: int
    triton_completed: int
    triton_failed: int
    triton_wait_s: float


def _current_triton_cache_dir() -> str:
    return os.environ.get("TRITON_CACHE_DIR") or str(triton.knobs.cache.dir)


def _resolve_triton_worker_count(n_tasks: int) -> int:
    cpus = max(2, available_cpu_count())
    return max(1, min(n_tasks, _MAX_TRITON_PRECOMPILE_WORKERS, cpus))


def _build_spec_emitter(sm: int):
    target = GPUTarget("cuda", sm, 32)
    backend = triton_backends["nvidia"].compiler(target)
    env_vars = get_cache_invalidating_env_vars()
    binders: dict[int, Any] = {}
    seen_keys: set[str] = set()
    specs: list[TritonCompileSpec] = []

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
            TritonCompileSpec(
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


def _emit_liger_flce_specs(emit, cfg: GptOssTritonConfig) -> None:
    dt = _AlignedPointerStub(cfg.dtype)
    fp32 = _AlignedPointerStub(torch.float32)
    i64 = _AlignedPointerStub(torch.int64)

    vocab = int(cfg.vocab_size)
    hidden = int(cfg.hidden_size)
    block_v = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(1, vocab)))

    # Longest-job-first: compile sum+acc=True (active in SFTTrainer with num_items_in_batch) first, then variants.
    for reduction in ("sum", "mean"):
        for ret_acc in (True, False):
            for n_non_ignore in (613, 608):
                emit(
                    f"liger_ce_{reduction}_acc{int(ret_acc)}_n{n_non_ignore % 16}",
                    liger_cross_entropy_kernel,
                    dt,
                    vocab,
                    i64,
                    1,
                    None,
                    fp32,
                    None,
                    1,
                    fp32 if ret_acc else None,
                    1 if ret_acc else 0,
                    None,
                    0,
                    vocab,
                    n_non_ignore,
                    1.0,
                    1.0,
                    -100,
                    lse_square_scale=0.0,
                    label_smoothing=0.0,
                    reduction=reduction,
                    softcap=None,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=ret_acc,
                    RETURN_PREDICTED_TOKENS=False,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=False,
                    HAS_GRADIENTS=True,
                    BLOCK_SIZE=block_v,
                    num_warps=32,
                )

    block_h = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(1, hidden)))
    emit(
        f"liger_elem_mul_h{hidden}",
        element_mul_kernel,
        dt,
        hidden,
        fp32,
        hidden,
        BLOCK_SIZE=block_h,
        num_warps=32,
    )


def _emit_adamw_bf16_specs(emit, cfg: GptOssTritonConfig) -> None:
    bf16 = _AlignedPointerStub(torch.bfloat16)
    fp32 = _AlignedPointerStub(torch.float32)
    i64 = _AlignedPointerStub(torch.int64)
    i32 = _AlignedPointerStub(torch.int32)
    b1 = _AlignedPointerStub(torch.bool)

    mt = get_adamw_bf16_multi_tensor_triton_kernels()
    base = get_adamw_bf16_triton_kernels()
    use_multi = cfg.use_multi_tensor_adamw or cfg.use_fused_clip
    table_size = (
        int(mt["table_size"])
        if cfg.use_fused_clip
        else int(mt["legacy_table_size"])
        if cfg.use_multi_tensor_adamw
        else 1
    )
    maxnreg = int(mt["maxnreg"]) if use_multi else int(base["max_registers"])
    blocks_per_prog = int(base["blocks_per_program"])
    block_size = int(base["block_size"])
    adam_warps = int(base["num_warps"])

    if cfg.use_fused_clip:
        pre_modes: tuple[bool, ...] = (False, True) if cfg.ep_size > 1 else (False,)
        for has_pre in pre_modes:
            for numel_div in (True, False):
                emit(
                    f"adamw_norm_sq_t{table_size}_pre{int(has_pre)}_d{int(numel_div)}",
                    mt["norm_sq"],
                    bf16,
                    i32,
                    i64,
                    fp32,
                    300,
                    fp32,
                    HAS_GRAD_PRE_SCALE=has_pre,
                    NUMEL_DIVISIBLE=numel_div,
                    GRAD_ALIGNED=True,
                    TABLE_SIZE=table_size,
                    BLOCKS_PER_PROGRAM=int(mt["norm_blocks_per_program"]),
                    BLOCK_SIZE=block_size,
                    num_warps=int(mt["norm_num_warps"]),
                )
        if cfg.ep_size > 1:
            for has_gs in (True, False):
                for numel_div in (True, False):
                    emit(
                        f"adamw_prescaled_t{table_size}_gs{int(has_gs)}_d{int(numel_div)}",
                        mt["adam_bf16_sr_prescaled"],
                        bf16,
                        bf16,
                        bf16,
                        bf16,
                        i64,
                        fp32,
                        fp32,
                        300,
                        fp32 if has_gs else bf16,
                        b1,
                        HAS_GRAD_SCALE=has_gs,
                        HAS_SKIP=True,
                        NUMEL_DIVISIBLE=numel_div,
                        P_ALIGNED=True,
                        GRAD_ALIGNED=True,
                        EA_ALIGNED=True,
                        EASQ_ALIGNED=True,
                        TABLE_SIZE=table_size,
                        BLOCKS_PER_PROGRAM=blocks_per_prog,
                        BLOCK_SIZE=block_size,
                        num_warps=adam_warps,
                        maxnreg=maxnreg,
                    )

    for has_gs in (True, False):
        for has_skip in (True, False):
            for numel_div in (True, False):
                emit(
                    f"adamw_sr_t{table_size}_gs{int(has_gs)}_sk{int(has_skip)}_d{int(numel_div)}",
                    base["adam_bf16_sr"],
                    bf16,
                    bf16,
                    bf16,
                    bf16,
                    i64,
                    fp32,
                    300,
                    fp32 if has_gs else bf16,
                    b1 if has_skip else bf16,
                    HAS_GRAD_SCALE=has_gs,
                    HAS_SKIP=has_skip,
                    NUMEL_DIVISIBLE=numel_div,
                    P_ALIGNED=True,
                    GRAD_ALIGNED=True,
                    EA_ALIGNED=True,
                    EASQ_ALIGNED=True,
                    TABLE_SIZE=table_size,
                    BLOCKS_PER_PROGRAM=blocks_per_prog,
                    BLOCK_SIZE=block_size,
                    num_warps=adam_warps,
                    maxnreg=maxnreg,
                )


def build_gptoss_triton_compile_specs(cfg: GptOssTritonConfig) -> list[TritonCompileSpec]:
    """Build the deduplicated Triton ``ASTSource`` compile list for a GptOss training run."""
    if cfg.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return []
    emit, specs = _build_spec_emitter(cfg.sm)
    if cfg.use_liger_kernel:
        _emit_liger_flce_specs(emit, cfg)
    if cfg.use_adamw_bf16:
        _emit_adamw_bf16_specs(emit, cfg)
    return specs


def compile_triton_spec_offline(spec: TritonCompileSpec) -> Any:
    """Compile one ``TritonCompileSpec`` on CPU into ``TRITON_CACHE_DIR`` without touching CUDA."""
    src = ASTSource(spec.jit_fn, spec.signature, spec.constexprs, spec.attrs)
    target = GPUTarget("cuda", spec.sm, 32)
    return triton.compile(src, target=target, options=spec.options_dict)


class _BackgroundTritonPrecompiler:
    """Thread-safe daemon worker pool that compiles Triton ``ASTSource`` specs and exits cleanly on drain."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: queue.Queue[TritonCompileSpec] = queue.Queue()
        self._workers: list[threading.Thread] = []
        self._submitted_keys: set[tuple[str, int, str]] = set()
        self._submitted_count = 0
        self._completed_count = 0
        self._failed_count = 0
        self._pending = 0

    def _worker_loop(self) -> None:
        while True:
            try:
                spec = self._queue.get_nowait()
            except queue.Empty:
                return
            try:
                compile_triton_spec_offline(spec)
                with self._lock:
                    self._completed_count += 1
            except Exception as err:  # noqa: BLE001
                with self._lock:
                    self._failed_count += 1
                logger.debug("GptOss async Triton precompile skipped %s: %s", spec.label, err)
            finally:
                with self._lock:
                    self._pending -= 1
                self._queue.task_done()

    def submit(self, specs: list[TritonCompileSpec], *, max_workers: int | None = None) -> int:
        if not specs:
            return 0
        cache_dir = _current_triton_cache_dir()
        to_enqueue: list[TritonCompileSpec] = []
        with self._lock:
            for spec in specs:
                dedup_key = (cache_dir, spec.sm, spec.cache_key)
                if dedup_key not in self._submitted_keys:
                    self._submitted_keys.add(dedup_key)
                    to_enqueue.append(spec)
            if not to_enqueue:
                return 0
            for spec in to_enqueue:
                self._queue.put(spec)
            self._submitted_count += len(to_enqueue)
            self._pending += len(to_enqueue)
            alive = [t for t in self._workers if t.is_alive()]
            target_workers = (
                max(1, min(len(to_enqueue), max_workers))
                if max_workers is not None
                else _resolve_triton_worker_count(self._pending)
            )
            spawn_n = max(0, target_workers - len(alive))
            for i in range(spawn_n):
                worker = threading.Thread(
                    target=self._worker_loop,
                    name=f"halo-gptoss-triton-{len(alive) + i}",
                    daemon=True,
                )
                worker.start()
                alive.append(worker)
            self._workers = alive
        return len(to_enqueue)

    def wait(self) -> tuple[int, int, int, float]:
        with self._lock:
            if self._pending == 0 and not self._workers:
                return self._submitted_count, self._completed_count, self._failed_count, 0.0
        t0 = time.perf_counter()
        self._queue.join()
        with self._lock:
            workers = list(self._workers)
        for worker in workers:
            worker.join()
        wall_wait = time.perf_counter() - t0
        with self._lock:
            self._workers = [t for t in self._workers if t.is_alive()]
            return self._submitted_count, self._completed_count, self._failed_count, wall_wait

    def reset(self) -> None:
        self.wait()
        with self._lock:
            self._submitted_keys.clear()
            self._submitted_count = 0
            self._completed_count = 0
            self._failed_count = 0


_triton_precompiler = _BackgroundTritonPrecompiler()


def start_gptoss_triton_precompile(cfg: GptOssTritonConfig, *, max_workers: int | None = None) -> int:
    """Queue live GptOss Triton kernels onto daemon CPU worker threads and return newly queued spec count."""
    specs = build_gptoss_triton_compile_specs(cfg)
    return _triton_precompiler.submit(specs, max_workers=max_workers)


def start_gptoss_async_precompile_from_config(
    checkpoint_config: Any,
    *,
    dtype: torch.dtype = torch.bfloat16,
    use_liger_kernel: bool = True,
    use_adamw_bf16: bool = True,
    ep_size: int = 1,
    local_rank: int = 0,
    sm: int | None = None,
) -> tuple[bool, int]:
    """Launch GptOss multi-TU CUDA compilation and parallel Triton precompilation in background threads.
    Only ``local_rank == 0`` spawns node-local builds so multi-GPU ranks do not thrash shared CPUs."""
    if not gptoss_async_precompile_enabled():
        return False, 0
    if local_rank != 0:
        return False, 0
    if checkpoint_config is None or not model_type_matches(checkpoint_config, "gpt_oss"):
        return False, 0

    if sm is None:
        if not torch.cuda.is_available():
            return False, 0
        major, minor = torch.cuda.get_device_capability()
        sm = major * 10 + minor
    arch_tag = f"sm{sm}"

    cuda_started = False
    if gptoss_fast_path_enabled() or gptoss_fused_aux_loss_enabled():
        cuda_started = start_gptoss_cuda_build_async(get_gptoss_cuda_sources(), arch_tag=arch_tag)

    hidden_size = int(get_config_field(checkpoint_config, "hidden_size", 2880))
    vocab_size = int(get_config_field(checkpoint_config, "vocab_size", 201088))
    triton_queued = start_gptoss_triton_precompile(
        GptOssTritonConfig(
            sm=sm,
            dtype=dtype,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            use_liger_kernel=use_liger_kernel,
            use_adamw_bf16=use_adamw_bf16,
            use_multi_tensor_adamw=adamw_bf16_multi_tensor_enabled(),
            use_fused_clip=adamw_bf16_fused_clip_enabled(),
            ep_size=ep_size,
        )
    )
    if is_global_main_process() and (cuda_started or triton_queued):
        logger.info(
            "GptOss async precompile started (arch=%s, cuda_mtu=%s, triton_specs=%d).",
            arch_tag,
            cuda_started,
            triton_queued,
        )
    return cuda_started, triton_queued


def wait_gptoss_async_precompile(arch_tag: str | None = None) -> GptOssPrecompileStats:
    """Join any active background GptOss CUDA and Triton precompile threads and return timing stats."""
    _mod, cuda_wait_s, cuda_build_s, cuda_warm_hit = wait_gptoss_cuda_build(arch_tag=arch_tag)
    sub, comp, fail, triton_wait_s = _triton_precompiler.wait()
    return GptOssPrecompileStats(
        cuda_wait_s=cuda_wait_s,
        cuda_build_s=cuda_build_s,
        cuda_warm_hit=cuda_warm_hit,
        triton_submitted=sub,
        triton_completed=comp,
        triton_failed=fail,
        triton_wait_s=triton_wait_s,
    )


def reset_gptoss_async_precompile_state() -> None:
    """Join any active background builds and reset process-local deduplication and CUDA build caches."""
    reset_gptoss_cuda_build_state()
    _triton_precompiler.reset()


__all__ = [
    "GptOssPrecompileStats",
    "GptOssTritonConfig",
    "TritonCompileSpec",
    "build_gptoss_triton_compile_specs",
    "compile_triton_spec_offline",
    "reset_gptoss_async_precompile_state",
    "start_gptoss_async_precompile_from_config",
    "start_gptoss_triton_precompile",
    "wait_gptoss_async_precompile",
]
