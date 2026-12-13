"""Parallel background CPU-only Triton ``ASTSource`` precompilation for Qwen3 behind
``HALO_QWEN3_ASYNC_PRECOMPILE`` (default off). Compiles only the exact live kernel set for the active
switches and target GPU into ``TRITON_CACHE_DIR`` on daemon worker threads beside model load."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import os
import queue
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import triton
from triton.backends import backends as triton_backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, get_cache_key
from triton.runtime.jit import create_function_from_signature, get_cache_invalidating_env_vars

from halo.hardware import available_cpu_count
from halo.kernels.exact_chunked_ce import (
    get_exact_chunked_ce_triton_kernels,
    resolve_ce_launch_geometry_for_sm,
)
from halo.kernels.qk_norm_rope import get_qk_norm_rope_triton_kernels, resolve_heads_per_block
from halo.kernels.qwen3_block import (
    get_qwen3_block_triton_kernels,
    resolve_rmsnorm_launch_config,
    resolve_swiglu_launch_config_for_sm,
)

logger = logging.getLogger(__name__)

_MAX_TRITON_PRECOMPILE_WORKERS = 8

# Compile heaviest kernels first (LJF) to minimize parallel makespan across worker threads.
_LJF_PRIORITY: dict[str, int] = {
    "ce_inplace": 0,
    "qkv_qk_norm_rope_bwd": 1,
    "qkv_qk_norm_rope_fwd": 2,
    "add_rmsnorm_bwd": 5,
    "packed_swiglu_bwd": 6,
    "add_rmsnorm_fwd": 15,
    "packed_swiglu_fwd": 16,
    "qk_norm_rope_bwd": 17,
    "qk_norm_rope_fwd": 18,
    "sorted_embed_grad_add": 19,
}


class AlignedPointerStub:
    """Zero-allocation tensor stub matching Triton's 16-byte-aligned CUDA pointer specialization."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, dtype: torch.dtype, ptr: int = 16) -> None:
        self.dtype = dtype
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


@dataclass(frozen=True)
class Qwen3TritonConfig:
    """Target architecture, model geometry, and active feature flags for offline Qwen3 Triton compilation."""

    sm: int
    sm_count: int
    dtype: torch.dtype
    hidden_size: int
    intermediate_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    tie_word_embeddings: bool = True
    pad_token_id: int | None = None
    has_logit_scale: bool = False
    has_softcap: bool = False
    fast_path: bool = True
    exact_chunked_head_loss: bool = True
    adaptive_causal: bool = False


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
class Qwen3TritonPrecompileStats:
    """Summary counters of completed background Triton precompilation."""

    submitted: int
    completed: int
    skipped_cached: int
    failed: int
    wall_wait_s: float


class _ActivePrecompileJob:
    def __init__(self, specs: list[TritonCompileSpec], cache_dir: str, max_workers: int) -> None:
        self.cache_dir = cache_dir
        self.submitted = len(specs)
        self.completed = 0
        self.skipped_cached = 0
        self.failed = 0
        self._lock = threading.Lock()
        self._queue: queue.Queue[TritonCompileSpec | None] = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._closed = False
        self._spec_keys: set[str] = set()

        ordered = sorted(specs, key=lambda s: _spec_priority(s.label))
        for spec in ordered:
            if spec.cache_key not in self._spec_keys:
                self._spec_keys.add(spec.cache_key)
                self._queue.put(spec)
        self.submitted = len(self._spec_keys)

        n_workers = max(1, min(max_workers, self.submitted)) if self.submitted > 0 else 0
        for idx in range(n_workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"halo-qwen3-triton-{idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def submit_more(self, specs: Sequence[TritonCompileSpec]) -> int:
        added = 0
        with self._lock:
            if self._closed:
                return 0
            for spec in specs:
                if spec.cache_key in self._spec_keys:
                    continue
                self._spec_keys.add(spec.cache_key)
                self._queue.put(spec)
                self.submitted += 1
                added += 1
            if added > 0 and not self._threads:
                t = threading.Thread(target=self._worker_loop, name="halo-qwen3-triton-0", daemon=True)
                t.start()
                self._threads.append(t)
        return added

    def _worker_loop(self) -> None:
        while True:
            spec = self._queue.get()
            if spec is None:
                self._queue.task_done()
                return
            try:
                if is_triton_spec_cached(spec, self.cache_dir):
                    with self._lock:
                        self.skipped_cached += 1
                else:
                    compile_triton_spec_offline(spec)
                    with self._lock:
                        self.completed += 1
            except Exception as exc:  # noqa: BLE001
                logger.debug("Qwen3 offline Triton precompile failed for %s: %s", spec.label, exc)
                with self._lock:
                    self.failed += 1
            finally:
                self._queue.task_done()

    def join(self) -> Qwen3TritonPrecompileStats:
        t0 = time.perf_counter()
        with self._lock:
            if not self._closed:
                self._closed = True
                for _ in self._threads:
                    self._queue.put(None)
        for t in self._threads:
            t.join()
        wall = time.perf_counter() - t0
        return Qwen3TritonPrecompileStats(
            submitted=self.submitted,
            completed=self.completed,
            skipped_cached=self.skipped_cached,
            failed=self.failed,
            wall_wait_s=wall,
        )


_state_lock = threading.Lock()
_active_job: _ActivePrecompileJob | None = None
_last_stats: Qwen3TritonPrecompileStats | None = None


def _spec_priority(label: str) -> int:
    prefix = label.split(":", 1)[0]
    return _LJF_PRIORITY.get(prefix, 50)


def get_triton_cache_dir() -> str:
    """Return the active Triton disk cache directory (``TRITON_CACHE_DIR`` or Triton's default)."""
    return os.environ.get("TRITON_CACHE_DIR") or str(triton.knobs.cache.dir)


def _triton_cache_key_dirs(root: str, cache_key: str) -> tuple[str, ...]:
    dirs: list[str] = []
    try:
        b32 = base64.b32encode(bytes.fromhex(cache_key)).decode("ascii").rstrip("=")
        dirs.append(os.path.join(root, b32))
    except ValueError:
        pass
    dirs.append(os.path.join(root, cache_key))
    return tuple(dirs)


def is_triton_spec_cached(spec: TritonCompileSpec, cache_dir: str | None = None) -> bool:
    """Return ``True`` if ``spec.cache_key`` already holds compiled metadata on disk in ``cache_dir``."""
    root = cache_dir if cache_dir is not None else get_triton_cache_dir()
    for key_dir in _triton_cache_key_dirs(root, spec.cache_key):
        if not os.path.isdir(key_dir):
            continue
        try:
            entries = os.listdir(key_dir)
        except OSError:
            continue
        if any(name.startswith("__grp__") and name.endswith(".json") for name in entries) and any(
            name.endswith(".cubin") for name in entries
        ):
            return True
    return False


def build_spec_emitter(sm: int):
    """Create a deduplicating ``(emit, specs)`` pair for offline ``ASTSource`` specs on ``GPUTarget('cuda', sm, 32)``."""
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
        inspect_hook = getattr(triton.knobs.runtime, "add_stages_inspection_hook", None)
        if inspect_hook is not None:
            inspect_stages_key, _ = inspect_hook()
            key += inspect_stages_key
        cache_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if cache_hash in seen_keys:
            return
        seen_keys.add(cache_hash)
        specs.append(
            TritonCompileSpec(
                label=label,
                jit_fn=jit_fn,
                signature=signature,
                constexprs=constexprs,
                attrs=attrs,
                options_dict=dict(options.__dict__),
                cache_key=cache_hash,
                sm=sm,
            )
        )

    return emit, specs


def compile_triton_spec_offline(spec: TritonCompileSpec) -> None:
    """Compile one ``TritonCompileSpec`` into ``TRITON_CACHE_DIR`` using CPU-only ``triton.compile``."""
    target = GPUTarget("cuda", spec.sm, 32)
    src = ASTSource(spec.jit_fn, spec.signature, spec.constexprs, spec.attrs)
    triton.compile(src, target=target, options=spec.options_dict)


def _emit_qwen3_block_specs(emit, cfg: Qwen3TritonConfig) -> None:
    k = get_qwen3_block_triton_kernels()
    dt = AlignedPointerStub(cfg.dtype)
    fp32 = AlignedPointerStub(torch.float32)

    h = int(cfg.hidden_size)
    m = int(cfg.intermediate_size)
    hq = int(cfg.num_q_heads)
    hkv = int(cfg.num_kv_heads)
    d = int(cfg.head_dim)
    sample_seq = 1024
    sample_tokens = 1024
    rms_progs = min(sample_tokens, max(1, int(cfg.sm_count)))
    qk_progs = min(sample_tokens, max(1, int(cfg.sm_count) * 4))

    rms_bs, rms_nw = resolve_rmsnorm_launch_config(h)
    # 1. RMSNorm fwd: HAS_RESIDUAL=False (layer 0 in-norm when BF16) and True (residual+norm & final norm).
    for has_res in (False, True):
        emit(
            f"add_rmsnorm_fwd:res={int(has_res)}",
            k["add_rmsnorm_fwd"],
            dt,
            dt,
            dt,
            dt,
            dt,
            fp32,
            h,
            1e-6,
            HAS_RESIDUAL=has_res,
            BLOCK_SIZE=rms_bs,
            num_warps=rms_nw,
        )

    # 2. RMSNorm bwd: final norm (False, False), eager/Tier-1 (True, True), and Tier-0 CUDA Graph (True, False).
    for has_d_res, write_normed in ((False, False), (True, True), (True, False)):
        emit(
            f"add_rmsnorm_bwd:dres={int(has_d_res)}_wn={int(write_normed)}",
            k["add_rmsnorm_bwd"],
            dt,
            dt,
            dt,
            fp32,
            dt,
            dt,
            fp32,
            dt,
            sample_tokens,
            h,
            rms_progs,
            HAS_D_RES=has_d_res,
            WRITE_NORMED=write_normed,
            BLOCK_SIZE=rms_bs,
            num_warps=rms_nw,
        )

    # 3. RMSNorm dW reduction.
    emit(
        "reduce_dw_2d",
        k["reduce_dw_2d"],
        fp32,
        dt,
        rms_progs,
        h,
        ROW_TILE=16,
        COL_TILE=64,
        num_warps=4,
    )

    # 4. Packed QKV QK-RMSNorm + RoPE fwd/bwd + dW reduction.
    qkv_dim = (hq + 2 * hkv) * d
    half_d = d // 2
    pad_half_d = triton.next_power_of_2(half_d)
    pad_d = triton.next_power_of_2(d)
    q_hb = min(4, triton.next_power_of_2(hq))
    k_hb = min(4, triton.next_power_of_2(hkv))

    emit(
        "qkv_qk_norm_rope_fwd",
        k["qkv_qk_norm_rope_fwd"],
        dt,
        dt,
        dt,
        dt,
        dt,
        dt,
        dt,
        fp32,
        fp32,
        sample_seq,
        qkv_dim,
        d,
        d,
        1e-6,
        HAS_BATCH_CS=False,
        HQ=hq,
        HKV=hkv,
        HEAD_DIM=d,
        HALF_D=half_d,
        PAD_HALF_D=pad_half_d,
        Q_HEAD_BLOCK=q_hb,
        K_HEAD_BLOCK=k_hb,
        num_warps=4,
    )

    dq_sb, dq_ss, dq_sh = sample_seq * hq * d, hq * d, d
    dk_sb, dk_ss, dk_sh = sample_seq * hkv * d, hkv * d, d
    emit(
        "qkv_qk_norm_rope_bwd",
        k["qkv_qk_norm_rope_bwd"],
        dt,
        dt,
        dt,
        dt,
        fp32,
        fp32,
        dt,
        dt,
        dt,
        dt,
        dt,
        fp32,
        sample_tokens,
        sample_seq,
        qk_progs,
        qkv_dim,
        d,
        d,
        dq_sb,
        dq_ss,
        dq_sh,
        dk_sb,
        dk_ss,
        dk_sh,
        dk_sb,
        dk_ss,
        dk_sh,
        HAS_BATCH_CS=False,
        HQ=hq,
        HKV=hkv,
        HEAD_DIM=d,
        HALF_D=half_d,
        PAD_HALF_D=pad_half_d,
        Q_HEAD_BLOCK=q_hb,
        K_HEAD_BLOCK=k_hb,
        num_warps=4,
    )

    emit(
        "reduce_dw_qk",
        k["reduce_dw_qk"],
        fp32,
        dt,
        dt,
        qk_progs,
        HEAD_DIM=d,
        PAD_D=pad_d,
        ROW_TILE=32,
        num_warps=4,
    )

    # 5. Packed SwiGLU fwd/bwd.
    sw_bm, sw_nw = resolve_swiglu_launch_config_for_sm(m, cfg.sm)
    emit(
        "packed_swiglu_fwd",
        k["packed_swiglu_fwd"],
        dt,
        dt,
        m,
        BLOCK_M=sw_bm,
        num_warps=sw_nw,
    )
    for write_act in (True, False):
        emit(
            f"packed_swiglu_bwd:wa={int(write_act)}",
            k["packed_swiglu_bwd"],
            dt,
            dt,
            dt,
            dt,
            m,
            WRITE_ACT=write_act,
            BLOCK_M=sw_bm,
            num_warps=sw_nw,
        )


def emit_exact_chunked_ce_specs(
    emit,
    *,
    sm: int,
    dtype: torch.dtype,
    vocab_size: int,
    hidden_size: int,
    has_logit_scale: bool = False,
    has_softcap: bool = False,
    tied: bool = True,
    padding_idx: int | None = None,
) -> None:
    """Emit all live ``exact_chunked_ce`` Triton compile specs for one head geometry."""
    k = get_exact_chunked_ce_triton_kernels()
    dt = AlignedPointerStub(dtype)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)
    i32 = AlignedPointerStub(torch.int32)

    v = int(vocab_size)
    h = int(hidden_size)
    ce_bs, ce_nw = resolve_ce_launch_geometry_for_sm(sm, dtype.itemsize, v)

    emit(
        "ce_inplace",
        k["ce_inplace"],
        dt,
        v,
        i64,
        1,
        fp32,
        fp32,
        i32,
        v,
        -100,
        1.0,
        1.0,
        1.0,
        BLOCK_SIZE=ce_bs,
        HAS_LOGIT_SCALE=has_logit_scale,
        HAS_SOFTCAP=has_softcap,
        COMPUTE_GRAD=True,
        RETURN_TOKEN_ACCURACY=True,
        num_warps=ce_nw,
    )
    emit(
        "conditional_scale",
        k["conditional_scale"],
        dt,
        fp32,
        v * h,
        BLOCK_SIZE=k["scale_block_size"],
    )
    scatter_block = min(k["scatter_max_block"], triton.next_power_of_2(max(1, h)))
    emit(
        "scatter_scale_rows",
        k["scatter_scale_rows"],
        dt,
        i64,
        dt,
        fp32,
        h,
        h,
        h,
        BLOCK_SIZE=scatter_block,
    )
    if tied:
        has_pad = padding_idx is not None
        pad_val = int(padding_idx) if has_pad else -1
        emit(
            f"sorted_embed_grad_add:pad={int(has_pad)}",
            k["sorted_embed_grad_add"],
            i32,
            i64,
            dt,
            dt,
            1024,
            h,
            h,
            h,
            pad_val,
            HAS_PADDING_IDX=has_pad,
            BLOCK_H=k["embed_add_block_h"],
            num_warps=4,
        )


def _emit_qk_norm_rope_specs(emit, cfg: Qwen3TritonConfig) -> None:
    k = get_qk_norm_rope_triton_kernels()
    dt = AlignedPointerStub(cfg.dtype)
    fp32 = AlignedPointerStub(torch.float32)

    hq = int(cfg.num_q_heads)
    hkv = int(cfg.num_kv_heads)
    d = int(cfg.head_dim)
    half_d = d // 2
    hpb = resolve_heads_per_block(d)
    n_q_blocks = triton.cdiv(hq, hpb)
    n_k_blocks = triton.cdiv(hkv, hpb)
    sample_seq = 1024
    sample_tokens = 1024
    target_ctas = max(1, (8 * max(1, int(cfg.sm_count))) // (n_q_blocks + n_k_blocks))
    tokens_per_cta = triton.cdiv(sample_tokens, min(sample_tokens, target_ctas))
    num_tok_ctas = triton.cdiv(sample_tokens, tokens_per_cta)

    emit(
        "qk_norm_rope_fwd",
        k["qk_norm_rope_fwd"],
        dt,
        hq * d,
        dt,
        hkv * d,
        dt,
        hq * d,
        dt,
        hkv * d,
        dt,
        dt,
        fp32,
        hq,
        fp32,
        hkv,
        dt,
        d,
        dt,
        d,
        sample_seq,
        1e-6,
        cos_bs=1,
        n_qh=hq,
        n_kh=hkv,
        n_q_blocks=n_q_blocks,
        head_dim=d,
        half_d=half_d,
        hpb=hpb,
        num_warps=4,
    )
    emit(
        "qk_norm_rope_bwd",
        k["qk_norm_rope_bwd"],
        dt,
        hq * d,
        dt,
        hkv * d,
        dt,
        hq * d,
        dt,
        hkv * d,
        dt,
        hq * d,
        dt,
        hkv * d,
        dt,
        dt,
        fp32,
        hq,
        fp32,
        hkv,
        dt,
        d,
        dt,
        d,
        fp32,
        num_tok_ctas * d,
        d,
        sample_tokens,
        sample_seq,
        tokens_per_cta,
        cos_bs=1,
        n_qh=hq,
        n_kh=hkv,
        n_q_blocks=n_q_blocks,
        head_dim=d,
        half_d=half_d,
        hpb=hpb,
        compute_dw=True,
        num_warps=4,
    )


def build_qwen3_triton_compile_specs(cfg: Qwen3TritonConfig) -> list[TritonCompileSpec]:
    """Return the exact deduplicated list of live Triton ``ASTSource`` compile specs for ``cfg``."""
    emit, specs = build_spec_emitter(cfg.sm)
    if cfg.fast_path:
        _emit_qwen3_block_specs(emit, cfg)
    elif cfg.adaptive_causal:
        _emit_qk_norm_rope_specs(emit, cfg)

    if cfg.exact_chunked_head_loss:
        emit_exact_chunked_ce_specs(
            emit,
            sm=cfg.sm,
            dtype=cfg.dtype,
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            has_logit_scale=cfg.has_logit_scale,
            has_softcap=cfg.has_softcap,
            tied=cfg.tie_word_embeddings,
            padding_idx=cfg.pad_token_id,
        )

    return specs


def resolve_triton_worker_count(n_tasks: int, *, cap: int = _MAX_TRITON_PRECOMPILE_WORKERS) -> int:
    cpus = max(2, available_cpu_count())
    return max(1, min(n_tasks, cap, cpus))


def start_qwen3_triton_precompile_async(
    specs: Sequence[TritonCompileSpec],
    *,
    max_workers: int | None = None,
) -> bool:
    """Start CPU-only parallel Triton precompilation of ``specs`` on daemon threads. Returns ``True`` if started."""
    spec_list = list(specs)
    if not spec_list:
        return False
    cache_dir = get_triton_cache_dir()
    workers = resolve_triton_worker_count(len(spec_list), cap=max_workers or _MAX_TRITON_PRECOMPILE_WORKERS)
    with _state_lock:
        global _active_job
        if _active_job is not None:
            _active_job.submit_more(spec_list)
            return True
        _active_job = _ActivePrecompileJob(spec_list, cache_dir=cache_dir, max_workers=workers)
        return True


def wait_qwen3_triton_precompile() -> Qwen3TritonPrecompileStats:
    """Join any in-flight Qwen3 background Triton precompilation and return its stats."""
    with _state_lock:
        global _active_job, _last_stats
        job = _active_job
        _active_job = None
    if job is None:
        return Qwen3TritonPrecompileStats(submitted=0, completed=0, skipped_cached=0, failed=0, wall_wait_s=0.0)
    stats = job.join()
    with _state_lock:
        _last_stats = stats
    return stats


def get_last_qwen3_triton_precompile_stats() -> Qwen3TritonPrecompileStats | None:
    """Return stats from the most recent completed precompilation, if any."""
    with _state_lock:
        return _last_stats


def are_exact_chunked_ce_specs_cached(
    *,
    sm: int,
    dtype: torch.dtype,
    vocab_size: int,
    hidden_size: int,
    has_logit_scale: bool = False,
    has_softcap: bool = False,
    tied: bool = True,
    padding_idx: int | None = None,
    cache_dir: str | None = None,
) -> bool:
    """Return ``True`` when every ``exact_chunked_ce`` Triton spec for this head is already compiled on disk."""
    emit, specs = build_spec_emitter(sm)
    emit_exact_chunked_ce_specs(
        emit,
        sm=sm,
        dtype=dtype,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        has_logit_scale=has_logit_scale,
        has_softcap=has_softcap,
        tied=tied,
        padding_idx=padding_idx,
    )
    root = cache_dir if cache_dir is not None else get_triton_cache_dir()
    return bool(specs) and all(is_triton_spec_cached(spec, root) for spec in specs)


def precompile_exact_chunked_ce_specs_now(
    *,
    sm: int,
    dtype: torch.dtype,
    vocab_size: int,
    hidden_size: int,
    has_logit_scale: bool = False,
    has_softcap: bool = False,
    tied: bool = True,
    padding_idx: int | None = None,
) -> bool:
    """Ensure every ``exact_chunked_ce`` Triton spec is compiled into ``TRITON_CACHE_DIR`` in parallel on CPU."""
    emit, specs = build_spec_emitter(sm)
    emit_exact_chunked_ce_specs(
        emit,
        sm=sm,
        dtype=dtype,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        has_logit_scale=has_logit_scale,
        has_softcap=has_softcap,
        tied=tied,
        padding_idx=padding_idx,
    )
    if not specs:
        return False
    cache_dir = get_triton_cache_dir()
    missing = [s for s in specs if not is_triton_spec_cached(s, cache_dir)]
    if not missing:
        return True
    job = _ActivePrecompileJob(missing, cache_dir=cache_dir, max_workers=resolve_triton_worker_count(len(missing)))
    stats = job.join()
    return stats.failed == 0 and all(is_triton_spec_cached(s, cache_dir) for s in specs)


def reset_qwen3_triton_precompile_state() -> None:
    """Join any in-flight Triton precompile job and clear process-local stats (for tests)."""
    with contextlib.suppress(Exception):
        wait_qwen3_triton_precompile()
    with _state_lock:
        global _last_stats
        _last_stats = None
