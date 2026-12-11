"""Parallel CPU-only Triton ``ASTSource`` precompiler for Nemotron-H behind ``HALO_NEMOTRON_ASYNC_PRECOMPILE``
(default off). Compiles only the live Triton kernel specializations for the active configuration into
``TRITON_CACHE_DIR`` on daemon worker threads beside dataset and model loading, skipping already-cached cubins."""

from __future__ import annotations

import hashlib
import logging
import math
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

from halo.hardware import available_cpu_count
from halo.kernels.gated_rms_norm import get_gated_rms_norm_triton_kernels
from halo.kernels.mamba2_scan.backward import BACKWARD_KERNEL_CONFIGS, get_mamba2_backward_triton_kernels
from halo.kernels.mamba2_scan.forward import (
    FORWARD_KERNEL_CONFIGS,
    get_mamba2_forward_triton_kernels,
    quantize_dt_bound,
)
from halo.kernels.mamba2_scan.pipelined import get_pipelined_mamba2_triton_kernels, supports_pipelined_scan
from halo.kernels.nemotron_h_moe import RMSNORM_MAX_HIDDEN, get_nemotron_moe_triton_kernels
from halo.kernels.nemotron_mamba_scan import get_nemotron_router_triton_kernels

logger = logging.getLogger(__name__)

_MAX_PRECOMPILE_WORKERS = 8


class AlignedPointerStub:
    """Zero-allocation tensor stub matching Triton's CUDA pointer specialization (default 16-byte aligned)."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, dtype: torch.dtype, ptr: int = 16) -> None:
        self.dtype = dtype
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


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
    kernel_name: str = ""


@dataclass(frozen=True)
class NemotronTritonConfig:
    """Target architecture, model geometry, and active feature flags for offline Nemotron-H Triton compilation."""

    sm: int
    dtype: torch.dtype
    hidden_size: int
    vocab_size: int
    mamba_heads: int = 64
    mamba_head_dim: int = 64
    ssm_state_size: int = 128
    mamba_groups: int = 8
    chunk_size: int = 128
    has_mamba: bool = True
    conv_bias: bool = True
    num_experts: int | None = None
    top_k: int | None = None
    norm_topk_prob: bool = True
    has_router_bias: bool = True
    fast_path: bool = True
    compact_moe: bool = True
    mamba2_scan_pipelined: bool = True
    include_non_pipelined_fallback: bool = True
    include_frozen_param_variants: bool = False
    ep_size: int = 1
    gpu_key: str = "default"
    param_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32)
    max_length: int | None = None
    has_seq_idx: bool | None = None


@dataclass(frozen=True)
class NemotronTritonStats:
    """Summary counters of completed background Triton precompilation work."""

    submitted: int
    completed: int
    failed: int
    skipped_cached: int
    wall_wait_s: float


def _current_triton_cache_dir() -> str:
    return os.environ.get("TRITON_CACHE_DIR") or str(triton.knobs.cache.dir)


def _resolve_worker_count(n_tasks: int, *, shard_world: int = 1) -> int:
    cpus = max(2, available_cpu_count())
    per_rank_cap = max(2, cpus // max(1, shard_world))
    return max(1, min(n_tasks, _MAX_PRECOMPILE_WORKERS, per_rank_cap))


def is_triton_spec_disk_cached(spec: TritonCompileSpec) -> bool:
    """Whether ``TRITON_CACHE_DIR`` already contains a compiled cubin metadata group for ``spec``."""
    if triton.knobs.compilation.always_compile or triton.knobs.runtime.add_stages_inspection_hook is not None:
        return False
    kernel_name = spec.kernel_name or getattr(getattr(spec.jit_fn, "fn", spec.jit_fn), "__name__", "")
    if not kernel_name:
        return False
    key_hash = hashlib.sha256(spec.cache_key.encode("utf-8")).hexdigest()
    metadata_filename = f"{kernel_name[:150]}.json"
    metadata_group = get_cache_manager(key_hash).get_group(metadata_filename) or {}
    meta_path = metadata_group.get(metadata_filename)
    if not meta_path or not os.path.isfile(meta_path) or os.path.getsize(meta_path) == 0:
        return False
    return any(
        k.endswith(".cubin") and bool(p) and os.path.isfile(p) and os.path.getsize(p) > 0
        for k, p in metadata_group.items()
    )


def build_spec_emitter(sm: int):
    """Create a ``(emit, specs)`` pair that packs Triton arguments and deduplicates by exact cache key."""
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
        kernel_name = getattr(getattr(jit_fn, "fn", jit_fn), "__name__", "")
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
                kernel_name=kernel_name,
            )
        )

    return emit, specs


def compile_triton_spec_offline(spec: TritonCompileSpec) -> None:
    """Compile one Triton ``ASTSource`` spec on CPU targeting ``GPUTarget('cuda', spec.sm, 32)`` into disk cache."""
    target = GPUTarget("cuda", spec.sm, 32)
    src = ASTSource(spec.jit_fn, spec.signature, spec.constexprs, spec.attrs)
    triton.compile(src, target=target, options=spec.options_dict)


def _lookup_scan_configs(cfg: NemotronTritonConfig) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    shape_key = (cfg.chunk_size, cfg.mamba_head_dim, cfg.ssm_state_size)
    fwd_by_gpu = FORWARD_KERNEL_CONFIGS.get(shape_key, FORWARD_KERNEL_CONFIGS["default"])
    bwd_by_gpu = BACKWARD_KERNEL_CONFIGS.get(shape_key, BACKWARD_KERNEL_CONFIGS["default"])
    fwd_cfgs = fwd_by_gpu.get(cfg.gpu_key, fwd_by_gpu["default"])
    bwd_cfgs = bwd_by_gpu.get(cfg.gpu_key, bwd_by_gpu["default"])
    return fwd_cfgs, bwd_cfgs


def _seq_modes(cfg: NemotronTritonConfig) -> tuple[bool, ...]:
    if cfg.has_seq_idx is False:
        return (False,)
    if cfg.has_seq_idx is True:
        return (True,)
    return (True, False)


def _emit_pipelined_mamba2_specs(emit, cfg: NemotronTritonConfig) -> None:
    """Emit all live pipelined Mamba-2 conv1d + grouped-CB scan fwd/bwd + cumsum + param-reduce Triton specs."""
    pk = get_pipelined_mamba2_triton_kernels()
    fk = get_mamba2_forward_triton_kernels()
    bk = get_mamba2_backward_triton_kernels()
    fwd_cfgs, bwd_cfgs = _lookup_scan_configs(cfg)

    heads = cfg.mamba_heads
    head_dim = cfg.mamba_head_dim
    dstate = cfg.ssm_state_size
    groups = cfg.mamba_groups
    chunk_size = cfg.chunk_size
    hpg = heads // groups
    d_inner = heads * head_dim
    gs_dim = groups * dstate
    conv_dim = d_inner + 2 * gs_dim
    in_dim = d_inner + conv_dim + heads
    dim = head_dim * dstate

    bf16 = AlignedPointerStub(torch.bfloat16)
    fp32 = AlignedPointerStub(torch.float32)
    # dA_cumsum[:, :, :, -1] sits at element offset (chunk_size - 1) -> 4-byte aligned, not 16-byte aligned.
    fp32_dA_last = AlignedPointerStub(torch.float32, ptr=4)
    i32 = AlignedPointerStub(torch.int32)

    seq_modes = _seq_modes(cfg)
    if cfg.max_length is not None and cfg.max_length <= 2048:
        conv_block_ls: tuple[int, ...] = (64,)
        nchunks_max = math.ceil(cfg.max_length / chunk_size)
        scan_hpcs: tuple[int, ...] = (int(pk["choose_scan_fwd_hpc"](hpg, nchunks_max)),)
        unpacked_sp_bcs: tuple[int, ...] = (
            (int(pk["sp_bwd_short_block_c"]),)
            if nchunks_max <= 8
            else (int(pk["sp_bwd_long_block_c"]), int(pk["sp_bwd_short_block_c"]))
        )
    else:
        conv_block_ls = (int(pk["conv_block_l"]), 64)
        scan_hpcs = tuple(
            dict.fromkeys([int(pk["choose_scan_fwd_hpc"](hpg, 17)), int(pk["choose_scan_fwd_hpc"](hpg, 2))])
        )
        unpacked_sp_bcs = (int(pk["sp_bwd_long_block_c"]), int(pk["sp_bwd_short_block_c"]))

    length = max(2 * chunk_size, 256)
    nchunks = math.ceil(length / chunk_size)
    has_bias = cfg.conv_bias
    conv_slots = 5 if has_bias else 4

    bm_st = max(16, triton.next_power_of_2(head_dim))
    bn_st = min(128, max(16, triton.next_power_of_2(dstate)))
    # Matches pipelined.py spill-free BK=32 for chunk_state_fwd and bwd_dstates.
    bk_st = min(32, max(16, triton.next_power_of_2(chunk_size)))
    bm_scan = min(64, max(16, triton.next_power_of_2(chunk_size)))
    bn_scan = max(16, triton.next_power_of_2(head_dim))
    bk_n = min(64, max(16, triton.next_power_of_2(dstate)))
    has_n_hi = dstate > bk_n
    n_tiles_cb = triton.cdiv(chunk_size, bm_scan)
    n_tiles_row_strict = max(n_tiles_cb - 1, 0)
    has_row_ws = n_tiles_row_strict > 0
    bm_bc = min(64, max(16, triton.next_power_of_2(chunk_size)))
    bn_bc = min(64, max(16, triton.next_power_of_2(dstate)))
    bk_bc = max(16, triton.next_power_of_2(head_dim))
    bcs_bc = min(64, max(16, triton.next_power_of_2(chunk_size)))
    n_tiles_db_n = triton.cdiv(dstate, bn_bc)
    n_blocks_sp = triton.cdiv(dim, int(pk["sp_block_d"]))
    block_chunk = max(16, triton.next_power_of_2(chunk_size))
    block_sp = max(16, triton.next_power_of_2(n_blocks_sp))
    dt_min_q = quantize_dt_bound(0.0, torch.bfloat16)
    dt_max_q = quantize_dt_bound(float("inf"), torch.bfloat16)

    x4_strides = (length * conv_dim, conv_dim, head_dim, 1)
    bc_strides = (length * conv_dim, conv_dim, dstate, 1)
    out_strides = (length * d_inner, d_inner, head_dim, 1)
    dt_in_strides = (length * in_dim, in_dim, 1)
    dt_out_strides = (heads * nchunks * chunk_size, chunk_size, nchunks * chunk_size, 1)
    states_strides = (nchunks * heads * head_dim * dstate, heads * head_dim * dstate, head_dim * dstate, dstate, 1)
    states_flat_strides = (nchunks * heads * dim, heads * dim, dim, 1)
    dA_last_strides = (heads * nchunks * chunk_size, chunk_size, nchunks * chunk_size)
    ddA_last_strides = (heads * nchunks * n_blocks_sp, n_blocks_sp, nchunks * n_blocks_sp, 1)
    cb_strides = (
        nchunks * groups * chunk_size * chunk_size,
        groups * chunk_size * chunk_size,
        chunk_size * chunk_size,
        chunk_size,
        1,
    )
    dcb_t_strides = (cb_strides[0], cb_strides[1], cb_strides[2], 1, chunk_size)
    ddt_ws_dx_strides = (heads * nchunks * chunk_size, chunk_size, nchunks * chunk_size, 1)
    ddt_ws_bwd_strides = (heads * nchunks * chunk_size, chunk_size, nchunks * chunk_size, chunk_size, 1)
    dD_ws_strides = (nchunks * heads, nchunks * heads, heads, 1)
    ddA_col_strides = (
        heads * nchunks * n_tiles_cb * chunk_size,
        n_tiles_cb * chunk_size,
        nchunks * n_tiles_cb * chunk_size,
        chunk_size,
        1,
    )
    ddA_row_strides = (
        (
            heads * nchunks * n_tiles_row_strict * chunk_size,
            n_tiles_row_strict * chunk_size,
            nchunks * n_tiles_row_strict * chunk_size,
            chunk_size,
            1,
        )
        if has_row_ws
        else (0, 0, 0, 0, 0)
    )
    g_ws_strides = (
        heads * nchunks * n_tiles_db_n * chunk_size,
        n_tiles_db_n * chunk_size,
        nchunks * n_tiles_db_n * chunk_size,
        chunk_size,
        1,
    )
    dA_ws_strides = (nchunks * heads, heads, 1)

    cs_fwd_cfg = fwd_cfgs["chunk_cumsum"]
    cs_bwd_cfg = bwd_cfgs["chunk_cumsum_bwd"]
    p_dtypes = tuple(dict.fromkeys(cfg.param_dtypes))
    dd_modes: tuple[bool, ...] = (True, False) if cfg.include_frozen_param_variants else (True,)
    conv_dw_modes: tuple[bool, ...] = (True, False) if cfg.include_frozen_param_variants else (True,)

    for has_seq in seq_modes:
        seq_ptr = i32 if has_seq else None
        seq_strides = (length, 1) if has_seq else (0, 0)

        emit(
            f"mamba_pipe_bwd_dcb_ddA_seq{int(has_seq)}",
            pk["bwd_dcb_ddA"],
            bf16,
            bf16,
            fp32,
            fp32,
            bf16,
            seq_ptr,
            bf16,
            fp32,
            fp32 if has_row_ws else None,
            chunk_size,
            head_dim,
            length,
            nchunks,
            hpg,
            *x4_strides,
            *out_strides,
            *dt_out_strides,
            *dt_out_strides,
            *cb_strides,
            *seq_strides,
            *cb_strides,
            *ddA_col_strides,
            *ddA_row_strides,
            HAS_SEQ_IDX=has_seq,
            HAS_ROW_WS=has_row_ws,
            BLOCK_SIZE_M=bm_scan,
            BLOCK_SIZE_N=bm_scan,
            BLOCK_SIZE_K=bk_bc,
            num_warps=4,
            num_stages=1,
        )

        emit(
            f"mamba_pipe_bwd_db_seq{int(has_seq)}",
            pk["bwd_db"],
            bf16,
            bf16,
            bf16,
            bf16,
            bf16,
            fp32,
            fp32,
            seq_ptr,
            bf16,
            fp32,
            chunk_size,
            dstate,
            head_dim,
            length,
            nchunks,
            hpg,
            *x4_strides,
            *states_strides,
            *bc_strides,
            *bc_strides,
            *dcb_t_strides,
            *dt_out_strides,
            *dt_out_strides,
            *seq_strides,
            *bc_strides,
            *g_ws_strides,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_M=bm_bc,
            BLOCK_SIZE_N=bn_bc,
            BLOCK_SIZE_K=bk_bc,
            BLOCK_SIZE_CS=bcs_bc,
            num_warps=4,
            num_stages=1,
        )

        emit(
            f"mamba_pipe_bwd_dc_seq{int(has_seq)}",
            pk["bwd_dc"],
            bf16,
            bf16,
            bf16,
            bf16,
            bf16,
            fp32,
            seq_ptr,
            bf16,
            fp32,
            chunk_size,
            dstate,
            head_dim,
            length,
            nchunks,
            hpg,
            *out_strides,
            *states_strides,
            *bc_strides,
            *bc_strides,
            *cb_strides,
            *dt_out_strides,
            *seq_strides,
            *bc_strides,
            *g_ws_strides,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_M=bm_bc,
            BLOCK_SIZE_N=bn_bc,
            BLOCK_SIZE_K=bk_bc,
            BLOCK_SIZE_CS=bcs_bc,
            num_warps=4,
            num_stages=1,
        )

        for p_dt in p_dtypes:
            p_stub = AlignedPointerStub(p_dt)
            p_tag = "bf16" if p_dt == torch.bfloat16 else "fp32"

            for hpc in scan_hpcs:
                emit(
                    f"mamba_pipe_scan_fwd_{p_tag}_hpc{hpc}_seq{int(has_seq)}",
                    pk["grouped_cb_scan_fwd"],
                    bf16,
                    bf16,
                    fp32,
                    fp32,
                    seq_ptr,
                    bf16,
                    bf16,
                    bf16,
                    p_stub,
                    chunk_size,
                    head_dim,
                    dstate,
                    length,
                    nchunks,
                    hpg,
                    *x4_strides,
                    *out_strides,
                    *dt_out_strides,
                    *dt_out_strides,
                    *seq_strides,
                    *bc_strides,
                    *bc_strides,
                    *states_strides,
                    1,
                    HAS_D=True,
                    HAS_SEQ_IDX=has_seq,
                    HAS_N_HI=has_n_hi,
                    HEADS_PER_CTA=hpc,
                    BLOCK_M=bm_scan,
                    BLOCK_N=bn_scan,
                    BLOCK_K_N=bk_n,
                    num_warps=4,
                    num_stages=2,
                )

            for compute_dd in dd_modes:
                emit(
                    f"mamba_pipe_bwd_dx_{p_tag}_dd{int(compute_dd)}_seq{int(has_seq)}",
                    pk["bwd_dx"],
                    bf16,
                    bf16,
                    fp32,
                    fp32,
                    seq_ptr,
                    p_stub,
                    bf16,
                    bf16,
                    bf16,
                    bf16,
                    fp32,
                    fp32 if compute_dd else None,
                    chunk_size,
                    head_dim,
                    dstate,
                    length,
                    nchunks,
                    hpg,
                    *x4_strides,
                    *out_strides,
                    *dt_out_strides,
                    *dt_out_strides,
                    *seq_strides,
                    1,
                    *bc_strides,
                    *cb_strides,
                    *states_strides,
                    *x4_strides,
                    *ddt_ws_dx_strides,
                    *(dD_ws_strides if compute_dd else (0, 0, 0, 0)),
                    HAS_D=True,
                    COMPUTE_DD=compute_dd,
                    HAS_SEQ_IDX=has_seq,
                    BLOCK_M=bm_scan,
                    BLOCK_N=bn_scan,
                    BLOCK_K=bk_n,
                    num_warps=4,
                    num_stages=2,
                )

            emit(
                f"mamba_cumsum_fwd_{p_tag}_seq{int(has_seq)}",
                fk["chunk_cumsum_fwd"],
                bf16,
                fp32,
                p_stub,
                seq_ptr,
                fp32,
                fp32,
                1,
                length,
                heads,
                chunk_size,
                dt_min_q,
                dt_max_q,
                *dt_in_strides,
                1,
                1,
                *seq_strides,
                *dt_out_strides,
                *dt_out_strides,
                DT_SOFTPLUS=True,
                HAS_DT_BIAS=True,
                HAS_SEQ_IDX=has_seq,
                BLOCK_SIZE_H=cs_fwd_cfg["BLOCK_SIZE_H"],
                BLOCK_SIZE_CHUNK=block_chunk,
                num_warps=cs_fwd_cfg["num_warps"],
                num_stages=cs_fwd_cfg["num_stages"],
            )

        emit(
            f"mamba_pipe_chunk_state_fwd_seq{int(has_seq)}",
            pk["chunk_state_fwd"],
            bf16,
            bf16,
            bf16,
            fp32,
            fp32,
            seq_ptr,
            head_dim,
            dstate,
            chunk_size,
            length,
            nchunks,
            hpg,
            *x4_strides,
            *bc_strides,
            *states_strides,
            *dt_out_strides,
            *dt_out_strides,
            *seq_strides,
            HAS_SEQ_IDX=has_seq,
            HEADS_PER_CTA=1,
            BLOCK_SIZE_M=bm_st,
            BLOCK_SIZE_N=bn_st,
            BLOCK_SIZE_K=bk_st,
            num_warps=4,
            num_stages=2,
        )

        emit(
            f"mamba_pipe_bwd_dstates_seq{int(has_seq)}",
            pk["bwd_dstates"],
            bf16,
            bf16,
            bf16,
            fp32,
            seq_ptr,
            head_dim,
            dstate,
            chunk_size,
            length,
            nchunks,
            hpg,
            *out_strides,
            *bc_strides,
            *states_strides,
            *dt_out_strides,
            *seq_strides,
            HAS_SEQ_IDX=has_seq,
            HEADS_PER_CTA=1,
            BLOCK_SIZE_M=bm_st,
            BLOCK_SIZE_N=bn_st,
            BLOCK_SIZE_K=bk_st,
            num_warps=4,
            num_stages=2,
        )

        emit(
            f"mamba_pipe_sp_fwd_seq{int(has_seq)}",
            pk["state_passing_fwd"],
            bf16,
            fp32_dA_last,
            seq_ptr,
            dim,
            nchunks,
            length,
            chunk_size,
            *states_flat_strides,
            *dA_last_strides,
            *seq_strides,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_C=int(pk["sp_fwd_block_c"]),
            BLOCK_SIZE_D=int(pk["sp_block_d"]),
            num_warps=4,
            num_stages=1,
        )

        # Matches pipelined.py: HAS_SEQ_IDX=True always selects BC=8 (_SP_BWD_SHORT_BLOCK_C) to avoid spills.
        sp_bcs = (int(pk["sp_bwd_short_block_c"]),) if has_seq else unpacked_sp_bcs
        for sp_bc in sp_bcs:
            emit(
                f"mamba_pipe_sp_bwd_bc{sp_bc}_seq{int(has_seq)}",
                pk["state_passing_bwd"],
                bf16,
                bf16,
                fp32_dA_last,
                seq_ptr,
                fp32,
                dim,
                nchunks,
                length,
                chunk_size,
                *states_flat_strides,
                *states_flat_strides,
                *dA_last_strides,
                *seq_strides,
                *ddA_last_strides,
                HAS_SEQ_IDX=has_seq,
                BLOCK_SIZE_C=sp_bc,
                BLOCK_SIZE_D=int(pk["sp_block_d"]),
                num_warps=4,
                num_stages=1,
            )

        emit(
            f"mamba_pipe_cb_lower_seq{int(has_seq)}",
            pk["cb_lower"],
            bf16,
            bf16,
            bf16,
            seq_ptr,
            chunk_size,
            dstate,
            length,
            nchunks,
            *bc_strides,
            *bc_strides,
            *cb_strides,
            *seq_strides,
            HAS_SEQ_IDX=has_seq,
            BLOCK_M=bm_scan,
            BLOCK_N=bm_scan,
            BLOCK_K=bk_n,
            num_warps=4,
            num_stages=1,
        )

        for block_l in conv_block_ls:
            emit(
                f"mamba_conv_fwd_bl{block_l}_seq{int(has_seq)}",
                pk["conv_fwd"],
                bf16,
                bf16,
                bf16 if has_bias else None,
                seq_ptr,
                bf16,
                length,
                conv_dim,
                length * in_dim,
                in_dim,
                int(pk["conv_width"]),
                1,
                length * conv_dim,
                conv_dim,
                *seq_strides,
                HAS_BIAS=has_bias,
                HAS_SEQ_IDX=has_seq,
                BLOCK_C=int(pk["conv_block_c"]),
                BLOCK_L=block_l,
                num_warps=4,
                num_stages=2,
            )
            n_l_blocks = triton.cdiv(length, block_l)
            for write_dw in conv_dw_modes:
                emit(
                    f"mamba_conv_bwd_bl{block_l}_dw{int(write_dw)}_seq{int(has_seq)}",
                    pk["conv_bwd"],
                    bf16,
                    bf16,
                    bf16,
                    bf16 if has_bias else None,
                    seq_ptr,
                    bf16,
                    fp32 if write_dw else None,
                    length,
                    conv_dim,
                    n_l_blocks,
                    length * in_dim,
                    in_dim,
                    length * conv_dim,
                    conv_dim,
                    int(pk["conv_width"]),
                    1,
                    length * in_dim,
                    in_dim,
                    *seq_strides,
                    conv_slots * conv_dim if write_dw else 0,
                    conv_dim if write_dw else 0,
                    HAS_BIAS=has_bias,
                    HAS_SEQ_IDX=has_seq,
                    WRITE_DX=True,
                    WRITE_DW=write_dw,
                    BLOCK_C=int(pk["conv_block_c"]),
                    BLOCK_L=block_l,
                    num_warps=4,
                    num_stages=2,
                )

    emit(
        "mamba_conv_reduce",
        pk["conv_reduce"],
        fp32,
        bf16,
        bf16 if has_bias else None,
        4,
        conv_dim,
        conv_slots * conv_dim,
        conv_dim,
        int(pk["conv_width"]),
        1,
        HAS_BIAS=has_bias,
        BLOCK_C=128,
        BLOCK_R=64,
        num_warps=4,
        num_stages=1,
    )

    for p_dt in p_dtypes:
        p_stub = AlignedPointerStub(p_dt)
        p_tag = "bf16" if p_dt == torch.bfloat16 else "fp32"
        emit(
            f"mamba_cumsum_bwd_{p_tag}",
            bk["chunk_cumsum_bwd"],
            fp32,
            fp32 if has_row_ws else None,
            fp32,
            fp32,
            fp32,
            fp32,
            bf16,
            fp32,
            p_stub,
            bf16,
            fp32,
            fp32,
            1,
            length,
            heads,
            chunk_size,
            n_blocks_sp,
            dt_min_q,
            dt_max_q,
            *ddA_col_strides,
            *ddA_row_strides,
            *g_ws_strides,
            *g_ws_strides,
            *ddA_last_strides,
            *ddt_ws_bwd_strides,
            *dt_in_strides,
            1,
            1,
            *dt_in_strides,
            *dA_ws_strides,
            *dA_ws_strides,
            DT_SOFTPLUS=True,
            HAS_DT_BIAS=True,
            HAS_ROW_WS=has_row_ws,
            N_TILES_COL=n_tiles_cb,
            N_TILES_ROW=n_tiles_row_strict,
            BLOCK_SIZE_M_DCB=bm_scan,
            BLOCK_SIZE_N_DCB=bm_scan,
            N_TILES_DB=n_tiles_db_n,
            N_TILES_DC=n_tiles_db_n,
            N_TILES_DX=1,
            BLOCK_SIZE_SP=block_sp,
            BLOCK_SIZE_H=cs_bwd_cfg["BLOCK_SIZE_H"],
            BLOCK_SIZE_CHUNK=block_chunk,
            num_warps=cs_bwd_cfg["num_warps"],
            num_stages=cs_bwd_cfg["num_stages"],
        )
        emit(
            f"mamba_reduce_param_grads_{p_tag}",
            bk["reduce_param_grads"],
            fp32,
            fp32,
            fp32,
            fp32,
            p_stub,
            p_stub,
            nchunks,
            n_tiles_cb * nchunks,
            heads,
            HAS_DT_BIAS=True,
            HAS_D=True,
            BLOCK_H=16,
            BLOCK_R=64,
            num_warps=4,
            num_stages=1,
        )


def _emit_non_pipelined_mamba2_specs(emit, cfg: NemotronTritonConfig) -> None:
    """Emit pruned live training specs for the non-pipelined Mamba-2 chunk scan (used when ``tokens < 2048``
    with CUDA ``causal_conv1d`` or when ``HALO_MAMBA2_SCAN_PIPELINED=0``)."""
    fk = get_mamba2_forward_triton_kernels()
    bk = get_mamba2_backward_triton_kernels()
    fwd_cfgs, bwd_cfgs = _lookup_scan_configs(cfg)

    heads = cfg.mamba_heads
    head_dim = cfg.mamba_head_dim
    dstate = cfg.ssm_state_size
    groups = cfg.mamba_groups
    chunk_size = cfg.chunk_size
    hpg = heads // groups
    d_inner = heads * head_dim
    gs_dim = groups * dstate
    conv_dim = d_inner + 2 * gs_dim
    in_dim = d_inner + conv_dim + heads
    dim = head_dim * dstate

    fast_bf16 = cfg.fast_path and cfg.dtype == torch.bfloat16
    x_dt = cfg.dtype
    x_stub = AlignedPointerStub(x_dt)
    fp32 = AlignedPointerStub(torch.float32)
    fp32_dA_last = AlignedPointerStub(torch.float32, ptr=4)
    i32 = AlignedPointerStub(torch.int32)
    out_stub = AlignedPointerStub(torch.bfloat16 if fast_bf16 else torch.float32)
    cb_stub = AlignedPointerStub(torch.bfloat16 if (fast_bf16 and x_dt == torch.bfloat16) else torch.float32)
    is_bf16 = x_dt == torch.bfloat16

    length = max(2 * chunk_size, 256)
    nchunks = math.ceil(length / chunk_size)
    seq_modes = _seq_modes(cfg)
    p_dtypes = tuple(dict.fromkeys(cfg.param_dtypes))
    dt_min_q = quantize_dt_bound(0.0, x_dt)
    dt_max_q = quantize_dt_bound(float("inf"), x_dt)

    # Non-pipelined fast path runs causal_conv1d on contiguous xbc_conv, so x4/B/C are split views of conv_dim.
    x4_strides = (length * conv_dim, conv_dim, head_dim, 1)
    bc_strides = (length * conv_dim, conv_dim, dstate, 1)
    dx_strides = (length * d_inner, d_inner, head_dim, 1)
    dbc_strides = (length * gs_dim, gs_dim, dstate, 1)
    dt_in_strides = (length * in_dim, in_dim, 1)
    ddt_strides = (length * heads, heads, 1)
    dt_out_strides = (heads * nchunks * chunk_size, chunk_size, nchunks * chunk_size, 1)
    states_strides = (nchunks * heads * head_dim * dstate, heads * head_dim * dstate, head_dim * dstate, dstate, 1)
    states_flat_strides = (nchunks * heads * dim, heads * dim, dim, 1)
    dA_last_strides = (heads * nchunks * chunk_size, chunk_size, nchunks * chunk_size)
    cb_strides = (
        nchunks * groups * chunk_size * chunk_size,
        groups * chunk_size * chunk_size,
        chunk_size * chunk_size,
        chunk_size,
        1,
    )
    cb_t_strides = (cb_strides[0], cb_strides[1], cb_strides[2], 1, chunk_size)

    cs_fwd_cfg = fwd_cfgs["chunk_cumsum"]
    bmm_cfg = fwd_cfgs["bmm_chunk"]
    st_cfg = fwd_cfgs["chunk_state"]
    sp_fwd_cfg = fwd_cfgs["state_passing"]
    scan_cfg = fwd_cfgs["chunk_scan"]
    ds_cfg = bwd_cfgs["bwd_dstates"]
    sp_bwd_cfg = bwd_cfgs["state_passing_bwd"]
    dx_cfg = bwd_cfgs["bwd_dx"]
    dcb_cfg = bwd_cfgs["bwd_dcb_ddA"]
    db_cfg = bwd_cfgs["bwd_db"]
    dc_cfg = bwd_cfgs["bwd_dc"]
    cs_bwd_cfg = bwd_cfgs["chunk_cumsum_bwd"]

    n_blocks_sp = triton.cdiv(dim, sp_bwd_cfg["BLOCK_SIZE_D"])
    block_chunk = max(16, triton.next_power_of_2(chunk_size))
    block_sp = max(16, triton.next_power_of_2(n_blocks_sp))
    n_tiles_dx_m = triton.cdiv(chunk_size, dx_cfg["BLOCK_SIZE_M"])
    n_tiles_dx_n = triton.cdiv(head_dim, dx_cfg["BLOCK_SIZE_N"])
    n_tiles_dcb_m = triton.cdiv(chunk_size, dcb_cfg["BLOCK_SIZE_M"])
    n_tiles_dcb_n = triton.cdiv(chunk_size, dcb_cfg["BLOCK_SIZE_N"])
    n_tiles_row_strict = max(n_tiles_dcb_n - 1, 0)
    has_row_ws = n_tiles_row_strict > 0
    n_tiles_db_n = triton.cdiv(dstate, db_cfg["BLOCK_SIZE_N"])
    n_tiles_dc_n = triton.cdiv(dstate, dc_cfg["BLOCK_SIZE_N"])

    ddA_last_strides = (heads * nchunks * n_blocks_sp, n_blocks_sp, nchunks * n_blocks_sp, 1)
    ddt_ws_strides = (
        heads * nchunks * n_tiles_dx_n * chunk_size,
        n_tiles_dx_n * chunk_size,
        nchunks * n_tiles_dx_n * chunk_size,
        chunk_size,
        1,
    )
    dD_ws_strides = (n_tiles_dx_n * nchunks * heads, nchunks * heads, nchunks * heads, heads, 1)
    ddA_col_strides = (
        heads * nchunks * n_tiles_dcb_m * chunk_size,
        n_tiles_dcb_m * chunk_size,
        nchunks * n_tiles_dcb_m * chunk_size,
        chunk_size,
        1,
    )
    ddA_row_strides = (
        (
            heads * nchunks * n_tiles_row_strict * chunk_size,
            n_tiles_row_strict * chunk_size,
            nchunks * n_tiles_row_strict * chunk_size,
            chunk_size,
            1,
        )
        if has_row_ws
        else (0, 0, 0, 0, 0)
    )
    g_db_strides = (
        heads * nchunks * n_tiles_db_n * chunk_size,
        n_tiles_db_n * chunk_size,
        nchunks * n_tiles_db_n * chunk_size,
        chunk_size,
        1,
    )
    g_dc_strides = (
        heads * nchunks * n_tiles_dc_n * chunk_size,
        n_tiles_dc_n * chunk_size,
        nchunks * n_tiles_dc_n * chunk_size,
        chunk_size,
        1,
    )
    dA_ws_strides = (nchunks * heads, heads, 1)

    for has_seq in seq_modes:
        seq_ptr = i32 if has_seq else None
        seq_strides = (length, 1) if has_seq else (0, 0)

        emit(
            f"mamba_np_bmm_fwd_seq{int(has_seq)}",
            fk["bmm_chunk_fwd"],
            x_stub,
            x_stub,
            cb_stub,
            seq_ptr,
            length,
            chunk_size,
            dstate,
            groups,
            *bc_strides,
            *bc_strides,
            *cb_strides,
            *seq_strides,
            USE_BF16_DOT=is_bf16,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_M=bmm_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=bmm_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=bmm_cfg["BLOCK_SIZE_K"],
            num_warps=bmm_cfg["num_warps"],
            num_stages=bmm_cfg["num_stages"],
        )

        emit(
            f"mamba_np_chunk_state_fwd_seq{int(has_seq)}",
            fk["chunk_state_fwd"],
            x_stub,
            x_stub,
            fp32,
            fp32,
            fp32,
            seq_ptr,
            head_dim,
            dstate,
            chunk_size,
            length,
            nchunks,
            hpg,
            *x4_strides,
            *bc_strides,
            *states_strides,
            *dt_out_strides,
            *dt_out_strides,
            *seq_strides,
            B_IS_BF16=is_bf16,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_M=st_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=st_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=st_cfg["BLOCK_SIZE_K"],
            FAST_BF16=fast_bf16,
            num_warps=st_cfg["num_warps"],
            num_stages=st_cfg["num_stages"],
        )

        emit(
            f"mamba_np_sp_fwd_seq{int(has_seq)}",
            fk["state_passing_fwd"],
            fp32,
            None,
            fp32_dA_last,
            None,
            seq_ptr,
            dim,
            nchunks,
            length,
            chunk_size,
            *states_flat_strides,
            0,
            0,
            0,
            *dA_last_strides,
            0,
            0,
            0,
            *seq_strides,
            HAS_INITSTATES=False,
            HAS_SEQ_IDX=has_seq,
            WRITE_FINAL_STATE=False,
            BLOCK_SIZE_C=sp_fwd_cfg["BLOCK_SIZE_C"],
            BLOCK_SIZE_D=sp_fwd_cfg["BLOCK_SIZE_D"],
            num_warps=sp_fwd_cfg["num_warps"],
            num_stages=sp_fwd_cfg["num_stages"],
        )

        emit(
            f"mamba_np_bwd_dstates_seq{int(has_seq)}",
            bk["bwd_dstates"],
            out_stub,
            x_stub,
            fp32,
            fp32,
            seq_ptr,
            head_dim,
            dstate,
            chunk_size,
            length,
            nchunks,
            hpg,
            *dx_strides,
            *bc_strides,
            *states_strides,
            *dt_out_strides,
            *seq_strides,
            C_IS_BF16=is_bf16,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_M=ds_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=ds_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=ds_cfg["BLOCK_SIZE_K"],
            FAST_BF16=fast_bf16,
            num_warps=ds_cfg["num_warps"],
            num_stages=ds_cfg["num_stages"],
        )

        emit(
            f"mamba_np_sp_bwd_seq{int(has_seq)}",
            bk["state_passing_bwd"],
            fp32,
            fp32,
            fp32_dA_last,
            None,
            seq_ptr,
            fp32,
            None,
            dim,
            nchunks,
            length,
            chunk_size,
            *states_flat_strides,
            *states_flat_strides,
            *dA_last_strides,
            0,
            0,
            0,
            *seq_strides,
            *ddA_last_strides,
            0,
            0,
            0,
            HAS_DFINAL_STATES=False,
            WRITE_DINITSTATES=False,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_C=sp_bwd_cfg["BLOCK_SIZE_C"],
            BLOCK_SIZE_D=sp_bwd_cfg["BLOCK_SIZE_D"],
            num_warps=sp_bwd_cfg["num_warps"],
            num_stages=sp_bwd_cfg["num_stages"],
        )

        emit(
            f"mamba_np_bwd_dcb_ddA_seq{int(has_seq)}",
            bk["bwd_dcb_ddA"],
            x_stub,
            out_stub,
            fp32,
            fp32,
            cb_stub,
            seq_ptr,
            cb_stub,
            fp32,
            fp32 if has_row_ws else None,
            chunk_size,
            head_dim,
            length,
            nchunks,
            hpg,
            *x4_strides,
            *dx_strides,
            *dt_out_strides,
            *dt_out_strides,
            *cb_strides,
            *seq_strides,
            *cb_strides,
            *ddA_col_strides,
            *ddA_row_strides,
            X_IS_BF16=is_bf16,
            HAS_SEQ_IDX=has_seq,
            HAS_ROW_WS=has_row_ws,
            BLOCK_SIZE_M=dcb_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=dcb_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=dcb_cfg["BLOCK_SIZE_K"],
            FAST_BF16=fast_bf16,
            num_warps=dcb_cfg["num_warps"],
            num_stages=dcb_cfg["num_stages"],
        )

        emit(
            f"mamba_np_bwd_db_seq{int(has_seq)}",
            bk["bwd_db"],
            x_stub,
            fp32,
            x_stub,
            x_stub,
            cb_stub,
            fp32,
            fp32,
            seq_ptr,
            x_stub,
            fp32,
            chunk_size,
            dstate,
            head_dim,
            length,
            nchunks,
            hpg,
            *x4_strides,
            *states_strides,
            *bc_strides,
            *bc_strides,
            *cb_t_strides,
            *dt_out_strides,
            *dt_out_strides,
            *seq_strides,
            *dbc_strides,
            *g_db_strides,
            X_IS_BF16=is_bf16,
            C_IS_BF16=is_bf16,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_M=db_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=db_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=db_cfg["BLOCK_SIZE_K"],
            BLOCK_SIZE_CS=db_cfg["BLOCK_SIZE_CS"],
            FAST_BF16=fast_bf16,
            num_warps=db_cfg["num_warps"],
            num_stages=db_cfg["num_stages"],
        )

        emit(
            f"mamba_np_bwd_dc_seq{int(has_seq)}",
            bk["bwd_dc"],
            out_stub,
            fp32,
            x_stub,
            x_stub,
            cb_stub,
            fp32,
            seq_ptr,
            x_stub,
            fp32,
            chunk_size,
            dstate,
            head_dim,
            length,
            nchunks,
            hpg,
            *dx_strides,
            *states_strides,
            *bc_strides,
            *bc_strides,
            *cb_strides,
            *dt_out_strides,
            *seq_strides,
            *dbc_strides,
            *g_dc_strides,
            DOUT_IS_BF16=fast_bf16,
            B_IS_BF16=is_bf16,
            HAS_SEQ_IDX=has_seq,
            BLOCK_SIZE_M=dc_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=dc_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=dc_cfg["BLOCK_SIZE_K"],
            BLOCK_SIZE_CS=dc_cfg["BLOCK_SIZE_CS"],
            FAST_BF16=fast_bf16,
            num_warps=dc_cfg["num_warps"],
            num_stages=dc_cfg["num_stages"],
        )

        for p_dt in p_dtypes:
            p_stub = AlignedPointerStub(p_dt)
            p_tag = "bf16" if p_dt == torch.bfloat16 else "fp32"

            emit(
                f"mamba_np_scan_fwd_{p_tag}_seq{int(has_seq)}",
                fk["chunk_scan_fwd"],
                cb_stub,
                x_stub,
                out_stub,
                fp32,
                fp32,
                seq_ptr,
                x_stub,
                fp32,
                p_stub,
                chunk_size,
                head_dim,
                dstate,
                length,
                nchunks,
                hpg,
                *cb_strides,
                *x4_strides,
                *dx_strides,
                *dt_out_strides,
                *dt_out_strides,
                *seq_strides,
                *bc_strides,
                *states_strides,
                1,
                C_IS_BF16=is_bf16,
                X_IS_BF16=is_bf16,
                HAS_D=True,
                HAS_SEQ_IDX=has_seq,
                BLOCK_SIZE_M=scan_cfg["BLOCK_SIZE_M"],
                BLOCK_SIZE_N=scan_cfg["BLOCK_SIZE_N"],
                BLOCK_SIZE_K=scan_cfg["BLOCK_SIZE_K"],
                FAST_BF16=fast_bf16,
                num_warps=scan_cfg["num_warps"],
                num_stages=scan_cfg["num_stages"],
            )

            emit(
                f"mamba_np_bwd_dx_{p_tag}_seq{int(has_seq)}",
                bk["bwd_dx"],
                x_stub,
                cb_stub,
                out_stub,
                fp32,
                fp32,
                seq_ptr,
                p_stub,
                x_stub,
                fp32,
                x_stub,
                fp32,
                fp32,
                chunk_size,
                head_dim,
                dstate,
                length,
                nchunks,
                hpg,
                *x4_strides,
                *cb_t_strides,
                *dx_strides,
                *dt_out_strides,
                *dt_out_strides,
                *seq_strides,
                1,
                *bc_strides,
                *states_strides,
                *dx_strides,
                *ddt_ws_strides,
                *dD_ws_strides,
                B_IS_BF16=is_bf16,
                DOUT_IS_BF16=fast_bf16,
                HAS_D=True,
                HAS_SEQ_IDX=has_seq,
                BLOCK_SIZE_M=dx_cfg["BLOCK_SIZE_M"],
                BLOCK_SIZE_N=dx_cfg["BLOCK_SIZE_N"],
                BLOCK_SIZE_K=dx_cfg["BLOCK_SIZE_K"],
                FAST_BF16=fast_bf16,
                num_warps=dx_cfg["num_warps"],
                num_stages=dx_cfg["num_stages"],
            )

            emit(
                f"mamba_cumsum_fwd_{p_tag}_seq{int(has_seq)}",
                fk["chunk_cumsum_fwd"],
                x_stub,
                fp32,
                p_stub,
                seq_ptr,
                fp32,
                fp32,
                1,
                length,
                heads,
                chunk_size,
                dt_min_q,
                dt_max_q,
                *dt_in_strides,
                1,
                1,
                *seq_strides,
                *dt_out_strides,
                *dt_out_strides,
                DT_SOFTPLUS=True,
                HAS_DT_BIAS=True,
                HAS_SEQ_IDX=has_seq,
                BLOCK_SIZE_H=cs_fwd_cfg["BLOCK_SIZE_H"],
                BLOCK_SIZE_CHUNK=block_chunk,
                num_warps=cs_fwd_cfg["num_warps"],
                num_stages=cs_fwd_cfg["num_stages"],
            )

    for p_dt in p_dtypes:
        p_stub = AlignedPointerStub(p_dt)
        p_tag = "bf16" if p_dt == torch.bfloat16 else "fp32"
        emit(
            f"mamba_np_cumsum_bwd_{p_tag}",
            bk["chunk_cumsum_bwd"],
            fp32,
            fp32 if has_row_ws else None,
            fp32,
            fp32,
            fp32,
            fp32,
            x_stub,
            fp32,
            p_stub,
            x_stub,
            fp32,
            fp32,
            1,
            length,
            heads,
            chunk_size,
            n_blocks_sp,
            dt_min_q,
            dt_max_q,
            *ddA_col_strides,
            *ddA_row_strides,
            *g_db_strides,
            *g_dc_strides,
            *ddA_last_strides,
            *ddt_ws_strides,
            *dt_in_strides,
            1,
            1,
            *ddt_strides,
            *dA_ws_strides,
            *dA_ws_strides,
            DT_SOFTPLUS=True,
            HAS_DT_BIAS=True,
            HAS_ROW_WS=has_row_ws,
            N_TILES_COL=n_tiles_dcb_m,
            N_TILES_ROW=n_tiles_row_strict,
            BLOCK_SIZE_M_DCB=dcb_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N_DCB=dcb_cfg["BLOCK_SIZE_N"],
            N_TILES_DB=n_tiles_db_n,
            N_TILES_DC=n_tiles_dc_n,
            N_TILES_DX=n_tiles_dx_n,
            BLOCK_SIZE_SP=block_sp,
            BLOCK_SIZE_H=cs_bwd_cfg["BLOCK_SIZE_H"],
            BLOCK_SIZE_CHUNK=block_chunk,
            num_warps=cs_bwd_cfg["num_warps"],
            num_stages=cs_bwd_cfg["num_stages"],
        )
        emit(
            f"mamba_reduce_param_grads_{p_tag}",
            bk["reduce_param_grads"],
            fp32,
            fp32,
            fp32,
            fp32,
            p_stub,
            p_stub,
            nchunks,
            n_tiles_dx_m * n_tiles_dx_n * nchunks,
            heads,
            HAS_DT_BIAS=True,
            HAS_D=True,
            BLOCK_H=16,
            BLOCK_R=64,
            num_warps=4,
            num_stages=1,
        )


def _emit_gated_and_block_norm_specs(emit, cfg: NemotronTritonConfig) -> None:
    """Emit live gated Mamba RMSNorm (and ungated block RMSNorm when compact RMSNorm does not cover hidden_size)."""
    nk = get_gated_rms_norm_triton_kernels()
    resolve_cfgs = nk["resolve_configs"]
    dt = AlignedPointerStub(cfg.dtype)
    fp32 = AlignedPointerStub(torch.float32)
    p_dtypes = tuple(dict.fromkeys(cfg.param_dtypes))
    dw_modes: tuple[bool, ...] = (True, False) if cfg.include_frozen_param_variants else (True,)

    # 1. Ungated block RMSNorm (used only when fast_path is off or hidden_size exceeds compact RMSNorm cap).
    if not (cfg.fast_path and cfg.hidden_size <= RMSNORM_MAX_HIDDEN and cfg.dtype == torch.bfloat16):
        block_gs = cfg.hidden_size
        block_s = max(16, triton.next_power_of_2(block_gs))
        b_cfgs = resolve_cfgs(block_gs)
        for w_dt in p_dtypes:
            w_stub = AlignedPointerStub(w_dt)
            w_tag = "bf16" if w_dt == torch.bfloat16 else "fp32"
            for store_rstd in (True, False):
                emit(
                    f"block_rmsnorm_fwd_{w_tag}_r{int(store_rstd)}",
                    nk["fwd"],
                    dt,
                    None,
                    w_stub,
                    dt,
                    fp32 if store_rstd else None,
                    block_gs,
                    0,
                    block_gs,
                    16,
                    block_gs,
                    1e-5,
                    b_cfgs["fwd"]["ROWS_PER_CTA"],
                    HAS_GATE=False,
                    STORE_RSTD=store_rstd,
                    CAST_BEFORE_WEIGHT=False,
                    CAST_MUL_TO_WEIGHT=False,
                    BLOCK_S=block_s,
                    num_warps=b_cfgs["fwd"]["num_warps"],
                    num_stages=b_cfgs["fwd"]["num_stages"],
                )
            for compute_dw in dw_modes:
                emit(
                    f"block_rmsnorm_bwd_{w_tag}_dw{int(compute_dw)}",
                    nk["bwd"],
                    dt,
                    dt,
                    None,
                    w_stub,
                    fp32,
                    dt,
                    None,
                    fp32 if compute_dw else None,
                    None,
                    block_gs,
                    block_gs,
                    0,
                    block_gs,
                    0,
                    block_gs if compute_dw else 0,
                    0,
                    16,
                    4,
                    block_gs,
                    HAS_GATE=False,
                    COMPUTE_DW=compute_dw,
                    CAST_BEFORE_WEIGHT=False,
                    CAST_M_TO_INPUT=False,
                    CAST_DW_PROD=False,
                    CAST_DY_TO_MUL=False,
                    BLOCK_S=block_s,
                    EMIT_Y=False,
                    CAST_MUL_TO_WEIGHT=False,
                    num_warps=b_cfgs["bwd"]["num_warps"],
                    num_stages=b_cfgs["bwd"]["num_stages"],
                )
            emit(
                f"block_rmsnorm_red_dw_{w_tag}",
                nk["reduce_dw"],
                fp32,
                w_stub,
                block_gs,
                4,
                block_gs,
                BLOCK_N=b_cfgs["reduce_dw"]["BLOCK_N"],
                BLOCK_R=b_cfgs["reduce_dw"]["BLOCK_R"],
                num_warps=b_cfgs["reduce_dw"]["num_warps"],
                num_stages=b_cfgs["reduce_dw"]["num_stages"],
            )

    # 2. Mamba mixer gated RMSNorm (HAS_GATE=True, group_size = (heads // groups) * head_dim).
    if not cfg.has_mamba:
        return
    d_inner = cfg.mamba_heads * cfg.mamba_head_dim
    conv_dim = d_inner + 2 * cfg.mamba_groups * cfg.ssm_state_size
    in_dim = d_inner + conv_dim + cfg.mamba_heads
    m_gs = (cfg.mamba_heads // cfg.mamba_groups) * cfg.mamba_head_dim
    m_block_s = max(16, triton.next_power_of_2(m_gs))
    m_cfgs = resolve_cfgs(m_gs)
    x_dt = cfg.dtype if cfg.fast_path else torch.float32
    x_stub = AlignedPointerStub(x_dt)
    weight_in_fp32 = cfg.fast_path

    for w_dt in p_dtypes:
        w_stub = AlignedPointerStub(w_dt)
        w_tag = "bf16" if w_dt == torch.bfloat16 else "fp32"
        raw_mul = torch.promote_types(w_dt, x_dt)
        eff_mul = torch.float32 if weight_in_fp32 else raw_mul
        cast_before_w = (x_dt != torch.float32) and not weight_in_fp32
        cast_mul_to_w = (raw_mul != torch.float32) and (cfg.dtype == torch.float32) and not weight_in_fp32
        cast_dw_prod = eff_mul != torch.float32
        cast_dy_to_mul = (eff_mul != torch.float32) and (cfg.dtype == torch.float32)

        for store_rstd in (True, False):
            emit(
                f"gated_rmsnorm_fwd_{w_tag}_r{int(store_rstd)}",
                nk["fwd"],
                x_stub,
                dt,
                w_stub,
                dt,
                fp32 if store_rstd else None,
                d_inner,
                in_dim,
                d_inner,
                16,
                m_gs,
                1e-5,
                m_cfgs["fwd"]["ROWS_PER_CTA"],
                HAS_GATE=True,
                STORE_RSTD=store_rstd,
                CAST_BEFORE_WEIGHT=cast_before_w,
                CAST_MUL_TO_WEIGHT=cast_mul_to_w,
                BLOCK_S=m_block_s,
                num_warps=m_cfgs["fwd"]["num_warps"],
                num_stages=m_cfgs["fwd"]["num_stages"],
            )
        for compute_dw in dw_modes:
            emit(
                f"gated_rmsnorm_bwd_{w_tag}_dw{int(compute_dw)}",
                nk["bwd"],
                dt,
                x_stub,
                dt,
                w_stub,
                fp32,
                x_stub,
                dt,
                fp32 if compute_dw else None,
                None,
                d_inner,
                d_inner,
                in_dim,
                d_inner,
                in_dim,
                d_inner if compute_dw else 0,
                0,
                16,
                4,
                m_gs,
                HAS_GATE=True,
                COMPUTE_DW=compute_dw,
                CAST_BEFORE_WEIGHT=cast_before_w,
                CAST_M_TO_INPUT=cast_before_w,
                CAST_DW_PROD=cast_dw_prod,
                CAST_DY_TO_MUL=cast_dy_to_mul,
                BLOCK_S=m_block_s,
                EMIT_Y=False,
                CAST_MUL_TO_WEIGHT=False,
                num_warps=m_cfgs["bwd"]["num_warps"],
                num_stages=m_cfgs["bwd"]["num_stages"],
            )
        emit(
            f"gated_rmsnorm_red_dw_{w_tag}",
            nk["reduce_dw"],
            fp32,
            w_stub,
            d_inner,
            4,
            d_inner,
            BLOCK_N=m_cfgs["reduce_dw"]["BLOCK_N"],
            BLOCK_R=m_cfgs["reduce_dw"]["BLOCK_R"],
            num_warps=m_cfgs["reduce_dw"]["num_warps"],
            num_stages=m_cfgs["reduce_dw"]["num_stages"],
        )


def _emit_moe_and_router_specs(emit, cfg: NemotronTritonConfig) -> None:
    """Emit live Nemotron compact-MoE, fused router, and compact block RMSNorm Triton specs."""
    mk = get_nemotron_moe_triton_kernels()
    rk = get_nemotron_router_triton_kernels()
    bf16 = AlignedPointerStub(torch.bfloat16)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)
    hidden = cfg.hidden_size

    # 1. Compact block RMSNorm (used by fast_path and compact_moe when hidden_size <= 4096 and bf16).
    if (cfg.fast_path or cfg.compact_moe) and cfg.dtype == torch.bfloat16 and hidden <= RMSNORM_MAX_HIDDEN:
        rmsnorm_bh = int(mk["rmsnorm_block_h"])
        emit(
            "compact_rmsnorm_fwd",
            mk["rmsnorm_fwd"],
            bf16,
            bf16,
            bf16,
            fp32,
            16,
            hidden,
            1e-5,
            BLOCK_H=rmsnorm_bh,
            num_warps=8,
        )
        emit(
            "compact_rmsnorm_bwd",
            mk["rmsnorm_bwd"],
            bf16,
            bf16,
            bf16,
            fp32,
            bf16,
            fp32,
            16,
            hidden,
            128,
            1,
            1,
            BLOCK_H=rmsnorm_bh,
            num_warps=8,
        )

    if cfg.num_experts is None or cfg.top_k is None:
        return
    num_experts = int(cfg.num_experts)
    top_k = int(cfg.top_k)

    # 2. Compact MoE ReLU^2 + adjoint + router backward kernels (bf16).
    if cfg.dtype == torch.bfloat16 and (cfg.fast_path or cfg.compact_moe):
        relu_bm = int(mk["relu2_block_m"])
        relu_rows = int(mk["relu2_rows"])
        adj_bm = int(mk["adjoint_block_m"])
        write_r_modes: tuple[bool, ...] = (False,) if cfg.fast_path else (True,)
        apply_relu_modes: tuple[bool, ...] = (True,) if cfg.fast_path else (False,)

        for write_r in write_r_modes:
            emit(
                f"moe_relu2_fwd_wr{int(write_r)}",
                mk["relu2_fwd"],
                bf16,
                bf16,
                16,
                64,
                BLOCK_M=relu_bm,
                ROWS=relu_rows,
                WRITE_R=write_r,
                num_warps=8,
            )
        for apply_relu in apply_relu_modes:
            emit(
                f"moe_relu2_adjoint_bwd_ar{int(apply_relu)}",
                mk["relu2_adjoint_bwd"],
                bf16,
                bf16,
                fp32,
                bf16,
                bf16,
                fp32,
                16,
                64,
                1,
                1,
                1,
                BLOCK_M=adj_bm,
                APPLY_RELU=apply_relu,
                num_warps=8,
            )
            emit(
                f"moe_relu2_mlp_bwd_ar{int(apply_relu)}",
                mk["relu2_mlp_bwd"],
                bf16,
                bf16,
                bf16,
                bf16,
                16,
                64,
                1,
                BLOCK_M=relu_bm,
                ROWS=relu_rows,
                APPLY_RELU=apply_relu,
                num_warps=8,
            )

        emit(
            f"moe_sparse_router_bwd_dx_k{top_k}",
            mk["sparse_router_bwd_dx"],
            fp32,
            i64,
            bf16,
            bf16,
            16,
            hidden,
            hidden,
            TOP_K=top_k,
            BLOCK_H=int(mk["sparse_bwd_block_h"]),
            num_warps=8,
        )

        if not cfg.fast_path:
            emit(
                "tc_router_fwd",
                mk["tc_router_fwd"],
                bf16,
                bf16,
                fp32,
                16,
                num_experts,
                hidden,
                hidden,
                hidden,
                num_experts,
                BLOCK_M=int(mk["router_block_m"]),
                BLOCK_N=int(mk["router_block_n"]),
                BLOCK_K=int(mk["router_block_k"]),
                num_warps=4,
                num_stages=3,
            )

    # 3. Fused Nemotron router (fast_path).
    if cfg.fast_path:
        e_pad = max(16, triton.next_power_of_2(num_experts))
        bk = min(64, max(16, triton.next_power_of_2(hidden)))
        use_bf16 = cfg.dtype == torch.bfloat16
        w_stub = bf16 if use_bf16 else fp32
        bias_stub = fp32 if cfg.has_router_bias else w_stub
        emit(
            f"fused_router_fwd_e{num_experts}_k{top_k}_bf{int(use_bf16)}",
            rk["router_fwd"],
            w_stub,
            w_stub,
            bias_stub,
            i64,
            fp32,
            fp32,
            fp32,
            32,
            hidden,
            hidden,
            2.5,
            H=hidden,
            E=num_experts,
            E_PAD=e_pad,
            TOP_K=top_k,
            HAS_BIAS=cfg.has_router_bias,
            NORM_TOPK=cfg.norm_topk_prob,
            USE_BF16=use_bf16,
            BM=32,
            BK=bk,
        )
        if not use_bf16:
            emit(
                f"fused_router_bwd_scatter_e{num_experts}_k{top_k}",
                rk["router_bwd_scatter"],
                fp32,
                i64,
                fp32,
                fp32,
                fp32,
                32,
                2.5,
                E=num_experts,
                TOP_K=top_k,
                NORM_TOPK=cfg.norm_topk_prob,
                BLOCK_T=64,
            )
            emit("nonbf16_relu2_fwd", rk["relu2_fwd"], fp32, fp32, 4096, BLOCK=1024)
            emit("nonbf16_relu2_bwd", rk["relu2_bwd_recompute"], fp32, fp32, fp32, fp32, 4096, BLOCK=1024)


def build_nemotron_triton_compile_specs(cfg: NemotronTritonConfig) -> list[TritonCompileSpec]:
    """Build the deduplicated, longest-job-first Triton ``ASTSource`` spec list for a Nemotron-H run."""
    emit, specs = build_spec_emitter(cfg.sm)
    use_pipelined = (
        cfg.has_mamba
        and cfg.fast_path
        and cfg.mamba2_scan_pipelined
        and cfg.dtype == torch.bfloat16
        and supports_pipelined_scan(
            heads=cfg.mamba_heads,
            head_dim=cfg.mamba_head_dim,
            state_size=cfg.ssm_state_size,
            groups=cfg.mamba_groups,
            chunk_size=cfg.chunk_size,
            fast_bf16=True,
            dtype=cfg.dtype,
        )
    )
    if use_pipelined:
        _emit_pipelined_mamba2_specs(emit, cfg)
    if cfg.has_mamba and (not use_pipelined or cfg.include_non_pipelined_fallback):
        _emit_non_pipelined_mamba2_specs(emit, cfg)
    _emit_gated_and_block_norm_specs(emit, cfg)
    _emit_moe_and_router_specs(emit, cfg)
    return specs


def shard_triton_specs(
    specs: list[TritonCompileSpec], *, shard_rank: int = 0, shard_world: int = 1
) -> list[TritonCompileSpec]:
    """Deterministic round-robin shard of ``specs`` across local ranks sharing ``TRITON_CACHE_DIR``."""
    if shard_world <= 1:
        return list(specs)
    return [spec for idx, spec in enumerate(specs) if (idx % shard_world) == shard_rank]


class _BackgroundNemotronPrecompiler:
    """Process-local daemon CPU worker pool that drains Triton ``ASTSource`` specs and exits cleanly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: queue.Queue[TritonCompileSpec] = queue.Queue()
        self._workers: list[threading.Thread] = []
        self._submitted_keys: set[tuple[str, int, str]] = set()
        self._pending = 0
        self._submitted_count = 0
        self._completed_count = 0
        self._failed_count = 0
        self._skipped_cached_count = 0

    def _worker_loop(self) -> None:
        while True:
            try:
                spec = self._queue.get_nowait()
            except queue.Empty:
                return
            failed = False
            try:
                compile_triton_spec_offline(spec)
            except Exception as exc:
                failed = True
                logger.warning("Nemotron Triton precompile failed for %s: %s", spec.label, exc)
            finally:
                with self._lock:
                    if failed:
                        self._failed_count += 1
                    else:
                        self._completed_count += 1
                    self._pending -= 1
                self._queue.task_done()

    def submit(
        self,
        specs: list[TritonCompileSpec],
        *,
        shard_rank: int = 0,
        shard_world: int = 1,
        max_workers: int | None = None,
    ) -> int:
        if not specs:
            return 0
        selected = shard_triton_specs(specs, shard_rank=shard_rank, shard_world=shard_world)
        if not selected:
            return 0
        cache_dir = _current_triton_cache_dir()
        to_enqueue: list[TritonCompileSpec] = []
        skipped_cached = 0
        with self._lock:
            for spec in selected:
                dedup_key = (cache_dir, spec.sm, spec.cache_key)
                if dedup_key not in self._submitted_keys:
                    self._submitted_keys.add(dedup_key)
                    if is_triton_spec_disk_cached(spec):
                        skipped_cached += 1
                    else:
                        to_enqueue.append(spec)
            self._skipped_cached_count += skipped_cached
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
                else _resolve_worker_count(self._pending, shard_world=shard_world)
            )
            spawn_n = max(0, target_workers - len(alive))
            for i in range(spawn_n):
                worker = threading.Thread(
                    target=self._worker_loop,
                    name=f"halo-nemotron-triton-{len(alive) + i}",
                    daemon=True,
                )
                worker.start()
                alive.append(worker)
            self._workers = alive
        return len(to_enqueue)

    def wait(self) -> NemotronTritonStats:
        with self._lock:
            if self._pending == 0 and not self._workers:
                return NemotronTritonStats(
                    submitted=self._submitted_count,
                    completed=self._completed_count,
                    failed=self._failed_count,
                    skipped_cached=self._skipped_cached_count,
                    wall_wait_s=0.0,
                )
        t0 = time.perf_counter()
        self._queue.join()
        with self._lock:
            workers = list(self._workers)
        for worker in workers:
            worker.join()
        wall_wait = time.perf_counter() - t0
        with self._lock:
            self._workers = [t for t in self._workers if t.is_alive()]
            return NemotronTritonStats(
                submitted=self._submitted_count,
                completed=self._completed_count,
                failed=self._failed_count,
                skipped_cached=self._skipped_cached_count,
                wall_wait_s=wall_wait,
            )

    def reset(self) -> None:
        self.wait()
        with self._lock:
            self._submitted_keys.clear()
            self._submitted_count = 0
            self._completed_count = 0
            self._failed_count = 0
            self._skipped_cached_count = 0


_precompiler = _BackgroundNemotronPrecompiler()
_warmed_expert_geoms: set[tuple[int, torch.dtype, int, int, int, bool, bool]] = set()
_early_precompile_active = False
_post_wait_hooks: list[Callable[[], None]] = []


def set_early_precompile_active(active: bool) -> None:
    """Mark whether an entrypoint started background precompile ahead of model load and will join before Step 1."""
    global _early_precompile_active
    _early_precompile_active = bool(active)


def is_early_precompile_active() -> bool:
    """Whether an entrypoint owns the final precompile join ahead of training."""
    return _early_precompile_active


def register_post_wait_hook(hook: Callable[[], None]) -> None:
    """Register a lightweight callback (e.g. warmed-set marker or expert warmup) to run once background builds join."""
    _post_wait_hooks.append(hook)


def run_post_wait_hooks() -> None:
    """Drain and execute every registered post-wait hook."""
    hooks = list(_post_wait_hooks)
    _post_wait_hooks.clear()
    for hook in hooks:
        hook()


def start_nemotron_triton_precompile(
    cfg: NemotronTritonConfig,
    *,
    shard_rank: int = 0,
    shard_world: int = 1,
    max_workers: int | None = None,
) -> int:
    """Queue live Nemotron-H Triton specs onto daemon CPU workers and return newly queued count."""
    specs = build_nemotron_triton_compile_specs(cfg)
    return _precompiler.submit(specs, shard_rank=shard_rank, shard_world=shard_world, max_workers=max_workers)


def submit_nemotron_triton_specs(
    specs: list[TritonCompileSpec],
    *,
    shard_rank: int = 0,
    shard_world: int = 1,
    max_workers: int | None = None,
) -> int:
    """Queue additional Triton ``ASTSource`` specs (e.g. ``AdamWBF16`` or Liger FLCE) onto the same worker pool."""
    return _precompiler.submit(specs, shard_rank=shard_rank, shard_world=shard_world, max_workers=max_workers)


def wait_nemotron_triton_precompile(*, run_hooks: bool = True) -> NemotronTritonStats:
    """Block until active background Nemotron-H Triton compiles finish and all worker threads exit."""
    stats = _precompiler.wait()
    if run_hooks:
        run_post_wait_hooks()
    return stats


def warm_nemotron_expert_kernels_once(
    mixer: Any,
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    top_k: int,
) -> bool:
    """Run ``mixer._warm_expert_kernels`` once per unique MoE geometry per process instead of once per layer.
    Returns ``True`` when this call executed the warmup, ``False`` when deduplicated."""
    if getattr(mixer, "_expert_kernels_warmed", False):
        return False
    dev_idx = device.index if device.type == "cuda" and device.index is not None else -1
    grouped = bool(getattr(mixer, "_use_grouped_mm", False))
    dispatched = int(getattr(mixer, "ep_size", 1)) > 1
    experts_per_rank = int(getattr(mixer, "experts_per_rank", 0))
    geom_key = (dev_idx, dtype, int(hidden), int(top_k), experts_per_rank, grouped, dispatched)
    if geom_key in _warmed_expert_geoms:
        mixer._expert_kernels_warmed = True
        return False
    mixer._warm_expert_kernels(device, dtype, hidden, top_k)
    _warmed_expert_geoms.add(geom_key)
    return True


def reset_nemotron_triton_precompile_state() -> None:
    """Join active background compiles and clear process-local deduplication and expert-warmup sets."""
    global _early_precompile_active
    _precompiler.reset()
    _warmed_expert_geoms.clear()
    _post_wait_hooks.clear()
    _early_precompile_active = False


__all__ = [
    "AlignedPointerStub",
    "NemotronTritonConfig",
    "NemotronTritonStats",
    "TritonCompileSpec",
    "build_nemotron_triton_compile_specs",
    "build_spec_emitter",
    "compile_triton_spec_offline",
    "is_early_precompile_active",
    "is_triton_spec_disk_cached",
    "register_post_wait_hook",
    "reset_nemotron_triton_precompile_state",
    "run_post_wait_hooks",
    "set_early_precompile_active",
    "shard_triton_specs",
    "start_nemotron_triton_precompile",
    "submit_nemotron_triton_specs",
    "wait_nemotron_triton_precompile",
    "warm_nemotron_expert_kernels_once",
]
