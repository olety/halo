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
from halo.kernels import moe_route_sort as _moe_route_sort
from halo.kernels.exact_chunked_ce import get_exact_chunked_ce_triton_kernels
from halo.kernels.gated_rms_norm import get_gated_rms_norm_triton_kernels
from halo.kernels.mamba2_scan.backward import BACKWARD_KERNEL_CONFIGS, get_mamba2_backward_triton_kernels
from halo.kernels.mamba2_scan.forward import (
    FORWARD_KERNEL_CONFIGS,
    get_mamba2_forward_triton_kernels,
    quantize_dt_bound,
)
from halo.kernels.mamba2_scan.pipelined import get_pipelined_mamba2_triton_kernels, supports_pipelined_scan
from halo.kernels.nemotron_ep_wire import get_nemotron_ep_wire_triton_kernels
from halo.kernels.nemotron_h_moe import get_nemotron_moe_triton_kernels
from halo.kernels.nemotron_mamba_scan import get_nemotron_router_triton_kernels

logger = logging.getLogger(__name__)

_MAX_PRECOMPILE_WORKERS = 8


class AlignedPointerStub:
    """Zero-allocation tensor stub matching Triton's 16-byte-aligned CUDA pointer specialization."""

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
    compact_single_pass: bool = True
    mamba2_scan_pipelined: bool = True
    ep_overlap: bool = True
    tunable_gemm: bool = True
    fp8_saved_moe: bool = False
    fp8_gemm_mode: str = "off"
    sync_graph_opt: bool = True
    use_liger_kernel: bool = True
    ep_size: int = 1
    gpu_key: str = "default"
    param_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32)
    max_length: int | None = None
    has_seq_idx: bool | None = None
    has_shared_expert: bool | None = None
    cold_step1_opt: bool = False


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
    return metadata_group.get(metadata_filename) is not None and any(k.endswith(".cubin") for k in metadata_group)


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

    if cfg.has_seq_idx is False:
        seq_modes: tuple[bool, ...] = (False,)
    elif cfg.has_seq_idx is True:
        seq_modes = (True,)
    else:
        seq_modes = (False, True)

    if cfg.max_length is not None and cfg.max_length <= 2048:
        conv_block_ls: tuple[int, ...] = (64,)
        nchunks_max = math.ceil(cfg.max_length / chunk_size)
        scan_hpcs: tuple[int, ...] = (int(pk["choose_scan_fwd_hpc"](hpg, nchunks_max)),)
        sp_bwd_bcs: tuple[int, ...] = (
            (int(pk["sp_bwd_short_block_c"]),)
            if nchunks_max <= 8
            else (int(pk["sp_bwd_long_block_c"]), int(pk["sp_bwd_short_block_c"]))
        )
    elif cfg.cold_step1_opt and cfg.max_length is not None and cfg.max_length > 2048:
        nchunks_max = math.ceil(cfg.max_length / chunk_size)
        conv_block_ls = (int(pk["conv_block_l"]), 64)
        scan_hpcs = (int(pk["choose_scan_fwd_hpc"](hpg, nchunks_max)),)
        sp_bwd_bcs = (int(pk["sp_bwd_long_block_c"]), int(pk["sp_bwd_short_block_c"]))
    else:
        # Longest-job-first: active long bucket first, plus short bucket for any shorter batch.
        conv_block_ls = (int(pk["conv_block_l"]), 64)
        scan_hpcs = tuple(
            dict.fromkeys([int(pk["choose_scan_fwd_hpc"](hpg, 17)), int(pk["choose_scan_fwd_hpc"](hpg, 2))])
        )
        sp_bwd_bcs = (int(pk["sp_bwd_long_block_c"]), int(pk["sp_bwd_short_block_c"]))

    length = max(2 * chunk_size, 256)
    nchunks = math.ceil(length / chunk_size)
    has_bias = cfg.conv_bias
    conv_slots = 5 if has_bias else 4

    bm_st = max(16, triton.next_power_of_2(head_dim))
    bn_st = min(128, max(16, triton.next_power_of_2(dstate)))
    bk_st = min(64, max(16, triton.next_power_of_2(chunk_size)))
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

    # Representative strides matching exact runtime tensors (proj.split -> xbc/dt, xbc_conv.split -> x4/b4/c4).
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

    # 1. Heavy backward & forward scan kernels first (longest-job-first scheduling across worker threads).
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
            BLOCK_SIZE_K=bn_scan,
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

            emit(
                f"mamba_pipe_bwd_dx_{p_tag}_seq{int(has_seq)}",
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
                fp32,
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
                *dD_ws_strides,
                HAS_D=True,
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

        for sp_bc in sp_bwd_bcs:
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
            emit(
                f"mamba_conv_bwd_bl{block_l}_seq{int(has_seq)}",
                pk["conv_bwd"],
                bf16,
                bf16,
                bf16,
                bf16 if has_bias else None,
                seq_ptr,
                bf16,
                fp32,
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
                conv_slots * conv_dim,
                conv_dim,
                HAS_BIAS=has_bias,
                HAS_SEQ_IDX=has_seq,
                WRITE_DX=True,
                WRITE_DW=True,
                BLOCK_C=int(pk["conv_block_c"]),
                BLOCK_L=block_l,
                num_warps=4,
                num_stages=2,
            )

    # 2. Sequence-independent reductions & chunk_cumsum_bwd.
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


def _emit_gated_and_block_norm_specs(emit, cfg: NemotronTritonConfig) -> None:
    """Emit live gated Mamba RMSNorm and block RMSNorm Triton specs (pruning unused dtype/emit_y combos)."""
    nk = get_gated_rms_norm_triton_kernels()
    resolve_cfgs = nk["resolve_configs"]
    dt = AlignedPointerStub(cfg.dtype)
    fp32 = AlignedPointerStub(torch.float32)
    p_dtypes = tuple(dict.fromkeys(cfg.param_dtypes))
    emit_y_modes: tuple[bool, ...] = (True, False) if (cfg.fast_path and cfg.compact_single_pass) else (False,)

    # 1. Block RMSNorm (ungated, group_size == hidden_size, weight_in_fp32=True).
    block_gs = cfg.hidden_size
    block_s = max(16, triton.next_power_of_2(block_gs))
    b_cfgs = resolve_cfgs(block_gs)
    store_rstd_modes: tuple[bool, ...] = (True,) if cfg.cold_step1_opt else (True, False)
    for w_dt in p_dtypes:
        w_stub = AlignedPointerStub(w_dt)
        w_tag = "bf16" if w_dt == torch.bfloat16 else "fp32"
        for store_rstd in store_rstd_modes:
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
        for emit_y in emit_y_modes:
            emit(
                f"block_rmsnorm_bwd_{w_tag}_ey{int(emit_y)}",
                nk["bwd"],
                dt,
                dt,
                None,
                w_stub,
                fp32,
                dt,
                None,
                fp32,
                dt,
                block_gs,
                block_gs,
                0,
                block_gs,
                0,
                block_gs,
                block_gs if emit_y else 0,
                16,
                4,
                block_gs,
                HAS_GATE=False,
                COMPUTE_DW=True,
                CAST_BEFORE_WEIGHT=False,
                CAST_M_TO_INPUT=False,
                CAST_DW_PROD=False,
                CAST_DY_TO_MUL=False,
                BLOCK_S=block_s,
                EMIT_Y=emit_y,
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

        for store_rstd in store_rstd_modes:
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
        for emit_y in emit_y_modes:
            emit(
                f"gated_rmsnorm_bwd_{w_tag}_ey{int(emit_y)}",
                nk["bwd"],
                dt,
                x_stub,
                dt,
                w_stub,
                fp32,
                x_stub,
                dt,
                fp32,
                dt if emit_y else x_stub,
                d_inner,
                d_inner,
                in_dim,
                d_inner,
                in_dim,
                d_inner,
                d_inner if emit_y else 0,
                16,
                4,
                m_gs,
                HAS_GATE=True,
                COMPUTE_DW=True,
                CAST_BEFORE_WEIGHT=cast_before_w,
                CAST_M_TO_INPUT=cast_before_w,
                CAST_DW_PROD=cast_dw_prod,
                CAST_DY_TO_MUL=cast_dy_to_mul,
                BLOCK_S=m_block_s,
                EMIT_Y=emit_y,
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


def _emit_moe_router_and_wire_specs(emit, cfg: NemotronTritonConfig) -> None:
    """Emit live Nemotron MoE router, ReLU^2, FP8-saved-MoE, and EP wire Triton specs."""
    if cfg.num_experts is None or cfg.top_k is None or cfg.num_experts <= 0:
        return
    num_experts = int(cfg.num_experts)
    top_k = int(cfg.top_k)
    hidden = int(cfg.hidden_size)
    bf16 = AlignedPointerStub(torch.bfloat16)
    fp32 = AlignedPointerStub(torch.float32)
    fp8 = AlignedPointerStub(torch.float8_e4m3fn)
    i64 = AlignedPointerStub(torch.int64)

    mk = get_nemotron_moe_triton_kernels()
    rk = get_nemotron_router_triton_kernels()

    # 1. Fused fast BF16 router forward + sparse top-k backward.
    if cfg.fast_path and num_experts <= 256 and top_k <= num_experts:
        e_pad = max(16, triton.next_power_of_2(num_experts))
        bk = min(64, max(16, triton.next_power_of_2(hidden)))
        use_bf16 = cfg.dtype == torch.bfloat16
        dt_stub = AlignedPointerStub(cfg.dtype)
        bias_stub = fp32 if cfg.has_router_bias else dt_stub
        emit(
            f"router_fwd_h{hidden}_e{num_experts}_k{top_k}",
            rk["router_fwd"],
            dt_stub,
            dt_stub,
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
                f"router_bwd_scatter_e{num_experts}_k{top_k}",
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

    if cfg.dtype == torch.bfloat16:
        emit(
            f"sparse_router_bwd_dx_k{top_k}",
            mk["sparse_router_bwd_dx"],
            fp32,
            i64,
            bf16,
            bf16,
            32,
            hidden,
            hidden,
            TOP_K=top_k,
            BLOCK_H=int(mk["sparse_bwd_block_h"]),
            num_warps=8,
        )

        # 2. Compact ReLU^2 kernels: readonly (WRITE_R=False / APPLY_RELU=True) is live on fast_path & ep_overlap;
        # inplace (WRITE_R=True / APPLY_RELU=False) is only needed when fast_path is off. Under tunable_gemm on BF16
        # EP1, nemotron_tg executes all three ReLU^2 kernels in pure CUDA, so the Triton fallbacks are dead.
        skip_triton_relu2 = (
            cfg.cold_step1_opt and cfg.tunable_gemm and cfg.ep_size <= 1 and cfg.dtype == torch.bfloat16
        )
        write_r_modes: tuple[bool, ...] = () if skip_triton_relu2 else ((False,) if cfg.fast_path else (True, False))
        apply_relu_modes: tuple[bool, ...] = () if skip_triton_relu2 else ((True,) if cfg.fast_path else (False, True))
        for write_r in write_r_modes:
            emit(
                f"relu2_fwd_wr{int(write_r)}",
                mk["relu2_fwd"],
                bf16,
                bf16,
                16,
                64,
                BLOCK_M=int(mk["relu2_block_m"]),
                ROWS=int(mk["relu2_rows"]),
                WRITE_R=write_r,
                num_warps=8,
            )
        for apply_relu in apply_relu_modes:
            emit(
                f"relu2_adjoint_bwd_ar{int(apply_relu)}",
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
                BLOCK_M=int(mk["adjoint_block_m"]),
                APPLY_RELU=apply_relu,
                num_warps=8,
            )
            emit(
                f"relu2_mlp_bwd_ar{int(apply_relu)}",
                mk["relu2_mlp_bwd"],
                bf16,
                bf16,
                bf16,
                bf16,
                16,
                64,
                1,
                BLOCK_M=int(mk["relu2_block_m"]),
                ROWS=int(mk["relu2_rows"]),
                APPLY_RELU=apply_relu,
                num_warps=8,
            )

        if not cfg.fast_path and cfg.compact_moe:
            emit(
                "tc_router_fwd",
                mk["tc_router_fwd"],
                bf16,
                bf16,
                fp32,
                32,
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

        if cfg.fp8_saved_moe:
            gs = int(mk["fp8_group_size"])
            rows = int(mk["relu2_rows"])
            emit(
                "relu2_fwd_fp8_r",
                mk["relu2_fwd_fp8_r"],
                bf16,
                bf16,
                fp8,
                fp32,
                16,
                gs,
                1,
                GROUP_SIZE=gs,
                ROWS=rows,
                num_warps=4,
            )
            emit(
                "relu2_adjoint_bwd_fp8_r",
                mk["relu2_adjoint_bwd_fp8_r"],
                fp8,
                fp32,
                bf16,
                fp32,
                bf16,
                bf16,
                fp32,
                16,
                gs,
                1,
                1,
                1,
                1,
                BLOCK_M=int(mk["adjoint_block_m"]),
                GROUP_SIZE=gs,
                num_warps=8,
            )
            emit(
                "relu2_mlp_bwd_fp8_r",
                mk["relu2_mlp_bwd_fp8_r"],
                fp8,
                fp32,
                bf16,
                bf16,
                bf16,
                16,
                gs,
                1,
                1,
                BLOCK_M=int(mk["relu2_block_m"]),
                ROWS=rows,
                GROUP_SIZE=gs,
                num_warps=8,
            )
            emit(
                "quantize_1x128_fp8",
                mk["quantize_1x128_fp8"],
                bf16,
                fp8,
                fp32,
                16,
                gs,
                1,
                gs,
                GROUP_SIZE=gs,
                ROWS=rows,
                num_warps=4,
            )
            emit(
                "dequant_gather_1x128_fp8",
                mk["dequant_gather_1x128_fp8"],
                fp8,
                fp32,
                i64,
                bf16,
                16,
                gs,
                1,
                GROUP_SIZE=gs,
                ROWS=rows,
                num_warps=4,
            )

    # 3. EP overlap wire kernels (prune pad_wire and HAS_B=True epilogues when ep_size == 1).
    if cfg.ep_overlap and cfg.dtype == torch.bfloat16:
        wk = get_nemotron_ep_wire_triton_kernels()
        block_h = int(wk["block_h"])
        ep_rows = int(wk["epilogue_rows"])
        if cfg.ep_size > 1:
            emit(
                "ep_wire_pad",
                wk["pad_wire"],
                bf16,
                bf16,
                16,
                hidden,
                hidden + 128,
                hidden,
                BLOCK_H=block_h,
                ROWS=int(wk["pad_rows"]),
                num_warps=8,
            )
            if cfg.cold_step1_opt and cfg.has_shared_expert is True:
                epilogue_combos: tuple[tuple[bool, bool, bool], ...] = (
                    (False, True, False),
                    (True, True, False),
                )
            elif cfg.cold_step1_opt and cfg.has_shared_expert is False:
                epilogue_combos = (
                    (False, False, True),
                    (False, False, False),
                    (True, False, True),
                    (True, False, False),
                )
            else:
                epilogue_combos = (
                    (False, True, False),
                    (False, False, True),
                    (False, False, False),
                    (False, True, True),
                    (True, True, False),
                    (True, False, True),
                    (True, False, False),
                    (True, True, True),
                )
        else:
            # EP1 overlapped path calls chunk_epilogue_add with part_b=None only.
            if cfg.cold_step1_opt and cfg.has_shared_expert is True:
                epilogue_combos = ((False, True, False),)
            elif cfg.cold_step1_opt and cfg.has_shared_expert is False:
                epilogue_combos = ((False, False, True),)
            else:
                epilogue_combos = (
                    (False, True, False),
                    (False, False, True),
                )
        if cfg.ep_size > 1 or not cfg.cold_step1_opt:
            padded_h_hint = hidden + 128 if cfg.ep_size > 1 else hidden
            for has_w in (True, False):
                emit(
                    f"ep_wire_gather_reduce_k{top_k}_w{int(has_w)}",
                    wk["gather_reduce_padded"],
                    bf16,
                    bf16,
                    i64,
                    bf16,
                    16 * top_k,
                    hidden,
                    padded_h_hint,
                    TOP_K=top_k,
                    HAS_WEIGHT=has_w,
                    BLOCK_H=block_h,
                )
            emit(
                f"ep_wire_unsort_dw_k{top_k}",
                wk["unsort_weight_grad"],
                fp32,
                i64,
                i64,
                i64,
                fp32,
                16,
                16 * top_k,
                max(1, num_experts // max(1, cfg.ep_size)),
                TOP_K=top_k,
                ROWS=int(wk["unsort_rows"]),
                num_warps=4,
            )
        for has_b, has_sh, has_res in epilogue_combos:
            emit(
                f"ep_wire_epilogue_b{int(has_b)}_s{int(has_sh)}_r{int(has_res)}",
                wk["chunk_epilogue_add"],
                bf16,
                bf16,
                bf16,
                bf16,
                bf16,
                8,
                16,
                hidden,
                hidden,
                hidden,
                hidden,
                hidden,
                HAS_B=has_b,
                HAS_SHARED=has_sh,
                HAS_RES=has_res,
                BLOCK_H=block_h,
                ROWS=ep_rows,
                num_warps=8,
            )

        if cfg.cold_step1_opt and (cfg.ep_size > 1 or not cfg.tunable_gemm):
            # Precompile moe_route_sort in the parallel Triton pool when the Triton sorter is live (EP>1 overlapped
            # path or TG=0); on EP1 with tunable_gemm=True, nemotron_tg runs route_hist_scan/route_place_i32 in CUDA.
            i32 = AlignedPointerStub(torch.int32)
            n_local = max(1, num_experts // max(1, cfg.ep_size))
            k_pad = triton.next_power_of_2(top_k)
            rows_rs = _moe_route_sort._BLOCK_SLOTS // k_pad
            e_pad_rs = triton.next_power_of_2(n_local)
            scan_chunk = max(1, _moe_route_sort._SCAN_TILE // e_pad_rs)
            emit(
                f"moe_route_sort_hist_e{n_local}_k{top_k}",
                _moe_route_sort._histogram_kernel,
                i64,
                i32,
                16,
                n_local,
                TOP_K=top_k,
                K_PAD=k_pad,
                ROWS=rows_rs,
                E_PAD=e_pad_rs,
            )
            emit(
                f"moe_route_sort_scan_e{n_local}",
                _moe_route_sort._scan_kernel,
                i32,
                i32,
                i32,
                i32,
                2,
                n_local,
                16 * top_k,
                E_PAD=e_pad_rs,
                CHUNK=scan_chunk,
            )
            emit(
                f"moe_route_sort_place_e{n_local}_k{top_k}",
                _moe_route_sort._place_kernel,
                i64,
                fp32,
                i32,
                i32,
                i64,
                fp32,
                i64,
                i64,
                16,
                n_local,
                16 * top_k,
                TOP_K=top_k,
                K_PAD=k_pad,
                ROWS=rows_rs,
                E_PAD=e_pad_rs,
                LANE_BITS=_moe_route_sort._LANE_BITS,
            )


def _emit_ce_head_specs(emit, cfg: NemotronTritonConfig) -> None:
    """Emit exact chunked CE Triton specs when sync_graph_opt owns the LM head."""
    if not (cfg.fast_path and cfg.sync_graph_opt and cfg.fp8_gemm_mode == "off"):
        return
    ck = get_exact_chunked_ce_triton_kernels()
    dt = AlignedPointerStub(cfg.dtype)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)
    i32 = AlignedPointerStub(torch.int32)

    vocab = int(cfg.vocab_size)
    hidden = int(cfg.hidden_size)
    elem_size = cfg.dtype.itemsize
    if cfg.sm >= 100 and elem_size == 2:
        target_block, ce_warps = 16384, 16
    else:
        target_block, ce_warps = 4096, 32
    ce_block = min(target_block, triton.next_power_of_2(max(vocab, 1)))

    for ret_acc in (True, False):
        emit(
            f"exact_ce_v{vocab}_acc{int(ret_acc)}",
            ck["ce_inplace"],
            dt,
            vocab,
            i64,
            1,
            fp32,
            fp32,
            i32 if ret_acc else fp32,
            vocab,
            -100,
            1.0,
            1.0,
            1.0,
            BLOCK_SIZE=ce_block,
            HAS_LOGIT_SCALE=False,
            HAS_SOFTCAP=False,
            COMPUTE_GRAD=True,
            RETURN_TOKEN_ACCURACY=ret_acc,
            num_warps=ce_warps,
        )

    scatter_block = min(int(ck["scatter_max_block"]), triton.next_power_of_2(max(hidden, 1)))
    emit(
        f"exact_ce_scatter_h{hidden}",
        ck["scatter_scale_rows"],
        dt,
        i64,
        dt,
        fp32,
        hidden,
        hidden,
        hidden,
        BLOCK_SIZE=scatter_block,
    )

    scale_n = 16 * max(hidden, 1)
    emit(
        f"exact_ce_scale_dt_n{scale_n % 16}",
        ck["scale_inplace"],
        dt,
        fp32,
        scale_n,
        BLOCK_SIZE=int(ck["scale_block_size"]),
    )


def build_nemotron_triton_compile_specs(cfg: NemotronTritonConfig) -> list[TritonCompileSpec]:
    """Build the deduplicated, longest-job-first Triton ``ASTSource`` spec list for a Nemotron-H run."""
    emit, specs = build_spec_emitter(cfg.sm)
    if (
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
    ):
        _emit_pipelined_mamba2_specs(emit, cfg)
    _emit_gated_and_block_norm_specs(emit, cfg)
    _emit_moe_router_and_wire_specs(emit, cfg)
    _emit_ce_head_specs(emit, cfg)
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
    """Whether an entrypoint owns the final precompile join ahead of ``DistributedSFTTrainer``."""
    return _early_precompile_active


def register_post_wait_hook(hook: Callable[[], None]) -> None:
    """Register a lightweight callback (e.g. warmed-set marker or SM90 probe) to run once background builds join."""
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


def warm_nemotron_ep_overlap_grouped_mm_only(
    mixer: Any,
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    top_k: int,
) -> bool:
    """Warm only ``F.grouped_mm`` once per unique MoE geometry when ``HALO_NEMOTRON_EP_OVERLAP`` +
    ``HALO_NEMOTRON_COLD_STEP1_OPT`` already precompiled ``moe_route_sort`` in the background pool and never call
    ``moe_permute`` or ``_warm_expert_activation``. Returns ``True`` when this call ran the warmup."""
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
    mixer._expert_kernels_warmed = True
    if grouped and device.type == "cuda" and experts_per_rank > 0 and hasattr(mixer, "up_proj"):
        up_w = mixer.up_proj
        if hasattr(up_w, "to_local"):
            up_w = up_w.to_local()
        if up_w.device.type == "cuda" and up_w.ndim == 3:
            w_tmp = (
                (up_w.detach() if up_w.dtype == dtype else up_w.detach().to(dtype))
                .new_zeros((experts_per_rank, hidden, 16))
                .requires_grad_(True)
            )
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
            ):
                for rows_per_expert in (1, 17):
                    rows = experts_per_rank * rows_per_expert
                    toks = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
                    offs = torch.arange(1, experts_per_rank + 1, device=device, dtype=torch.int32) * rows_per_expert
                    out = torch.nn.functional.grouped_mm(toks, w_tmp, offs=offs)
                    torch.autograd.grad(out.sum(), (toks, w_tmp))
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
    "warm_nemotron_ep_overlap_grouped_mm_only",
    "warm_nemotron_expert_kernels_once",
]
