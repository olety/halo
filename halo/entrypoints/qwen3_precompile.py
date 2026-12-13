"""Entrypoint orchestrator for parallel background Qwen3 CUDA/Triton precompilation behind
``HALO_QWEN3_ASYNC_PRECOMPILE`` (default off). Starts both the lean 4-TU ``tunable_gemm`` build
and CPU-only Triton ``ASTSource`` builds beside dataset and model loading."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
import triton
from liger_kernel.ops.cross_entropy import element_mul_kernel, liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE

from halo.env import (
    adamw_bf16_multi_tensor_enabled,
    qwen3_async_precompile_enabled,
    trainer_host_fast_enabled,
    tunable_gemm_cache_enabled,
)
from halo.hardware import available_cpu_count
from halo.kernels.qwen3_precompile import (
    AlignedPointerStub,
    Qwen3TritonConfig,
    TritonCompileSpec,
    build_qwen3_triton_compile_specs,
    build_spec_emitter,
    reset_qwen3_triton_precompile_state,
    start_qwen3_triton_precompile_async,
    wait_qwen3_triton_precompile,
)
from halo.kernels.tunable_gemm import (
    get_tunable_gemm_sources,
    start_tunable_gemm_prebuild_async,
    tunable_gemm_enabled,
    wait_tunable_gemm_prebuild,
)
from halo.kernels.tunable_gemm_build import (
    has_warm_tunable_gemm_so,
    reset_tunable_gemm_build_state,
    start_tunable_gemm_build_async,
    wait_tunable_gemm_build,
)
from halo.models.attention.adaptive_causal import adaptive_causal_attention_enabled
from halo.models.exact_chunked_head_loss import is_exact_chunked_head_loss_enabled
from halo.models.families.qwen3 import qwen3_fast_path_enabled
from halo.models.introspection.config_access import get_config_field, model_type_matches
from halo.optimizers.adamw_bf16 import get_adamw_bf16_triton_kernels
from halo.optimizers.adamw_bf16_multi_tensor import get_adamw_bf16_multi_tensor_triton_kernels
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Qwen3PrecompileSummary:
    """Combined CUDA extension and Triton precompilation completion stats."""

    cuda_wait_s: float
    cuda_build_s: float
    cuda_warm_hit: bool
    triton_submitted: int
    triton_completed: int
    triton_skipped_cached: int
    triton_failed: int
    triton_wait_s: float


def _emit_adamw_bf16_specs(
    emit,
    *,
    sm: int,
    use_multi_tensor: bool,
) -> None:
    bf16 = AlignedPointerStub(torch.bfloat16)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)
    b_ptr = AlignedPointerStub(torch.bool)

    k_base = get_adamw_bf16_triton_kernels()
    if use_multi_tensor:
        k_mt = get_adamw_bf16_multi_tensor_triton_kernels()
        emit(
            "adamw_mt_norm_sq",
            k_mt["norm_sq"],
            bf16,
            i64,
            i64,
            7,
            fp32,
            NUMEL_DIVISIBLE=True,
            GRAD_ALIGNED=True,
            TABLE_SIZE=k_mt["table_size"],
            BLOCKS_PER_PROGRAM=k_mt["norm_blocks_per_program"],
            BLOCK_SIZE=k_mt["block_size"],
            num_warps=k_mt["norm_num_warps"],
        )
        for has_grad_scale in (False, True):
            gs_ptr = fp32 if has_grad_scale else bf16
            for has_skip in (False, True):
                sk_ptr = b_ptr if has_skip else bf16
                emit(
                    f"adamw_mt_sr:gs={int(has_grad_scale)}_sk={int(has_skip)}",
                    k_base["adam_bf16_sr"],
                    bf16,
                    bf16,
                    bf16,
                    bf16,
                    i64,
                    fp32,
                    7,
                    gs_ptr,
                    sk_ptr,
                    HAS_GRAD_SCALE=has_grad_scale,
                    HAS_SKIP=has_skip,
                    NUMEL_DIVISIBLE=True,
                    P_ALIGNED=True,
                    GRAD_ALIGNED=True,
                    EA_ALIGNED=True,
                    EASQ_ALIGNED=True,
                    TABLE_SIZE=k_mt["table_size"],
                    BLOCKS_PER_PROGRAM=k_base["blocks_per_program"],
                    BLOCK_SIZE=k_mt["block_size"],
                    num_warps=k_base["adam_num_warps"],
                    maxnreg=k_mt["max_registers"],
                )
        return

    cap = (sm // 10, sm % 10)
    table_size = k_base["max_tensors_per_launch"] if cap in k_base["multi_tensor_capabilities"] else 1
    for has_grad_scale in (False, True):
        gs_ptr = fp32 if has_grad_scale else bf16
        for has_skip in (False, True):
            sk_ptr = b_ptr if has_skip else bf16
            emit(
                f"adamw_sr:gs={int(has_grad_scale)}_sk={int(has_skip)}",
                k_base["adam_bf16_sr"],
                bf16,
                bf16,
                bf16,
                bf16,
                i64,
                fp32,
                7 if table_size > 1 else 1,
                gs_ptr,
                sk_ptr,
                HAS_GRAD_SCALE=has_grad_scale,
                HAS_SKIP=has_skip,
                NUMEL_DIVISIBLE=True,
                P_ALIGNED=True,
                GRAD_ALIGNED=True,
                EA_ALIGNED=True,
                EASQ_ALIGNED=True,
                TABLE_SIZE=table_size,
                BLOCKS_PER_PROGRAM=k_base["blocks_per_program"],
                BLOCK_SIZE=k_base["block_size"],
                num_warps=k_base["adam_num_warps"],
                maxnreg=k_base["adam_max_registers"],
            )


def _emit_liger_flce_specs(emit, *, dtype: torch.dtype, vocab_size: int, hidden_size: int) -> None:
    dt = AlignedPointerStub(dtype)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)
    vocab = int(vocab_size)
    hidden = int(hidden_size)
    block_v = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(1, vocab)))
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


def build_qwen3_triton_config_from_checkpoint(
    checkpoint_config: Any,
    *,
    sm: int,
    sm_count: int,
    dtype: torch.dtype,
) -> Qwen3TritonConfig | None:
    """Derive a ``Qwen3TritonConfig`` from a probed checkpoint config and active environment switches."""
    hidden = get_config_field(checkpoint_config, "hidden_size", None)
    inter = get_config_field(checkpoint_config, "intermediate_size", None)
    hq = get_config_field(checkpoint_config, "num_attention_heads", None)
    hkv = get_config_field(checkpoint_config, "num_key_value_heads", hq)
    vocab = get_config_field(checkpoint_config, "vocab_size", None)
    if not all(isinstance(v, int) and v > 0 for v in (hidden, inter, hq, hkv, vocab)):
        return None
    head_dim = get_config_field(checkpoint_config, "head_dim", None)
    if not isinstance(head_dim, int) or head_dim <= 0:
        head_dim = hidden // hq
    tie_emb = bool(get_config_field(checkpoint_config, "tie_word_embeddings", True))
    pad_token_id = get_config_field(checkpoint_config, "pad_token_id", None)
    if not isinstance(pad_token_id, int):
        pad_token_id = None
    softcap = get_config_field(checkpoint_config, "final_logit_softcapping", None)
    has_softcap = isinstance(softcap, (int, float)) and softcap > 0

    return Qwen3TritonConfig(
        sm=sm,
        sm_count=sm_count,
        dtype=dtype,
        hidden_size=hidden,
        intermediate_size=inter,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        vocab_size=vocab,
        tie_word_embeddings=tie_emb,
        pad_token_id=pad_token_id,
        has_logit_scale=False,
        has_softcap=has_softcap,
        fast_path=qwen3_fast_path_enabled(),
        exact_chunked_head_loss=is_exact_chunked_head_loss_enabled(),
        adaptive_causal=adaptive_causal_attention_enabled(),
    )


def start_qwen3_async_precompile_from_config(
    checkpoint_config: Any,
    *,
    dtype: torch.dtype,
    use_liger_kernel: bool = True,
    use_adamw_bf16: bool = False,
) -> bool:
    """Start parallel CUDA extension and Triton background precompilation for Qwen3 beside dataset & model load."""
    if not qwen3_async_precompile_enabled() or not torch.cuda.is_available():
        return False
    if checkpoint_config is None or not model_type_matches(checkpoint_config, "qwen3"):
        return False

    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    sm = props.major * 10 + props.minor
    arch_tag = f"sm{props.major}{props.minor}"
    cpus = max(2, available_cpu_count())

    started_any = False
    cuda_cold = False
    if tunable_gemm_enabled():
        if tunable_gemm_cache_enabled():
            started_any = start_tunable_gemm_prebuild_async() or started_any
        else:
            cpp_src, cuda_src = get_tunable_gemm_sources()
            cuda_cold = not has_warm_tunable_gemm_so(cpp_src, cuda_src, arch_tag=arch_tag)
            cuda_jobs = min(4, cpus)
            started_any = (
                start_tunable_gemm_build_async(cpp_src, cuda_src, arch_tag=arch_tag, max_jobs=cuda_jobs) or started_any
            )

    cfg = build_qwen3_triton_config_from_checkpoint(
        checkpoint_config,
        sm=sm,
        sm_count=props.multi_processor_count,
        dtype=dtype,
    )
    if cfg is not None:
        specs: list[TritonCompileSpec] = build_qwen3_triton_compile_specs(cfg)
        extra_emit, extra_specs = build_spec_emitter(sm)
        if use_adamw_bf16:
            _emit_adamw_bf16_specs(
                extra_emit,
                sm=sm,
                use_multi_tensor=adamw_bf16_multi_tensor_enabled() or trainer_host_fast_enabled("deferred_clip"),
            )
        if use_liger_kernel and not cfg.exact_chunked_head_loss:
            _emit_liger_flce_specs(extra_emit, dtype=dtype, vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size)
        specs.extend(extra_specs)
        triton_workers = max(2, min(6, cpus - 4)) if cuda_cold else min(8, cpus)
        started_any = start_qwen3_triton_precompile_async(specs, max_workers=triton_workers) or started_any

    return started_any


def wait_qwen3_async_precompile() -> Qwen3PrecompileSummary:
    """Join all in-flight Qwen3 CUDA/Triton precompilation threads and log a concise rank-0 summary."""
    cuda_wait_s = 0.0
    cuda_build_s = 0.0
    cuda_warm_hit = False
    if tunable_gemm_enabled():
        if tunable_gemm_cache_enabled():
            wait_tunable_gemm_prebuild()
        else:
            _mod, cuda_wait_s, cuda_build_s, cuda_warm_hit = wait_tunable_gemm_build()
    tstats = wait_qwen3_triton_precompile()
    summary = Qwen3PrecompileSummary(
        cuda_wait_s=cuda_wait_s,
        cuda_build_s=cuda_build_s,
        cuda_warm_hit=cuda_warm_hit,
        triton_submitted=tstats.submitted,
        triton_completed=tstats.completed,
        triton_skipped_cached=tstats.skipped_cached,
        triton_failed=tstats.failed,
        triton_wait_s=tstats.wall_wait_s,
    )
    if is_global_main_process() and (summary.cuda_build_s > 0.0 or summary.triton_submitted > 0):
        logger.info(
            "HALO_QWEN3_ASYNC_PRECOMPILE ready: cuda_build=%.3fs (wait=%.3fs, warm=%s), "
            "triton=%d/%d compiled (%d cached, %d failed, wait=%.3fs).",
            summary.cuda_build_s,
            summary.cuda_wait_s,
            summary.cuda_warm_hit,
            summary.triton_completed,
            summary.triton_submitted,
            summary.triton_skipped_cached,
            summary.triton_failed,
            summary.triton_wait_s,
        )
    return summary


def reset_qwen3_async_precompile_state() -> None:
    """Reset both CUDA and Triton precompile process-local state (for tests)."""
    reset_tunable_gemm_build_state()
    reset_qwen3_triton_precompile_state()
