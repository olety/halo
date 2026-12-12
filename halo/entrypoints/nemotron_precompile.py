"""Parallel background cold-start precompilation coordinator for Nemotron-H behind
``HALO_NEMOTRON_ASYNC_PRECOMPILE`` (default off). Starts multi-TU CUDA builds and CPU-only Triton
``ASTSource`` compilation (Mamba-2, norms, MoE, EP wire, CE head, ``AdamWBF16``) beside dataset and model load."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import triton
from liger_kernel.ops.cross_entropy import element_mul_kernel, liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE

from halo.env import adamw_bf16_multi_tensor_enabled, data_path, nemotron_async_precompile_enabled
from halo.kernels.blockwise_fp8_sm90 import get_blockwise_fp8_cuda_sources
from halo.kernels.mamba2_scan.forward import resolve_kernel_config_gpu
from halo.kernels.mamba2_scan.pipelined import mamba2_scan_pipelined_enabled
from halo.kernels.nemotron_cuda_build import (
    reset_nemotron_cuda_build_state,
    start_blockwise_fp8_cuda_build_async,
    start_nemotron_tg_cuda_build_async,
    wait_blockwise_fp8_cuda_build,
    wait_nemotron_tg_cuda_build,
)
from halo.kernels.nemotron_h_moe import nemotron_fp8_gemm_mode
from halo.kernels.nemotron_precompile import (
    AlignedPointerStub,
    NemotronTritonConfig,
    TritonCompileSpec,
    build_nemotron_triton_compile_specs,
    build_spec_emitter,
    reset_nemotron_triton_precompile_state,
    run_post_wait_hooks,
    set_early_precompile_active,
    submit_nemotron_triton_specs,
    wait_nemotron_triton_precompile,
)
from halo.kernels.nemotron_tunable_gemm import get_nemotron_tg_cuda_source, nemotron_tunable_gemm_enabled
from halo.models.families.nemotron_fast import nemotron_fast_path_enabled, nemotron_sync_graph_opt_enabled
from halo.models.introspection.config_access import get_config_field, model_type_matches, text_config
from halo.models.nemotron_ep_overlap import nemotron_ep_overlap_enabled
from halo.models.nemotron_h_compact_moe import (
    is_nemotron_compact_moe_enabled,
    is_nemotron_compact_single_pass_enabled,
    is_nemotron_fp8_saved_moe_enabled,
)
from halo.optimizers.adamw_bf16 import get_adamw_bf16_triton_kernels
from halo.optimizers.adamw_bf16_multi_tensor import get_adamw_bf16_multi_tensor_triton_kernels
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.ranks import is_global_main_process, is_local_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NemotronPrecompileStats:
    """Summary counters of completed background CUDA and Triton precompilation work."""

    tg_wait_s: float
    tg_build_s: float
    tg_warm_hit: bool
    fp8_wait_s: float
    fp8_build_s: float
    fp8_warm_hit: bool
    triton_submitted: int
    triton_completed: int
    triton_failed: int
    triton_skipped_cached: int
    triton_wait_s: float


def _current_triton_cache_dir() -> str:
    return os.environ.get("TRITON_CACHE_DIR") or str(triton.knobs.cache.dir)


def _is_shared_dir_across_ranks(path: str, local_world_size: int) -> bool:
    """COLLECTIVE when ``world_size == local_world_size > 1``: whether every rank resolves ``path`` to one inode."""
    if local_world_size <= 1 or not is_multi_rank_run():
        return False
    if dist.get_world_size() != local_world_size:
        return False
    try:
        os.makedirs(path, exist_ok=True)
        st = os.stat(path)
        vals = [st.st_dev, st.st_ino, 1]
    except OSError:
        vals = [-1, -1, 0]
    dev = collective_device()
    min_t = torch.tensor(vals, dtype=torch.int64, device=dev)
    max_t = min_t.clone()
    dist.all_reduce(min_t, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_t, op=dist.ReduceOp.MAX)
    return bool(
        int(min_t[2].item()) == 1
        and int(min_t[0].item()) == int(max_t[0].item())
        and int(min_t[1].item()) == int(max_t[1].item())
    )


def _deduplicate_triton_specs(specs: list[TritonCompileSpec]) -> list[TritonCompileSpec]:
    seen: set[str] = set()
    unique: list[TritonCompileSpec] = []
    for spec in specs:
        if spec.cache_key not in seen:
            seen.add(spec.cache_key)
            unique.append(spec)
    return unique


def build_adamw_bf16_compile_specs(
    sm: int,
    *,
    use_multi_tensor: bool = True,
    ep_size: int = 1,
) -> list[TritonCompileSpec]:
    """Build exact ``AdamWBF16`` Triton ``ASTSource`` specs (multi-tensor + EP prescaled or stock) for ``sm``."""
    emit, specs = build_spec_emitter(sm)
    bf16 = AlignedPointerStub(torch.bfloat16)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)
    b1 = AlignedPointerStub(torch.bool)

    base = get_adamw_bf16_triton_kernels()
    mt = get_adamw_bf16_multi_tensor_triton_kernels()
    blocks_per_prog = int(base["blocks_per_program"])
    block_size = int(base["block_size"])
    adam_warps = int(base["num_warps"])

    if use_multi_tensor:
        table_size = int(mt["table_size"])
        maxnreg = int(mt["maxnreg"])
        pre_modes: tuple[bool, ...] = (False, True) if ep_size > 1 else (False,)
        for has_pre in pre_modes:
            for numel_div in (True, False):
                emit(
                    f"adamw_norm_sq_t{table_size}_pre{int(has_pre)}_d{int(numel_div)}",
                    mt["norm_sq"],
                    bf16,
                    i64,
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
        if ep_size > 1:
            for gs_stub, gs_tag in ((fp32, "fp32"), (bf16, "bf16"), (None, "none")):
                has_gs = gs_stub is not None
                for has_skip in (True, False):
                    for numel_div in (True, False):
                        emit(
                            f"adamw_prescaled_t{table_size}_gs{gs_tag}_sk{int(has_skip)}_d{int(numel_div)}",
                            mt["adam_bf16_sr_prescaled"],
                            bf16,
                            bf16,
                            bf16,
                            bf16,
                            i64,
                            fp32,
                            fp32,
                            300,
                            gs_stub if has_gs else bf16,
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
    else:
        cap = (sm // 10, sm % 10)
        table_size = int(base["max_tensors_per_launch"]) if cap in base["multi_tensor_caps"] else 1
        maxnreg = int(base["max_registers"])

    for gs_stub, gs_tag in ((fp32, "fp32"), (bf16, "bf16"), (None, "none")):
        has_gs = gs_stub is not None
        for has_skip in (True, False):
            for numel_div in (True, False):
                emit(
                    f"adamw_sr_t{table_size}_gs{gs_tag}_sk{int(has_skip)}_d{int(numel_div)}",
                    base["adam_bf16_sr"],
                    bf16,
                    bf16,
                    bf16,
                    bf16,
                    i64,
                    fp32,
                    300,
                    gs_stub if has_gs else bf16,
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
    return specs


def build_liger_ce_compile_specs(
    sm: int,
    *,
    dtype: torch.dtype,
    hidden_size: int,
    vocab_size: int,
    include_fp8_predicted_variant: bool = False,
) -> list[TritonCompileSpec]:
    """Build live Liger FLCE (and optional SM90 FP8 CE predicted-tokens) Triton specs for ``sm``."""
    emit, specs = build_spec_emitter(sm)
    dt = AlignedPointerStub(dtype)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)

    vocab = int(vocab_size)
    hidden = int(hidden_size)
    block_v = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(1, vocab)))

    if include_fp8_predicted_variant:
        for reduction in ("sum", "mean"):
            for n_non_ignore in (613, 608):
                emit(
                    f"liger_fp8_ce_{reduction}_n{n_non_ignore % 16}",
                    liger_cross_entropy_kernel,
                    dt,
                    vocab,
                    i64,
                    1,
                    None,
                    fp32,
                    None,
                    1,
                    None,
                    0,
                    i64,
                    1,
                    vocab,
                    n_non_ignore,
                    n_non_ignore,
                    0.0,
                    -100,
                    lse_square_scale=0.0,
                    label_smoothing=0.0,
                    reduction=reduction,
                    softcap=None,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=False,
                    RETURN_PREDICTED_TOKENS=True,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=False,
                    HAS_GRADIENTS=True,
                    BLOCK_SIZE=block_v,
                    num_warps=32,
                )
    else:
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
                        n_non_ignore,
                        0.0,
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
    return specs


def _nemotron_triton_config_from_checkpoint(
    checkpoint_config: Any,
    *,
    sm: int,
    dtype: torch.dtype,
    gpu_key: str,
    use_liger_kernel: bool,
    ep_size: int,
    max_length: int | None,
    has_seq_idx: bool | None,
) -> NemotronTritonConfig:
    tcfg = text_config(checkpoint_config)
    pattern = str(get_config_field(tcfg, "hybrid_override_pattern", "M") or "")
    has_mamba = "M" in pattern if pattern else True
    return NemotronTritonConfig(
        sm=sm,
        dtype=dtype,
        hidden_size=int(get_config_field(tcfg, "hidden_size", 2688)),
        vocab_size=int(get_config_field(tcfg, "vocab_size", 131072)),
        mamba_heads=int(get_config_field(tcfg, "mamba_num_heads", 64)),
        mamba_head_dim=int(get_config_field(tcfg, "mamba_head_dim", 64)),
        ssm_state_size=int(get_config_field(tcfg, "ssm_state_size", 128)),
        mamba_groups=int(get_config_field(tcfg, "n_groups", 8)),
        chunk_size=int(get_config_field(tcfg, "chunk_size", 128)),
        has_mamba=has_mamba,
        conv_bias=bool(get_config_field(tcfg, "use_conv_bias", True)),
        num_experts=get_config_field(tcfg, "n_routed_experts", None),
        top_k=get_config_field(tcfg, "num_experts_per_tok", None),
        norm_topk_prob=bool(get_config_field(tcfg, "norm_topk_prob", True)),
        has_router_bias=True,
        fast_path=nemotron_fast_path_enabled(),
        compact_moe=is_nemotron_compact_moe_enabled(),
        compact_single_pass=is_nemotron_compact_single_pass_enabled(),
        mamba2_scan_pipelined=mamba2_scan_pipelined_enabled(),
        ep_overlap=nemotron_ep_overlap_enabled(),
        tunable_gemm=nemotron_tunable_gemm_enabled(),
        fp8_saved_moe=is_nemotron_fp8_saved_moe_enabled(),
        fp8_gemm_mode=nemotron_fp8_gemm_mode(),
        sync_graph_opt=nemotron_sync_graph_opt_enabled(),
        use_liger_kernel=use_liger_kernel,
        ep_size=ep_size,
        gpu_key=gpu_key,
        max_length=max_length,
        has_seq_idx=has_seq_idx,
    )


def start_nemotron_async_precompile_from_config(
    checkpoint_config: Any,
    *,
    dtype: torch.dtype = torch.bfloat16,
    use_liger_kernel: bool = True,
    use_adamw_bf16: bool = True,
    ep_size: int = 1,
    local_rank: int = 0,
    local_world_size: int = 1,
    max_length: int | None = None,
    has_seq_idx: bool | None = None,
    sm: int | None = None,
    gpu_key: str | None = None,
) -> tuple[bool, bool, int]:
    """Launch Nemotron-H multi-TU CUDA builds (on ``local_rank == 0``) and parallel Triton precompilation beside
    dataset and model loading. Returns ``(tg_cuda_started, fp8_cuda_started, triton_specs_queued)``."""
    if not nemotron_async_precompile_enabled():
        return False, False, 0
    if checkpoint_config is None or not model_type_matches(checkpoint_config, "nemotron_h"):
        return False, False, 0

    if sm is None:
        if not torch.cuda.is_available():
            return False, False, 0
        major, minor = torch.cuda.get_device_capability()
        sm = major * 10 + minor
    arch_tag = f"sm{sm}"
    if gpu_key is None:
        gpu_key = resolve_kernel_config_gpu(torch.cuda.current_device()) if torch.cuda.is_available() else "default"

    # Launch multi-TU CUDA builds only on local_rank == 0 when peers share cuda_ops; if each rank has its own dir,
    # build locally so every rank overlaps its compile with model load.
    tg_started = False
    fp8_started = False
    fp8_req = nemotron_fp8_gemm_mode()
    need_tg_ext = nemotron_tunable_gemm_enabled()
    # Skip building blockwise_fp8_sm90 on non-SM90 when native mode falls back to exact BF16.
    need_fp8_ext = fp8_req == "emulate" or (fp8_req == "native" and sm == 90)
    cuda_shared = _is_shared_dir_across_ranks(data_path("cuda_ops"), local_world_size)
    should_build_cuda = (
        local_rank == 0
        if (
            local_world_size <= 1
            or cuda_shared
            or not is_multi_rank_run()
            or dist.get_world_size() != local_world_size
        )
        else True
    )
    if should_build_cuda:
        if need_tg_ext:
            tg_started = start_nemotron_tg_cuda_build_async(get_nemotron_tg_cuda_source(), arch_tag=arch_tag)
        if need_fp8_ext:
            fp8_src, fp8_bind = get_blockwise_fp8_cuda_sources()
            fp8_started = start_blockwise_fp8_cuda_build_async(fp8_src, fp8_bind, arch_tag=arch_tag)

    triton_shared = _is_shared_dir_across_ranks(_current_triton_cache_dir(), local_world_size)
    if triton_shared:
        shard_world = int(local_world_size)
        # Rotate local_rank 0 to the tail shard so the rank building CUDA extensions takes the lightest Triton slice.
        if cuda_shared and (need_tg_ext or need_fp8_ext):
            shard_rank = (int(local_rank) - 1) % shard_world
        else:
            shard_rank = int(local_rank)
    else:
        shard_rank, shard_world = 0, 1
    cfg = _nemotron_triton_config_from_checkpoint(
        checkpoint_config,
        sm=sm,
        dtype=dtype,
        gpu_key=gpu_key,
        use_liger_kernel=use_liger_kernel,
        ep_size=ep_size,
        max_length=max_length,
        has_seq_idx=has_seq_idx,
    )
    all_specs = list(build_nemotron_triton_compile_specs(cfg))
    if use_adamw_bf16:
        all_specs.extend(
            build_adamw_bf16_compile_specs(
                sm,
                use_multi_tensor=adamw_bf16_multi_tensor_enabled(),
                ep_size=ep_size,
            )
        )
    uses_exact_ce = cfg.fast_path and cfg.sync_graph_opt and cfg.fp8_gemm_mode == "off"
    if use_liger_kernel and not uses_exact_ce:
        fp8_active_on_sm = cfg.fp8_gemm_mode == "emulate" or (cfg.fp8_gemm_mode == "native" and sm == 90)
        all_specs.extend(
            build_liger_ce_compile_specs(
                sm,
                dtype=dtype,
                hidden_size=cfg.hidden_size,
                vocab_size=cfg.vocab_size,
                include_fp8_predicted_variant=fp8_active_on_sm,
            )
        )
    all_specs = _deduplicate_triton_specs(all_specs)
    triton_queued = submit_nemotron_triton_specs(all_specs, shard_rank=shard_rank, shard_world=shard_world)

    set_early_precompile_active(True)
    if is_global_main_process() and (tg_started or fp8_started or triton_queued):
        logger.info(
            "Nemotron async precompile started (arch=%s, gpu=%s, tg_mtu=%s, fp8_mtu=%s, triton_specs=%d, shard=%d/%d).",
            arch_tag,
            gpu_key,
            tg_started,
            fp8_started,
            triton_queued,
            shard_rank,
            shard_world,
        )
    return tg_started, fp8_started, triton_queued


def wait_nemotron_async_precompile(arch_tag: str | None = None) -> NemotronPrecompileStats:
    """COLLECTIVE when distributed is initialized: join active background CUDA and Triton precompile threads across
    ranks before any post-wait hook loads shared artifacts, then run post-wait hooks local-rank-0-first so load-time
    expert Triton warmups compile once per shared cache."""
    try:
        with barrier_on_exit("Nemotron async precompile"):
            _, tg_wait_s, tg_build_s, tg_warm = wait_nemotron_tg_cuda_build(arch_tag=arch_tag)
            _, fp8_wait_s, fp8_build_s, fp8_warm = wait_blockwise_fp8_cuda_build(arch_tag=arch_tag)
            t_stats = wait_nemotron_triton_precompile(run_hooks=False)

        if is_multi_rank_run():
            with barrier_on_exit("Nemotron async precompile finalize (local rank 0)"):
                if is_local_main_process():
                    run_post_wait_hooks()
            with barrier_on_exit("Nemotron async precompile finalize (peers)"):
                if not is_local_main_process():
                    run_post_wait_hooks()
        else:
            run_post_wait_hooks()
    finally:
        set_early_precompile_active(False)
    return NemotronPrecompileStats(
        tg_wait_s=tg_wait_s,
        tg_build_s=tg_build_s,
        tg_warm_hit=tg_warm,
        fp8_wait_s=fp8_wait_s,
        fp8_build_s=fp8_build_s,
        fp8_warm_hit=fp8_warm,
        triton_submitted=t_stats.submitted,
        triton_completed=t_stats.completed,
        triton_failed=t_stats.failed,
        triton_skipped_cached=t_stats.skipped_cached,
        triton_wait_s=t_stats.wall_wait_s,
    )


def reset_nemotron_async_precompile_state() -> None:
    """Join any active background builds and clear process-local CUDA and Triton precompile caches."""
    reset_nemotron_cuda_build_state()
    reset_nemotron_triton_precompile_state()


__all__ = [
    "NemotronPrecompileStats",
    "build_adamw_bf16_compile_specs",
    "build_liger_ce_compile_specs",
    "reset_nemotron_async_precompile_state",
    "start_nemotron_async_precompile_from_config",
    "wait_nemotron_async_precompile",
]
