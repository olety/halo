"""Parallel background cold-start Triton precompilation coordinator for Nemotron-H behind
``HALO_NEMOTRON_ASYNC_PRECOMPILE`` (default off). Compiles live CPU-only Triton ``ASTSource`` kernels
(Mamba-2, norms, MoE, EP wire, CE head, ``AdamWBF16``) beside dataset and model load."""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import triton
from liger_kernel.ops import fused_linear_cross_entropy as _liger_flce
from liger_kernel.ops.cross_entropy import element_mul_kernel, liger_cross_entropy_kernel

from halo.entrypoints.nemotron_launch_fast import (
    early_precompile_signature,
    has_early_precompile_helper,
    wait_early_precompile_helper,
)
from halo.env import (
    adamw_bf16_multi_tensor_enabled,
    nemotron_async_precompile_enabled,
    nemotron_cold_step1_opt_enabled,
    nemotron_fast_path_enabled,
    nemotron_launch_fast_enabled,
    validate_removed_nemotron_switches,
)
from halo.kernels.mamba2_scan.forward import resolve_kernel_config_gpu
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
from halo.models.introspection.config_access import get_config_field, model_type_matches, text_config
from halo.optimizers.adamw_bf16 import get_adamw_bf16_triton_kernels
from halo.optimizers.adamw_bf16_multi_tensor import get_adamw_bf16_multi_tensor_triton_kernels
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.ranks import is_global_main_process, is_local_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Lock-protected background spec-packing coordinator thread (active only under HALO_NEMOTRON_COLD_STEP1_OPT=1).
_spec_coord_lock = threading.Lock()
_spec_coord_thread: threading.Thread | None = None
_spec_coord_error: BaseException | None = None


def _join_spec_coordinator() -> None:
    global _spec_coord_thread, _spec_coord_error
    with _spec_coord_lock:
        thread = _spec_coord_thread
    if thread is not None:
        thread.join()
    with _spec_coord_lock:
        err = _spec_coord_error
        _spec_coord_thread = None
        _spec_coord_error = None
    if err is not None:
        logger.warning("Nemotron async Triton spec coordinator failed: %s", err)


@dataclass(frozen=True)
class NemotronPrecompileStats:
    """Summary counters of completed background Triton precompilation work."""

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
    max_grad_norm: float | None = None,
    cold_step1_opt: bool = False,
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

    if cold_step1_opt:
        # BF16 training uses no GradScaler, so skip_ptr is always None (HAS_SKIP=False).
        skip_modes: tuple[bool, ...] = (False,)
        if max_grad_norm is not None and 0.0 < float(max_grad_norm) < math.inf:
            gs_modes: tuple[tuple[AlignedPointerStub | None, str], ...] = (
                ((fp32, "fp32"),) if ep_size > 1 else ((fp32, "fp32"), (bf16, "bf16"))
            )
        elif max_grad_norm is not None and float(max_grad_norm) <= 0.0:
            gs_modes = ((None, "none"),)
        else:
            gs_modes = ((fp32, "fp32"), (bf16, "bf16"), (None, "none"))
        numel_div_modes: tuple[bool, ...] = (True, False) if ep_size > 1 else (True,)
    else:
        skip_modes = (True, False)
        gs_modes = ((fp32, "fp32"), (bf16, "bf16"), (None, "none"))
        numel_div_modes = (True, False)

    if use_multi_tensor:
        table_size = int(mt["table_size"])
        maxnreg = int(mt["maxnreg"])
        pre_modes: tuple[bool, ...] = (False, True) if ep_size > 1 else (False,)
        for has_pre in pre_modes:
            for numel_div in numel_div_modes:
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
            for gs_stub, gs_tag in gs_modes:
                has_gs = gs_stub is not None
                for has_skip in skip_modes:
                    for numel_div in numel_div_modes:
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

    for gs_stub, gs_tag in gs_modes:
        has_gs = gs_stub is not None
        for has_skip in skip_modes:
            for numel_div in numel_div_modes:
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
    average_tokens_across_devices: bool | None = None,
    cold_step1_opt: bool = False,
) -> list[TritonCompileSpec]:
    """Build live Liger FLCE Triton specs for ``sm``."""
    emit, specs = build_spec_emitter(sm)
    dt = AlignedPointerStub(dtype)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)

    vocab = int(vocab_size)
    hidden = int(hidden_size)
    max_fused_size = int(_liger_flce.MAX_FUSED_SIZE)
    block_v = min(max_fused_size, triton.next_power_of_2(max(1, vocab)))

    if cold_step1_opt and average_tokens_across_devices is True:
        reductions: tuple[str, ...] = ("sum",)
    elif cold_step1_opt and average_tokens_across_devices is False:
        reductions = ("mean",)
    else:
        reductions = ("sum", "mean")
    ret_acc_modes: tuple[bool, ...] = (True,) if cold_step1_opt else (True, False)

    for reduction in reductions:
        for ret_acc in ret_acc_modes:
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
    block_h = min(max_fused_size, triton.next_power_of_2(max(1, hidden)))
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
    cold_step1_opt: bool = False,
) -> NemotronTritonConfig:
    tcfg = text_config(checkpoint_config)
    pattern = str(get_config_field(tcfg, "hybrid_override_pattern", "M") or "")
    has_mamba = "M" in pattern if pattern else True
    param_dtypes: tuple[torch.dtype, ...] = (
        (torch.bfloat16,) if (cold_step1_opt and dtype == torch.bfloat16) else (torch.bfloat16, torch.float32)
    )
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
        use_liger_kernel=use_liger_kernel,
        ep_size=ep_size,
        gpu_key=gpu_key,
        param_dtypes=param_dtypes,
        max_length=max_length,
        has_seq_idx=has_seq_idx,
        cold_step1_opt=cold_step1_opt,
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
    max_grad_norm: float | None = None,
    average_tokens_across_devices: bool | None = None,
) -> int:
    """Launch parallel Triton precompilation beside dataset and model loading. Returns ``triton_specs_queued``."""
    global _spec_coord_thread, _spec_coord_error
    validate_removed_nemotron_switches()
    if not nemotron_async_precompile_enabled():
        return 0
    if checkpoint_config is None or not model_type_matches(checkpoint_config, "nemotron_h"):
        return 0

    cold_opt = nemotron_cold_step1_opt_enabled()
    if sm is None:
        if not torch.cuda.is_available():
            return 0
        major, minor = torch.cuda.get_device_capability()
        sm = major * 10 + minor
    arch_tag = f"sm{sm}"
    if gpu_key is None:
        gpu_key = resolve_kernel_config_gpu(torch.cuda.current_device()) if torch.cuda.is_available() else "default"

    triton_shared = _is_shared_dir_across_ranks(_current_triton_cache_dir(), local_world_size)
    shard_rank, shard_world = (int(local_rank), int(local_world_size)) if triton_shared else (0, 1)
    cfg = _nemotron_triton_config_from_checkpoint(
        checkpoint_config,
        sm=sm,
        dtype=dtype,
        gpu_key=gpu_key,
        use_liger_kernel=use_liger_kernel,
        ep_size=ep_size,
        max_length=max_length,
        has_seq_idx=has_seq_idx,
        cold_step1_opt=cold_opt,
    )
    use_multi_tensor = adamw_bf16_multi_tensor_enabled()
    launch_fast = nemotron_launch_fast_enabled()

    def _build_all_specs() -> list[TritonCompileSpec]:
        all_specs = list(build_nemotron_triton_compile_specs(cfg))
        if use_adamw_bf16:
            all_specs.extend(
                build_adamw_bf16_compile_specs(
                    sm,
                    use_multi_tensor=use_multi_tensor,
                    ep_size=ep_size,
                    max_grad_norm=max_grad_norm,
                    cold_step1_opt=cold_opt,
                )
            )
        uses_exact_ce = cfg.fast_path
        if use_liger_kernel and not uses_exact_ce:
            all_specs.extend(
                build_liger_ce_compile_specs(
                    sm,
                    dtype=dtype,
                    hidden_size=cfg.hidden_size,
                    vocab_size=cfg.vocab_size,
                    average_tokens_across_devices=average_tokens_across_devices,
                    cold_step1_opt=cold_opt,
                )
            )
        return _deduplicate_triton_specs(all_specs)

    def _build_and_submit_triton() -> int:
        if launch_fast and has_early_precompile_helper():
            # Warm in-process Triton backend hash (`ptxas --version`), JITFunction AST hashes, and lazy
            # `adamw_bf16_multi_tensor` while model loading and the early precompile helper run in parallel;
            # without this, Step 1 pays ~0.7s synchronously even when all cubins hit disk cache.
            all_specs = _build_all_specs()
            early_status = wait_early_precompile_helper()
            expected_sig = early_precompile_signature(
                sm=sm,
                gpu_key=gpu_key,
                dtype_name=str(dtype),
                hidden_size=cfg.hidden_size,
                vocab_size=cfg.vocab_size,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                ep_size=ep_size,
                has_seq_idx=has_seq_idx,
                max_length=max_length,
                fast_path=cfg.fast_path,
                cold_step1_opt=cold_opt,
                use_multi_tensor=use_multi_tensor,
                use_adamw_bf16=use_adamw_bf16,
                use_liger_kernel=use_liger_kernel,
                max_grad_norm=max_grad_norm if cold_opt else None,
                average_tokens_across_devices=average_tokens_across_devices if cold_opt else None,
            )
            if early_status == f"ok:{expected_sig}":
                return 0
            return submit_nemotron_triton_specs(all_specs, shard_rank=shard_rank, shard_world=shard_world)
        all_specs = _build_all_specs()
        return submit_nemotron_triton_specs(all_specs, shard_rank=shard_rank, shard_world=shard_world)

    if cold_opt or (launch_fast and has_early_precompile_helper()):
        # Overlap Triton ASTSource binder/cache-key construction (~2s first-run main-thread cost) or early helper
        # completion wait with dataset/model load on one daemon coordinator thread joined in wait().
        _join_spec_coordinator()

        def _coord_run() -> None:
            global _spec_coord_error
            try:
                _build_and_submit_triton()
            except BaseException as exc:  # noqa: BLE001
                with _spec_coord_lock:
                    _spec_coord_error = exc

        coord = threading.Thread(target=_coord_run, name="halo-nemotron-spec-coord", daemon=True)
        with _spec_coord_lock:
            _spec_coord_thread = coord
            _spec_coord_error = None
        coord.start()
        triton_queued = 1
    else:
        triton_queued = _build_and_submit_triton()

    set_early_precompile_active(True)
    if is_global_main_process() and triton_queued:
        logger.info(
            "Nemotron async precompile started (arch=%s, gpu=%s, triton_specs=%d, shard=%d/%d).",
            arch_tag,
            gpu_key,
            triton_queued,
            shard_rank,
            shard_world,
        )
    return triton_queued


def wait_nemotron_async_precompile() -> NemotronPrecompileStats:
    """COLLECTIVE when distributed is initialized: join active background Triton precompile threads across ranks
    before any post-wait hook loads shared artifacts, then run post-wait hooks local-rank-0-first so load-time
    expert Triton warmups compile once per shared cache."""
    try:
        with barrier_on_exit("Nemotron async precompile"):
            _join_spec_coordinator()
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
        triton_submitted=t_stats.submitted,
        triton_completed=t_stats.completed,
        triton_failed=t_stats.failed,
        triton_skipped_cached=t_stats.skipped_cached,
        triton_wait_s=t_stats.wall_wait_s,
    )


def reset_nemotron_async_precompile_state() -> None:
    """Join any active background builds and clear process-local Triton precompile caches."""
    _join_spec_coordinator()
    reset_nemotron_triton_precompile_state()


__all__ = [
    "NemotronPrecompileStats",
    "build_adamw_bf16_compile_specs",
    "build_liger_ce_compile_specs",
    "reset_nemotron_async_precompile_state",
    "start_nemotron_async_precompile_from_config",
    "wait_nemotron_async_precompile",
]
