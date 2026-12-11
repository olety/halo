"""Parallel background cold-start precompilation coordinator for Nemotron-H behind
``HALO_NEMOTRON_ASYNC_PRECOMPILE`` (default off). Starts CPU-only Triton ``ASTSource`` compilation
(Mamba-2, norms, MoE, ``AdamWBF16``, optional Liger CE) sharded across local ranks sharing ``TRITON_CACHE_DIR``
beside dataset and model load, and coordinates rank-0-first post-load warmups (EP expert kernels and chunked GRPO
head log-probs) before training begins."""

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

from halo.env import nemotron_async_precompile_enabled
from halo.kernels.head_logprobs import VOCAB_TILE, chunked_head_logprobs
from halo.kernels.mamba2_scan.forward import resolve_kernel_config_gpu
from halo.kernels.mamba2_scan.pipelined import mamba2_scan_pipelined_enabled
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
from halo.models.families.nemotron_fast import nemotron_fast_path_enabled
from halo.models.introspection.config_access import get_config_field, model_type_matches, text_config
from halo.models.nemotron_h_compact_moe import is_nemotron_compact_moe_enabled
from halo.optimizers.adamw_bf16 import get_adamw_bf16_triton_kernels
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.ranks import is_global_main_process, is_local_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NemotronPrecompileStats:
    """Summary counters of completed background Triton precompilation work."""

    triton_submitted: int
    triton_completed: int
    triton_failed: int
    triton_skipped_cached: int
    triton_wait_s: float


_pending_head_logprobs_warmup: tuple[torch.dtype, int] | None = None
_warmed_head_logprobs_keys: set[tuple[int, torch.dtype]] = set()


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
    has_skip_modes: tuple[bool, ...] = (True, False),
    numel_divisible_modes: tuple[bool, ...] = (True, False),
) -> list[TritonCompileSpec]:
    """Build exact ``AdamWBF16`` Triton ``ASTSource`` specs for ``sm``."""
    emit, specs = build_spec_emitter(sm)
    bf16 = AlignedPointerStub(torch.bfloat16)
    fp32 = AlignedPointerStub(torch.float32)
    i64 = AlignedPointerStub(torch.int64)
    b1 = AlignedPointerStub(torch.bool)

    base = get_adamw_bf16_triton_kernels()
    blocks_per_prog = int(base["blocks_per_program"])
    block_size = int(base["block_size"])
    adam_warps = int(base["num_warps"])
    cap = (sm // 10, sm % 10)
    table_size = int(base["max_tensors_per_launch"]) if cap in base["multi_tensor_caps"] else 1
    maxnreg = int(base["max_registers"])

    for gs_stub, gs_tag in ((fp32, "fp32"), (None, "none")):
        has_gs = gs_stub is not None
        for has_skip in has_skip_modes:
            for numel_div in numel_divisible_modes:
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
) -> list[TritonCompileSpec]:
    """Build live Liger FLCE Triton specs for ``sm``."""
    emit, specs = build_spec_emitter(sm)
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
        "liger_element_mul_hidden",
        element_mul_kernel,
        dt,
        hidden,
        fp32,
        hidden,
        BLOCK_SIZE=block_h,
        num_warps=32,
    )
    return specs


def warm_chunked_head_logprobs(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    vocab_size: int = VOCAB_TILE,
) -> bool:
    """Warm ``chunked_head_logprobs`` forward and backward compiled tiles once per device/dtype using a small
    multi-tile dummy tensor so Step 1 triggers zero live TorchInductor/Triton compiles."""
    if device.type != "cuda":
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype)
    if key in _warmed_head_logprobs_keys:
        return False
    _warmed_head_logprobs_keys.add(key)
    # Use rows > SM count on Ada/Hopper so TorchInductor selects the non-split reduction kernel, and cover both
    # 16-aligned (256), 8-mod-16 (264, odd completion lengths at batch=8) and unaligned (257) row counts so variable
    # offline GRPO batches trigger zero live Triton compiles across ranks.
    n_vocab = VOCAB_TILE + 16 if (vocab_size % VOCAB_TILE != 0) else 2 * VOCAB_TILE
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        weight = torch.zeros((n_vocab, 64), device=device, dtype=dtype, requires_grad=True)
        for n_rows in (256, 264, 257):
            hidden = torch.zeros((n_rows, 64), device=device, dtype=dtype, requires_grad=True)
            targets = torch.arange(n_rows, device=device, dtype=torch.int64) % n_vocab
            targets[n_rows // 2 :] = (targets[n_rows // 2 :] + VOCAB_TILE) % n_vocab
            logps, _ = chunked_head_logprobs(hidden, weight, targets, None, 1.0, compute_entropy=False)
            torch.autograd.grad(logps.sum(), (hidden, weight))
    torch.cuda.synchronize(device)
    return True


def _nemotron_triton_config_from_checkpoint(
    checkpoint_config: Any,
    *,
    sm: int,
    dtype: torch.dtype,
    gpu_key: str,
    ep_size: int,
    max_length: int | None,
    has_seq_idx: bool | None,
    include_non_pipelined_fallback: bool,
    include_frozen_param_variants: bool,
    param_dtypes: tuple[torch.dtype, ...],
) -> NemotronTritonConfig:
    tcfg = text_config(checkpoint_config)
    layers_block_type = get_config_field(tcfg, "layers_block_type", default=None)
    pattern = str(get_config_field(tcfg, "hybrid_override_pattern", default="") or "")
    has_mamba = (
        any(b in ("mamba", "linear_attention", "M") for b in layers_block_type)
        if layers_block_type is not None
        else ("M" in pattern if pattern else True)
    )
    return NemotronTritonConfig(
        sm=sm,
        dtype=dtype,
        hidden_size=int(get_config_field(tcfg, "hidden_size", default=2688)),
        vocab_size=int(get_config_field(tcfg, "vocab_size", default=131072)),
        mamba_heads=int(get_config_field(tcfg, "mamba_num_heads", default=64)),
        mamba_head_dim=int(get_config_field(tcfg, "mamba_head_dim", default=64)),
        ssm_state_size=int(get_config_field(tcfg, "ssm_state_size", default=128)),
        mamba_groups=int(get_config_field(tcfg, "n_groups", default=8)),
        chunk_size=int(get_config_field(tcfg, "chunk_size", default=128)),
        has_mamba=has_mamba,
        conv_bias=bool(get_config_field(tcfg, "use_conv_bias", default=True)),
        num_experts=get_config_field(tcfg, "n_routed_experts", default=None),
        top_k=get_config_field(tcfg, "num_experts_per_tok", default=None),
        norm_topk_prob=bool(get_config_field(tcfg, "norm_topk_prob", default=True)),
        has_router_bias=True,
        fast_path=nemotron_fast_path_enabled(),
        compact_moe=is_nemotron_compact_moe_enabled(),
        mamba2_scan_pipelined=mamba2_scan_pipelined_enabled(),
        include_non_pipelined_fallback=include_non_pipelined_fallback,
        include_frozen_param_variants=include_frozen_param_variants,
        ep_size=ep_size,
        gpu_key=gpu_key,
        param_dtypes=param_dtypes,
        max_length=max_length,
        has_seq_idx=has_seq_idx,
    )


def start_nemotron_async_precompile_from_config(
    checkpoint_config: Any,
    *,
    dtype: torch.dtype = torch.bfloat16,
    use_liger_kernel: bool = False,
    use_adamw_bf16: bool = True,
    use_chunked_grpo_logprobs: bool = False,
    use_peft: bool = False,
    fp32_non_ep_params: bool = False,
    ep_size: int = 1,
    local_rank: int = 0,
    local_world_size: int = 1,
    max_length: int | None = None,
    has_seq_idx: bool | None = None,
    include_non_pipelined_fallback: bool = True,
    max_grad_norm: float | None = None,
    sm: int | None = None,
    gpu_key: str | None = None,
) -> int:
    """COLLECTIVE (when ``local_world_size > 1``): start parallel CPU-only Triton precompilation for Nemotron-H
    beside dataset and model loading. Returns the number of Triton specs queued on this rank."""
    global _pending_head_logprobs_warmup
    if not nemotron_async_precompile_enabled():
        return 0
    if checkpoint_config is None or not model_type_matches(checkpoint_config, "nemotron_h"):
        return 0

    if sm is None:
        if not torch.cuda.is_available():
            return 0
        major, minor = torch.cuda.get_device_capability()
        sm = major * 10 + minor
    if gpu_key is None:
        gpu_key = resolve_kernel_config_gpu(torch.cuda.current_device()) if torch.cuda.is_available() else "default"

    triton_shared = _is_shared_dir_across_ranks(_current_triton_cache_dir(), local_world_size)
    if triton_shared:
        shard_world = int(local_world_size)
        # Rotate local_rank 0 to the tail shard so the rank owning serial post-wait warmups takes the lightest slice.
        shard_rank = (int(local_rank) - 1) % shard_world
    else:
        shard_rank, shard_world = 0, 1
    # cast_parameters_to_run_dtype casts every non-EP parameter to dtype unless fp32_non_ep_params=True.
    param_dtypes: tuple[torch.dtype, ...] = (torch.float32, dtype) if fp32_non_ep_params else (dtype,)
    cfg = _nemotron_triton_config_from_checkpoint(
        checkpoint_config,
        sm=sm,
        dtype=dtype,
        gpu_key=gpu_key,
        ep_size=ep_size,
        max_length=max_length,
        has_seq_idx=has_seq_idx,
        include_non_pipelined_fallback=include_non_pipelined_fallback,
        include_frozen_param_variants=use_peft,
        param_dtypes=param_dtypes,
    )
    all_specs = list(build_nemotron_triton_compile_specs(cfg))
    if use_adamw_bf16:
        # FSDP2 shards 1D parameters (e.g. A_log, D, dt_bias of length mamba_heads=64 -> 8 elements/rank on 8 GPUs)
        # across ranks, so local shard numel stays divisible by 16 only when the full dim is divisible by 16 * dp.
        shard_div = dist.get_world_size() if is_multi_rank_run() else max(1, int(local_world_size))
        dim_div = 16 * shard_div
        all_div16 = (
            cfg.hidden_size % dim_div == 0
            and cfg.vocab_size % dim_div == 0
            and cfg.mamba_heads % dim_div == 0
            and cfg.mamba_head_dim % 16 == 0
            and cfg.ssm_state_size % 16 == 0
            and (cfg.num_experts is None or int(cfg.num_experts) % dim_div == 0)
        )
        has_skip_modes: tuple[bool, ...] = (
            (True,) if (max_grad_norm is not None and max_grad_norm > 0.0) else (True, False)
        )
        numel_div_modes: tuple[bool, ...] = (True,) if all_div16 else (True, False)
        all_specs.extend(
            build_adamw_bf16_compile_specs(
                sm,
                has_skip_modes=has_skip_modes,
                numel_divisible_modes=numel_div_modes,
            )
        )
    if use_liger_kernel:
        all_specs.extend(
            build_liger_ce_compile_specs(
                sm,
                dtype=dtype,
                hidden_size=cfg.hidden_size,
                vocab_size=cfg.vocab_size,
            )
        )
    all_specs = _deduplicate_triton_specs(all_specs)
    triton_queued = submit_nemotron_triton_specs(all_specs, shard_rank=shard_rank, shard_world=shard_world)

    _pending_head_logprobs_warmup = (dtype, cfg.vocab_size) if use_chunked_grpo_logprobs else None
    set_early_precompile_active(True)
    if is_global_main_process() and (triton_queued or use_chunked_grpo_logprobs):
        logger.info(
            "Nemotron async precompile started (sm=%d, gpu=%s, triton_specs=%d, shard=%d/%d, chunked_logprobs=%s).",
            sm,
            gpu_key,
            triton_queued,
            shard_rank,
            shard_world,
            use_chunked_grpo_logprobs,
        )
    return triton_queued


def _run_local_post_wait(head_logprobs_spec: tuple[torch.dtype, int] | None) -> None:
    run_post_wait_hooks()
    if head_logprobs_spec is not None and torch.cuda.is_available():
        dtype, vocab_size = head_logprobs_spec
        warm_chunked_head_logprobs(torch.device("cuda", torch.cuda.current_device()), dtype, vocab_size=vocab_size)


def wait_nemotron_async_precompile(
    *,
    local_rank: int = 0,
    local_world_size: int = 1,
) -> NemotronPrecompileStats:
    """COLLECTIVE (when ``local_world_size > 1``): join active background Nemotron-H Triton precompile threads,
    then run post-wait warmups (EP expert kernels and chunked GRPO head log-probs) rank-0-first across local ranks
    so shared disk caches are populated once with zero concurrent write races."""
    global _pending_head_logprobs_warmup
    if not nemotron_async_precompile_enabled():
        return NemotronPrecompileStats(
            triton_submitted=0,
            triton_completed=0,
            triton_failed=0,
            triton_skipped_cached=0,
            triton_wait_s=0.0,
        )
    head_spec = _pending_head_logprobs_warmup
    _pending_head_logprobs_warmup = None
    try:
        with barrier_on_exit("Nemotron async precompile"):
            t_stats = wait_nemotron_triton_precompile(run_hooks=False)

        if is_multi_rank_run():
            is_local0 = is_local_main_process() if local_world_size > 1 else (local_rank == 0)
            with barrier_on_exit("Nemotron async precompile finalize (local rank 0)"):
                if is_local0:
                    _run_local_post_wait(head_spec)
            with barrier_on_exit("Nemotron async precompile finalize (peers)"):
                if not is_local0:
                    _run_local_post_wait(head_spec)
        else:
            _run_local_post_wait(head_spec)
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
    """Join active background builds and clear process-local Triton and head-logprobs precompile caches."""
    global _pending_head_logprobs_warmup
    reset_nemotron_triton_precompile_state()
    _pending_head_logprobs_warmup = None
    _warmed_head_logprobs_keys.clear()


__all__ = [
    "NemotronPrecompileStats",
    "build_adamw_bf16_compile_specs",
    "build_liger_ce_compile_specs",
    "reset_nemotron_async_precompile_state",
    "start_nemotron_async_precompile_from_config",
    "wait_nemotron_async_precompile",
    "warm_chunked_head_logprobs",
]
