"""Multi-rank shared-cache coordinator for Gemma 4 background Triton precompilation behind
``HALO_GEMMA4_ASYNC_PRECOMPILE`` (default off). Verifies inode sharing across ranks for ``TRITON_CACHE_DIR``,
shards deduplicated Triton ``ASTSource`` specs (``AdamWBF16`` and EP MoE warmup kernels) across local ranks while
dataset and model loading proceed, and joins behind ``barrier_on_exit`` with local-rank-0-first finalize."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.distributed as dist

from halo.env import gemma4_async_precompile_enabled, gemma4_cold_step1_fast_enabled
from halo.kernels.gemma4_precompile import (
    KernelCompileSpec,
    PrecompileStats,
    build_ep_moe_compile_specs,
    get_triton_cache_dir,
    reset_gemma4_precompile_state,
    run_post_wait_hooks,
    set_early_precompile_active,
    submit_extra_gemma4_compile_specs,
    wait_gemma4_precompile,
)
from halo.models.introspection.config_access import model_type_matches
from halo.optimizers.adamw_bf16 import build_adamw_bf16_compile_specs
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.ranks import (
    get_local_rank,
    get_local_world_size,
    is_global_main_process,
    is_local_main_process,
    is_multi_rank_run,
)

logger = logging.getLogger(__name__)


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


def _deduplicate_triton_specs(specs: list[KernelCompileSpec]) -> list[KernelCompileSpec]:
    seen: set[str] = set()
    unique: list[KernelCompileSpec] = []
    for spec in specs:
        if spec.cache_key not in seen:
            seen.add(spec.cache_key)
            unique.append(spec)
    return unique


def _resolve_triton_shard_assignment(
    *,
    local_rank: int,
    local_world_size: int,
    triton_shared: bool,
) -> tuple[int, int]:
    """Return ``(shard_rank, shard_world)`` for sharded Triton precompilation across local ranks."""
    if not triton_shared or local_world_size <= 1:
        return 0, 1
    return int(local_rank), int(local_world_size)


def _triton_spec_ljf_priority(spec: KernelCompileSpec) -> int:
    """Approximate compile-cost rank (lower = slower = scheduled first) to minimize sharded makespan."""
    lbl = spec.label
    if lbl.startswith(("adamw_bf16_step_", "adamw_bf16_mt_")):
        return 0
    if lbl.startswith("fused_glu_"):
        return 1
    if lbl.startswith("moe_permute_"):
        return 2
    return 3


def build_gemma4_triton_specs_from_config(
    checkpoint_config: Any,
    *,
    sm: int,
    dtype: torch.dtype,
    ep_size: int = 1,
    use_liger_kernel: bool = False,
    use_adamw_bf16: bool = True,
    include_ep_moe_specs: bool | None = None,
    average_tokens_across_devices: bool | None = None,
) -> list[KernelCompileSpec]:
    """Assemble and deduplicate Gemma 4 SMPO step-1 Triton ``ASTSource`` specs (``AdamWBF16`` and EP MoE warmup
    kernels) for ``sm``."""
    del use_liger_kernel, average_tokens_across_devices
    text_cfg = (
        checkpoint_config.get_text_config() if hasattr(checkpoint_config, "get_text_config") else checkpoint_config
    )
    hidden_size = int(getattr(text_cfg, "hidden_size", 0) or 0)
    cold_fast = gemma4_cold_step1_fast_enabled()

    all_specs: list[KernelCompileSpec] = []
    if use_adamw_bf16:
        all_specs.extend(build_adamw_bf16_compile_specs(sm, ep_size=ep_size))
    need_ep_moe = (ep_size > 1) if include_ep_moe_specs is None else bool(include_ep_moe_specs)
    if need_ep_moe and bool(getattr(text_cfg, "enable_moe_block", False)):
        num_experts = int(getattr(text_cfg, "num_experts", 0) or 0)
        top_k = int(getattr(text_cfg, "top_k_experts", 0) or 0)
        moe_inter = int(getattr(text_cfg, "moe_intermediate_size", 0) or 0)
        if num_experts > 0 and ep_size > 0 and num_experts % ep_size == 0 and top_k > 0 and moe_inter > 0:
            all_specs.extend(
                build_ep_moe_compile_specs(
                    sm,
                    dtype=dtype,
                    hidden_size=hidden_size,
                    moe_intermediate_size=moe_inter,
                    num_local_experts=num_experts // ep_size,
                    top_k=top_k,
                )
            )
    unique = _deduplicate_triton_specs(all_specs)
    if cold_fast:
        unique.sort(key=_triton_spec_ljf_priority)
    return unique


def start_gemma4_async_precompile_from_config(
    checkpoint_config: Any,
    *,
    dtype: torch.dtype = torch.bfloat16,
    ep_size: int = 1,
    use_liger_kernel: bool = False,
    use_adamw_bf16: bool = True,
    include_ep_moe_specs: bool | None = None,
    average_tokens_across_devices: bool | None = None,
    local_rank: int | None = None,
    local_world_size: int | None = None,
    sm: int | None = None,
    arch_tag: str | None = None,
    max_jobs: int | None = None,
) -> tuple[bool, int]:
    """COLLECTIVE when multi-rank: start sharded CPU-only Triton precompilation beside dataset and model loading.
    Returns ``(False, triton_specs_queued)``."""
    del max_jobs
    if not gemma4_async_precompile_enabled():
        return False, 0
    if checkpoint_config is None or not model_type_matches(checkpoint_config, "gemma4"):
        return False, 0

    if sm is None:
        if not torch.cuda.is_available():
            return False, 0
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        sm = major * 10 + minor
    resolved_arch = arch_tag if arch_tag is not None else ("sm90a" if sm == 90 else f"sm{sm}")

    lrank = get_local_rank() if local_rank is None else int(local_rank)
    lworld = get_local_world_size() if local_world_size is None else int(local_world_size)

    triton_shared = _is_shared_dir_across_ranks(get_triton_cache_dir(), lworld)
    shard_rank, shard_world = _resolve_triton_shard_assignment(
        local_rank=lrank,
        local_world_size=lworld,
        triton_shared=triton_shared,
    )
    specs = build_gemma4_triton_specs_from_config(
        checkpoint_config,
        sm=sm,
        dtype=dtype,
        ep_size=ep_size,
        use_liger_kernel=use_liger_kernel,
        use_adamw_bf16=use_adamw_bf16,
        include_ep_moe_specs=include_ep_moe_specs,
        average_tokens_across_devices=average_tokens_across_devices,
    )
    triton_queued = submit_extra_gemma4_compile_specs(specs, shard_rank=shard_rank, shard_world=shard_world)

    set_early_precompile_active(True)
    if is_global_main_process() and (triton_queued or (triton_shared and lworld > 1)):
        logger.info(
            "Gemma 4 async precompile started (arch=%s, triton_shared=%s, rank0_triton=%d, local_world=%d).",
            resolved_arch,
            triton_shared,
            triton_queued,
            lworld,
        )
    return False, triton_queued


def wait_gemma4_async_precompile() -> PrecompileStats:
    """COLLECTIVE when distributed is initialized: join all background Triton precompile threads behind
    ``barrier_on_exit``, then run deferred load-time warmup hooks local-rank-0-first."""
    try:
        with barrier_on_exit("Gemma 4 async precompile"):
            stats = wait_gemma4_precompile(raise_cuda_errors=True)

        if is_multi_rank_run():
            with barrier_on_exit("Gemma 4 async precompile finalize (local rank 0)"):
                if is_local_main_process():
                    run_post_wait_hooks()
            with barrier_on_exit("Gemma 4 async precompile finalize (peers)"):
                if not is_local_main_process():
                    run_post_wait_hooks()
        else:
            run_post_wait_hooks()
    finally:
        set_early_precompile_active(False)
    return stats


__all__ = [
    "PrecompileStats",
    "build_gemma4_triton_specs_from_config",
    "reset_gemma4_precompile_state",
    "start_gemma4_async_precompile_from_config",
    "wait_gemma4_async_precompile",
]
