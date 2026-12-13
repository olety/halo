"""Load-time installation of runtime-tuned cuBLASLt GEMMs onto ``nn.Linear`` and non-EP ``GptOssExperts`` instances.

No-op when ``HALO_TUNABLE_GEMM`` is off (the default); idempotent, preserves module classes, parameters, FSDP2 hooks,
and state dicts, and registers eager load-time extension compilation."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.tunable_gemm import (
    MIN_TUNABLE_LINEAR_DIM,
    is_plain_tensor,
    tunable_gemm_enabled,
    tunable_linear,
    tunable_split_mm,
    warm_tunable_gemm,
)
from halo.models.kernel_warmups import register_kernel_warmup
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_tunable_gemm"


def is_tunable_gemm_forward(forward_fn: object) -> bool:
    """Whether ``forward_fn`` is an instance forward installed by :func:`install_tunable_gemm`."""
    return bool(getattr(forward_fn, _PATCHED_ATTR, False))


def _make_linear_forward(linear: nn.Linear):
    def forward(x: torch.Tensor) -> torch.Tensor:
        return tunable_linear(x, linear.weight, linear.bias)

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _is_gptoss_experts(module: nn.Module) -> bool:
    return type(module).__name__ == "GptOssExperts" and all(
        hasattr(module, attr)
        for attr in ("gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias", "_apply_gate", "num_experts")
    )


def _grouped_or_split_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    offsets: torch.Tensor,
    expert_ids_g: torch.Tensor,
    counts: tuple[int, ...] | None,
) -> torch.Tensor:
    """On SM90+ use Halo's zero-sync ``grouped_mm``; on SM < 90 run zero-copy ``tunable_split_mm`` with fused bias."""
    if counts is None:
        out = grouped_mm(x, weight, offs=offsets)
        return out if bias is None else out + bias[expert_ids_g]
    return tunable_split_mm(x, weight, bias, counts)


def _make_gptoss_experts_forward(module: nn.Module, stock_forward):
    def forward(*args, **kwargs) -> torch.Tensor:
        if len(args) >= 3:
            hidden_states, router_indices, routing_weights = args[0], args[1], args[2]
        else:
            hidden_states = args[0] if args else kwargs.get("hidden_states")
            router_indices = args[1] if len(args) > 1 else kwargs.get("router_indices")
            routing_weights = args[2] if len(args) > 2 else kwargs.get("routing_weights")
        if (
            hidden_states is None
            or router_indices is None
            or routing_weights is None
            or getattr(module, "_is_expert_parallel", False)
            or getattr(module, "has_post_expert_norm", False)
            or not getattr(module, "is_transposed", True)
            or not (
                is_plain_tensor(hidden_states)
                and is_plain_tensor(module.gate_up_proj)
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
            )
        ):
            return stock_forward(*args, **kwargs)

        device = hidden_states.device
        num_tokens, hidden_dim = hidden_states.shape
        num_top_k = router_indices.size(-1)
        sample_weights = routing_weights.reshape(-1)
        expert_ids = router_indices.reshape(-1)

        expert_ids_g, perm = torch.sort(expert_ids)
        selected_hidden_states_g = hidden_states[perm // num_top_k]
        sample_weights_g = sample_weights[perm]
        tokens_per_expert = torch.histc(expert_ids_g.int(), bins=module.num_experts, min=0, max=module.num_experts - 1)
        offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

        counts: tuple[int, ...] | None = None
        if torch.cuda.get_device_capability(device)[0] < 9:
            ends = offsets.tolist()
            starts = [0, *ends[:-1]]
            counts = tuple(end - start for start, end in zip(starts, ends, strict=True))

        proj_out = _grouped_or_split_mm(
            selected_hidden_states_g,
            module.gate_up_proj,
            module.gate_up_proj_bias,
            offsets,
            expert_ids_g,
            counts,
        )
        proj_out = module._apply_gate(proj_out)
        proj_out = _grouped_or_split_mm(
            proj_out,
            module.down_proj,
            module.down_proj_bias,
            offsets,
            expert_ids_g,
            counts,
        )

        weighted_out = proj_out * sample_weights_g.unsqueeze(-1)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=device)
        weighted_out = weighted_out[inv_perm]
        final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
        return final_hidden_states.to(hidden_states.dtype)

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def install_tunable_gemm(model: nn.Module) -> int:
    """Install runtime-tuned GEMM forwards on eligible ``nn.Linear`` and ``GptOssExperts`` modules.

    Returns the number of newly patched modules (0 when ``HALO_TUNABLE_GEMM`` is off or already installed).
    """
    if not tunable_gemm_enabled():
        return 0
    patched_linears = 0
    patched_experts = 0
    for module in model.modules():
        if getattr(module.forward, _PATCHED_ATTR, False):
            continue
        if type(module) is nn.Linear:
            if min(module.in_features, module.out_features) < MIN_TUNABLE_LINEAR_DIM:
                continue
            module.forward = _make_linear_forward(module)
            patched_linears += 1
        elif _is_gptoss_experts(module) and not getattr(module, "_is_expert_parallel", False):
            module.forward = _make_gptoss_experts_forward(module, module.forward)
            patched_experts += 1
    if (patched_linears or patched_experts) and is_global_main_process():
        logger.info(
            "HALO_TUNABLE_GEMM installed runtime cuBLASLt/Triton GEMM tuning on %d linears and %d expert blocks.",
            patched_linears,
            patched_experts,
        )
    return patched_linears + patched_experts


def _warm_tunable_gemm_for_model(_model: nn.Module) -> None:
    warm_tunable_gemm()


register_kernel_warmup(_warm_tunable_gemm_for_model)
