"""Attention registry view that routes ``smpo_prompt_once_plan`` calls to two-group prompt-once attention on
stock transformers forwards (FA3, FA2, FA4, SDPA) while leaving all other forwards untouched."""

from __future__ import annotations

import functools
import logging
import sys

import torch

from halo.kernels.smpo_prompt_once import (
    PROMPT_ONCE_BACKEND_FA2,
    PROMPT_ONCE_BACKEND_FA3,
    PROMPT_ONCE_BACKEND_SDPA,
    PROMPT_ONCE_PLAN_KEY,
    PromptOncePlan,
    prompt_once_attention,
)
from halo.models.attention.selection import (
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
)
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def _fa4_prompt_once_attention(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    plan: PromptOncePlan,
    *,
    softmax_scale: float,
    sliding_window: int | None,
) -> torch.Tensor:
    """FA4 (Blackwell) two-group prompt-once via ``flash_attn.cute.flash_attn_varlen_func``."""
    varlen = flash_kernel("flash_attention_4", varlen=True)
    q_v = q_bhsd[0].transpose(0, 1).contiguous()
    k_v = k_bhsd[0].transpose(0, 1).contiguous()
    v_v = v_bhsd[0].transpose(0, 1).contiguous()

    t_a = plan.group_a_tokens
    t_b = plan.group_b_tokens
    sw = sliding_window if (sliding_window is not None and sliding_window > 0) else None
    part = plan.sliding if (sw is not None and plan.sliding is not None and plan.sliding_window == sw) else plan.full
    win_a = (sw - 1, 0) if (sw is not None and plan.max_seqlen_a > sw) else (-1, -1)
    win_b = (sw - 1, 0) if (sw is not None and part.max_seqlen_k > sw) else (-1, -1)

    parts: list[torch.Tensor] = []
    if t_a > 0:
        out_a = varlen(
            q_v[:t_a],
            k_v[:t_a],
            v_v[:t_a],
            cu_seqlens_q=plan.cu_seqlens_a,
            cu_seqlens_k=plan.cu_seqlens_a,
            max_seqlen_q=plan.max_seqlen_a,
            max_seqlen_k=plan.max_seqlen_a,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=win_a,
        )
        parts.append(out_a[0] if isinstance(out_a, tuple) else out_a)
    if t_b > 0:
        k_b = k_v.index_select(0, part.kv_gather_idx)
        v_b = v_v.index_select(0, part.kv_gather_idx)
        out_b = varlen(
            q_v[t_a:],
            k_b,
            v_b,
            cu_seqlens_q=part.cu_seqlens_q,
            cu_seqlens_k=part.cu_seqlens_k,
            max_seqlen_q=part.max_seqlen_q,
            max_seqlen_k=part.max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=win_b,
        )
        parts.append(out_b[0] if isinstance(out_b, tuple) else out_b)
    return torch.cat(parts, dim=0).unsqueeze(0)


def _resolve_prompt_once_backend(attn_impl: str | None, query: torch.Tensor) -> int | str:
    if not query.is_cuda:
        return PROMPT_ONCE_BACKEND_SDPA
    if attn_impl == "flash_attention_3":
        return PROMPT_ONCE_BACKEND_FA3
    if attn_impl == "flash_attention_2":
        return PROMPT_ONCE_BACKEND_FA2
    if attn_impl == "flash_attention_4":
        return "flash_attention_4"
    return PROMPT_ONCE_BACKEND_SDPA


class PromptOnceAttentionRegistry:
    """View over a modeling module's ``ALL_ATTENTION_FUNCTIONS`` that intercepts only ``smpo_prompt_once_plan``."""

    def __init__(self, inner):
        self._inner = inner

    def _wrap(self, impl, fn):
        @functools.wraps(fn)
        def with_prompt_once(module, query, key, value, attention_mask, **fkwargs):
            plan = fkwargs.pop(PROMPT_ONCE_PLAN_KEY, None)
            if plan is None:
                return fn(module, query, key, value, attention_mask, **fkwargs)
            scaling = fkwargs.get("scaling")
            if scaling is None:
                scaling = query.size(-1) ** -0.5
            if "sliding_window" in fkwargs:
                sliding_window = fkwargs.get("sliding_window")
            else:
                sliding_window = getattr(module, "sliding_window", None)
            attn_impl = effective_attn_implementation(getattr(module, "config", None)) or (
                impl if isinstance(impl, str) else None
            )
            backend = _resolve_prompt_once_backend(attn_impl, query)
            if backend == "flash_attention_4":
                out = _fa4_prompt_once_attention(
                    query,
                    key,
                    value,
                    plan,
                    softmax_scale=float(scaling),
                    sliding_window=sliding_window,
                )
            else:
                out = prompt_once_attention(
                    query,
                    key,
                    value,
                    plan,
                    softmax_scale=float(scaling),
                    sliding_window=sliding_window,
                    attn_backend=backend,
                    deterministic=flash_attention_deterministic(),
                )
            return out, None

        return with_prompt_once

    def get_interface(self, impl, *args, **kwargs):
        return self._wrap(impl, self._inner.get_interface(impl, *args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __contains__(self, key):
        return key in self._inner

    def __getitem__(self, key):
        return self._wrap(key, self._inner[key])

    def __iter__(self):
        return iter(self._inner)

    def __len__(self):
        return len(self._inner)


def install_prompt_once_attention(model: torch.nn.Module) -> bool:
    """Install :class:`PromptOnceAttentionRegistry` on ``model``'s modeling module if all attention layers share it.

    Idempotent. Returns ``True`` if every decoder self-attention layer routes through the wrapped registry.
    """
    base = base_transformers_model(model)
    backbone = backbone_with_layers(base)
    layers = decoder_layers(backbone) if backbone is not None else ()
    attentions = [getattr(layer, "self_attn", None) for layer in layers]
    attentions = [attn for attn in attentions if attn is not None]
    if not attentions:
        return False
    mod_names = {type(attn).__module__ for attn in attentions}
    if len(mod_names) != 1:
        return False
    module = sys.modules.get(next(iter(mod_names)))
    if module is None or not hasattr(module, "ALL_ATTENTION_FUNCTIONS"):
        return False
    if isinstance(module.ALL_ATTENTION_FUNCTIONS, PromptOnceAttentionRegistry):
        return True
    module.ALL_ATTENTION_FUNCTIONS = PromptOnceAttentionRegistry(module.ALL_ATTENTION_FUNCTIONS)
    if is_global_main_process():
        logger.info(f"Installed SMPO prompt-once attention registry on {module.__name__}")
    return True
