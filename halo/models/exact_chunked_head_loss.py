"""Opt-in exact chunked head loss (``HALO_EXACT_CHUNKED_HEAD_LOSS=1``, off by default): scores only supervised
next-token rows through an in-place Triton CE kernel with async count prefetch, folded argmax, HeadTransform
support (scale, softcap, vocab cut) and in-place sparse tied-embedding backward."""

from __future__ import annotations

import logging
from types import MethodType

import torch
import torch.nn as nn
from liger_kernel.transformers.model.output_classes import LigerCausalLMOutputWithPast
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.env import env_flag, qwen3_async_precompile_enabled
from halo.kernels.exact_chunked_ce import (
    add_sorted_embedding_grad_inplace,
    exact_chunked_linear_ce,
    resolve_ce_launch_geometry,
    shift_causal_labels,
    tied_embedding_lookup,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.qwen3_precompile import (
    precompile_exact_chunked_ce_specs_now,
    wait_qwen3_triton_precompile,
)
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.module_tree import embedding_module, hidden_state_backbone
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

EXACT_CHUNKED_HEAD_LOSS_ENV = "HALO_EXACT_CHUNKED_HEAD_LOSS"
# Optional host-computed supervised token count stamped on ``labels`` / ``shift_labels`` by async H2D prefetch.
SHIFT_VALID_COUNT_ATTR = "_halo_shift_valid_count"

_INSTALLED_ATTR = "_halo_exact_chunked_head_loss_installed"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_warmed_kernel_keys: set[tuple] = set()


class _AsyncCountBuffer:
    """Reusable pinned host scalar + CUDA event for zero-stall pre-backbone supervised token counting."""

    def __init__(self) -> None:
        self.host_count: torch.Tensor | None = None
        self.event: torch.cuda.Event | None = None

    def prepare(
        self, labels: torch.Tensor | None, shifted: torch.Tensor | None, ignore_index: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
        """Resolve causal targets and start a count before the backbone, unless the loader supplied one."""
        source = shifted if shifted is not None else labels
        stamped = getattr(source, SHIFT_VALID_COUNT_ATTR, None) if ignore_index == LABEL_IGNORE_INDEX else None
        if shifted is None:
            shifted = shift_causal_labels(labels, ignore_index=ignore_index)
        if isinstance(stamped, int) and 0 <= stamped <= source.numel():
            return shifted, None, stamped
        supervised_mask = shifted.reshape(-1) != ignore_index
        return shifted, supervised_mask, self.queue(supervised_mask)

    def queue(self, supervised_mask: torch.Tensor) -> int | None:
        """Return a host count directly, or None while a CUDA count is in flight."""
        if not supervised_mask.is_cuda:
            return int(supervised_mask.sum().item())
        if self.host_count is None:
            self.host_count = torch.empty((), dtype=torch.int64, pin_memory=True)
            self.event = torch.cuda.Event()
        count_gpu = supervised_mask.sum(dtype=torch.int64)
        self.host_count.copy_(count_gpu, non_blocking=True)
        self.event.record()
        return None

    def finish(self) -> int:
        self.event.synchronize()
        return int(self.host_count.item())


def _supervised_indices(
    hidden: torch.Tensor, shifted: torch.Tensor, mask: torch.Tensor | None, count: int, ignore_index: int
) -> torch.Tensor | None:
    """Compact only partially supervised CUDA batches. A known count avoids a device sync."""
    if not hidden.is_cuda or not 0 < count < shifted.numel():
        return None
    if mask is None:
        mask = shifted.reshape(-1) != ignore_index
    if mask.device != hidden.device:
        mask = mask.to(hidden.device)
    return torch.nonzero_static(mask, size=count).squeeze(1)


class _TiedEmbedState:
    """Per-model call-scoped carrier linking ``_TiedEmbeddingLookup`` and ``_ExactChunkedLinearCEFunction``."""

    def __init__(self) -> None:
        self.active_slot: list[torch.Tensor | None] | None = None
        self.armed: bool = False


def is_exact_chunked_head_loss_enabled() -> bool:
    """Whether ``HALO_EXACT_CHUNKED_HEAD_LOSS`` opts in to the exact chunked head loss (default False)."""
    return env_flag(EXACT_CHUNKED_HEAD_LOSS_ENV, default=False)


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or module._is_full_backward_hook
    )


def _is_plain_linear_head(head: nn.Module | None) -> bool:
    return isinstance(head, nn.Linear) and type(head).forward is nn.Linear.forward and not _has_module_hooks(head)


def _is_plain_tied_embedding(embed: nn.Module | None, head: nn.Linear) -> bool:
    return (
        isinstance(embed, nn.Embedding)
        and type(embed).forward is nn.Embedding.forward
        and embed.weight is head.weight
        and embed.max_norm is None
        and not embed.scale_grad_by_freq
        and not embed.sparse
        and not _has_module_hooks(embed)
    )


def _resolve_eligible_model(model: nn.Module) -> tuple[nn.Module, nn.Linear, HeadTransform] | None:
    """``(backbone, head, transform)`` if ``model`` is a plain causal LM eligible for the exact chunked head."""
    if getattr(model, "loss_function", None) is not ForCausalLMLoss:
        return None
    backbone = getattr(model, "model", None)
    if backbone is None or backbone is not hidden_state_backbone(model):
        return None
    head = getattr(model, "lm_head", None)
    if not _is_plain_linear_head(head):
        return None
    if any(getattr(module, "base_layer", None) is head for module in model.modules()):
        return None
    try:
        transform = resolve_head_transform(model)
    except (TypeError, ValueError):
        return None
    return backbone, head, transform


def _can_run_exact_chunked_head(
    model: nn.Module,
    *,
    has_labels: bool,
    skip_logits: bool | None,
    logits_to_keep: int | torch.Tensor,
    use_token_scaling: bool,
    output_router_logits: bool,
) -> bool:
    if not has_labels or use_token_scaling or output_router_logits:
        return False
    if skip_logits is None:
        skip_logits = model.training
    if not skip_logits:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if not _is_plain_linear_head(head):
        return False
    weight = head.weight
    # Plain local tensor only: DTensor (TP/FSDP2 sharded) and meta weights stay on the stock forward.
    if type(weight.data) is not torch.Tensor or weight.device.type == "meta":
        return False
    if weight.dtype not in _SUPPORTED_DTYPES:
        return False
    return head.bias is None or (type(head.bias.data) is torch.Tensor and head.bias.dtype in _SUPPORTED_DTYPES)


def warm_exact_chunked_head_kernels(model: nn.Module, transform: HeadTransform, *, tied: bool) -> None:
    """Precompile the Triton CE, scatter, conditional-scale and tied-embed kernels once at load so none compile
    mid-run."""
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or not head.weight.is_cuda or type(head.weight.data) is not torch.Tensor:
        return
    dtype = head.weight.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return
    vocab_size = transform.vocab_size if transform.vocab_size is not None else head.out_features
    hidden_size = head.in_features
    device = head.weight.device
    key = (
        device.index,
        dtype,
        vocab_size,
        hidden_size,
        transform.logit_scale is not None,
        transform.softcap is not None,
        tied,
    )
    if key in _warmed_kernel_keys:
        return

    if qwen3_async_precompile_enabled():
        cap = torch.cuda.get_device_capability(device)
        sm = cap[0] * 10 + cap[1]
        pad_idx = getattr(embedding_module(model, "input"), "padding_idx", None) if tied else None
        wait_qwen3_triton_precompile()
        if precompile_exact_chunked_ce_specs_now(
            sm=sm,
            dtype=dtype,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            has_logit_scale=transform.logit_scale is not None,
            has_softcap=transform.softcap is not None,
            tied=tied,
            padding_idx=pad_idx,
        ):
            _warmed_kernel_keys.add(key)
            return

    block_size, _ = resolve_ce_launch_geometry(device, dtype.itemsize, vocab_size)
    # Match vocab divisibility by 16 so Triton compiles the exact same kernel specialization with < 40 MB VRAM.
    rem = vocab_size % 16
    warm_vocab = min(vocab_size, block_size + rem) if rem else min(vocab_size, block_size)

    with torch.inference_mode(False), torch.enable_grad():
        dummy_h = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        dummy_w = torch.zeros((warm_vocab, hidden_size), device=device, dtype=dtype, requires_grad=True)
        dummy_labels = torch.tensor([[LABEL_IGNORE_INDEX, 0, 1, 2]], device=device, dtype=torch.long)
        loss, _ = exact_chunked_linear_ce(
            dummy_h,
            dummy_w,
            dummy_labels,
            hidden_scale=transform.hidden_scale,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
            return_token_accuracy=True,
        )
        loss.backward()
        if tied:
            add_sorted_embedding_grad_inplace(
                dummy_w.grad,
                torch.tensor([0, 1, 1, 2], device=device, dtype=torch.long),
                torch.zeros((4, hidden_size), device=device, dtype=dtype),
                padding_idx=getattr(embedding_module(model, "input"), "padding_idx", None),
            )
    _warmed_kernel_keys.add(key)


def _install_tied_embedding_forward(module: nn.Embedding, state: _TiedEmbedState) -> None:
    original_embed_forward = module.forward

    def tied_embed_forward(self_emb: nn.Embedding, input_ids: torch.Tensor) -> torch.Tensor:
        slot = state.active_slot
        if (
            slot is not None
            and torch.is_grad_enabled()
            and self_emb.weight.requires_grad
            and type(self_emb.weight.data) is torch.Tensor
        ):
            state.armed = True
            return tied_embedding_lookup(input_ids, self_emb.weight, self_emb.padding_idx, slot)
        return original_embed_forward(input_ids)

    module.forward = MethodType(tied_embed_forward, module)


def _build_exact_chunked_head_forward(
    original_forward,
    cache_name: str,
    transform: HeadTransform,
    count_buf: _AsyncCountBuffer,
    embed_module: nn.Embedding | None,
    embed_state: _TiedEmbedState | None,
):
    @takes_legacy_cache_names
    def exact_chunked_head_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        use_token_scaling = bool(kwargs.get("use_token_scaling", False))
        has_labels = labels is not None or shift_labels is not None
        explicit_router = kwargs.get("output_router_logits")
        wants_router_logits = (
            bool(explicit_router)
            if explicit_router is not None
            else bool(get_config_field(self.config, "output_router_logits", False))
        )

        if skip_logits and not has_labels:
            raise ValueError("skip_logits is True, but labels and shift_labels are None")

        if not _can_run_exact_chunked_head(
            self,
            has_labels=has_labels,
            skip_logits=skip_logits,
            logits_to_keep=logits_to_keep,
            use_token_scaling=use_token_scaling,
            output_router_logits=wants_router_logits,
        ):
            fallback_kwargs = {
                k: v for k, v in kwargs.items() if k not in ("return_token_accuracy", "use_token_scaling")
            }
            if return_dict is not None:
                fallback_kwargs["return_dict"] = return_dict
            return original_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **{cache_name: cache},
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **fallback_kwargs,
            )

        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        ignore_index = kwargs.pop("ignore_index", LABEL_IGNORE_INDEX)
        return_token_accuracy = bool(kwargs.pop("return_token_accuracy", True))
        kwargs.pop("use_token_scaling", None)

        shift_labels, supervised_mask, count = count_buf.prepare(labels, shift_labels, ignore_index)
        tied_slot: list[torch.Tensor | None] | None = None
        if (
            embed_state is not None
            and embed_module is not None
            and input_ids is not None
            and inputs_embeds is None
            and torch.is_grad_enabled()
            and self.lm_head.weight.requires_grad
            and self.lm_head.weight is embed_module.weight
            and not _has_module_hooks(embed_module)
        ):
            tied_slot = [None]
            embed_state.active_slot = tied_slot
            embed_state.armed = False

        use_return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **{cache_name: cache},
                **kwargs,
            )
        finally:
            if embed_state is not None and tied_slot is not None:
                armed = embed_state.armed
                embed_state.active_slot = None
                embed_state.armed = False
                if not armed:
                    tied_slot = None

        hidden_states = outputs.last_hidden_state
        num_supervised = count_buf.finish() if count is None else int(count)

        if hidden_states.dtype not in _SUPPORTED_DTYPES:
            logits = transform.project(self.lm_head, hidden_states)
            loss_kwargs = {"ignore_index": ignore_index}
            if num_items_in_batch is not None:
                loss_kwargs["num_items_in_batch"] = num_items_in_batch
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                shift_labels=shift_labels,
                vocab_size=logits.shape[-1],
                **loss_kwargs,
            )
            if not use_return_dict:
                return (loss, logits, *outputs[1:])
            return LigerCausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=getattr(outputs, cache_name),
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

        loss, token_accuracy = exact_chunked_linear_ce(
            hidden_states,
            self.lm_head.weight,
            bias=self.lm_head.bias,
            shift_labels=shift_labels,
            valid_idx=_supervised_indices(hidden_states, shift_labels, supervised_mask, num_supervised, ignore_index),
            num_supervised=num_supervised,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            hidden_scale=transform.hidden_scale,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
            vocab_size=transform.vocab_size,
            return_token_accuracy=return_token_accuracy,
            tied_slot=tied_slot if hidden_states.is_cuda else None,
        )

        if not use_return_dict:
            output = (loss, None, *outputs[1:])
            return output + (token_accuracy,) if token_accuracy is not None else output

        return LigerCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            token_accuracy=token_accuracy,
        )

    return exact_chunked_head_forward


def install_exact_chunked_head_loss(model: nn.Module) -> bool:
    """Bind the exact chunked head forward on an eligible causal LM instance (and tied-embedding fusion when tied).
    Idempotent."""
    if getattr(model, _INSTALLED_ATTR, False):
        return True
    resolved = _resolve_eligible_model(model)
    if resolved is None:
        return False
    backbone, head, transform = resolved
    cache_name = resolve_cache_name(backbone.forward)
    count_buf = _AsyncCountBuffer()

    embed = embedding_module(model, "input")
    embed_state: _TiedEmbedState | None = None
    tied = False
    if _is_plain_tied_embedding(embed, head):
        embed_state = _TiedEmbedState()
        _install_tied_embedding_forward(embed, embed_state)
        tied = True
    else:
        embed = None

    model.forward = MethodType(
        _build_exact_chunked_head_forward(model.forward, cache_name, transform, count_buf, embed, embed_state),
        model,
    )
    setattr(model, _INSTALLED_ATTR, True)
    warm_exact_chunked_head_kernels(model, transform, tied=tied)
    if is_global_main_process():
        logger.info(
            f"Installed exact chunked head loss on {type(model).__name__} (tied_embed_fusion={tied}, {transform})"
        )
    return True
