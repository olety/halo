"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.env import env_flag
from halo.kernels.chunked_softcapped_ce import (
    chunked_softcapped_ce_enabled,
    chunked_softcapped_cross_entropy,
    warm_chunked_softcapped_ce,
)
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.inkling2_frozen_moe import (
    can_use_frozen_moe_ep_layer,
    can_use_frozen_moe_hf_experts,
    fused_frozen_adjoint_moe,
    inkling2_frozen_moe_enabled,
    warm_inkling2_frozen_moe_kernels,
)
from halo.kernels.inkling2_fused import (
    block_attention_residual,
    fused_message_gate,
    inkling2_fast_path_enabled,
    softcapped_swiglu,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcapped_glu import resolve_softcapped_glu
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_fast import (
    is_fast_message_gate,
    try_fast_causal_lm_forward,
    try_fast_decoder_layer_forward,
    try_fast_loop_text_model_forward,
    warm_inkling2_fast_model,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass, patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# ``HALO_INKLING2_COMPILE_LAYERS=1``: each decoder layer's own forward runs compiled (Inductor), so the chains of small
# fp32 operations between its GEMMs run as few fused kernels. Read once, when the patches are applied; the checkpoint
# wrapper and the patched forward's per-call settings stay eager around it.
COMPILE_LAYERS_ENV = "HALO_INKLING2_COMPILE_LAYERS"
# Graphs one layer forward may compile: the layer kinds, the grad modes of a reentrant checkpoint (its first forward
# runs without grad, its recompute with it), the first pass's call without messages and the later passes' with them.
_COMPILE_RECOMPILE_LIMIT = 64

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    if inkling2_fast_path_enabled() and partial_block_states.is_cuda and partial_block_states.dtype != torch.float64:
        return block_attention_residual(block_states, partial_block_states, self.query, float(self.norm.eps))
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    if (
        inkling2_fast_path_enabled()
        and hidden_states.is_cuda
        and hidden_states.dtype != torch.float64
        and is_fast_message_gate(self)
    ):
        return fused_message_gate(
            hidden_states,
            message,
            self.down_proj.weight,
            self.forget_gate_proj.weight,
            self.message_gate_proj.weight,
            float(self.norm.eps),
        )
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if inkling2_fast_path_enabled() and partial_block_states.is_cuda and partial_block_states.dtype != torch.float64:
        ys = block_attention_residual(
            block_states, partial_block_states, self.query[loop_layer_idx], float(self.norm.eps)
        )
        return torch.stack(ys, dim=-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _softcapped_swiglu_forward(upstream):
    """Under ``HALO_INKLING2_FAST_PATH=1``, routes SoftcappedSwiGLU through the fused Triton kernel on CUDA."""

    @functools.wraps(upstream)
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if inkling2_fast_path_enabled() and gate.is_cuda and gate.dtype != torch.float64:
            return softcapped_swiglu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)
        return upstream(self, gate, up)

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _compiled_layer_forward(upstream):
    """Under :data:`COMPILE_LAYERS_ENV`, the layer class's own ``forward`` compiled, else ``upstream``.

    The compiled function is the innermost one under ``upstream``'s wrappers: transformers' checkpointing wrapper,
    which passes through once :func:`patch_layer_forward` puts the outer one around the patch, and the deprecation
    wrapper, whose ``past_key_values`` rename :func:`takes_legacy_cache_names` does on the patch. Both wrappers are one
    code object shared by every layer class, so compiled, the classes' graphs would fill one cache and evict each
    other. A module's integer attributes (each layer's ``layer_idx``) are made dynamic, so the layers of a class share
    one graph instead of compiling one per index."""
    if not env_flag(COMPILE_LAYERS_ENV, False):
        return upstream
    dynamo_config = torch._dynamo.config
    dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, _COMPILE_RECOMPILE_LIMIT)
    dynamo_config.accumulated_recompile_limit = max(
        dynamo_config.accumulated_recompile_limit, 4 * _COMPILE_RECOMPILE_LIMIT
    )
    dynamo_config.allow_unspec_int_on_nn_module = True
    return torch.compile(inspect.unwrap(upstream))


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""
    layer_forward = _compiled_layer_forward(upstream)

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if inkling2_fast_path_enabled() and len(args) in (2, 3):
            fast = try_fast_decoder_layer_forward(
                self,
                args[0],
                args[1],
                messages=args[2] if len(args) == 3 else kwargs.get("messages"),
                attention_mask=kwargs.get("attention_mask"),
                relative_distance=kwargs.get("relative_distance"),
                conv_mask=kwargs.get("conv_mask"),
                cache=kwargs.get("cache"),
                kwargs=kwargs,
            )
            if fast is not None:
                return fast
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        skip_mlp_output = _can_skip_mlp_output_on_recompute(self, kwargs.get("cache"))
        mlp_target = _frozen_moe_target(self) if skip_mlp_output else None
        if mlp_target is not None:
            mlp_target._skip_frozen_moe_output = True
        try:
            return layer_forward(self, *args, **kwargs)
        finally:
            if mlp_target is not None:
                mlp_target._skip_frozen_moe_output = False
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def _loop_text_model_forward(upstream):
    """Under ``HALO_INKLING2_FAST_PATH=1``, routes ``Inkling2LoopTextModel.forward`` through the zero-sync, dynamic-GC,
    optional CUDA-Graph backbone; off by default it is an immediate pass-through."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if inkling2_fast_path_enabled() and not args:
            rest = {
                k: v
                for k, v in kwargs.items()
                if k not in ("input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache")
            }
            if "past_key_values" not in rest:
                fast = try_fast_loop_text_model_forward(
                    self,
                    input_ids=kwargs.get("input_ids"),
                    attention_mask=kwargs.get("attention_mask"),
                    position_ids=kwargs.get("position_ids"),
                    cache=kwargs.get("cache"),
                    inputs_embeds=kwargs.get("inputs_embeds"),
                    use_cache=kwargs.get("use_cache"),
                    kwargs=rest,
                )
                if fast is not None:
                    return fast
        return upstream(self, *args, **kwargs)

    return forward


def _loop_causal_lm_forward(upstream, *, is_conditional_generation: bool):
    """Under ``HALO_INKLING2_FAST_PATH=1`` (and when ``HALO_CHUNKED_SOFTCAPPED_CE`` is off), routes labelled training
    forwards through the fused supervised softcapped CE head; off by default it is an immediate pass-through."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if inkling2_fast_path_enabled() and not chunked_softcapped_ce_enabled() and not args:
            model_kwargs = {k: v for k, v in kwargs.items() if k not in ("labels", "logits_to_keep")}
            fast = try_fast_causal_lm_forward(
                self,
                is_conditional_generation=is_conditional_generation,
                labels=kwargs.get("labels"),
                logits_to_keep=kwargs.get("logits_to_keep", 0),
                model_kwargs=model_kwargs,
                loss_kwargs=kwargs,
            )
            if fast is not None:
                return fast
        return upstream(self, *args, **kwargs)

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_EP_INKLING2_MOE_CLASS_NAMES = frozenset({"EPInkling2MoELayer", "EPInkling2LoopMoELayer"})
_EXPERTS_CLASSES = (inkling2_modeling.Inkling2Experts, inkling2_loop_modeling.Inkling2LoopExperts)
_SHORT_CONV_CLASSES = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)
_CAUSAL_LM_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)
_CONDITIONAL_GEN_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)
_CHUNKED_HEAD_MARKER = "_halo_chunked_softcapped_ce_patched"
_DISALLOWED_LOSS_KWARGS = frozenset({"label_smoothing", "ce_weight", "reduction", "z_loss"})
_FUSED_HEAD_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Latched on each experts module at construction: the fused combine of its softcapped SwiGLU, or None.
_GLU_COMBINE_ATTR = "_halo_softcapped_glu_combine"


@dataclass
class _Inkling2FusedCausalLMOutputWithPast(inkling2_modeling.Inkling2CausalLMOutputWithPast):
    token_accuracy: torch.Tensor | None = None


@dataclass
class _Inkling2LoopFusedCausalLMOutputWithPast(inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast):
    token_accuracy: torch.Tensor | None = None


def _frozen_moe_target(layer: nn.Module) -> nn.Module | None:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return None
    if type(mlp).__name__ in _EP_INKLING2_MOE_CLASS_NAMES:
        return mlp
    experts = getattr(mlp, "experts", None)
    return experts if isinstance(experts, _EXPERTS_CLASSES) else None


def _can_skip_mlp_output_on_recompute(layer: nn.Module, cache) -> bool:
    """Whether this decoder-layer call is a checkpoint recompute whose post-MLP tail is frozen & affine, so no
    backward op reads the numerical value of ``self.mlp(...)``."""
    if not (inkling2_frozen_moe_enabled() and layer.gradient_checkpointing and layer.training and cache is None):
        return False
    scope = active_recompute_scope()
    is_recompute = scope.is_recompute if scope is not None else in_backward_pass()
    if not is_recompute:
        return False
    conv = getattr(layer, "post_mlp_convolution", None)
    if not isinstance(conv, _SHORT_CONV_CLASSES):
        return False
    if (
        layer._forward_hooks
        or layer.mlp._forward_hooks
        or conv._forward_hooks
        or nn.modules.module._global_forward_hooks
    ):
        return False
    return not any(p.requires_grad for p in conv.parameters())


def _recompute_cache_slot(owner: object) -> dict | None:
    scope = active_recompute_scope()
    if scope is not None and scope.grad_enabled:
        return scope.slot(owner, "frozen_moe")
    return None


def _experts_forward(upstream):
    """Fused EP1 frozen-expert adjoint MoE for unwrapped Inkling 2 expert containers when
    ``HALO_INKLING2_FROZEN_MOE`` is enabled; falls back to upstream otherwise."""

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if inkling2_frozen_moe_enabled() and can_use_frozen_moe_hf_experts(self, hidden_states, top_k_index):
            return fused_frozen_adjoint_moe(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.gate_up_proj,
                self.down_proj,
                gate_softcap=float(self.act_fn.gate_softcap.softcap),
                up_softcap=float(self.act_fn.up_softcap.softcap),
                weights_transposed=bool(getattr(self, "is_transposed", False)),
                skip_output=bool(getattr(self, "_skip_frozen_moe_output", False)),
                cache_slot=_recompute_cache_slot(self),
            )
        return upstream(self, hidden_states, top_k_index, top_k_weights)

    forward._inkling2_frozen_moe = True
    return forward


def _wrap_ep_compute_experts(layer: nn.Module) -> bool:
    original = layer._compute_experts
    if getattr(original, "_inkling2_frozen_moe", False):
        return False

    def compute_experts(
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        if inkling2_frozen_moe_enabled() and can_use_frozen_moe_ep_layer(
            layer, tokens, experts, output_dtype, recv_counts
        ):
            return fused_frozen_adjoint_moe(
                tokens,
                experts,
                weights,
                layer.gate_up_proj,
                layer.down_proj,
                gate_softcap=float(layer.act_fn.gate_softcap.softcap),
                up_softcap=float(layer.act_fn.up_softcap.softcap),
                weights_transposed=True,
                skip_output=bool(getattr(layer, "_skip_frozen_moe_output", False)),
                cache_slot=_recompute_cache_slot(layer),
            )
        return original(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    compute_experts._inkling2_frozen_moe = True
    layer._compute_experts = compute_experts
    return True


def _patch_experts_if_enabled(modeling, prefix: str) -> None:
    if not inkling2_frozen_moe_enabled():
        return
    experts_cls = getattr(modeling, f"{prefix}Experts")
    if getattr(experts_cls.forward, "_inkling2_frozen_moe", False):
        return
    upstream = experts_cls.forward
    verify_upstream_parameters(upstream, ("self", "hidden_states", "top_k_index", "top_k_weights"), "_experts_forward")
    patch_layer_forward(experts_cls, _experts_forward(upstream))


def install_inkling2_frozen_moe(model: nn.Module) -> int:
    """Install the fused EP1 frozen-expert adjoint MoE onto every Inkling 2 EP MoE layer of ``model`` and warm its
    Triton binaries on CUDA. No-op unless ``HALO_INKLING2_FROZEN_MOE`` is enabled."""
    if not inkling2_frozen_moe_enabled():
        return 0
    _patch_experts_if_enabled(inkling2_modeling, "Inkling2")
    _patch_experts_if_enabled(inkling2_loop_modeling, "Inkling2Loop")
    installed = 0
    for module in model.modules():
        if type(module).__name__ in _EP_INKLING2_MOE_CLASS_NAMES:
            if _wrap_ep_compute_experts(module):
                installed += 1
            if (
                module.ep_size == 1
                and module.expert_tp_size == 1
                and module.ep_config.use_grouped_gemm
                and hasattr(module, "gate_up_proj")
                and hasattr(module, "down_proj")
                and module.gate_up_proj.is_cuda
                and module.gate_up_proj.dtype == torch.bfloat16
                and hasattr(module.act_fn, "gate_softcap")
                and hasattr(module.act_fn, "up_softcap")
            ):
                warm_inkling2_frozen_moe_kernels(
                    module.experts_per_rank,
                    module.top_k,
                    module.hidden_dim,
                    module.down_proj.shape[1],
                    module.gate_up_proj.device,
                    module.gate_up_proj.dtype,
                    gate_softcap=float(module.act_fn.gate_softcap.softcap),
                    up_softcap=float(module.act_fn.up_softcap.softcap),
                )
        elif (
            isinstance(module, _EXPERTS_CLASSES)
            and module.gate_up_proj.is_cuda
            and module.gate_up_proj.dtype == torch.bfloat16
            and hasattr(module.act_fn, "gate_softcap")
            and hasattr(module.act_fn, "up_softcap")
        ):
            top_k = getattr(getattr(module, "config", None), "num_experts_per_tok", 8)
            warm_inkling2_frozen_moe_kernels(
                module.num_experts,
                top_k,
                module.hidden_dim,
                module.intermediate_dim,
                module.gate_up_proj.device,
                module.gate_up_proj.dtype,
                gate_softcap=float(module.act_fn.gate_softcap.softcap),
                up_softcap=float(module.act_fn.up_softcap.softcap),
            )
    return installed


def _is_fusable_head(model: nn.Module) -> bool:
    head = getattr(model, "lm_head", None)
    softcap = getattr(model, "logit_softcap", None)
    return (
        isinstance(head, nn.Linear)
        and type(head).forward is nn.Linear.forward
        and type(head.weight) in (torch.Tensor, nn.Parameter)
        and head.weight.is_cuda
        and head.weight.dtype in _FUSED_HEAD_DTYPES
        and softcap is not None
        and hasattr(softcap, "softcap")
        and getattr(model, "loss_function", None) is ForCausalLMLoss
    )


def _eager_tail_output(
    model: nn.Module,
    outputs,
    output_cls: type,
    *,
    is_conditional: bool,
    labels,
    shift_labels,
    num_items_in_batch,
    ignore_index: int,
):
    logits = model.logit_softcap(model.lm_head(outputs.last_hidden_state).float())
    loss_kwargs = {"logits": logits, "labels": labels, "vocab_size": logits.shape[-1], "ignore_index": ignore_index}
    if shift_labels is not None:
        loss_kwargs["shift_labels"] = shift_labels
    if num_items_in_batch is not None:
        loss_kwargs["num_items_in_batch"] = num_items_in_batch
    loss = model.loss_function(**loss_kwargs)
    extra = {"image_outputs": outputs.image_outputs, "video_outputs": outputs.video_outputs} if is_conditional else {}
    return output_cls(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
        **extra,
    )


def _score_fused_head(
    model: nn.Module,
    outputs,
    output_cls: type,
    *,
    is_conditional: bool,
    labels,
    shift_labels,
    num_items_in_batch,
    ignore_index: int,
):
    hidden_states = outputs.last_hidden_state
    if not hidden_states.is_cuda or hidden_states.dtype not in _FUSED_HEAD_DTYPES:
        return _eager_tail_output(
            model,
            outputs,
            output_cls,
            is_conditional=is_conditional,
            labels=labels,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
        )
    scored = chunked_softcapped_cross_entropy(
        hidden_states,
        model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        bias=model.lm_head.bias,
        softcap=model.logit_softcap.softcap,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        compute_accuracy=True,
    )
    if scored is None:
        return _eager_tail_output(
            model,
            outputs,
            output_cls,
            is_conditional=is_conditional,
            labels=labels,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
        )
    loss, token_accuracy = scored
    extra = {"image_outputs": outputs.image_outputs, "video_outputs": outputs.video_outputs} if is_conditional else {}
    return output_cls(
        loss=loss,
        logits=None,
        token_accuracy=token_accuracy,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
        **extra,
    )


def _can_use_chunked_head(model: nn.Module, labels, logits_to_keep, kwargs: dict) -> bool:
    if not chunked_softcapped_ce_enabled():
        return False
    skip_logits = kwargs.get("skip_logits")
    if skip_logits is False or (not model.training and skip_logits is not True):
        return False
    if labels is None and kwargs.get("shift_labels") is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    return_dict = kwargs.get("return_dict")
    if not (return_dict if return_dict is not None else getattr(model.config, "return_dict", True)):
        return False
    if any(key in kwargs for key in _DISALLOWED_LOSS_KWARGS):
        return False
    return _is_fusable_head(model)


def _causal_lm_chunked_forward(upstream, output_cls: type):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if not _can_use_chunked_head(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        kwargs.pop("skip_logits", None)
        kwargs.pop("return_token_accuracy", None)
        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        ignore_index = kwargs.pop("ignore_index", LABEL_IGNORE_INDEX)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return _score_fused_head(
            self,
            outputs,
            output_cls,
            is_conditional=False,
            labels=labels,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
        )

    setattr(forward, _CHUNKED_HEAD_MARKER, True)
    return forward


def _conditional_gen_chunked_forward(upstream, output_cls: type):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if not _can_use_chunked_head(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        kwargs.pop("skip_logits", None)
        kwargs.pop("return_token_accuracy", None)
        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        ignore_index = kwargs.pop("ignore_index", LABEL_IGNORE_INDEX)
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        return _score_fused_head(
            self,
            outputs,
            output_cls,
            is_conditional=True,
            labels=labels,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
        )

    setattr(forward, _CHUNKED_HEAD_MARKER, True)
    return forward


def _patch_chunked_head_loss() -> None:
    targets = (
        (
            inkling2_modeling.Inkling2ForCausalLM,
            _Inkling2FusedCausalLMOutputWithPast,
            False,
            _CAUSAL_LM_PARAMETERS,
        ),
        (
            inkling2_modeling.Inkling2ForConditionalGeneration,
            _Inkling2FusedCausalLMOutputWithPast,
            True,
            _CONDITIONAL_GEN_PARAMETERS,
        ),
        (
            inkling2_loop_modeling.Inkling2LoopForCausalLM,
            _Inkling2LoopFusedCausalLMOutputWithPast,
            False,
            _CAUSAL_LM_PARAMETERS,
        ),
        (
            inkling2_loop_modeling.Inkling2LoopForConditionalGeneration,
            _Inkling2LoopFusedCausalLMOutputWithPast,
            True,
            _CONDITIONAL_GEN_PARAMETERS,
        ),
    )
    for model_cls, output_cls, is_conditional, expected_params in targets:
        if getattr(model_cls.forward, _CHUNKED_HEAD_MARKER, False):
            continue
        verify_upstream_parameters(model_cls.forward, expected_params, "_chunked_head_forward")
        builder = _conditional_gen_chunked_forward if is_conditional else _causal_lm_chunked_forward
        patch_layer_forward(model_cls, builder(model_cls.forward, output_cls))
    register_kernel_warmup(warm_chunked_softcapped_ce)


def _experts_init(upstream):
    """Upstream's constructor, then the latch of the module's fused combine, resolved once outside every forward (and
    outside a compiled layer's trace)."""

    @functools.wraps(upstream)
    def init(self, *args, **kwargs):
        upstream(self, *args, **kwargs)
        setattr(self, _GLU_COMBINE_ATTR, resolve_softcapped_glu(self.act_fn))

    init.__wrapped_upstream__ = upstream
    return init


def _experts_apply_gate(upstream):
    """``_apply_gate`` over the packed ``[gate | up]`` projection, as both the grouped and the eager expert paths call
    it: on CUDA the fused softcapped SwiGLU, one kernel each way that reads the halves in place and saves the bf16
    projection for its backward instead of the module's fp32 chain; upstream's module on CPU, under HALO_FUSED_GLU=0,
    on a module built before the patch, for an activation the combine does not reproduce, and inside a compiled
    layer (:data:`COMPILE_LAYERS_ENV`), whose compiler fuses the chain with its neighbours and breaks no graph."""

    @functools.wraps(upstream)
    def apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        combine = self.__dict__.get(_GLU_COMBINE_ATTR)
        if combine is None or not gate_up.is_cuda or not fused_glu_enabled() or torch.compiler.is_compiling():
            return upstream(self, gate_up)
        return combine.packed(gate_up)

    apply_gate.__wrapped_upstream__ = upstream
    return apply_gate


def _patch_experts(experts: type) -> None:
    if hasattr(experts._apply_gate, "__wrapped_upstream__"):
        return
    verify_upstream_parameters(experts._apply_gate, ("self", "gate_up"), "_experts_apply_gate")
    experts.__init__ = _experts_init(experts.__init__)
    experts._apply_gate = _experts_apply_gate(experts._apply_gate)


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    _patch_experts(cls("Experts"))
    _patch_experts_if_enabled(modeling, prefix)
    swiglu_cls = cls("SoftcappedSwiGLU")
    patch_layer_forward(swiglu_cls, _softcapped_swiglu_forward(swiglu_cls.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        text_model = inkling2_loop_modeling.Inkling2LoopTextModel
        patch_layer_forward(text_model, _loop_text_model_forward(text_model.forward))
        causal_lm = inkling2_loop_modeling.Inkling2LoopForCausalLM
        patch_layer_forward(causal_lm, _loop_causal_lm_forward(causal_lm.forward, is_conditional_generation=False))
        cond_gen = inkling2_loop_modeling.Inkling2LoopForConditionalGeneration
        patch_layer_forward(cond_gen, _loop_causal_lm_forward(cond_gen.forward, is_conditional_generation=True))
    _patch_experts_if_enabled(inkling2_modeling, "Inkling2")
    _patch_experts_if_enabled(inkling2_loop_modeling, "Inkling2Loop")
    register_kernel_warmup(warm_inkling2_fast_model)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    if chunked_softcapped_ce_enabled():
        _patch_chunked_head_loss()
