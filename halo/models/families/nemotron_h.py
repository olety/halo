"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan run per group and per document
(Halo's Triton chunk scan on CUDA), its norms on fused kernels, every block's mixer run once per step under reentrant
checkpointing, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream signature fails
loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import env_flag, env_float, nemotron_async_precompile_enabled, nemotron_logit_headroom_enabled
from halo.kernels.gated_rms_norm import gated_rms_norm, warm_gated_rms_norm, warm_rms_norm
from halo.kernels.mamba2_scan.chunk_scan import mamba2_chunk_scan, warm_mamba2_chunk_scan
from halo.kernels.mamba2_scan.forward import resolve_kernel_config_gpu
from halo.kernels.mamba2_scan.pipelined import mamba2_scan_pipelined_enabled, supports_pipelined_scan
from halo.kernels.nemotron_precompile import (
    NemotronTritonConfig,
    is_early_precompile_active,
    start_nemotron_triton_precompile,
    wait_nemotron_triton_precompile,
)
from halo.models.attention.nemotron_fast_attention import apply_nemotron_fast_attention_patches
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.families.nemotron_fast import install_nemotron_fast_path, nemotron_fast_path_enabled
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.nemotron_h_compact_moe import (
    install_nemotron_h_compact_moe,
    is_nemotron_compact_moe_enabled,
    is_nemotron_compact_single_pass_enabled,
)
from halo.models.nemotron_logit_headroom import has_headroom_for_mixer, install_nemotron_logit_headroom
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# A mixer keeps its first-pass graph while the device's allocated memory stays within this share of its total. The rest
# is for the backward's own peak: the loss head, a recomputed layer and the gradients it adds.
_SINGLE_PASS_MEMORY_FRACTION = 0.6
_FUSED_BLOCK_NORM_ENV = "HALO_NEMOTRON_FUSED_BLOCK_NORM"


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _dispatch_document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Halo's Triton chunk scan on CUDA, which resets the state at each ``seq_idx`` document start; elsewhere
    :func:`_document_chunk_scan`."""
    if not hidden_states.is_cuda:
        return _document_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            return_final_states,
            seq_idx,
        )
    return mamba2_chunk_scan(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        seq_idx=seq_idx,
        initial_states=initial_states,
        return_final_states=return_final_states,
    )


def warm_mamba_scan_kernels(model: nn.Module) -> None:
    """Compile the chunk scan for each Mamba mixer geometry of ``model`` on the current CUDA device, so no step
    compiles one. bf16, the compute dtype under autocast and under FSDP2's bf16 policy, and the mixers' own dtypes are
    warmed, for the activations and for ``D`` and ``dt_bias``, as the run dtype is not known here. A state carried in,
    which no training step and no prefill passes, compiles at first use. Rank-local, no collective; a no-op without
    CUDA."""
    if not torch.cuda.is_available():
        return
    fast_bf16 = nemotron_fast_path_enabled()
    mixers = [module for module in model.modules() if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer)]
    if not mixers:
        return
    dtypes = tuple(sorted({torch.bfloat16, *(mixer.in_proj.weight.dtype for mixer in mixers)}, key=str))
    param_dtypes = tuple(sorted({torch.bfloat16, *(p.dtype for m in mixers for p in (m.D, m.dt_bias))}, key=str))
    geometries = {
        (mixer.num_heads, mixer.head_dim, mixer.ssm_state_size, mixer.n_groups, mixer.chunk_size) for mixer in mixers
    }
    device = torch.device("cuda", torch.cuda.current_device())
    if (
        nemotron_async_precompile_enabled()
        and fast_bf16
        and mamba2_scan_pipelined_enabled()
        and all(
            supports_pipelined_scan(
                heads=h,
                head_dim=hd,
                state_size=ss,
                groups=g,
                chunk_size=cs,
                fast_bf16=True,
                dtype=torch.bfloat16,
            )
            for h, hd, ss, g, cs in geometries
        )
    ):
        # Pipelined BF16 scan completely supersedes non-pipelined forward/backward kernels on Nemotron-H. When an
        # entrypoint already launched pruned & local-rank-sharded precompilation, skip re-submitting un-pruned specs.
        if is_early_precompile_active():
            return
        major, minor = torch.cuda.get_device_capability(device)
        sm = major * 10 + minor
        gpu_key = resolve_kernel_config_gpu(device.index)
        hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 2688))
        vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 131072))
        has_conv_bias = any(m.conv1d.bias is not None for m in mixers)
        for heads, head_dim, state_size, groups, chunk_size in sorted(geometries):
            start_nemotron_triton_precompile(
                NemotronTritonConfig(
                    sm=sm,
                    dtype=torch.bfloat16,
                    hidden_size=hidden_size,
                    vocab_size=vocab_size,
                    mamba_heads=heads,
                    mamba_head_dim=head_dim,
                    ssm_state_size=state_size,
                    mamba_groups=groups,
                    chunk_size=chunk_size,
                    has_mamba=True,
                    conv_bias=has_conv_bias,
                    fast_path=True,
                    compact_moe=False,
                    compact_single_pass=is_nemotron_compact_single_pass_enabled(),
                    mamba2_scan_pipelined=True,
                    ep_overlap=False,
                    tunable_gemm=False,
                    sync_graph_opt=False,
                    use_liger_kernel=False,
                    gpu_key=gpu_key,
                    param_dtypes=param_dtypes,
                )
            )
        return
    extra = {"fast_bf16": True} if fast_bf16 else {}
    for heads, head_dim, state_size, groups, chunk_size in sorted(geometries):
        warm_mamba2_chunk_scan(
            device,
            heads=heads,
            head_dim=head_dim,
            state_size=state_size,
            groups=groups,
            chunk_size=chunk_size,
            dtypes=dtypes,
            param_dtypes=param_dtypes,
            include_initial_states=False,
            **extra,
        )


def warm_gated_norm_kernels(model: nn.Module) -> None:
    """Compile the fused gated norm for each Mamba mixer width of ``model`` on the current CUDA device: the scan's fp32
    output in (or bf16 under ``HALO_NEMOTRON_FAST_PATH=1``), the gate and the output in bf16 or the mixers' weight
    dtype, the weight in either or the norm's own dtype. Rank-local, no collective; a no-op without CUDA."""
    if not torch.cuda.is_available():
        return
    fast = nemotron_fast_path_enabled()
    mixers = [module for module in model.modules() if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer)]
    if not mixers:
        return
    if nemotron_async_precompile_enabled() and fast:
        # Gated RMSNorm specs are compiled in parallel with the Mamba/model precompile pool.
        return
    compute_dtypes = {torch.bfloat16, *(mixer.in_proj.weight.dtype for mixer in mixers)}
    weight_dtypes = compute_dtypes | {mixer.norm.weight.dtype for mixer in mixers}
    widths = {(mixer.norm.weight.numel(), mixer.norm.group_size, mixer.in_proj.weight.shape[0]) for mixer in mixers}
    device = torch.device("cuda", torch.cuda.current_device())
    input_dtypes = (torch.bfloat16,) if fast else (torch.float32,)
    extra: dict[str, bool] = {"weight_in_fp32": True} if fast else {}
    if fast and is_nemotron_compact_single_pass_enabled():
        extra["include_emit_y"] = True
    for hidden_size, group_size, projection_size in sorted(widths):
        warm_gated_rms_norm(
            device,
            hidden_size=hidden_size,
            group_size=group_size,
            projection_size=projection_size,
            input_dtypes=input_dtypes,
            gate_dtypes=tuple(sorted(compute_dtypes, key=str)),
            weight_dtypes=tuple(sorted(weight_dtypes, key=str)),
            out_dtypes=tuple(sorted(compute_dtypes, key=str)),
            **extra,
        )


def warm_block_norm_kernels(model: nn.Module) -> None:
    """Compile the fused block norm for each ``NemotronHRMSNorm`` width of ``model`` on the current CUDA device, its input
    and weight in bf16 or the norm's own weight dtype, as the block casts its input to the weight's. Rank-local, no
    collective; a no-op without CUDA or with ``HALO_NEMOTRON_FUSED_BLOCK_NORM`` off."""
    if not torch.cuda.is_available():
        return
    compact_sp = nemotron_fast_path_enabled() and is_nemotron_compact_single_pass_enabled()
    if not compact_sp and (not env_flag(_FUSED_BLOCK_NORM_ENV, True) or nemotron_fast_path_enabled()):
        return
    if nemotron_async_precompile_enabled() and nemotron_fast_path_enabled():
        # Block RMSNorm specs are compiled in parallel with the Mamba/model precompile pool; join only if standalone.
        if not is_early_precompile_active() and not any(
            isinstance(m, nemotron_modeling.NemotronHBlock) for m in model.modules()
        ):
            wait_nemotron_triton_precompile()
        return
    norms = [module for module in model.modules() if isinstance(module, nemotron_modeling.NemotronHRMSNorm)]
    dtypes = tuple(sorted({torch.bfloat16, *(norm.weight.dtype for norm in norms)}, key=str))
    device = torch.device("cuda", torch.cuda.current_device())
    extra = {"include_emit_y": True} if compact_sp else {}
    for hidden_size in sorted({norm.weight.numel() for norm in norms}):
        warm_rms_norm(device, hidden_size=hidden_size, input_dtypes=dtypes, weight_dtypes=dtypes, **extra)


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


class _FirstPassGraph(NamedTuple):
    """A mixer's graph from a reentrant checkpoint's first pass: the detached input it ran on, the output that graph
    ends in, and the output's other members (attention's weights)."""

    input: torch.Tensor
    output: torch.Tensor
    rest: tuple


class _ReplayFirstPass(torch.autograd.Function):
    """The recompute's mixer: the first pass's output, with the first pass's graph run as its backward."""

    @staticmethod
    def forward(ctx, hidden_states, graph):
        ctx.graph = graph
        return graph.output.detach()

    @staticmethod
    def backward(ctx, grad_output):
        graph, ctx.graph = ctx.graph, None
        torch.autograd.backward(graph.output, grad_output)
        return graph.input.grad, None


@functools.cache
def _device_memory(index: int) -> int:
    return torch.cuda.get_device_properties(index).total_memory


def _has_room_for_graph(device: torch.device) -> bool:
    if device.type != "cuda":
        return True
    fraction = env_float("HALO_NEMOTRON_SINGLE_PASS_MEMORY", _SINGLE_PASS_MEMORY_FRACTION)
    return torch.cuda.memory_allocated(device) <= fraction * _device_memory(device.index)


def _run_once_per_step(forward: Callable) -> Callable:
    """``forward`` of a mixer that runs once per step inside a reentrant checkpoint: the first pass, which the
    checkpoint runs without grad, builds the mixer's graph and keeps it in the checkpoint's recompute scope while the
    device has room, and the recompute returns that output, whose backward is the kept graph. The gradients are the
    recompute's, as both passes compute the same forward, and an EP layer's backward runs the same DeepEP calls from
    the first pass's nodes as from its replay nodes. Without room, a scope, or with a cache, the mixer runs as
    upstream's."""

    @functools.wraps(forward)
    def run(self, hidden_states, *args, **kwargs):
        scope = active_recompute_scope()
        if scope is None or not scope.grad_enabled or not self.training or kwargs.get("cache") is not None:
            return forward(self, hidden_states, *args, **kwargs)
        slot = scope.slot(self, "first_pass_graph")
        if scope.is_recompute:
            graph = slot.pop("graph", None)
            if graph is None:
                return forward(self, hidden_states, *args, **kwargs)
            replayed = _ReplayFirstPass.apply(hidden_states, graph)
            return (replayed, *graph.rest) if graph.rest else replayed
        if torch.is_grad_enabled() or not env_flag("HALO_NEMOTRON_SINGLE_PASS", True):
            return forward(self, hidden_states, *args, **kwargs)
        if nemotron_logit_headroom_enabled():
            if not has_headroom_for_mixer(self, hidden_states, include_estimate=True):
                return forward(self, hidden_states, *args, **kwargs)
            with torch.enable_grad():
                graph_input = hidden_states.detach().requires_grad_()
                output = forward(self, graph_input, *args, **kwargs)
            mixed, rest = (output[0], output[1:]) if isinstance(output, tuple) else (output, ())
            rest = tuple(member.detach() if isinstance(member, torch.Tensor) else member for member in rest)
            if has_headroom_for_mixer(self, mixed, include_estimate=False):
                slot["graph"] = _FirstPassGraph(graph_input, mixed, rest)
            mixed = mixed.detach()
            return (mixed, *rest) if isinstance(output, tuple) else mixed
        with torch.enable_grad():
            graph_input = hidden_states.detach().requires_grad_()
            output = forward(self, graph_input, *args, **kwargs)
        mixed, rest = (output[0], output[1:]) if isinstance(output, tuple) else (output, ())
        rest = tuple(member.detach() if isinstance(member, torch.Tensor) else member for member in rest)
        if _has_room_for_graph(mixed.device):
            slot["graph"] = _FirstPassGraph(graph_input, mixed, rest)
        mixed = mixed.detach()
        return (mixed, *rest) if isinstance(output, tuple) else mixed

    return run


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


_mix_once_per_step = _run_once_per_step(nn.Module.__call__)


def _patch_block() -> None:
    """Upstream's block, with its mixer called through :func:`_run_once_per_step`: whichever module the block holds,
    an EP layer after the swap included."""

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, hidden_states, cache=None, attention_mask=None, position_ids=None, use_cache=False, **kwargs):
        residual = hidden_states
        hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
        if self.block_type == "linear_attention":
            hidden_states = _mix_once_per_step(
                self.mixer, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs
            )
        elif self.block_type == "full_attention":
            hidden_states, _ = _mix_once_per_step(
                self.mixer,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        else:
            hidden_states = _mix_once_per_step(self.mixer, hidden_states)
        return residual + hidden_states

    patch_layer_forward(nemotron_modeling.NemotronHBlock, forward)


def _patch_gated_norm() -> None:
    """On CUDA the mixer's gated norm runs as one fused kernel forward and two backward, and returns the gate's dtype,
    the one ``in_proj`` computed in. ``out_proj`` computes in that same dtype, so the mixer's cast before it moves no
    value."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if gate is None or not hidden_states.is_cuda:
            return original_forward(self, hidden_states, gate)
        return gated_rms_norm(
            hidden_states,
            self.weight,
            gate,
            group_size=self.group_size,
            eps=self.variance_epsilon,
            out_dtype=gate.dtype,
        )

    patch_layer_forward(norm_cls, forward)


def _patch_block_norm() -> None:
    """On CUDA each block's ``NemotronHRMSNorm``, and the final one, runs as the fused kernel with the weight in fp32 as
    upstream's: one launch forward and two backward against about eight eager launches each way.
    ``HALO_NEMOTRON_FUSED_BLOCK_NORM=0`` (read per call) runs upstream's eager norm instead."""
    norm_cls = nemotron_modeling.NemotronHRMSNorm
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states):
        if not hidden_states.is_cuda or not env_flag(_FUSED_BLOCK_NORM_ENV, True):
            return original_forward(self, hidden_states)
        return gated_rms_norm(
            hidden_states,
            self.weight,
            group_size=hidden_states.shape[-1],
            eps=self.variance_epsilon,
            out_dtype=hidden_states.dtype,
            weight_in_fp32=True,
        )

    patch_layer_forward(norm_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _dispatch_document_chunk_scan:
        if is_nemotron_compact_moe_enabled():
            install_nemotron_h_compact_moe()
        apply_nemotron_fast_attention_patches()
        if nemotron_fast_path_enabled():
            install_nemotron_fast_path()
        if nemotron_logit_headroom_enabled():
            install_nemotron_logit_headroom()
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHRMSNorm.forward, ("self", "hidden_states"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHBlock.forward,
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        patch,
    )
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _dispatch_document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_block()
    _patch_gated_norm()
    _patch_block_norm()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_nemotron_compact_moe_enabled():
        install_nemotron_h_compact_moe()
    apply_nemotron_fast_attention_patches()
    if nemotron_fast_path_enabled():
        install_nemotron_fast_path()
    if nemotron_logit_headroom_enabled():
        install_nemotron_logit_headroom()
    register_kernel_warmup(warm_mamba_scan_kernels)
    register_kernel_warmup(warm_gated_norm_kernels)
    register_kernel_warmup(warm_block_norm_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its gated and block norms (Triton on CUDA), "
            "its blocks to run each mixer once per step under reentrant checkpointing, its time-step limit, Radio's "
            "lambda1, and PEFT's Mamba target check to admit out_proj"
        )
