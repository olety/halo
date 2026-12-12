"""Parallel multi-TU pure-CUDA and minimal-header C++ builder for GptOss's fused extension behind
``HALO_GPTOSS_ASYNC_PRECOMPILE`` (default off). Splits the monolithic source into pure-CUDA ``.cu``
files (zero PyTorch headers) and host ``.cpp`` files compiled concurrently via ninja, with async
background building beside model load and direct warm ``.so`` loading."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib
import importlib.util
import itertools
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from halo.env import data_path, gptoss_lean_build_enabled
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_BUILD_SCHEMA_VERSION = "mtu_v4"
_BUILDER_SOURCE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]

_SHARED_HOST_INLINE_HELPERS: tuple[str, ...] = (
    "host_aligned16",
    "choose_fp8_threads",
    "choose_glu_striped_threads",
    "vec8_block_threads",
    "choose_expert_splits",
    "choose_block_threads",
)

# Partition the 51 __global__ kernels across 4 balanced pure-CUDA TUs (zero PyTorch headers, ~3-4s solo each)
# to match the 4 host .cpp TUs (~5-6s solo each) without oversubscribing CPU cores or L3 cache.
_KERNEL_TU_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "cu_norm_rope_sort",
        (
            "rmsnorm_gemma_fwd_kernel",
            "rmsnorm_gemma_bwd_stage1_kernel",
            "rmsnorm_gemma_fwd_vec_kernel",
            "rmsnorm_gemma_bwd_vec_kernel",
            "rmsnorm_dw_reduce_kernel",
            "rmsnorm_recomp_vec_kernel",
            "rmsnorm_recomp_scalar_kernel",
            "rope_bshd_inplace_kernel",
            "rope_bshd_inplace_vec_kernel",
            "router_topk_softmax_bwd_kernel",
            "router_topk_softmax_fwd_e32_kernel",
            "router_topk_softmax_bwd_e32_kernel",
            "moe_sort_hist_kernel",
            "moe_sort_scan_kernel",
            "moe_sort_scan_checked_kernel",
            "moe_sort_place_kernel",
            "moe_gather_permute_kernel",
            "moe_scatter_permute_kernel",
            "gather_reduce_bwd_kernel",
            "gather_reduce_bwd_vec_kernel",
            "scatter_weight_grad_kernel",
            "segment_bias_grad_1_kernel",
            "segment_bias_grad_2_kernel",
            "tg_build_grouped_meta_kernel",
        ),
    ),
    (
        "cu_moe_glu",
        (
            "bias_gptoss_glu_fwd_kernel",
            "bias_gptoss_glu_fwd_vec_kernel",
            "bias_gptoss_glu_bwd_kernel",
            "bias_gptoss_glu_bwd_fused_kernel",
            "reduce_bias_partials_1_kernel",
            "reduce_bias_partials_2_kernel",
            "gptoss_glu_bwd_striped_kernel",
            "gptoss_glu_bwd_row_fallback_kernel",
        ),
    ),
    (
        "cu_moe_unpermute",
        (
            "bias_weighted_unpermute_fwd_kernel",
            "bias_weighted_unpermute_fwd_vec_kernel",
            "bias_weighted_unpermute_bwd_kernel",
            "bias_weighted_unpermute_bwd_fused_tok_kernel",
            "bias_weighted_unpermute_bwd_striped_kernel",
            "unpermute_bwd_adjoint_tok_kernel",
            "unpermute_bwd_adjoint_row_kernel",
            "segment_weighted_bias_grad_kernel",
        ),
    ),
    (
        "cu_moe_fp8_aux",
        (
            "moe_gather_permute_fp8_kernel",
            "moe_scatter_permute_fp8_kernel",
            "dequant_1x128_fp8_to_bf16_kernel",
            "bias_gptoss_glu_fwd_fp8_kernel",
            "aux_loss_accum_kernel",
            "aux_loss_finalize_kernel",
            "aux_loss_bwd_kernel",
            "aux_loss_v2_accum_e32_kernel",
            "aux_loss_v2_finalize_kernel",
            "aux_loss_v2_bwd_e32_kernel",
            "batched_expert_bincount_kernel",
        ),
    ),
)

_FLOAT_BF16 = ("float", "__nv_bfloat16")
_BOOLS = ("false", "true")
_IDX_TYPES = ("int32_t", "int64_t")
_EID_TYPES = ("uint8_t", "int64_t")
_COUPLED_EID_MAP = (("uint8_t", "int32_t"), ("int64_t", "int64_t"))
_COUPLED_TOK_EID = (("int32_t", "uint8_t"), ("int64_t", "int64_t"))


def _exact_kernel_instantiations() -> dict[str, tuple[tuple[str, ...], ...]]:
    """Return the exact live template instantiations referenced by the GptOss host C++ launchers."""
    inst: dict[str, tuple[tuple[str, ...], ...]] = {
        "rmsnorm_gemma_fwd_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS)),
        "rmsnorm_gemma_fwd_vec_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS)),
        "rmsnorm_gemma_bwd_stage1_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS, _BOOLS)),
        "rmsnorm_gemma_bwd_vec_kernel": tuple(
            (wt, hdr, ndx, ndw)
            for wt in _FLOAT_BF16
            for hdr in _BOOLS
            for ndx, ndw in (("true", "true"), ("true", "false"), ("false", "true"))
        ),
        "rmsnorm_dw_reduce_kernel": tuple((wt,) for wt in _FLOAT_BF16),
        "rmsnorm_recomp_vec_kernel": tuple((wt,) for wt in _FLOAT_BF16),
        "rmsnorm_recomp_scalar_kernel": tuple((wt,) for wt in _FLOAT_BF16),
        "rope_bshd_inplace_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS)),
        "rope_bshd_inplace_vec_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS)),
        "router_topk_softmax_bwd_kernel": tuple((t,) for t in _FLOAT_BF16),
        "router_topk_softmax_fwd_e32_kernel": tuple((t,) for t in _FLOAT_BF16),
        "router_topk_softmax_bwd_e32_kernel": tuple((t,) for t in _FLOAT_BF16),
        "moe_sort_place_kernel": (("int32_t", "uint8_t", "int32_t"), ("int64_t", "int64_t", "int64_t")),
        "moe_gather_permute_kernel": tuple((t,) for t in _IDX_TYPES),
        "moe_gather_permute_fp8_kernel": tuple((t,) for t in _IDX_TYPES),
        "gather_reduce_bwd_kernel": tuple(itertools.product(_BOOLS, _IDX_TYPES)),
        "gather_reduce_bwd_vec_kernel": tuple(itertools.product(_BOOLS, _IDX_TYPES)),
        "segment_bias_grad_1_kernel": tuple((t,) for t in _FLOAT_BF16),
        "segment_bias_grad_2_kernel": tuple((t,) for t in _FLOAT_BF16),
        "segment_weighted_bias_grad_kernel": tuple((t,) for t in _FLOAT_BF16),
        "reduce_bias_partials_1_kernel": tuple((t,) for t in _FLOAT_BF16),
        "reduce_bias_partials_2_kernel": tuple((t,) for t in _FLOAT_BF16),
        "bias_gptoss_glu_fwd_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS, _EID_TYPES)),
        "bias_gptoss_glu_fwd_vec_kernel": tuple(
            (bt, il, hb, et)
            for il in _BOOLS
            for bt, hb in (("__nv_bfloat16", "false"), ("float", "true"), ("__nv_bfloat16", "true"))
            for et in _EID_TYPES
        ),
        "bias_gptoss_glu_bwd_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS)),
        "bias_gptoss_glu_bwd_fused_kernel": tuple(
            (bt, il, hb, nb)
            for il in _BOOLS
            for bt, hb, nb in (
                ("__nv_bfloat16", "false", "false"),
                ("float", "true", "true"),
                ("float", "true", "false"),
                ("__nv_bfloat16", "true", "true"),
                ("__nv_bfloat16", "true", "false"),
            )
        ),
        "bias_gptoss_glu_fwd_fp8_kernel": tuple(itertools.product(_BOOLS, _EID_TYPES)),
        "gptoss_glu_bwd_striped_kernel": tuple(itertools.product(_BOOLS, _BOOLS)),
        "gptoss_glu_bwd_row_fallback_kernel": tuple(itertools.product(_BOOLS, _BOOLS, _EID_TYPES)),
        "bias_weighted_unpermute_fwd_kernel": tuple(
            (bt, hr, et, mt) for bt in _FLOAT_BF16 for hr in _BOOLS for et, mt in _COUPLED_EID_MAP
        ),
        "bias_weighted_unpermute_fwd_vec_kernel": tuple(
            (bt, hr, hb, et, mt)
            for bt, hb in (("__nv_bfloat16", "false"), ("float", "true"), ("__nv_bfloat16", "true"))
            for hr in _BOOLS
            for et, mt in _COUPLED_EID_MAP
        ),
        "bias_weighted_unpermute_bwd_kernel": tuple((t,) for t in _FLOAT_BF16),
        "bias_weighted_unpermute_bwd_fused_tok_kernel": tuple(
            (bt, hb, nw, nbd, atm)
            for bt, hb in (("__nv_bfloat16", "false"), ("float", "true"), ("__nv_bfloat16", "true"))
            for nw, nbd, atm in (
                ("true", "true", "true"),
                ("true", "true", "false"),
                ("true", "false", "true"),
                ("false", "true", "true"),
                ("false", "true", "false"),
                ("false", "false", "true"),
            )
        ),
        "bias_weighted_unpermute_bwd_striped_kernel": tuple(
            (bt, hb, nw, nbd)
            for bt, hb in (("__nv_bfloat16", "false"), ("float", "true"), ("__nv_bfloat16", "true"))
            for nw in _BOOLS
            for nbd in _BOOLS
        ),
        "unpermute_bwd_adjoint_tok_kernel": tuple(itertools.product(_BOOLS, _BOOLS, _EID_TYPES)),
        "unpermute_bwd_adjoint_row_kernel": _COUPLED_TOK_EID,
        "aux_loss_accum_kernel": tuple((t,) for t in _FLOAT_BF16),
        "aux_loss_bwd_kernel": tuple((t,) for t in _FLOAT_BF16),
        "aux_loss_v2_accum_e32_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS)),
        "aux_loss_v2_bwd_e32_kernel": tuple(itertools.product(_FLOAT_BF16, _BOOLS)),
    }
    return inst


_KERNEL_INSTANTIATIONS = _exact_kernel_instantiations()


@dataclass(frozen=True)
class _ExtractedKernel:
    name: str
    template_line: str
    tparams: tuple[tuple[str, str], ...]
    params_raw: str
    param_names: tuple[str, ...]
    body: str
    start: int
    end: int


@dataclass
class _PendingCudaBuild:
    arch_tag: str
    thread: threading.Thread
    module: Any = None
    error: BaseException | None = None
    build_s: float = 0.0
    warm_hit: bool = False


_build_lock = threading.Lock()
_pending_builds: dict[str, _PendingCudaBuild] = {}
_parallel_ext_cache: dict[str, Any] = {}


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth_paren = 0
    depth_angle = 0
    depth_brack = 0
    start = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack -= 1
        elif ch == "," and depth_paren == 0 and depth_angle == 0 and depth_brack == 0:
            part = text[start:i].strip()
            if part:
                parts.append(part)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_template_params(template_line: str) -> tuple[tuple[str, str], ...]:
    if not template_line:
        return ()
    m = re.match(r"^\s*template\s*<(.+)>\s*$", template_line)
    if not m:
        return ()
    out: list[tuple[str, str]] = []
    for item in _split_top_level_commas(m.group(1)):
        tokens = item.split()
        if len(tokens) >= 2:
            out.append((tokens[0], tokens[-1]))
    return tuple(out)


def _extract_param_names(params_raw: str) -> tuple[str, ...]:
    names: list[str] = []
    for raw in _split_top_level_commas(params_raw):
        cleaned = raw.split("=")[0].strip()
        cleaned = re.sub(r"\[[^\]]*\]\s*$", "", cleaned).strip()
        m = re.search(r"([A-Za-z_]\w*)\s*$", cleaned)
        if not m:
            raise ValueError(f"Could not parse CUDA kernel parameter name from {raw!r}")
        names.append(m.group(1))
    return tuple(names)


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end_c = text.find("*/", i + 2)
            i = n if end_c == -1 else end_c + 2
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {open_ch!r} at offset {open_idx}")


def _extract_global_kernels(src: str) -> tuple[list[_ExtractedKernel], str]:
    """Extract all top-level ``__global__ void`` definitions and return ``(kernels, src_without_kernels)``."""
    pattern = re.compile(
        r"(?m)^(?:(template\s*<[^\n>]+>)\s*\n)?__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\("
    )
    kernels: list[_ExtractedKernel] = []
    spans: list[tuple[int, int]] = []
    for match in pattern.finditer(src):
        start = match.start()
        template_line = (match.group(1) or "").strip()
        name = match.group(2)
        paren_open = match.end() - 1
        paren_close = _find_matching_delim(src, paren_open, "(", ")")
        params_raw = src[paren_open + 1 : paren_close].strip()
        brace_open = src.find("{", paren_close + 1)
        if brace_open == -1:
            raise ValueError(f"Kernel {name} missing opening brace")
        brace_close = _find_matching_delim(src, brace_open, "{", "}")
        end = brace_close + 1
        if end < len(src) and src[end] == "\n":
            end += 1
        kernels.append(
            _ExtractedKernel(
                name=name,
                template_line=template_line,
                tparams=_parse_template_params(template_line),
                params_raw=params_raw,
                param_names=_extract_param_names(params_raw),
                body=src[start:end],
                start=start,
                end=end,
            )
        )
        spans.append((start, end))

    chunks: list[str] = []
    cursor = 0
    for s, e in spans:
        chunks.append(src[cursor:s])
        cursor = e
    chunks.append(src[cursor:])
    return kernels, "".join(chunks)


def _rewrite_cuda_launches(code: str, kernel_names: set[str]) -> str:
    """Replace ``kernel[<T>]<<<G, B, S, ST>>>(args)`` with ``launch_kernel[<T>](_as_dim3(G), ..., args)``."""
    names_re = "|".join(sorted(kernel_names, key=len, reverse=True))
    pattern = re.compile(rf"\b({names_re})(\s*<[^\n>]*>)?\s*<<<([^\n]*?)>>>\s*\(")

    def _repl(match: re.Match[str]) -> str:
        kname = match.group(1)
        tmpl = match.group(2) or ""
        cfg = match.group(3)
        parts = _split_top_level_commas(cfg)
        if len(parts) != 4:
            raise ValueError(f"Expected 4 CUDA launch config args for {kname}, got {parts!r}")
        g, b, smem, stream = parts
        return (
            f"launch_{kname}{tmpl}("
            f"halo_gptoss_as_dim3({g}), halo_gptoss_as_dim3({b}), "
            f"static_cast<size_t>({smem}), {stream}, "
        )

    return pattern.sub(_repl, code)


def _render_kernel_launcher_decl(k: _ExtractedKernel) -> str:
    prefix = f"{k.template_line}\n" if k.template_line else ""
    return (
        f"{prefix}void launch_{k.name}(\n"
        f"    dim3 _grid, dim3 _block, size_t _smem, cudaStream_t _stream,\n"
        f"    {k.params_raw}\n"
        f");\n"
    )


def _render_kernel_launcher_def(k: _ExtractedKernel) -> str:
    prefix = f"{k.template_line}\n" if k.template_line else ""
    targ_str = f"<{', '.join(name for _, name in k.tparams)}>" if k.tparams else ""
    args_str = ", ".join(k.param_names)
    lines = [
        k.body.rstrip(),
        "",
        f"{prefix}void launch_{k.name}(",
        "    dim3 _grid, dim3 _block, size_t _smem, cudaStream_t _stream,",
        f"    {k.params_raw}",
        ") {",
        f"    {k.name}{targ_str}<<<_grid, _block, _smem, _stream>>>({args_str});",
        "}",
    ]
    if k.tparams:
        insts = _KERNEL_INSTANTIATIONS.get(k.name)
        if not insts:
            raise ValueError(f"Missing explicit template instantiations for templated CUDA kernel {k.name}")
        for combo in insts:
            if len(combo) != len(k.tparams):
                raise ValueError(f"Template arity mismatch for {k.name}: {combo!r} vs {k.tparams!r}")
            sub_params = k.params_raw
            for (kind, pname), val in zip(k.tparams, combo, strict=True):
                if kind == "typename":
                    sub_params = re.sub(rf"\b{re.escape(pname)}\b", val, sub_params)
            combo_str = ", ".join(combo)
            lines.append(
                f"template void launch_{k.name}<{combo_str}>(dim3, dim3, size_t, cudaStream_t, {sub_params});"
            )
    lines.append("")
    return "\n".join(lines)


def _extract_top_level_block(src: str, marker: str, end_marker: str | None = None) -> str:
    s = src.find(marker)
    if s == -1:
        raise ValueError(f"Marker {marker!r} not found in GptOss CUDA source")
    if end_marker is None:
        return src[s:]
    e = src.find(end_marker, s)
    if e == -1:
        raise ValueError(f"End marker {end_marker!r} not found after {marker!r}")
    return src[s:e]


def _extract_aux_v2_device_part(aux_src: str) -> tuple[str, str]:
    """Split ``AUX_LOSS_V2_CUDA_SRC`` into ``(device_helpers_and_enum, host_functions)`` after kernel removal."""
    marker = "inline std::tuple<at::Tensor, const void*, int32_t> resolve_aux_v2_mask("
    idx = aux_src.find(marker)
    if idx == -1:
        raise ValueError("Could not find resolve_aux_v2_mask in AUX_LOSS_V2_CUDA_SRC")
    return aux_src[:idx], aux_src[idx:]


def _extract_step_fast_host_part(step_src: str) -> str:
    marker = "at::Tensor batched_expert_bincount("
    idx = step_src.find(marker)
    if idx == -1:
        raise ValueError("Could not find batched_expert_bincount in STEP_FAST_CUDA_SRC")
    return step_src[idx:]


def _extract_cpp_signature_decl(src: str, fn_name: str, *, strip_defaults: bool = False) -> str:
    pattern = re.compile(rf"(?m)^(?:inline\s+)?([^\n;{{}}]*?\b{re.escape(fn_name)}\s*\()")
    m = pattern.search(src)
    if not m:
        raise ValueError(f"Could not find definition of {fn_name} for header declaration")
    # Handle multi-line return type (e.g. std::tuple<...\n> fn_name()
    line_start = src.rfind("\n", 0, m.start()) + 1
    scan_start = line_start
    prefix_line = src[line_start : m.start()].strip()
    if prefix_line.startswith(">") or prefix_line == "" or "std::tuple" not in src[line_start : m.end()]:
        # Walk backwards while preceding line is part of return type (not blank, not comment, not closing brace).
        prev_nl = line_start - 1
        while prev_nl > 0:
            pstart = src.rfind("\n", 0, prev_nl) + 1
            pline = src[pstart:prev_nl].strip()
            if not pline or pline.startswith("//") or pline.endswith("}") or pline.endswith(";"):
                break
            scan_start = pstart
            prev_nl = pstart - 1
    paren_open = m.end() - 1
    paren_close = _find_matching_delim(src, paren_open, "(", ")")
    decl = src[scan_start : paren_close + 1].strip()
    decl = re.sub(r"^inline\s+", "", decl)
    if strip_defaults:
        decl = re.sub(r"\s*=\s*true\b", "", decl)
    return decl + ";"


def _extract_inline_function(src: str, fn_name: str) -> str:
    """Extract a complete top-level ``inline`` host helper definition verbatim from ``src``."""
    pattern = re.compile(rf"(?m)^inline\s+[^\n;{{}}]*?\b{re.escape(fn_name)}\s*\(")
    match = pattern.search(src)
    if not match:
        raise ValueError(f"Could not find inline helper {fn_name} in GptOss CUDA source")
    paren_open = match.end() - 1
    paren_close = _find_matching_delim(src, paren_open, "(", ")")
    brace_open = src.find("{", paren_close + 1)
    if brace_open == -1:
        raise ValueError(f"Inline helper {fn_name} missing opening brace")
    brace_close = _find_matching_delim(src, brace_open, "{", "}")
    return src[match.start() : brace_close + 1]


def generate_gptoss_multi_tu_sources(sources: Mapping[str, str], *, lean: bool = False) -> dict[str, str]:
    """Deterministically partition the GptOss CUDA/C++ sources into 4 pure-CUDA ``.cu`` files, 5 ``.cpp``
    files, and 3 internal headers with zero duplicated kernel or helper logic."""
    common_src = sources["common"]
    body_src = sources["body"]
    tg_src = sources["tunable_gemm"]
    step_src = sources["step_fast"]
    aux_v2_src = sources["aux_loss_v2"]
    bindings_src = sources["bindings"]

    # 1. Extract all 51 __global__ kernels from the 4 source blocks.
    k_body, body_no_k = _extract_global_kernels(body_src)
    k_tg, tg_no_k = _extract_global_kernels(tg_src)
    k_step, step_no_k = _extract_global_kernels(step_src)
    k_aux, aux_no_k = _extract_global_kernels(aux_v2_src)
    all_kernels = k_body + k_tg + k_step + k_aux
    by_name = {k.name: k for k in all_kernels}
    all_names = set(by_name)

    # 2. Build shared pure-CUDA header gptoss_device_common.cuh (ZERO PyTorch/ATen headers).
    common_inner = common_src.replace("namespace {", "", 1)
    body_preamble = _extract_top_level_block(body_no_k, "struct alignas(16) Bf16x8", "// =====").strip()
    body_preamble = re.sub(
        r"static bool g_moe_bw_enabled = false;\s*"
        r"void set_moe_bw_enabled\(bool enabled\)\s*\{\s*g_moe_bw_enabled = enabled;\s*\}\s*"
        r"bool get_moe_bw_enabled\(\)\s*\{\s*return g_moe_bw_enabled;\s*\}",
        "",
        body_preamble,
        flags=re.S,
    )
    aux_dev_part, aux_host_part = _extract_aux_v2_device_part(aux_no_k)
    slot_table_m = re.search(r"struct SlotLenTable\s*\{[^}]*\};", step_no_k)
    if not slot_table_m:
        raise ValueError("SlotLenTable not found in STEP_FAST_CUDA_SRC")
    slot_table_def = slot_table_m.group(0)

    enum_aux_m = re.search(r"enum AuxMaskKind\s*:\s*int32_t\s*\{[^}]*\};", aux_dev_part)
    if not enum_aux_m:
        raise ValueError("AuxMaskKind not found in AUX_LOSS_V2_CUDA_SRC")
    enum_aux_def = enum_aux_m.group(0)

    # Extract shared inline host helpers verbatim from body_no_k so none can drift from single-TU.
    shared_host_helpers = {fn: _extract_inline_function(body_no_k, fn) for fn in _SHARED_HOST_INLINE_HELPERS}

    # Strip host-only functions and shared types owned by gptoss_launchers.h so pure .cu files avoid <algorithm>.
    common_dev_only = re.sub(r"constexpr int MAX_LAYERS_BATCH\s*=\s*64;", "", common_inner)
    common_dev_only = re.sub(r"struct ConstPtrTable\s*\{[^}]*\};", "", common_dev_only)
    common_dev_only = re.sub(r"struct MutPtrTable\s*\{[^}]*\};", "", common_dev_only)
    aux_dev_only = re.sub(r"enum AuxMaskKind\s*:\s*int32_t\s*\{[^}]*\};", "", aux_dev_part)
    body_dev_preamble = body_preamble
    for fn in ("host_aligned16", "choose_fp8_threads", "choose_glu_striped_threads"):
        body_dev_preamble = body_dev_preamble.replace(shared_host_helpers[fn], "", 1)

    device_common_cuh = "\n".join(
        [
            "#pragma once",
            '#include "gptoss_launchers.h"',
            "#include <cassert>",
            "#include <climits>",
            "#include <cmath>",
            "#include <type_traits>",
            "",
            "#ifndef CUDA_KERNEL_ASSERT",
            "#define CUDA_KERNEL_ASSERT(cond) assert(cond)",
            "#endif",
            "",
            common_dev_only.strip(),
            "",
            body_dev_preamble.strip(),
            "",
            aux_dev_only.strip(),
            "",
        ]
    )

    # 3. Build gptoss_launchers.h (minimal CUDA runtime header + all 51 launcher declarations).
    launcher_decls = [_render_kernel_launcher_decl(k) for k in all_kernels]
    launchers_h = "\n".join(
        [
            "#pragma once",
            "#include <cuda_bf16.h>",
            "#include <cuda_fp16.h>",
            "#include <cuda_fp8.h>",
            "#include <cuda_runtime.h>",
            "#include <cstdint>",
            "",
            "constexpr int MAX_LAYERS_BATCH = 64;",
            "struct ConstPtrTable { const void* ptrs[MAX_LAYERS_BATCH]; };",
            "struct MutPtrTable { void* ptrs[MAX_LAYERS_BATCH]; };",
            slot_table_def,
            enum_aux_def,
            "",
            "inline dim3 halo_gptoss_as_dim3(dim3 d) { return d; }",
            "inline dim3 halo_gptoss_as_dim3(unsigned int x) { return dim3(x); }",
            "inline dim3 halo_gptoss_as_dim3(int x) { return dim3(static_cast<unsigned int>(x)); }",
            "inline dim3 halo_gptoss_as_dim3(int64_t x) { return dim3(static_cast<unsigned int>(x)); }",
            "inline dim3 halo_gptoss_as_dim3(size_t x) { return dim3(static_cast<unsigned int>(x)); }",
            "",
            *launcher_decls,
        ]
    )

    # 4. Emit the 9 pure-CUDA .cu files.
    files: dict[str, str] = {
        "gptoss_device_common.cuh": device_common_cuh,
        "gptoss_launchers.h": launchers_h,
    }
    assigned: set[str] = set()
    for tu_name, klist in _KERNEL_TU_GROUPS:
        blocks = ['#include "gptoss_device_common.cuh"', '#include "gptoss_launchers.h"', ""]
        for kname in klist:
            if kname in by_name:
                blocks.append(_render_kernel_launcher_def(by_name[kname]))
                assigned.add(kname)
        files[f"{tu_name}.cu"] = "\n".join(blocks)
    unassigned = sorted(all_names - assigned)
    if unassigned:
        extra = "\n".join(_render_kernel_launcher_def(by_name[kname]) for kname in unassigned)
        files["cu_moe_fp8_aux.cu"] += "\n" + extra

    # 5. Split host C++ code across 4 .cpp TUs + bindings.cpp.
    host_start_marker = "// C++ Launch Helpers"
    moe_start_marker = "// Batched Local MoE Forward & Backward"
    moe_mem_marker = "std::vector<at::Tensor> moe_grouped_fwd_mem("
    aux_start_marker = "// Fused Multi-Layer Router Aux Loss Forward & Backward"

    host_attn_section = _extract_top_level_block(body_no_k, host_start_marker, moe_start_marker)
    host_moe_all = _extract_top_level_block(body_no_k, moe_start_marker, aux_start_marker)
    host_aux_norm_section = _extract_top_level_block(body_no_k, aux_start_marker)

    # Partition host_moe_all into std helpers+entry points vs mem helpers+entry points.
    sort_mem_marker = "inline std::tuple<\n    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,\n    std::optional<at::Tensor>\n> launch_moe_sort_and_gather_mem("
    if sort_mem_marker not in host_moe_all:
        # Fallback regex locate
        m_sm = re.search(r"(?m)^inline\s+std::tuple<[^>]+>\s*\n?launch_moe_sort_and_gather_mem\(", host_moe_all)
        if not m_sm:
            raise ValueError("Could not locate launch_moe_sort_and_gather_mem in gpt_oss_block")
        idx_sort_mem = m_sm.start()
    else:
        idx_sort_mem = host_moe_all.find(sort_mem_marker)

    idx_dequant = host_moe_all.find("inline at::Tensor launch_dequant_1x128_fp8_to_bf16(")
    idx_glu_fwd = host_moe_all.find("inline void launch_moe_glu_fwd(")
    idx_glu_fp8 = host_moe_all.find(
        "inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> launch_moe_glu_fwd_fp8("
    )
    idx_unp_fwd = host_moe_all.find("inline void launch_moe_unpermute_fwd(")
    idx_adj = host_moe_all.find("inline void launch_moe_unpermute_bwd_adjoint(")
    idx_moe_grouped = host_moe_all.find("std::vector<at::Tensor> moe_grouped_fwd(")
    idx_moe_mem = host_moe_all.find(moe_mem_marker)
    if (
        min(idx_sort_mem, idx_dequant, idx_glu_fwd, idx_glu_fp8, idx_unp_fwd, idx_adj, idx_moe_grouped, idx_moe_mem)
        < 0
    ):
        raise ValueError("Could not locate expected MoE host section markers in gpt_oss_block")

    moe_std_helpers = (
        host_moe_all[:idx_sort_mem] + host_moe_all[idx_glu_fwd:idx_glu_fp8] + host_moe_all[idx_unp_fwd:idx_adj]
    )
    moe_std_entries = host_moe_all[idx_moe_grouped:idx_moe_mem]
    moe_mem_helpers = (
        host_moe_all[idx_sort_mem:idx_glu_fwd]
        + host_moe_all[idx_glu_fp8:idx_unp_fwd]
        + host_moe_all[idx_adj:idx_moe_grouped]
    )
    moe_mem_entries = host_moe_all[idx_moe_mem:]

    # Remove `inline ` from cross-TU helpers so host_moe_mem.cpp links cleanly to host_moe_std.cpp.
    cross_tu_moe_helpers = (
        "launch_moe_sort_and_gather",
        "launch_moe_glu_fwd",
        "launch_moe_unpermute_fwd",
        "launch_moe_unpermute_bwd",
        "launch_moe_glu_bwd",
        "launch_moe_gather_reduce_bwd",
    )
    for fn in cross_tu_moe_helpers:
        moe_std_helpers = re.sub(
            rf"(?m)^inline\s+([^\n]*?\b{fn}\s*\()",
            r"\1",
            moe_std_helpers,
        )
        moe_std_helpers = re.sub(
            rf"(?m)^inline\s+(std::tuple<[^\n]*>)\s*\n({fn}\s*\()",
            r"\1\n\2",
            moe_std_helpers,
        )

    # Clean host_tunable_gemm.cpp (strip namespace {, export tg_*_2d without inline, export g_tunable_gemm_enabled).
    tg_host = tg_no_k
    tg_host = tg_host.replace("namespace {", "", 1)
    idx_ns_end = tg_host.rfind("}  // namespace")
    if idx_ns_end != -1:
        tg_host = tg_host[:idx_ns_end] + tg_host[idx_ns_end + len("}  // namespace") :]
    tg_host = tg_host.replace("static bool g_tunable_gemm_enabled = false;", "bool g_tunable_gemm_enabled = false;", 1)
    for fn in ("tg_linear_2d", "tg_dgrad_2d", "tg_dgrad_2d_accum", "tg_wgrad_bgrad_2d"):
        tg_host = re.sub(rf"(?m)^inline\s+([^\n]*?\b{fn}\s*\()", r"\1", tg_host)
    tg_host = _rewrite_cuda_launches(tg_host, all_names)

    step_host = _rewrite_cuda_launches(_extract_step_fast_host_part(step_no_k), all_names)
    aux_v2_host = _rewrite_cuda_launches(aux_host_part, all_names)
    host_attn_code = _rewrite_cuda_launches(host_attn_section + "\n" + host_aux_norm_section, all_names)
    host_moe_std_code = _rewrite_cuda_launches(moe_std_helpers + "\n" + moe_std_entries, all_names)
    host_moe_mem_code = _rewrite_cuda_launches(moe_mem_helpers + "\n" + moe_mem_entries, all_names)

    # Build gptoss_bindings_api.h (ultra-lean: <ATen/core/Tensor.h> only, keeps bindings.cpp at ~3.7s!)
    bound_names = re.findall(r'm\.def\("[^"]+",\s*&(\w+)', bindings_src)
    combined_host = (
        tg_host
        + "\n"
        + host_attn_code
        + "\n"
        + aux_v2_host
        + "\n"
        + step_host
        + "\n"
        + host_moe_std_code
        + "\n"
        + host_moe_mem_code
    )
    bound_decls: list[str] = [
        "void set_moe_bw_enabled(bool enabled);",
        "bool get_moe_bw_enabled();",
        "void set_fixed_step_fast_enabled(bool enabled);",
        "bool get_fixed_step_fast_enabled();",
    ]
    already_declared = {
        "set_moe_bw_enabled",
        "get_moe_bw_enabled",
        "set_fixed_step_fast_enabled",
        "get_fixed_step_fast_enabled",
    }
    for fn in bound_names:
        if fn in already_declared:
            continue
        bound_decls.append(_extract_cpp_signature_decl(combined_host, fn, strip_defaults=True))
        already_declared.add(fn)

    bindings_api_h = "\n".join(
        [
            "#pragma once",
            "#include <ATen/core/Tensor.h>",
            "#include <cstdint>",
            "#include <optional>",
            "#include <string>",
            "#include <tuple>",
            "#include <vector>",
            "",
            *bound_decls,
            "",
        ]
    )

    # Build gptoss_host_api.h (shared host inline helpers + extern flags + cross-TU decls).
    cross_decls = [
        _extract_cpp_signature_decl(tg_host, fn)
        for fn in (
            "tg_run_gemm_2d_into",
            "tg_linear_2d",
            "tg_dgrad_2d",
            "tg_dgrad_2d_accum",
            "tg_wgrad_bgrad_2d",
            "tg_grouped_mm",
        )
    ] + [_extract_cpp_signature_decl(host_moe_std_code, fn) for fn in cross_tu_moe_helpers]
    # Avoid parsing the whole generated ATen API in each host compiler. Tensor methods come from
    # Tensor.h (bindings API below); only the free functions used in the host code need op headers.
    aten = "#include <ATen/ATen.h>"
    if lean:
        ops = (
            "_assert_async",
            "_softmax",
            "addmm",
            "empty",
            "empty_like",
            "linalg_vector_norm",
            "mm",
            "sum",
            "topk",
            "zeros",
            "zeros_like",
        )
        aten = "\n".join(f"#include <ATen/ops/{op}.h>" for op in ops)
    host_api_h = "\n".join(
        [
            "#pragma once",
            aten,
            "#include <ATen/Context.h>",
            "#include <ATen/ops/_grouped_mm.h>",
            "#include <ATen/cuda/CUDAContext.h>",
            "#include <c10/cuda/CUDAGuard.h>",
            "#include <c10/cuda/CUDAException.h>",
            "#include <algorithm>",
            "#include <cstdint>",
            "#include <optional>",
            "#include <string>",
            "#include <tuple>",
            "#include <utility>",
            "#include <vector>",
            '#include "gptoss_launchers.h"',
            '#include "gptoss_bindings_api.h"',
            "",
            "extern bool g_moe_bw_enabled;",
            "extern bool g_tunable_gemm_enabled;",
            "extern bool g_fixed_step_fast_enabled;",
            "",
            *(shared_host_helpers[fn] for fn in _SHARED_HOST_INLINE_HELPERS),
            "",
            *cross_decls,
            "",
        ]
    )

    # Remove duplicate choose_block_threads in host_attn_code (now in gptoss_host_api.h).
    host_attn_code = host_attn_code.replace(shared_host_helpers["choose_block_threads"], "", 1)

    files["gptoss_bindings_api.h"] = bindings_api_h
    files["gptoss_host_api.h"] = host_api_h

    files["host_tunable_gemm.cpp"] = "\n".join(
        [
            '#include "gptoss_host_api.h"',
            tg_host,
        ]
    )
    files["host_attn_router.cpp"] = "\n".join(
        [
            "#include <ATen/core/stack.h>",
            "#include <ATen/core/dispatch/Dispatcher.h>",
            '#include "gptoss_host_api.h"',
            "",
            "bool g_moe_bw_enabled = false;",
            "void set_moe_bw_enabled(bool enabled) { g_moe_bw_enabled = enabled; }",
            "bool get_moe_bw_enabled() { return g_moe_bw_enabled; }",
            "bool g_fixed_step_fast_enabled = false;",
            "void set_fixed_step_fast_enabled(bool enabled) { g_fixed_step_fast_enabled = enabled; }",
            "bool get_fixed_step_fast_enabled() { return g_fixed_step_fast_enabled; }",
            "",
            host_attn_code,
            "",
            aux_v2_host,
            "",
            step_host,
        ]
    )
    files["host_moe_std.cpp"] = "\n".join(
        [
            '#include "gptoss_host_api.h"',
            host_moe_std_code,
        ]
    )
    files["host_moe_mem.cpp"] = "\n".join(
        [
            '#include "gptoss_host_api.h"',
            host_moe_mem_code,
        ]
    )

    bindings_body = bindings_src.replace("}  // namespace", "", 1).strip()
    files["bindings.cpp"] = "\n".join(
        [
            "#include <torch/csrc/utils/pybind.h>",
            '#include "gptoss_bindings_api.h"',
            "namespace py = pybind11;",
            "",
            bindings_body,
            "",
        ]
    )
    return files


def _can_split_bindings() -> bool:
    # Four device, four host and three binding objects. Don't pay for two more header parses
    # if they would force a second compiler wave.
    jobs = os.environ.get("MAX_JOBS", "")
    return available_cpu_count() >= 11 and (not jobs.isdigit() or int(jobs) >= 11)


def _split_bindings(files: dict[str, str]) -> None:
    """Parallelize pybind template instantiation, keeping one module and the same registration order."""
    source = files["bindings.cpp"]
    start = source.index("PYBIND11_MODULE(")
    attn = source.index('    m.def("attn_pre_fa_fwd"')
    moe = source.index('    m.def("router_topk_fwd"')
    end = source.rindex("}")
    headers = source[:start]
    declarations = []
    calls = []
    for name, body in (("attn", source[attn:moe]), ("moe", source[moe:end])):
        fn = f"bind_gptoss_{name}"
        signature = f"void {fn}(py::module_& m)"
        files[f"bindings_{name}.cpp"] = f"{headers}{signature} {{\n{body}}}\n"
        declarations.append(signature + ";\n")
        calls.append(f"    {fn}(m);\n")
    files["bindings.cpp"] = headers + "".join(declarations) + source[start:attn] + "".join(calls) + source[end:]


def _writable_jit_dir(tag: str) -> str:
    candidates = [data_path("jit", tag), os.path.join(tempfile.gettempdir(), "halo_jit", tag)]
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            probe = os.path.join(path, ".write_probe")
            with open(probe, "w"):
                pass
            os.unlink(probe)
            return path
        except OSError:
            continue
    return tempfile.mkdtemp(prefix=f"halo_{tag}_")


def _resolve_arch_tag(arch_tag: str | None) -> str:
    if arch_tag is not None:
        return arch_tag
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return f"sm{major}{minor}"
    return "cpu"


def _compute_build_tag(sources: Mapping[str, str], arch_tag: str, *, lean: bool = False, split: bool = False) -> str:
    h = hashlib.sha256()
    if lean:
        h.update(b"per-op-headers")
    if split:
        h.update(b"split-bindings")
    h.update(_BUILD_SCHEMA_VERSION.encode("utf-8"))
    h.update(_BUILDER_SOURCE_SHA.encode("utf-8"))
    h.update(sources["full_src"].encode("utf-8"))
    src_hash = h.hexdigest()[:12]
    cuda_ver = (torch.version.cuda or "none").replace(".", "_")
    torch_ver = torch.__version__.split("+")[0].replace(".", "_")
    return f"gptoss_fast_mtu_{src_hash}_pt{torch_ver}_cu{cuda_ver}_{arch_tag}"


def _load_existing_so(ext_name: str, so_path: str):
    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_if_changed(path: str, content: str) -> None:
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as fh:
                if fh.read() == content:
                    return
        except OSError:
            pass
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)


def _build_or_load_parallel(sources: Mapping[str, str], arch_tag: str) -> tuple[Any, float, bool]:
    """Compile (once, flock-guarded, parallel multi-TU via ninja) or fast-load the cached ``.so``."""
    t0 = time.perf_counter()
    lean = gptoss_lean_build_enabled()
    split = lean and _can_split_bindings()
    tag = _compute_build_tag(sources, arch_tag, lean=lean, split=split)
    ext_name = f"_halo_{tag}"
    build_dir = _writable_jit_dir(tag)
    so_path = os.path.join(build_dir, f"{ext_name}.so")
    lock_path = os.path.join(build_dir, ".build.lock")

    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.isfile(so_path):
                mod = _load_existing_so(ext_name, so_path)
                if mod is not None:
                    return mod, time.perf_counter() - t0, True

            tu_files = generate_gptoss_multi_tu_sources(sources, lean=lean)
            if split:
                _split_bindings(tu_files)
            compile_sources: list[str] = []
            for fname, content in sorted(tu_files.items()):
                fpath = os.path.join(build_dir, fname)
                _write_if_changed(fpath, content)
                if fname.endswith((".cu", ".cpp")):
                    compile_sources.append(fpath)

            if lean:
                # Queue the slow host objects first so a lone C++ compile need not drain the build.
                compile_sources.sort(key=lambda path: path.endswith(".cu"))
            cpp_ext = importlib.import_module("torch.utils.cpp_extension")
            prev_max_jobs = os.environ.get("MAX_JOBS")
            prev_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
            if prev_max_jobs is None:
                os.environ["MAX_JOBS"] = str(max(1, min(len(compile_sources), available_cpu_count())))
            pinned_arch = False
            if arch_tag.startswith("sm") and arch_tag[2:].isdigit():
                digits = arch_tag[2:]
                os.environ["TORCH_CUDA_ARCH_LIST"] = f"{digits[:-1]}.{digits[-1]}"
                pinned_arch = True
            try:
                mod = cpp_ext.load(
                    name=ext_name,
                    sources=compile_sources,
                    build_directory=build_dir,
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
                    extra_cflags=["-O3"],
                    extra_include_paths=[build_dir, "/usr/local/cuda/include"],
                    extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt"],
                    with_cuda=True,
                    verbose=False,
                )
            finally:
                if prev_max_jobs is None:
                    os.environ.pop("MAX_JOBS", None)
                if pinned_arch:
                    if prev_arch_list is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch_list
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    return mod, time.perf_counter() - t0, False


def start_gptoss_cuda_build_async(sources: Mapping[str, str], arch_tag: str | None = None) -> bool:
    """Start the parallel multi-TU GptOss CUDA extension build on a daemon thread. Returns ``True`` if launched."""
    key = _resolve_arch_tag(arch_tag)
    with _build_lock:
        if key in _parallel_ext_cache or key in _pending_builds:
            return False

        def _worker(pending: _PendingCudaBuild) -> None:
            try:
                mod, dt, warm = _build_or_load_parallel(sources, key)
                pending.module = mod
                pending.build_s = dt
                pending.warm_hit = warm
            except BaseException as err:  # noqa: BLE001
                pending.error = err

        pending = _PendingCudaBuild(arch_tag=key, thread=threading.Thread(name=f"halo-gptoss-cuda-{key}", daemon=True))
        worker = threading.Thread(
            target=_worker,
            args=(pending,),
            name=f"halo-gptoss-cuda-{key}",
            daemon=True,
        )
        pending.thread = worker
        _pending_builds[key] = pending
        worker.start()
        return True


def wait_gptoss_cuda_build(arch_tag: str | None = None) -> tuple[Any | None, float, float, bool]:
    """Join any active background CUDA build for ``arch_tag`` and return ``(mod, wait_s, build_s, warm_hit)``."""
    key = _resolve_arch_tag(arch_tag)
    with _build_lock:
        if key in _parallel_ext_cache:
            return _parallel_ext_cache[key], 0.0, 0.0, True
        pending = _pending_builds.get(key)
    if pending is None:
        return None, 0.0, 0.0, False
    t0 = time.perf_counter()
    pending.thread.join()
    wait_s = time.perf_counter() - t0
    with _build_lock:
        _pending_builds.pop(key, None)
        if pending.error is None and pending.module is not None:
            _parallel_ext_cache[key] = pending.module
    if pending.error is not None:
        raise pending.error
    return pending.module, wait_s, pending.build_s, pending.warm_hit


def load_gptoss_cuda_ops_parallel(sources: Mapping[str, str], arch_tag: str | None = None):
    """Return the multi-TU GptOss C++/CUDA extension, joining a background build or building directly."""
    key = _resolve_arch_tag(arch_tag)
    with _build_lock:
        cached = _parallel_ext_cache.get(key)
        if cached is not None:
            return cached
        has_pending = key in _pending_builds
    if has_pending:
        mod, _wait_s, _build_s, _warm = wait_gptoss_cuda_build(key)
        if mod is not None:
            return mod
    mod, _build_s, _warm = _build_or_load_parallel(sources, key)
    with _build_lock:
        _parallel_ext_cache[key] = mod
    return mod


def reset_gptoss_cuda_build_state() -> None:
    """Join any in-flight background CUDA builds and clear process-local extension caches (for tests)."""
    with _build_lock:
        keys = list(_pending_builds)
    for key in keys:
        with contextlib.suppress(Exception):
            wait_gptoss_cuda_build(key)
    with _build_lock:
        _pending_builds.clear()
        _parallel_ext_cache.clear()


__all__ = [
    "generate_gptoss_multi_tu_sources",
    "load_gptoss_cuda_ops_parallel",
    "reset_gptoss_cuda_build_state",
    "start_gptoss_cuda_build_async",
    "wait_gptoss_cuda_build",
]
