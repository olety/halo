"""Zero-init multi-threaded safetensors loader for native single-device checkpoints behind
``HALO_NEMOTRON_LAUNCH_FAST`` (default off). Builds a config meta shell with real buffers and streams exact-key
safetensors tensors straight onto the target device, falling back to ``from_pretrained`` on any conversion or layout
mismatch."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import GenerationConfig, PreTrainedModel

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.model_loading.checkpoint_keys import build_key_plan, is_expert_bank_merge, resolve_model_conversions
from halo.models.introspection.param_roles import fp32_pin_matches, fp32_pinned_names

logger = logging.getLogger(__name__)

_SAFE_KWARGS = frozenset(
    {
        "config",
        "dtype",
        "torch_dtype",
        "trust_remote_code",
        "attn_implementation",
        "device_map",
        "revision",
        "local_files_only",
    }
)
_MAX_LOAD_WORKERS = 6


def _resolve_single_device(device_map) -> torch.device | None:
    """Return the single target ``torch.device`` for ``device_map`` (``'cpu'``, ``'cuda:0'``, or ``{'': dev}``),
    or ``None`` if ``device_map`` splits across multiple devices."""
    if device_map is None:
        return torch.device("cpu")
    if isinstance(device_map, (int, str, torch.device)):
        if isinstance(device_map, str) and device_map in ("auto", "balanced", "balanced_low_0", "sequential"):
            return None
        return torch.device(f"cuda:{device_map}" if isinstance(device_map, int) else device_map)
    if isinstance(device_map, dict) and set(device_map) == {""}:
        target = device_map[""]
        if isinstance(target, int):
            return torch.device(f"cuda:{target}")
        if isinstance(target, (str, torch.device)):
            return torch.device(target)
    return None


def _advise_shards(paths: list[str]) -> None:
    fadvise = getattr(os, "posix_fadvise", None)
    willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
    if fadvise is None or willneed is None:
        return
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            fadvise(fd, 0, 0, willneed)
        except OSError:
            pass
        finally:
            os.close(fd)


def _assign_tensor(model: nn.Module, key: str, tensor: torch.Tensor) -> None:
    owner_name, _, attr = key.rpartition(".")
    owner = model.get_submodule(owner_name) if owner_name else model
    old = getattr(owner, attr, None)
    if isinstance(old, nn.Parameter):
        setattr(owner, attr, nn.Parameter(tensor, requires_grad=old.requires_grad))
    elif attr in owner._buffers:
        owner.register_buffer(attr, tensor)
    else:
        setattr(owner, attr, tensor)


def try_fast_safetensors_load(
    model_class,
    model_name_or_path: str,
    **kwargs,
) -> tuple[PreTrainedModel, dict[str, list[str]]] | None:
    """Fast zero-init threaded load for a local plain-safetensors checkpoint whose keys match ``model.state_dict()``
    verbatim (or through 1-to-1 renames / ``MergeModulelist`` expert stacks). Returns ``(model, loading_info)`` on
    hit, or ``None`` to fall back to ``model_class.from_pretrained``."""
    if not os.path.isdir(model_name_or_path):
        return None
    if kwargs.get("state_dict") is not None or kwargs.get("quantization_config") is not None:
        return None
    if not (set(kwargs) <= _SAFE_KWARGS):
        return None
    config = kwargs.get("config")
    if config is None or getattr(config, "auto_map", None) or getattr(config, "quantization_config", None) is not None:
        return None

    target_device = _resolve_single_device(kwargs.get("device_map"))
    if target_device is None:
        return None

    weights = resolve_checkpoint_weights(model_name_or_path)
    if not weights.shard_files or weights.absent_shard_files():
        return None
    weight_map = weights.weight_map
    if not weight_map:
        return None

    dtype = kwargs.get("dtype") or kwargs.get("torch_dtype")
    if not isinstance(dtype, torch.dtype):
        dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, None)
    if not isinstance(dtype, torch.dtype):
        return None

    build_kwargs: dict = {"dtype": dtype}
    if kwargs.get("attn_implementation") is not None:
        build_kwargs["attn_implementation"] = kwargs["attn_implementation"]
    factory = getattr(model_class, "from_config", None)
    if factory is not None:
        build_kwargs["trust_remote_code"] = bool(kwargs.get("trust_remote_code", False))
    else:
        factory = model_class._from_config

    try:
        with init_empty_weights(include_buffers=False):
            model = factory(config, **build_kwargs)
    except Exception:
        return None
    if not isinstance(model, PreTrainedModel):
        return None

    state = model.state_dict(keep_vars=True)
    conversions = resolve_model_conversions(model, add_legacy=True)
    plan = build_key_plan(
        weight_map.keys(),
        state.keys(),
        conversions,
        getattr(model, "base_model_prefix", None),
    )
    bank_groups: dict[str, tuple[list[tuple[str, str]], int]] = {}
    for group in plan.live_groups():
        ops = getattr(group.converter, "operations", ())
        if (
            not is_expert_bank_merge(group.converter)
            or len(group.targets) != 1
            or len(group.converter.source_patterns) != 1
            or len(ops) != 1
            or type(ops[0]).__name__ != "MergeModulelist"
        ):
            return None
        target_key = group.targets[0]
        dim = int(getattr(ops[0], "dim", 0))
        parts = [(dk, weight_map[dk]) for dk, _ in group.parts if dk in weight_map]
        if len(parts) != len(group.parts):
            return None
        bank_groups[target_key] = (parts, dim)
    live_renames = plan.live_renames()

    seen_ids: set[int] = set()
    to_load: list[tuple[str, str, str, torch.Tensor]] = []
    banks_to_load: list[tuple[str, list[tuple[str, str]], int, torch.Tensor]] = []
    tied_aliases: list[str] = []
    for model_key, tensor in state.items():
        tid = id(tensor)
        disk_key = live_renames.get(model_key)
        if disk_key is not None and disk_key in weight_map:
            if tid not in seen_ids:
                seen_ids.add(tid)
                to_load.append((model_key, disk_key, weight_map[disk_key], tensor))
        elif model_key in bank_groups:
            if tid not in seen_ids:
                seen_ids.add(tid)
                parts, dim = bank_groups[model_key]
                banks_to_load.append((model_key, parts, dim, tensor))
        else:
            tied_aliases.append(model_key)

    missing_keys = [key for key in tied_aliases if id(state[key]) not in seen_ids]
    if missing_keys:
        return None

    unique_shards = sorted(
        {sf for _, _, sf, _ in to_load} | {sf for _, parts, _, _ in banks_to_load for _, sf in parts}
    )
    shard_paths = [os.path.join(model_name_or_path, sf) for sf in unique_shards]
    _advise_shards(shard_paths)

    plan_fp32 = set(fp32_pin_matches((name for name, _ in model.named_parameters()), model._get_dtype_plan(dtype)))
    pinned_buffers = fp32_pinned_names(model, include_buffers=True)

    header_handles: dict[str, object] = {}
    try:
        for sf in unique_shards:
            header_handles[sf] = safe_open(os.path.join(model_name_or_path, sf), framework="pt", device="cpu")
        for _, disk_key, sf, live in to_load:
            sl = header_handles[sf].get_slice(disk_key)
            if list(sl.get_shape()) != list(live.shape):
                return None
            if sl.get_dtype() in ("F8_E4M3", "F8_E5M2"):
                return None
        for _, parts, dim, live in banks_to_load:
            live_shape = list(live.shape)
            norm_dim = dim if dim >= 0 else len(live_shape) + dim
            if norm_dim < 0 or norm_dim >= len(live_shape) or len(parts) != live_shape[norm_dim]:
                return None
            expected_part_shape = live_shape[:norm_dim] + live_shape[norm_dim + 1 :]
            for disk_key, sf in parts:
                sl = header_handles[sf].get_slice(disk_key)
                if list(sl.get_shape()) != expected_part_shape:
                    return None
                if sl.get_dtype() in ("F8_E4M3", "F8_E5M2"):
                    return None
    finally:
        header_handles.clear()

    tls = threading.local()

    def _thread_handle(sf: str):
        handles = getattr(tls, "handles", None)
        if handles is None:
            handles = tls.handles = {}
        h = handles.get(sf)
        if h is None:
            h = handles[sf] = safe_open(os.path.join(model_name_or_path, sf), framework="pt", device="cpu")
        return h

    def _target_dtype(model_key: str, live: torch.Tensor, src_dtype: torch.dtype) -> torch.dtype:
        if not src_dtype.is_floating_point:
            return src_dtype
        if isinstance(live, nn.Parameter):
            return torch.float32 if model_key in plan_fp32 else dtype
        if model_key in pinned_buffers:
            return torch.float32
        return src_dtype

    def _read_one(item: tuple[str, str, str, torch.Tensor]) -> tuple[str, torch.Tensor, torch.Tensor]:
        model_key, disk_key, sf, live = item
        return model_key, _thread_handle(sf).get_tensor(disk_key), live

    def _read_bank_part(
        disk_key: str, sf: str, out_buf: torch.Tensor, dim: int, idx: int, target_dt: torch.dtype
    ) -> None:
        part = _thread_handle(sf).get_tensor(disk_key)
        if part.dtype != target_dt:
            part = part.to(dtype=target_dt)
        out_buf.select(dim, idx).copy_(part)

    total_reads = len(to_load) + sum(len(parts) for _, parts, _, _ in banks_to_load)
    n_workers = min(_MAX_LOAD_WORKERS, max(1, total_reads // 8))
    non_blocking = target_device.type == "cuda"
    window = n_workers * 2

    # Pre-reserve one contiguous caching-allocator slab covering medium (10-64 MiB) weights on CUDA so each
    # 19-21 MiB parameter splits cleanly without leaving ~1 MiB unsplit 2 MiB-rounded segment tails.
    if non_blocking:
        medium_bytes = sum(
            live.numel() * dtype.itemsize
            for _, _, _, live in to_load
            if 10 * 1024 * 1024 <= live.numel() * dtype.itemsize <= 64 * 1024 * 1024
        )
        if medium_bytes > 0:
            slab_bytes = min(medium_bytes + 4 * 1024 * 1024, 512 * 1024 * 1024)
            with contextlib.suppress(RuntimeError):
                slab = torch.empty(slab_bytes, dtype=torch.uint8, device=target_device)
                del slab

    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="halo-fast-st") as pool:
        it = iter(to_load)
        pending = []
        for _ in range(window):
            nxt = next(it, None)
            if nxt is None:
                break
            pending.append(pool.submit(_read_one, nxt))
        while pending:
            fut = pending.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(_read_one, nxt))
            key, tensor, live = fut.result()
            target_dt = _target_dtype(key, live, tensor.dtype)
            if tensor.dtype != target_dt:
                tensor = tensor.to(dtype=target_dt)
            if tensor.device != target_device:
                tensor = tensor.to(device=target_device, non_blocking=non_blocking)
            _assign_tensor(model, key, tensor)
            del tensor

        for model_key, parts, dim, live in banks_to_load:
            first_part = _thread_handle(parts[0][1]).get_tensor(parts[0][0])
            target_dt = _target_dtype(model_key, live, first_part.dtype)
            stacked = torch.empty(live.shape, dtype=target_dt, device="cpu")
            first_cast = first_part if first_part.dtype == target_dt else first_part.to(dtype=target_dt)
            stacked.select(dim, 0).copy_(first_cast)
            del first_part, first_cast
            futs = [
                pool.submit(_read_bank_part, dk, sf, stacked, dim, idx, target_dt)
                for idx, (dk, sf) in enumerate(parts[1:], start=1)
            ]
            for fut in futs:
                fut.result()
            if stacked.device != target_device:
                stacked = stacked.to(device=target_device, non_blocking=non_blocking)
            _assign_tensor(model, model_key, stacked)
            del stacked

    for _, module in model.named_modules():
        for attr, buf in list(module._buffers.items()):
            if buf is not None and not buf.is_meta and buf.device != target_device:
                module._buffers[attr] = buf.to(device=target_device, non_blocking=non_blocking)

    if non_blocking:
        torch.cuda.current_stream(target_device).synchronize()

    if getattr(config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    if os.path.isfile(os.path.join(model_name_or_path, "generation_config.json")):
        model.generation_config = GenerationConfig.from_pretrained(model_name_or_path)

    model.eval()
    return model, {"missing_keys": []}
