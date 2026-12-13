"""FlashAttention backend and shape checks for rectangular sliding-window groups."""

from collections.abc import Callable

import torch

from halo.models.attention.selection import FLASH_MAX_HEAD_DIM, flash_kernel

_FLASH_HEAD_ALIGNMENT = 8
# On SM89 (101 KiB opt-in SMEM), FA3's SM86 local-window kernel above head_dim 192 exceeds shared memory; SM80 (164 KiB)
# and SM90 (227 KiB) fit it. Pure causal (seq_len <= window) fits every SM80+ GPU up to FLASH_MAX_HEAD_DIM.
_LOCAL_WIDE_HEAD_THRESHOLD = 192
_LOCAL_WIDE_MIN_SMEM_BYTES = 160_000

# Keyed by (major, minor) compute capability; None caches an unavailable architecture.
_backend_cache: dict[tuple[int, int], tuple[str, Callable, Callable] | None] = {}


def resolve_flash_sliding_kernels(device: torch.device) -> tuple[str, Callable, Callable] | None:
    """``(impl, dense_fn, varlen_fn)`` on SM80-SM90 CUDA GPUs, or ``None`` elsewhere (including Blackwell, where
    FlexAttention runs SM100-tuned tiles and FA4 rejects head_dim-256 sliding windows)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    cap = torch.cuda.get_device_capability(device)
    if cap in _backend_cache:
        return _backend_cache[cap]
    if cap[0] < 8 or cap[0] >= 10:
        _backend_cache[cap] = None
        return None
    for impl in ("flash_attention_3", "flash_attention_2"):
        try:
            dense_fn = flash_kernel(impl, varlen=False)
            varlen_fn = flash_kernel(impl, varlen=True)
        except ImportError:
            continue
        resolved = (impl, dense_fn, varlen_fn)
        _backend_cache[cap] = resolved
        return resolved
    _backend_cache[cap] = None
    return None


def _supports_local_wide_head(device: torch.device) -> bool:
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin >= _LOCAL_WIDE_MIN_SMEM_BYTES


def supports_flash_sliding_shape(
    device: torch.device, *, head_dim: int, v_head_dim: int, seq_len: int, window: int
) -> bool:
    """Whether the resolved FlashAttention backend runs a sliding-window call of this geometry on ``device``."""
    if not (
        window > 1
        and seq_len > 1
        and head_dim == v_head_dim
        and 0 < head_dim <= FLASH_MAX_HEAD_DIM
        and head_dim % _FLASH_HEAD_ALIGNMENT == 0
    ):
        return False
    if resolve_flash_sliding_kernels(device) is None:
        return False
    if seq_len > window and head_dim > _LOCAL_WIDE_HEAD_THRESHOLD:
        return _supports_local_wide_head(device)
    return True
