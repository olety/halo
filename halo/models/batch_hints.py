"""Tensor-verified host-side batch hints published by async H2D prefetch and consumed by model forwards
to eliminate mid-forward host syncs (``attention_mask.all()``, ``nonzero()``) and redundant placeholder scans.
Tool-safe (stdlib and ``torch`` only)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(slots=True)
class _AllAttendedHint:
    data_ptr: int
    version: int
    shape: tuple[int, ...]
    device: torch.device
    all_attended: bool


@dataclass(slots=True)
class _SupervisedHint:
    data_ptr: int
    version: int
    shape: tuple[int, ...]
    device: torch.device
    count: int
    indices: torch.Tensor | None
    shifted_targets: torch.Tensor | None


@dataclass(slots=True)
class _NoMediaHint:
    data_ptr: int
    version: int
    shape: tuple[int, ...]
    device: torch.device
    media_ids: tuple[int, ...]


_all_attended_hints: dict[int, _AllAttendedHint] = {}
_supervised_hints: dict[int, _SupervisedHint] = {}
_no_media_hints: dict[int, _NoMediaHint] = {}


def register_all_attended(mask: torch.Tensor, all_attended: bool) -> None:
    """Record whether every element of ``mask`` is attended, verified by pointer, version, shape and device."""
    _all_attended_hints[id(mask)] = _AllAttendedHint(
        data_ptr=mask.data_ptr(),
        version=mask._version,
        shape=tuple(mask.shape),
        device=mask.device,
        all_attended=all_attended,
    )


def lookup_all_attended(mask: torch.Tensor | None) -> bool | None:
    """Return the verified ``all_attended`` hint for ``mask``, or ``None`` if absent or stale."""
    if mask is None:
        return None
    hint = _all_attended_hints.get(id(mask))
    if (
        hint is not None
        and hint.data_ptr == mask.data_ptr()
        and hint.version == mask._version
        and hint.shape == tuple(mask.shape)
        and hint.device == mask.device
    ):
        return hint.all_attended
    return None


def register_supervised_indices(
    labels: torch.Tensor,
    count: int,
    indices: torch.Tensor | None,
    shifted_targets: torch.Tensor | None,
) -> None:
    """Record precomputed shifted supervised-position count and optional device index/target tensors for ``labels``."""
    _supervised_hints[id(labels)] = _SupervisedHint(
        data_ptr=labels.data_ptr(),
        version=labels._version,
        shape=tuple(labels.shape),
        device=labels.device,
        count=count,
        indices=indices,
        shifted_targets=shifted_targets,
    )


def lookup_supervised_indices(
    labels: torch.Tensor | None,
) -> tuple[int, torch.Tensor | None, torch.Tensor | None] | None:
    """Return ``(count, indices, shifted_targets)`` for ``labels`` if verified, else ``None``."""
    if labels is None:
        return None
    hint = _supervised_hints.get(id(labels))
    if (
        hint is not None
        and hint.data_ptr == labels.data_ptr()
        and hint.version == labels._version
        and hint.shape == tuple(labels.shape)
        and hint.device == labels.device
    ):
        return hint.count, hint.indices, hint.shifted_targets
    return None


def register_no_media_placeholders(input_ids: torch.Tensor, media_ids: tuple[int, ...]) -> None:
    """Record that ``input_ids`` contains none of ``media_ids``, verified by pointer, version, shape and device."""
    _no_media_hints[id(input_ids)] = _NoMediaHint(
        data_ptr=input_ids.data_ptr(),
        version=input_ids._version,
        shape=tuple(input_ids.shape),
        device=input_ids.device,
        media_ids=media_ids,
    )


def has_no_media_placeholders(input_ids: torch.Tensor | None, media_ids: tuple[int, ...]) -> bool:
    """Return True iff ``input_ids`` was verified to contain none of ``media_ids``."""
    if input_ids is None:
        return False
    hint = _no_media_hints.get(id(input_ids))
    return (
        hint is not None
        and hint.data_ptr == input_ids.data_ptr()
        and hint.version == input_ids._version
        and hint.shape == tuple(input_ids.shape)
        and hint.device == input_ids.device
        and hint.media_ids == media_ids
    )


def clear_batch_hints(batch: Mapping[str, Any] | None = None) -> None:
    """Drop hints for ``batch``'s tensors, or clear every hint table when ``batch`` is ``None``."""
    if batch is None:
        _all_attended_hints.clear()
        _supervised_hints.clear()
        _no_media_hints.clear()
        return
    mask = batch.get("attention_mask")
    if isinstance(mask, torch.Tensor):
        _all_attended_hints.pop(id(mask), None)
    labels = batch.get("labels")
    if isinstance(labels, torch.Tensor):
        _supervised_hints.pop(id(labels), None)
    input_ids = batch.get("input_ids")
    if isinstance(input_ids, torch.Tensor):
        _no_media_hints.pop(id(input_ids), None)
