"""In-process C BFD packer with vectored Arrow IPC stream emission (``HALO_PACK_VECTOR_SINK``).
Plans exact TRL BFD bins in C and writes document token spans directly to Arrow IPC shards via ``writev``,
avoiding the forked pack pool, memfd handoff, and intermediate token-array gathers."""

import concurrent.futures
import contextlib
import ctypes
import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, config
from datasets.utils.py_utils import asdict

from halo.env import DP_COLD_COLLAPSE, PACK_VECTOR_SINK, env_flag
from halo.model_loading.native_build import (
    bind_library,
    build_error_reason,
    c_fields,
    find_native_bundle,
    start_c_library_compile,
)

logger = logging.getLogger(__name__)
_SOURCE = Path(__file__).with_suffix(".c")
_SIGNATURES = {"vector_pack_run": "i:p"}
_STRATEGIES = {"bfd": 0, "bfd_split": 1}
_MAX_SEQ_LENGTH = 65_536
_EOS_MARKER = b"\xff\xff\xff\xff\x00\x00\x00\x00"
_schema_cache: dict[tuple[str, pa.DataType], tuple[bytes, dict]] = {}


@dataclass(frozen=True)
class DirectPackedSplit:
    """A packed split whose Arrow shards, ``state.json``, and ``dataset_info.json`` were written directly to disk."""

    path: str
    split: str
    num_rows: int

    def __len__(self) -> int:
        return self.num_rows


class _ChunkDesc(ctypes.Structure):
    _fields_ = c_fields("values:p offsets:p row_offset:q num_rows:q row_start:q offset_width:i value_width:i")


class _ShardTask(ctypes.Structure):
    _fields_ = c_fields(
        "batch_begin:i batch_end:i partial_path:s final_path:s out_rows:q out_tokens:q status:i err_no:i"
    )


class _PackJob(ctypes.Structure):
    _fields_ = c_fields(
        "chunks:p n_chunks:i total_rows:q seq_length:i batch_rows:i split_overflow:i "
        "offset_width:i value_width:i schema_msg:p schema_msg_len:q tasks:p n_tasks:i"
    )


def _is_list(dtype: pa.DataType) -> bool:
    return pa.types.is_list(dtype) or pa.types.is_large_list(dtype)


def _load_library() -> ctypes.CDLL | None:
    if (compiled := start_vector_pack_sink_compile()) is None:
        return None
    try:
        return bind_library(compiled.result(), _SIGNATURES)
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        logger.warning(f"Packing without vector sink: {build_error_reason('vector_pack_sink.c', exc)}.")
        return None


def _build_schema_msg_and_info(field: pa.Field) -> tuple[bytes, dict]:
    cache_key = (field.name, field.type)
    if (cached := _schema_cache.get(cache_key)) is not None:
        return cached
    seq_len_type = pa.int64() if pa.types.is_large_list(field.type) else pa.int32()
    schema = pa.schema([pa.field(field.name, field.type), pa.field("seq_lengths", pa.list_(seq_len_type))])
    info = asdict(DatasetInfo(features=Features.from_arrow_schema(schema)))
    schema = schema.with_metadata({"huggingface": json.dumps({"info": {"features": info["features"]}})})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, schema):
        pass
    raw = sink.getvalue().to_pybytes()
    if not raw.endswith(_EOS_MARKER):
        raise RuntimeError("pyarrow.ipc.new_stream did not terminate its empty stream with the IPC EOS marker")
    result = (raw[: -len(_EOS_MARKER)], info)
    _schema_cache[cache_key] = result
    return result


def _build_schema_msg(field: pa.Field) -> bytes:
    return _build_schema_msg_and_info(field)[0]


def _balanced_batch_bounds(
    column: pa.ChunkedArray, batch_rows: int, workers: int, seq_length: int, split_overflow: bool
) -> list[int] | None:
    n_batches = -(-len(column) // batch_rows)
    groups = min(n_batches, max(1, workers))
    weights = np.zeros(n_batches, dtype=np.int64)
    row_start = 0
    for chunk in column.chunks:
        if not len(chunk):
            continue
        off_dtype = np.int64 if pa.types.is_large_list(chunk.type) else np.int32
        offsets = np.frombuffer(chunk.buffers()[1], dtype=off_dtype)[chunk.offset : chunk.offset + len(chunk) + 1]
        lens = np.diff(offsets)
        if not split_overflow:
            lens = np.minimum(lens, seq_length)
        batch = row_start // batch_rows
        pos = 0
        while pos < len(lens):
            stop = min((batch + 1) * batch_rows - row_start, len(lens))
            weights[batch] += int(lens[pos:stop].sum())
            pos = stop
            batch += 1
        row_start += len(chunk)
    # TRL's _pack_bfd raises on an all-empty 1,000-row batch; fall back so error behavior matches.
    if not np.all(weights > 0):
        return None
    if groups <= 1:
        return [0, n_batches]
    cumulative = np.cumsum(weights)
    total = int(cumulative[-1])
    bounds = [0]
    for i in range(1, groups):
        cut = int(np.searchsorted(cumulative, total * i / groups, side="right"))
        bounds.append(max(bounds[-1] + 1, min(cut, n_batches - (groups - i))))
    bounds.append(n_batches)
    return bounds


def _build_chunk_descriptors(column: pa.ChunkedArray) -> tuple[ctypes.Array, list]:
    non_empty = [chunk for chunk in column.chunks if len(chunk)]
    descs = (_ChunkDesc * len(non_empty))()
    keepalive: list = []
    row_start = 0
    for index, chunk in enumerate(non_empty):
        off_buf = chunk.buffers()[1]
        values = chunk.values
        val_buf = values.buffers()[1]
        keepalive.extend((chunk, off_buf, values, val_buf))
        ow = 8 if pa.types.is_large_list(chunk.type) else 4
        vw = chunk.type.value_type.bit_width // 8
        val_addr = val_buf.address + values.offset * vw if val_buf is not None else 0
        descs[index] = _ChunkDesc(val_addr, off_buf.address, chunk.offset, len(chunk), row_start, ow, vw)
        row_start += len(chunk)
    return descs, keepalive


def is_vector_pack_sink_enabled() -> bool:
    """Whether ``HALO_PACK_VECTOR_SINK`` is enabled (off by default, or on under ``HALO_DP_COLD_COLLAPSE``)."""
    return env_flag(PACK_VECTOR_SINK, default=env_flag(DP_COLD_COLLAPSE, default=False))


def start_vector_pack_sink_compile() -> concurrent.futures.Future | None:
    """Start compiling ``vector_pack_sink.c`` on a background thread when ``HALO_PACK_VECTOR_SINK`` is on."""
    if not is_vector_pack_sink_enabled():
        return None
    if env_flag(DP_COLD_COLLAPSE, default=False) and (bundled := find_native_bundle("vector_pack_sink")) is not None:
        return bundled
    return start_c_library_compile("vector_pack_sink", [_SOURCE], ("-O1", "-pipe"))


def pack_documents_to_vector_sink(
    documents: Dataset,
    seq_length: int,
    strategy: str,
    folder: str,
    stem: str,
    workers: int,
    batch_rows: int,
    *,
    skip_partial: bool = False,
    create_folder: bool = False,
    on_start: Callable[[], None] | None = None,
) -> list[tuple[str, int]] | None:
    """Pack single-column ``documents`` into Arrow IPC shards via C BFD + ``writev``; returns None if ineligible."""
    if strategy not in _STRATEGIES or not (1 <= seq_length <= _MAX_SEQ_LENGTH) or documents._indices is not None:
        return None
    table = documents.data.table
    if table.num_columns != 1 or not len(table):
        return None
    field = table.schema.field(0)
    column = table.column(0)
    if field.name == "seq_lengths" or not _is_list(field.type):
        return None
    value_type = field.type.value_type
    if not (pa.types.is_integer(value_type) or pa.types.is_floating(value_type)):
        return None
    if column.null_count or any(chunk.values.null_count for chunk in column.chunks):
        return None
    if (library := _load_library()) is None:
        return None

    split_overflow = _STRATEGIES[strategy]
    offset_width = 8 if pa.types.is_large_list(field.type) else 4
    value_width = value_type.bit_width // 8
    bounds = _balanced_batch_bounds(column, batch_rows, workers, seq_length, bool(split_overflow))
    if bounds is None:
        return None
    if on_start is not None:
        on_start()
    if create_folder:
        os.makedirs(folder, exist_ok=True)
    schema_msg = _build_schema_msg(field)
    descs, keepalive = _build_chunk_descriptors(column)
    n_tasks = len(bounds) - 1
    tasks = (_ShardTask * n_tasks)()
    paths: list[tuple[str, str, bytes, bytes]] = []
    pid = os.getpid()
    for index in range(n_tasks):
        final = os.path.join(folder, f"{stem}-{index:05d}-of-{n_tasks:05d}.arrow")
        partial = final if skip_partial else f"{final}.{pid}.partial"
        partial_b, final_b = os.fsencode(partial), os.fsencode(final)
        paths.append((partial, final, partial_b, final_b))
        tasks[index] = _ShardTask(bounds[index], bounds[index + 1], partial_b, final_b)

    schema_buf = ctypes.create_string_buffer(schema_msg, len(schema_msg))
    job = _PackJob(
        ctypes.addressof(descs),
        len(descs),
        len(column),
        seq_length,
        batch_rows,
        split_overflow,
        offset_width,
        value_width,
        ctypes.addressof(schema_buf),
        len(schema_msg),
        ctypes.addressof(tasks),
        n_tasks,
    )
    try:
        rc = library.vector_pack_run(ctypes.byref(job))
        if rc != 0:
            errs = [(i, tasks[i].status, tasks[i].err_no) for i in range(n_tasks) if tasks[i].status != 0]
            raise RuntimeError(f"vector_pack_run failed with status {rc}: {errs}")
        return [(final, int(tasks[i].out_rows)) for i, (_, final, _, _) in enumerate(paths)]
    except BaseException:
        for partial, final, _, _ in paths:
            for leftover in (partial, final):
                with contextlib.suppress(OSError):
                    os.unlink(leftover)
        raise
    finally:
        del keepalive


def pack_documents_to_staged_dir(
    documents: Dataset,
    seq_length: int,
    strategy: str,
    target_dir: str,
    split: str,
    workers: int,
    batch_rows: int,
    *,
    on_start: Callable[[], None] | None = None,
) -> DirectPackedSplit | None:
    """Packs ``documents`` straight into ``target_dir`` as a ``save_to_disk`` split, skipping open/concat/hardlink."""
    written = pack_documents_to_vector_sink(
        documents,
        seq_length,
        strategy,
        target_dir,
        "data",
        workers,
        batch_rows,
        skip_partial=True,
        create_folder=True,
        on_start=on_start,
    )
    if written is None:
        return None
    field = documents.data.table.schema.field(0)
    _, info = _build_schema_msg_and_info(field)
    names = [os.path.basename(path) for path, _ in written]
    total_rows = sum(rows for _, rows in written)
    fingerprint = hashlib.md5(f"{documents._fingerprint}|{strategy}|{seq_length}|{total_rows}".encode()).hexdigest()
    source_format = documents.format
    fmt_type = source_format["type"]
    fmt_cols = (
        None
        if fmt_type is None and not source_format["output_all_columns"]
        else [*source_format["columns"], "seq_lengths"]
    )
    state = {
        "_data_files": [{"filename": name} for name in names],
        "_fingerprint": fingerprint,
        "_format_columns": fmt_cols,
        "_format_kwargs": source_format["format_kwargs"],
        "_format_type": fmt_type,
        "_output_all_columns": source_format["output_all_columns"],
        "_split": None,
    }
    Path(target_dir, config.DATASET_STATE_JSON_FILENAME).write_text(
        json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
    )
    Path(target_dir, config.DATASET_INFO_FILENAME).write_text(
        json.dumps({k: info[k] for k in sorted(info)}, indent=2), encoding="utf-8"
    )
    return DirectPackedSplit(path=target_dir, split=split, num_rows=total_rows)
