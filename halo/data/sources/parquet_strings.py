"""Parallel C decoder for flat Parquet string/binary columns (``HALO_PARQUET_C_DECODER``), with pyarrow fallback."""

import concurrent.futures
import ctypes
import logging
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.env import DATA_PROCESSING_FAST, PARQUET_C_DECODER, env_flag
from halo.model_loading.native_build import bind_library, start_c_library_compile

logger = logging.getLogger(__name__)
_SOURCE = Path(__file__).with_suffix(".c")
_CODECS, _NARROW_BYTES = {"UNCOMPRESSED": 0, "SNAPPY": 1}, (1 << 31) - 1
_NARROW_TYPES, _WIDE_TYPES = (pa.string(), pa.binary()), (pa.large_string(), pa.large_binary())
_UNITS = (
    ("-O0", "-DPQ_UNITS=2"),
    ("-O0", "-DPQ_UNITS=4"),
    ("-O1", "-DPQ_UNITS=8"),
    ("-O1", "-DPQ_UNITS=16"),
    ("-O1", "-DPQ_UNITS=32"),
)
_SIGNATURES = {"pq_scan": "p:pqqiiipp", "pq_fill": "i:ppippi", "pq_free": "v:p"}


def start_parquet_strings_build() -> concurrent.futures.Future | None:
    """Start compiling ``parquet_strings.c`` in five parallel units when ``HALO_PARQUET_C_DECODER`` is on."""
    if not env_flag(PARQUET_C_DECODER, default=True):
        return None
    needs_libgcc = not env_flag(DATA_PROCESSING_FAST, default=False)
    return start_c_library_compile("parquet_strings", [_SOURCE], ("-pipe",), _UNITS, needs_libgcc=needs_libgcc)


class DecodedPastBound(Exception):
    """A read's columns would take more bytes in memory than its bound."""


def _load_library() -> ctypes.CDLL | None:
    if (build := start_parquet_strings_build()) is None:
        return None
    try:
        return bind_library(build.result(), _SIGNATURES)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning(f"Reading parquet string columns with pyarrow alone: the decoder did not build ({exc}).")
        return None


def read_parquet_table(
    path: str,
    threads: int,
    max_bytes: int | None = None,
    columns: Sequence[str] | None = None,
    *,
    parquet: pq.ParquetFile | None = None,
) -> pa.Table:
    """Read ``path`` as ``pq.read_table(..., memory_map=True)``, decoding flat string/binary columns in C."""
    requested = list(columns) if columns is not None else None
    if not env_flag(PARQUET_C_DECODER, default=True) or (library := _load_library()) is None:
        return pq.read_table(path, columns=requested, memory_map=True)
    parquet = parquet if parquet is not None else pq.ParquetFile(path, memory_map=True)
    schema, metadata = parquet.schema_arrow, parquet.metadata
    if requested is not None:
        by_name = {schema.field(i).name: i for i in range(len(schema))}
        if len(set(requested)) != len(requested) or any(name not in by_name for name in requested):
            return pq.read_table(path, columns=requested, memory_map=True)
        selected = [by_name[name] for name in requested]
        out_schema = pa.schema([schema.field(i) for i in selected], metadata=schema.metadata)
    else:
        selected, out_schema = list(range(len(schema))), schema
    flat = len(schema) == metadata.num_columns
    targets = [i for i in selected if flat and _decodable(schema.field(i), metadata, i)]
    if not targets:
        return pq.read_table(path, columns=requested, memory_map=True)
    decoded: dict[int, pa.ChunkedArray] = {}
    take = _byte_budget(max_bytes)
    with pa.memory_map(path) as source:
        whole = source.read_buffer()
        for idx in targets:
            if (
                col := _decode_column(library, whole, metadata, idx, schema.field(idx).type, threads, take)
            ) is not None:
                decoded[idx] = col
    undecoded = [i for i in selected if i not in decoded]
    take(
        sum(
            metadata.row_group(g).column(i).total_uncompressed_size
            for i in undecoded
            for g in range(metadata.num_row_groups)
        )
    )
    others = (
        pq.read_table(path, columns=[schema.field(i).name for i in undecoded], memory_map=True) if undecoded else None
    )
    arrays = [decoded[i] if i in decoded else others.column(schema.field(i).name) for i in selected]
    return pa.Table.from_arrays(arrays, schema=out_schema)


def _decodable(field: pa.Field, metadata: pq.FileMetaData, index: int) -> bool:
    leaf = metadata.schema.column(index)
    return (
        leaf.physical_type == "BYTE_ARRAY"
        and leaf.max_repetition_level == 0
        and leaf.max_definition_level <= 1
        and field.type in _NARROW_TYPES + _WIDE_TYPES
        and all(metadata.row_group(g).column(index).compression in _CODECS for g in range(metadata.num_row_groups))
    )


def _byte_budget(max_bytes: int | None) -> Callable[[int], None]:
    left = max_bytes

    def take(size: int) -> None:
        nonlocal left
        if left is not None and (left := left - size) < 0:
            raise DecodedPastBound(f"its columns would take more than {max_bytes} bytes in memory")

    return take


def _decode_column(
    library: ctypes.CDLL,
    whole: pa.Buffer,
    metadata: pq.FileMetaData,
    index: int,
    kind: pa.DataType,
    threads: int,
    take: Callable[[int], None],
) -> pa.ChunkedArray | None:
    leaf, chunks = metadata.schema.column(index), []
    for g in range(metadata.num_row_groups):
        chunk = metadata.row_group(g).column(index)
        has_dict = chunk.has_dictionary_page and chunk.dictionary_page_offset
        start = min(chunk.data_page_offset, chunk.dictionary_page_offset) if has_dict else chunk.data_page_offset
        if start < 0 or start + chunk.total_compressed_size > whole.size:
            return None
        totals, code = np.zeros(3, np.int64), ctypes.c_int32(0)
        handle = library.pq_scan(
            whole.address + start,
            chunk.total_compressed_size,
            metadata.row_group(g).num_rows,
            _CODECS[chunk.compression],
            leaf.max_definition_level,
            threads,
            totals.ctypes.data,
            ctypes.byref(code),
        )
        if not handle:
            logger.info(
                f"Reading parquet column {leaf.name!r} with pyarrow: the decoder refused it (code {code.value})."
            )
            return None
        try:
            rows, nulls, size = (int(v) for v in totals)
            wide = kind in _WIDE_TYPES or size > _NARROW_BYTES
            take(size + (rows + 1) * (8 if wide else 4) + ((rows + 7) // 8 if nulls else 0))
            offsets, data = pa.allocate_buffer((rows + 1) * (8 if wide else 4)), pa.allocate_buffer(size)
            validity = pa.py_buffer(np.zeros((rows + 7) // 8, np.uint8)) if nulls else None
            val_addr = validity.address if validity else None
            rc = library.pq_fill(handle, offsets.address, int(wide), data.address, val_addr, threads)
        finally:
            library.pq_free(handle)
        if rc != 0:
            logger.info(f"Reading parquet column {leaf.name!r} with pyarrow: the decoder refused it (code {rc}).")
            return None
        if not wide or kind in _WIDE_TYPES:
            chunks.append(pa.Array.from_buffers(kind, rows, [validity, offsets, data], null_count=nulls))
        elif (narrow := _narrow_chunks(kind, rows, validity, offsets, data)) is None:
            return None
        else:
            chunks += narrow
    return pa.chunked_array(chunks, kind)


def _narrow_chunks(
    kind: pa.DataType, rows: int, validity: pa.Buffer | None, offsets: pa.Buffer, data: pa.Buffer
) -> list[pa.Array] | None:
    starts = np.frombuffer(offsets, np.int64)[: rows + 1]
    valid = (
        None
        if validity is None
        else np.unpackbits(np.frombuffer(validity, np.uint8), count=rows, bitorder="little").astype(bool)
    )
    arrays, first = [], 0
    while first < rows:
        if (last := int(np.searchsorted(starts, starts[first] + _NARROW_BYTES, side="right")) - 1) == first:
            return None
        base, end = int(starts[first]), int(starts[last])
        if valid is not None:
            kept = valid[first:last]
            bits, nulls = pa.py_buffer(np.packbits(kept, bitorder="little")), int(kept.size - kept.sum())
        else:
            bits, nulls = None, 0
        narrow = pa.py_buffer((starts[first : last + 1] - base).astype(np.int32))
        arrays.append(pa.Array.from_buffers(kind, last - first, [bits, narrow, data.slice(base, end - base)], nulls))
        first = last
    return arrays
