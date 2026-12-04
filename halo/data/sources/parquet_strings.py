"""A local parquet file read as ``pq.read_table(path, memory_map=True)`` reads it, with its flat string and binary
columns decoded page by page on several threads by ``parquet_strings.c`` (pyarrow decodes one column chunk on one
thread, and a file of one row group is then one thread's work). Every other column, and a column whose pages or codec
the decoder does not take, is read by pyarrow. The decoder compiles on a thread :func:`start_parquet_strings_build`
starts; without a C compiler every column is pyarrow's."""

import concurrent.futures
import ctypes
import logging
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.env import NATIVE_COMPILE_UNITS, PARQUET_C_DECODER, fast_path_on
from halo.model_loading.native_build import link_shared_library

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).with_suffix(".c")
_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1}
_NARROW_TYPES = (pa.string(), pa.binary())
_WIDE_TYPES = (pa.large_string(), pa.large_binary())
# The most data bytes one array of a narrow type addresses with its int32 offsets.
_NARROW_BYTES = (1 << 31) - 1
_P, _I64, _I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
_SIGNATURES = {
    "pq_scan": (_P, [_P, _I64, _I64, _I32, _I32, _I32, _P, _P]),
    "pq_fill": (_I32, [_P, _P, _I32, _P, _P, _I32]),
    "pq_free": (None, [_P]),
}

# The decoder's build: started once per process, read by every decode.
_build_lock = threading.Lock()
_build: concurrent.futures.Future | None = None


def start_parquet_strings_build() -> None:
    """Starts compiling the decoder on a thread, once per process, so a later read finds it built; nothing where
    ``HALO_PARQUET_C_DECODER`` is off."""
    global _build
    if not fast_path_on(PARQUET_C_DECODER):
        return
    with _build_lock:
        if _build is None:
            _build = concurrent.futures.Future()
            threading.Thread(target=_run_build, args=(_build,), name="parquet-strings-build", daemon=True).start()


class DecodedPastBound(Exception):
    """A read's columns would take more bytes in memory than its bound."""


def read_parquet_table(path: str, threads: int, max_bytes: int | None = None) -> pa.Table:
    """The table ``pq.read_table(path, memory_map=True)`` returns, its flat string and binary columns decoded on up to
    ``threads`` threads; pyarrow's own read where ``HALO_PARQUET_C_DECODER`` is off. With ``max_bytes``, raises
    :class:`DecodedPastBound` before it allocates the row group that would take the decoded columns past it, the
    columns pyarrow reads counted at their uncompressed size (a dictionary page may decode to far more than its
    size on disk)."""
    if not fast_path_on(PARQUET_C_DECODER):
        return pq.read_table(path, memory_map=True)
    start_parquet_strings_build()
    library = _build.result()
    parquet = pq.ParquetFile(path, memory_map=True)
    schema, metadata = parquet.schema_arrow, parquet.metadata
    flat = len(schema) == metadata.num_columns
    targets = [index for index in range(len(schema)) if flat and _decodable(schema.field(index), metadata, index)]
    if library is None or not targets:
        return pq.read_table(path, memory_map=True)
    decoded: dict[int, pa.ChunkedArray] = {}
    take = _byte_budget(max_bytes)
    with pa.memory_map(path) as source:
        whole = source.read_buffer()
        for index in targets:
            column = _decode_column(library, whole, metadata, index, schema.field(index).type, threads, take)
            if column is not None:
                decoded[index] = column
    undecoded = [index for index in range(len(schema)) if index not in decoded]
    groups = range(metadata.num_row_groups)
    take(
        sum(metadata.row_group(group).column(index).total_uncompressed_size for index in undecoded for group in groups)
    )
    rest = [schema.field(index).name for index in undecoded]
    others = pq.read_table(path, columns=rest, memory_map=True) if rest else None
    columns = [decoded[index] if index in decoded else others.column(field.name) for index, field in enumerate(schema)]
    return pa.Table.from_arrays(columns, schema=schema)


def _run_build(build: concurrent.futures.Future) -> None:
    try:
        build.set_result(_compiled_library())
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning(f"Reading parquet string columns with pyarrow alone: the decoder did not build ({exc}).")
        build.set_result(None)


def _compiled_library() -> ctypes.CDLL:
    """``parquet_strings.c`` built with the host's C compiler and loaded, at -O1 where ``HALO_NATIVE_COMPILE_UNITS`` is on
    (the read waits for this compile), else at -O2; raises OSError or CalledProcessError."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler (cc or gcc) on PATH")
    with tempfile.TemporaryDirectory(prefix="halo-parquet-strings-") as directory:
        target, built = str(Path(directory) / "parquet_strings.so"), str(Path(directory) / "parquet_strings.o")
        level = "-O1" if fast_path_on(NATIVE_COMPILE_UNITS) else "-O2"
        command = [compiler, level, "-pipe", "-c", "-fPIC", "-std=c11", "-pthread", "-o", built, str(_SOURCE)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        library = link_shared_library(compiler, [built], target)
    for name, (result, arguments) in _SIGNATURES.items():
        getattr(library, name).restype, getattr(library, name).argtypes = result, arguments
    return library


def _decodable(field: pa.Field, metadata: pq.FileMetaData, index: int) -> bool:
    """A flat byte-array column of string or binary type, at most one definition level, in codecs the decoder reads."""
    leaf = metadata.schema.column(index)
    if leaf.physical_type != "BYTE_ARRAY" or leaf.max_repetition_level != 0 or leaf.max_definition_level > 1:
        return False
    if field.type not in _NARROW_TYPES + _WIDE_TYPES:
        return False
    return all(
        metadata.row_group(group).column(index).compression in _CODECS for group in range(metadata.num_row_groups)
    )


def _byte_budget(max_bytes: int | None) -> Callable[[int], None]:
    """A count of bytes against ``max_bytes`` that raises :class:`DecodedPastBound` once they pass it; no bound
    without ``max_bytes``."""
    left = max_bytes

    def take(size: int) -> None:
        nonlocal left
        if left is not None:
            left -= size
            if left < 0:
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
    """One column, a chunk per row group (several where a narrow type's row group passes :data:`_NARROW_BYTES`), or
    None where the decoder refuses a chunk's pages. Each row group's decoded bytes are counted by ``take`` between the
    scan that sizes them and their allocation."""
    leaf = metadata.schema.column(index)
    chunks = []
    for group in range(metadata.num_row_groups):
        chunk = metadata.row_group(group).column(index)
        start = chunk.data_page_offset
        if chunk.has_dictionary_page and chunk.dictionary_page_offset:
            start = min(start, chunk.dictionary_page_offset)
        if start < 0 or start + chunk.total_compressed_size > whole.size:
            return None
        totals, code = np.zeros(3, np.int64), ctypes.c_int32(0)
        handle = library.pq_scan(
            whole.address + start,
            chunk.total_compressed_size,
            metadata.row_group(group).num_rows,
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
            rows, nulls, size = (int(value) for value in totals)
            wide = kind in _WIDE_TYPES or size > _NARROW_BYTES
            take(size + (rows + 1) * (8 if wide else 4) + ((rows + 7) // 8 if nulls else 0))
            offsets = pa.allocate_buffer((rows + 1) * (8 if wide else 4))
            data = pa.allocate_buffer(size)
            validity = pa.py_buffer(np.zeros((rows + 7) // 8, np.uint8)) if nulls else None
            library.pq_fill(
                handle, offsets.address, int(wide), data.address, validity.address if validity else None, threads
            )
        finally:
            library.pq_free(handle)
        if not wide or kind in _WIDE_TYPES:
            chunks.append(pa.Array.from_buffers(kind, rows, [validity, offsets, data], null_count=nulls))
            continue
        narrow = _narrow_chunks(kind, rows, validity, offsets, data)
        if narrow is None:
            return None
        chunks += narrow
    return pa.chunked_array(chunks, kind)


def _narrow_chunks(
    kind: pa.DataType, rows: int, validity: pa.Buffer | None, offsets: pa.Buffer, data: pa.Buffer
) -> list[pa.Array] | None:
    """A row group decoded with int64 ``offsets`` as consecutive arrays of narrow ``kind``, each of at most
    :data:`_NARROW_BYTES` of ``data``, which they share uncopied; None where one row alone holds more."""
    starts = np.frombuffer(offsets, np.int64)[: rows + 1]
    valid = None
    if validity is not None:
        valid = np.unpackbits(np.frombuffer(validity, np.uint8), count=rows, bitorder="little").astype(bool)
    arrays, first = [], 0
    while first < rows:
        last = int(np.searchsorted(starts, starts[first] + _NARROW_BYTES, side="right")) - 1
        if last == first:
            return None
        base, end = int(starts[first]), int(starts[last])
        bits, nulls = None, 0
        if valid is not None:
            kept = valid[first:last]
            bits, nulls = pa.py_buffer(np.packbits(kept, bitorder="little")), int(kept.size - kept.sum())
        narrow = pa.py_buffer((starts[first : last + 1] - base).astype(np.int32))
        arrays.append(pa.Array.from_buffers(kind, last - first, [bits, narrow, data.slice(base, end - base)], nulls))
        first = last
    return arrays
