"""Runtime native C compilation, symbol binding, Arrow row-view extraction, range partitioning, and output
buffers shared by Halo's C Parquet decoder and BPE encoders."""

import concurrent.futures
import contextlib
import ctypes
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

COMPACT_ID_MAX = (1 << 20) - 2
COMPACT_RANK_MAX = (1 << 24) - 2
_HUGE_PAGE_BYTES = 2 << 20
_RANGES_PER_THREAD, _RANGE_BYTES = 4, 1 << 30
_STATUS_NO_MEMORY = -2
_LINK_FLAGS = ("-shared", "--build-id", "--eh-frame-hdr", "--hash-style=gnu", "-z", "relro")
_FAST_LINK_FLAGS = ("-shared",)
_FAST_COMPILE_FLAGS = ("-pipe", "-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-fno-ident")
_libgcc_archives: dict[str, str] = {}
_libgcc_lock = threading.Lock()
_compiles: dict[tuple, concurrent.futures.Future] = {}
_bundles: dict[str, concurrent.futures.Future] = {}
_compiles_lock = threading.Lock()
_CTYPES = {
    "v": None,
    "p": ctypes.c_void_p,
    "s": ctypes.c_char_p,
    "i": ctypes.c_int32,
    "u": ctypes.c_uint32,
    "q": ctypes.c_int64,
}


def c_fields(spec: str) -> list[tuple[str, Any]]:
    """Builds a ``ctypes.Structure._fields_`` list from ``'name:code ...'`` (codes: p/s/i/u/q)."""
    return [(k, _CTYPES[c]) for item in spec.split() for k, c in [item.split(":")]]


class EncodeOptions(ctypes.Structure):
    """Shared ABI for ``bpe_encode_opts_t`` in ``bpe_runtime.h``."""

    _fields_ = c_fields("eos:p n_eos:q cap:q has_cap:i encode_special_tokens:i text_is_nfc:i")


class RangeOutput(ctypes.Structure):
    """Shared ABI for ``bpe_chunk_out_t`` / ``gemma_chunk_out_t`` row-range output buffers."""

    _fields_ = c_fields(
        "row_begin:q row_end:q ids:p ids_cap:q ids_len:q offsets:p fallback_rows:p fallback_reasons:p "
        "fallback_cap:q n_fallback:q n_empty:q rows_done:q longest_uncut:q has_invalid_utf8:i status:i"
    )


def bind_library(library: ctypes.CDLL, signatures: Mapping[str, str]) -> ctypes.CDLL:
    """Sets ``restype`` and ``argtypes`` on ``library`` from ``{'fn': 'ret:args'}`` type codes."""
    for name, sig in signatures.items():
        ret, args = sig.split(":")
        fn = getattr(library, name)
        fn.restype, fn.argtypes = _CTYPES[ret], [_CTYPES[c] for c in args]
    return library


def build_error_reason(source_name: str, exc: BaseException) -> str:
    """Formats a one-line compile/link failure message for ``source_name``."""
    lines = (getattr(exc, "stderr", None) or "").strip().splitlines()
    return f"{source_name} did not build ({lines[0] if lines else exc})"


def start_c_library_compile(
    name: str, sources: Sequence[Path], flags: Sequence[str] = ("-O3",), units: Sequence[Sequence[str]] = ()
) -> concurrent.futures.Future:
    """Compiles ``sources`` into shared library ``name`` on a daemon thread, cached once per process."""
    key = (name, tuple(map(str, sources)), tuple(flags), tuple(tuple(unit) for unit in units))
    with _compiles_lock:
        if (compiled := _compiles.get(key)) is None:
            compiled = _compiles[key] = concurrent.futures.Future()
            try:
                args = (compiled, *key)
                threading.Thread(target=_run_compile, args=args, name=f"{name}-compile", daemon=True).start()
            except RuntimeError as exc:
                compiled.set_exception(OSError(f"the compile thread of {name} did not start ({exc})"))
        return compiled


def _run_compile(
    compiled: concurrent.futures.Future,
    name: str,
    sources: tuple[str, ...],
    flags: tuple[str, ...],
    units: tuple[tuple[str, ...], ...],
) -> None:
    try:
        compiled.set_result(_compile_library(name, sources, flags, units))
    except (OSError, subprocess.CalledProcessError) as exc:
        compiled.set_exception(exc)
    except Exception as exc:
        compiled.set_exception(OSError(f"the compile of {name} failed ({exc!r})"))


def register_native_bundle(roles: Sequence[str], compiled: concurrent.futures.Future) -> None:
    """Registers ``compiled`` as the bundle serving each role name in ``roles``."""
    with _compiles_lock:
        for role in roles:
            _bundles[role] = compiled


def find_native_bundle(role: str) -> concurrent.futures.Future | None:
    """Returns the registered bundle future serving ``role``, or ``None``."""
    with _compiles_lock:
        return _bundles.get(role)


def start_c_bundle_compile(
    name: str,
    unit_specs: Sequence[tuple[Path, Sequence[str]]],
    *,
    need_libgcc: bool = True,
) -> concurrent.futures.Future:
    """Compiles ``unit_specs`` ``(source, flags)`` in parallel and links one shared library, cached per process."""
    specs = tuple((str(source), tuple(flags)) for source, flags in unit_specs)
    key = ("bundle", name, specs, bool(need_libgcc))
    with _compiles_lock:
        if (compiled := _compiles.get(key)) is None:
            compiled = _compiles[key] = concurrent.futures.Future()
            try:
                args = (compiled, name, specs, bool(need_libgcc))
                threading.Thread(target=_run_bundle_compile, args=args, name=f"{name}-compile", daemon=True).start()
            except RuntimeError as exc:
                compiled.set_exception(OSError(f"the compile thread of {name} did not start ({exc})"))
        return compiled


def _run_bundle_compile(
    compiled: concurrent.futures.Future,
    name: str,
    specs: tuple[tuple[str, tuple[str, ...]], ...],
    need_libgcc: bool,
) -> None:
    try:
        compiled.set_result(_compile_bundle(name, specs, need_libgcc))
    except (OSError, subprocess.CalledProcessError) as exc:
        compiled.set_exception(exc)
    except Exception as exc:
        compiled.set_exception(OSError(f"the compile of {name} failed ({exc!r})"))


def _forget_unfinished_compiles() -> None:
    global _compiles_lock, _libgcc_lock
    _compiles_lock = threading.Lock()
    _libgcc_lock = threading.Lock()
    for key in [k for k, f in _compiles.items() if not f.done()]:
        del _compiles[key]
    for role in [r for r, f in _bundles.items() if not f.done()]:
        del _bundles[role]


os.register_at_fork(after_in_child=_forget_unfinished_compiles)


def _compile_bundle(name: str, specs: tuple[tuple[str, tuple[str, ...]], ...], need_libgcc: bool) -> ctypes.CDLL:
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler (cc or gcc) on PATH")
    with tempfile.TemporaryDirectory(prefix=f"halo-{name}-") as directory:
        target = str(Path(directory) / f"{name}.so")
        objects = [str(Path(directory) / f"{name}-{i}.o") for i in range(len(specs))]
        _run_at_once(
            [compiler, *_FAST_COMPILE_FLAGS, *flags, "-c", "-fPIC", "-std=c11", "-pthread", "-o", obj, src]
            for (src, flags), obj in zip(specs, objects, strict=True)
        )
        return link_shared_library(compiler, objects, target, need_libgcc=need_libgcc, fast=True)


def _compile_library(
    name: str, sources: tuple[str, ...], flags: tuple[str, ...], units: tuple[tuple[str, ...], ...]
) -> ctypes.CDLL:
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler (cc or gcc) on PATH")
    with tempfile.TemporaryDirectory(prefix=f"halo-{name}-") as directory:
        target = str(Path(directory) / f"{name}.so")
        objects = [str(Path(directory) / f"{name}-{i}.o") for i in range(max(1, len(units)))]
        _run_at_once(
            [compiler, *flags, *unit, "-c", "-fPIC", "-std=c11", "-pthread", "-o", obj, *sources]
            for unit, obj in zip(units or [()], objects, strict=True)
        )
        return link_shared_library(compiler, objects, target)


def link_shared_library(
    compiler: str, objects: Sequence[str], target: str, *, need_libgcc: bool = True, fast: bool = False
) -> ctypes.CDLL:
    """Links ``objects`` via ``ld`` + ``libgcc.a`` when available (faster than the compiler driver), else ``compiler``."""
    linker = shutil.which("ld")
    archive = _libgcc_archive(compiler) if need_libgcc else ""
    link_flags = _FAST_LINK_FLAGS if fast else _LINK_FLAGS
    if linker is not None and archive is not None:
        ld_cmd = [linker, *link_flags, "-o", target, *objects, *([archive] if archive else ())]
        if subprocess.run(ld_cmd, capture_output=True).returncode == 0:
            with contextlib.suppress(OSError):
                return ctypes.CDLL(target)
    cmd = [compiler, "-shared", "-pthread", "-o", target, *objects]
    subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace")
    return ctypes.CDLL(target)


def _libgcc_archive(compiler: str) -> str | None:
    if compiler in _libgcc_archives:
        return _libgcc_archives[compiler]
    with _libgcc_lock:
        if compiler not in _libgcc_archives:
            with contextlib.suppress(OSError, subprocess.CalledProcessError):
                asked = subprocess.run(
                    [compiler, "-print-libgcc-file-name"], capture_output=True, text=True, check=True
                )
                if os.path.isfile(path := asked.stdout.strip()):
                    _libgcc_archives[compiler] = path
        return _libgcc_archives.get(compiler)


def _run_at_once(commands: Iterable[list[str]]) -> None:
    processes: list[tuple[list[str], subprocess.Popen]] = []
    try:
        for cmd in commands:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
            processes.append((cmd, proc))
    except OSError:
        for _, proc in processes:
            proc.kill()
            proc.wait()
        raise
    for cmd, proc, out, err in [(c, p, *p.communicate()) for c, p in processes]:
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd, out, err)


def row_ranges(sizes: np.ndarray, threads: int, per_thread: int = 4, max_bytes: int = 1 << 30) -> list[int]:
    """Contiguous row-range bounds of roughly equal byte weight, capped at ``max_bytes`` per range."""
    total = int(sizes.sum())
    parts = max(1, min(max(1, threads), len(sizes)) * per_thread, -(-total // max_bytes))
    cuts = np.searchsorted(np.cumsum(sizes), np.arange(1, parts) * (total / parts), side="right")
    return sorted({0, *cuts.tolist(), len(sizes)})


def column_rows(column: pa.Array | pa.ChunkedArray) -> tuple[np.ndarray, list[pa.Array]]:
    """Non-null, non-empty string views ``(ptr, len)`` into ``column`` chunks, plus those chunks kept alive."""
    chunks = (pa.chunked_array([column]) if isinstance(column, pa.Array) else column).cast(pa.large_string()).chunks
    parts = []
    for chunk in chunks:
        _, offsets_buf, data = chunk.buffers()
        if not len(chunk) or data is None:
            continue
        offsets = np.frombuffer(offsets_buf, np.int64)[chunk.offset : chunk.offset + len(chunk) + 1]
        keep = offsets[1:] > offsets[:-1]
        if chunk.null_count:
            keep &= chunk.is_valid().to_numpy(zero_copy_only=False)
        part = np.empty((int(keep.sum()), 2), np.int64)
        part[:, 0], part[:, 1] = data.address + offsets[:-1][keep], (offsets[1:] - offsets[:-1])[keep]
        parts.append(part)
    return (np.concatenate(parts) if parts else np.empty((0, 2), np.int64)), chunks


def row_texts(rows: np.ndarray) -> list[str]:
    """Decodes ``column_rows`` views as UTF-8 strings; raises ``UnicodeDecodeError`` on invalid UTF-8."""
    return [ctypes.string_at(address, size).decode() for address, size in rows.tolist()]


def id_buffer(count: int) -> np.ndarray:
    """Uninitialised int32 buffer; >= 2 MiB uses Arrow's mimalloc pool to avoid THP compaction stalls."""
    if 4 * count < _HUGE_PAGE_BYTES:
        return np.empty(count, np.int32)
    return np.frombuffer(pa.allocate_buffer(4 * count), np.int32, count)


def peek_tokenizer_json_fields(path: Path, keys: Sequence[str], head_bytes: int = 1 << 20) -> dict[str, Any] | None:
    """Decodes selected top-level JSON fields from the first ``head_bytes`` of ``tokenizer.json`` without parsing vocab."""
    try:
        with path.open("rb") as fh:
            head = fh.read(head_bytes).decode("utf-8", errors="ignore")
    except OSError:
        return None
    fields, decoder = {}, json.JSONDecoder()
    for key in keys:
        if (found := re.search(rf'"{key}"\s*:\s*', head)) is None:
            return None
        try:
            fields[key] = decoder.raw_decode(head, found.end())[0]
        except ValueError:
            return None
    return fields


def pack_added_tokens(
    added: Sequence[dict[str, Any]], flags_spec: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Packs added-token UTF-8 bytes, offsets, int32 ids, and bitmask flags for the C BPE encoders."""
    contents = [token["content"].encode() for token in added]
    flags = [sum(1 << i for i, flag in enumerate(flags_spec) if token.get(flag)) for token in added]
    return (
        np.frombuffer(b"".join(contents) + b"\0", np.uint8),
        np.array([0, *itertools.accumulate(map(len, contents))], np.int32),
        np.array([token["id"] for token in added] or [0], np.int32),
        np.array(flags or [0], np.uint8),
    )


def run_chunk_encode(
    encode_fn: Any,
    model: int,
    rows: np.ndarray,
    eos: list[int],
    cap: int | None,
    threads: int,
    split_special: bool,
    allocate: Callable[[int, type], np.ndarray] | None = None,
    *,
    text_is_nfc: bool = False,
    with_reasons: bool = False,
) -> tuple[list[int], ctypes.Array, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]]:
    """Partitions ``rows`` into ranges, allocates output buffers, and runs C chunk encoding ``encode_fn``."""
    bounds = row_ranges(rows[:, 1] + len(eos), threads, _RANGES_PER_THREAD, _RANGE_BYTES)
    outputs = (RangeOutput * (len(bounds) - 1))()
    buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for index, (first, last) in enumerate(itertools.pairwise(bounds)):
        cap_ids = int(rows[first:last, 1].sum()) + (last - first) * len(eos)
        ids = id_buffer(cap_ids) if allocate is None else allocate(cap_ids, np.int32)
        offsets = np.empty(last - first + 1, np.int32) if allocate is None else allocate(last - first + 1, np.int32)
        fb = np.empty(last - first, np.int64)
        rs = np.empty(last - first, np.uint8) if with_reasons else None
        rs_ptr = rs.ctypes.data if rs is not None else 0
        outputs[index] = RangeOutput(
            first, last, ids.ctypes.data, cap_ids, 0, offsets.ctypes.data, fb.ctypes.data, rs_ptr, last - first
        )
        buffers.append((ids, offsets, fb, rs))
    eos_ids = np.array(eos or [0], np.int32)
    bounded = 0 if cap is None else min(max(cap, -(2**62)), 2**62)
    opts = EncodeOptions(
        eos_ids.ctypes.data, len(eos), bounded, cap is not None, int(bool(split_special)), int(text_is_nfc)
    )
    status = encode_fn(
        model, threads, rows.ctypes.data, ctypes.addressof(opts), ctypes.addressof(outputs), len(outputs)
    )
    if status == _STATUS_NO_MEMORY:
        raise MemoryError("the C encoder could not allocate its workers")
    if status < 0 or any(out.status < 0 for out in outputs):
        raise RuntimeError(f"the C encoder refused a row range (status {status})")
    return bounds, outputs, buffers


def encode_rust_rows(
    encode_batches: Callable[[Any, list[list[str]], int], list[list[list[int]]]],
    tokenizer: Any,
    texts: list[str],
    eos: list[int],
    cap: int | None,
    threads: int,
) -> tuple[list[np.ndarray], int]:
    """Encodes fallback ``texts`` in parallel batches on ``tokenizer``'s Rust backend, applying ``cap`` and ``eos``."""
    step = -(-len(texts) // threads)
    batches = [texts[i : i + step] for i in range(0, len(texts), step)]
    whole = [ids for batch in encode_batches(tokenizer, batches, threads) for ids in batch]
    longest = max((len(ids) for ids in whole), default=0)
    return [np.array((ids if cap is None else ids[:cap]) + eos, np.int32) for ids in whole], longest


def assemble_range_pieces(
    bounds: Sequence[int],
    outputs: ctypes.Array,
    buffers: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    spliced: Mapping[int, np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assembles zero-copy C-encoded range runs interleaved with ``spliced`` fallback rows."""
    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    for (first, last), (rids, roff, _, _), out in zip(itertools.pairwise(bounds), buffers, outputs, strict=True):
        if not out.n_fallback and not out.n_empty:
            pieces.append((rids[: out.ids_len], roff))
            continue
        offsets, start, n_rows = roff[: last - first + 1], 0, last - first
        for row in [*np.flatnonzero(offsets[1:] == offsets[:-1]).tolist(), n_rows]:
            if row > start:
                low = offsets[start]
                pieces.append((rids[low : offsets[row]], offsets[start : row + 1] - low))
            if (ids := spliced.get(first + row) if row < n_rows else None) is not None and len(ids):
                pieces.append((ids, np.array([0, len(ids)], np.int32)))
            start = row + 1
    return pieces
