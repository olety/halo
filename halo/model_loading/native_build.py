"""The native C libraries Halo's encoders build on the host at run time: each library compiled once per process on a
thread of its own, a string column's rows read in place for them, rows split into contiguous ranges of about equal bytes
for the encoders' threads, and the buffers those threads write ids into."""

import concurrent.futures
import contextlib
import ctypes
import mmap
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa

from halo.env import ENCODER_HUGE_PAGES, PARQUET_DIRECT_DECODE, env_flag

# A transparent huge page: an id buffer this large or larger starts on its boundary, advised to the kernel as huge.
_HUGE_PAGE_BYTES = 2 << 20

# The compiler driver's link of a library adds the C runtime's start files (a program's, not a library's), the LTO
# plugin, and a search of a dozen directories for libgcc, libgcc_s, libpthread and libc, whose symbols the loading
# process already holds: most of a small library's link, every step a process or a file. ld links the objects with
# the driver's own output flags and libgcc's archive (helpers such as __cpu_model live only there).
_LINK_FLAGS = ("-shared", "--build-id", "--eh-frame-hdr", "--hash-style=gnu", "-z", "relro")
_libgcc_archives: dict[str, str] = {}

# One compile per (library name, sources, flags, units) in this process, started by start_c_library_compile.
_compiles: dict[
    tuple[str, tuple[str, ...], tuple[str, ...], tuple[tuple[str, ...], ...]], concurrent.futures.Future
] = {}
_compiles_lock = threading.Lock()


def start_c_library_compile(
    name: str, sources: Sequence[Path], flags: Sequence[str] = ("-O3",), units: Sequence[Sequence[str]] = ()
) -> concurrent.futures.Future:
    """Starts compiling ``sources`` with ``flags`` into the shared library ``name`` on a daemon thread, once per
    (name, sources, flags, units) in this process, so a later build finds it compiled. With ``units``, ``sources`` are
    compiled once per unit with that unit's flags added, every unit at once, and the objects linked: the build waits for
    its slowest unit. The future holds the loaded library (built in a temporary directory removed once it is loaded), or
    the compile's OSError or CalledProcessError; any other failure of the compile, or of its thread's start, as an
    OSError, so a caller always gets an answer."""
    key = (name, tuple(map(str, sources)), tuple(flags), tuple(tuple(unit) for unit in units))
    with _compiles_lock:
        compiled = _compiles.get(key)
        if compiled is None:
            compiled = _compiles[key] = concurrent.futures.Future()
            thread = threading.Thread(target=_run_compile, args=(compiled, *key), name=f"{name}-compile", daemon=True)
            try:
                thread.start()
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


def _forget_unfinished_compiles() -> None:
    """In a forked child: no compile thread came along, so a compile still running in the parent is started again here
    by the next caller; a finished one keeps its loaded library."""
    global _compiles_lock
    _compiles_lock = threading.Lock()
    for key in [key for key, compiled in _compiles.items() if not compiled.done()]:
        del _compiles[key]


os.register_at_fork(after_in_child=_forget_unfinished_compiles)


def _compile_library(
    name: str, sources: tuple[str, ...], flags: tuple[str, ...], units: tuple[tuple[str, ...], ...]
) -> ctypes.CDLL:
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler (cc or gcc) on PATH")
    with tempfile.TemporaryDirectory(prefix=f"halo-{name}-") as directory:
        target = str(Path(directory) / f"{name}.so")
        if not units and len(sources) > 1:
            command = [compiler, *flags, "-shared", "-fPIC", "-std=c11", "-pthread", "-o", target, *sources]
            subprocess.run(command, check=True, capture_output=True, text=True, errors="replace")
            return ctypes.CDLL(target)
        objects = [str(Path(directory) / f"{name}-{index}.o") for index in range(max(1, len(units)))]
        _run_at_once(
            [compiler, *flags, *unit, "-c", "-fPIC", "-std=c11", "-pthread", "-o", target_object, *sources]
            for unit, target_object in zip(units or [()], objects, strict=True)
        )
        return link_shared_library(compiler, objects, target)


def link_shared_library(compiler: str, objects: Sequence[str], target: str) -> ctypes.CDLL:
    """``objects`` (built ``-fPIC -pthread``) linked into the shared library ``target`` and loaded, every symbol bound
    at once: by ld with libgcc's archive where both are found and the library so links and loads, else by
    ``compiler``'s driver (``-shared -pthread``); raises the driver's CalledProcessError or the load's OSError."""
    linker, archive = shutil.which("ld"), _libgcc_archive(compiler)
    if linker is not None and archive is not None:
        linked = subprocess.run([linker, *_LINK_FLAGS, "-o", target, *objects, archive], capture_output=True)
        if linked.returncode == 0:
            with contextlib.suppress(OSError):
                return ctypes.CDLL(target)
    command = [compiler, "-shared", "-pthread", "-o", target, *objects]
    subprocess.run(command, check=True, capture_output=True, text=True, errors="replace")
    return ctypes.CDLL(target)


def _libgcc_archive(compiler: str) -> str | None:
    """The path of ``compiler``'s libgcc.a (asked once per compiler, kept once found), or None where it names none."""
    if compiler not in _libgcc_archives:
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            asked = subprocess.run([compiler, "-print-libgcc-file-name"], capture_output=True, text=True, check=True)
            if os.path.isfile(asked.stdout.strip()):
                _libgcc_archives[compiler] = asked.stdout.strip()
    return _libgcc_archives.get(compiler)


def _run_at_once(commands: Iterable[list[str]]) -> None:
    """Runs ``commands`` as processes all started before any is waited for; the first (in order) that fails raises its
    CalledProcessError, as ``subprocess.run(check=True)`` would, once every one has ended."""
    processes: list[tuple[list[str], subprocess.Popen]] = []
    try:
        for command in commands:
            pipe = subprocess.PIPE
            processes.append(
                (command, subprocess.Popen(command, stdout=pipe, stderr=pipe, text=True, errors="replace"))
            )
    except OSError:
        for _, process in processes:
            process.kill()
            process.wait()
        raise
    ended = [(command, process, *process.communicate()) for command, process in processes]
    for command, process, out, err in ended:
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, out, err)


def row_ranges(sizes: np.ndarray, threads: int, per_thread: int = 4, max_bytes: int = 1 << 30) -> list[int]:
    """Bounds of contiguous ranges of rows of ``sizes`` bytes, about equal in bytes: ``per_thread`` ranges per thread,
    or more where a share would pass ``max_bytes``. A row is never split, so a range around a row longer than a share
    holds more, and ranges that would be empty are left out. Past ``per_thread`` ranges per row, more threads cut
    nothing more."""
    total = int(sizes.sum())
    parts = max(1, min(max(1, threads), len(sizes)) * per_thread, -(-total // max_bytes))
    cuts = np.searchsorted(np.cumsum(sizes), np.arange(1, parts) * (total / parts), side="right")
    return sorted({0, *cuts.tolist(), len(sizes)})


def column_rows(column: pa.Array | pa.ChunkedArray) -> tuple[np.ndarray, list[pa.Array]]:
    """The non-null, non-empty strings of ``column`` as the encoders' row records, int64 pairs of a string's first
    byte's address and its byte count, read in place from each chunk's buffers (a multi-chunk column is never joined
    into one copy); and the chunks those addresses point into, which must stay alive while the rows are read."""
    chunks = (pa.chunked_array([column]) if isinstance(column, pa.Array) else column).cast(pa.large_string()).chunks
    parts = []
    for chunk in chunks:
        _, offsets_buffer, data = chunk.buffers()
        if not len(chunk) or data is None:
            continue
        offsets = np.frombuffer(offsets_buffer, np.int64)[chunk.offset : chunk.offset + len(chunk) + 1]
        keep = offsets[1:] > offsets[:-1]
        if chunk.null_count:
            keep &= chunk.is_valid().to_numpy(zero_copy_only=False)
        part = np.empty((int(keep.sum()), 2), np.int64)
        part[:, 0], part[:, 1] = data.address + offsets[:-1][keep], (offsets[1:] - offsets[:-1])[keep]
        parts.append(part)
    return (np.concatenate(parts) if parts else np.empty((0, 2), np.int64)), chunks


def row_texts(rows: np.ndarray) -> list[str]:
    """The UTF-8 strings :func:`column_rows` records point at; raises UnicodeDecodeError where one is not UTF-8."""
    return [ctypes.string_at(address, size).decode() for address, size in rows.tolist()]


def id_buffer(count: int) -> np.ndarray:
    """An uninitialised int32 array of ``count`` ids for an encoder's C threads to write. With ``HALO_ENCODER_HUGE_PAGES``
    set true and from 2 MiB up it is a private anonymous mapping that starts on a huge-page boundary and is advised
    MADV_HUGEPAGE, so the threads' first writes fault 2 MiB pages rather than 4 KiB ones (a kernel that refuses the advice
    leaves plain pages); otherwise from 2 MiB up with ``HALO_PARQUET_DIRECT_DECODE`` set true it comes from Arrow's
    buffer pool (mimalloc, avoiding transparent-huge-page compaction stalls on fragmented hosts); unset (the default),
    below 2 MiB, or where a huge-page mapping is refused or unsupported, it is np.empty's.
    Freed with the array."""
    if 4 * count < _HUGE_PAGE_BYTES:
        return np.empty(count, np.int32)
    if env_flag(ENCODER_HUGE_PAGES):
        advice = getattr(mmap, "MADV_HUGEPAGE", None)
        if advice is None:
            return np.empty(count, np.int32)
        try:
            region = mmap.mmap(-1, 4 * count + _HUGE_PAGE_BYTES, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        except OSError:
            return np.empty(count, np.int32)
        start = -np.frombuffer(region, np.uint8, 1).ctypes.data % _HUGE_PAGE_BYTES
        with contextlib.suppress(OSError):
            region.madvise(advice, start, 4 * count)
        return np.frombuffer(region, np.int32, count, start)
    if env_flag(PARQUET_DIRECT_DECODE):
        return np.frombuffer(pa.allocate_buffer(4 * count), np.int32, count)
    return np.empty(count, np.int32)
