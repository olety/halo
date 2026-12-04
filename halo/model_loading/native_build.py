"""The native C libraries Halo's encoders build on the host at run time: each library compiled once per process on a
thread of its own, and rows split into contiguous ranges of about equal bytes for the encoders' threads."""

import concurrent.futures
import ctypes
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# One compile per (library name, sources, flags) in this process, started by start_c_library_compile.
_compiles: dict[tuple[str, tuple[str, ...], tuple[str, ...]], concurrent.futures.Future] = {}
_compiles_lock = threading.Lock()


def start_c_library_compile(
    name: str, sources: Sequence[Path], flags: Sequence[str] = ("-O3",)
) -> concurrent.futures.Future:
    """Starts compiling ``sources`` with ``flags`` into the shared library ``name`` on a daemon thread, once per
    (name, sources, flags) in this process, so a later build finds it compiled. The future holds the loaded library
    (built in a temporary directory removed once it is loaded), or the compile's OSError or CalledProcessError."""
    key = (name, tuple(map(str, sources)), tuple(flags))
    with _compiles_lock:
        compiled = _compiles.get(key)
        if compiled is None:
            compiled = _compiles[key] = concurrent.futures.Future()
            thread = threading.Thread(target=_run_compile, args=(compiled, *key), name=f"{name}-compile", daemon=True)
            thread.start()
        return compiled


def _run_compile(
    compiled: concurrent.futures.Future, name: str, sources: tuple[str, ...], flags: tuple[str, ...]
) -> None:
    try:
        compiled.set_result(_compile_library(name, sources, flags))
    except (OSError, subprocess.CalledProcessError) as exc:
        compiled.set_exception(exc)


def _compile_library(name: str, sources: tuple[str, ...], flags: tuple[str, ...]) -> ctypes.CDLL:
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler (cc or gcc) on PATH")
    with tempfile.TemporaryDirectory(prefix=f"halo-{name}-") as directory:
        target = str(Path(directory) / f"{name}.so")
        command = [compiler, *flags, "-shared", "-fPIC", "-std=c11", "-pthread", "-o", target, *sources]
        subprocess.run(command, check=True, capture_output=True, text=True)
        return ctypes.CDLL(target)


def row_ranges(sizes: np.ndarray, threads: int, per_thread: int = 4, max_bytes: int = 1 << 30) -> list[int]:
    """Bounds of contiguous ranges of rows of ``sizes`` bytes, about equal in bytes: ``per_thread`` ranges per thread,
    or more where a share would pass ``max_bytes``. A row is never split, so a range around a row longer than a share
    holds more, and ranges that would be empty are left out."""
    total = int(sizes.sum())
    parts = max(1, threads * per_thread, -(-total // max_bytes))
    cuts = np.searchsorted(np.cumsum(sizes), np.arange(1, parts) * (total / parts), side="right")
    return sorted({0, *cuts.tolist(), len(sizes)})
