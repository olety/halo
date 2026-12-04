"""The native C libraries Halo's encoders build on the host at run time: each library compiled once per process on a
thread of its own, and rows split into contiguous ranges of about equal bytes for the encoders' threads."""

import concurrent.futures
import ctypes
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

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
        if not units:
            command = [compiler, *flags, "-shared", "-fPIC", "-std=c11", "-pthread", "-o", target, *sources]
            subprocess.run(command, check=True, capture_output=True, text=True, errors="replace")
            return ctypes.CDLL(target)
        objects = [str(Path(directory) / f"{name}-{index}.o") for index in range(len(units))]
        _run_at_once(
            [compiler, *flags, *unit, "-c", "-fPIC", "-std=c11", "-pthread", "-o", target_object, *sources]
            for unit, target_object in zip(units, objects, strict=True)
        )
        command = [compiler, "-shared", "-pthread", "-o", target, *objects]
        subprocess.run(command, check=True, capture_output=True, text=True, errors="replace")
        return ctypes.CDLL(target)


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
