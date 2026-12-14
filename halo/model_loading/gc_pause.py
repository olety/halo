"""Nestable, fork-safe cyclic GC pause around bulk object allocations during tokenizer and encoder setup."""

import contextlib
import gc
import os
import threading
from collections.abc import Iterator

from halo.env import GC_PAUSE, env_flag

_lock = threading.Lock()
_pauses = 0
_was_enabled = False


@contextlib.contextmanager
def cyclic_gc_paused() -> Iterator[None]:
    """Pause cyclic GC for the block while ``HALO_GC_PAUSE`` is on; restores prior state after the outermost exit."""
    global _pauses, _was_enabled
    if not env_flag(GC_PAUSE, default=True):
        yield
        return
    with _lock:
        if _pauses == 0:
            _was_enabled = gc.isenabled()
            gc.disable()
        _pauses += 1
    try:
        yield
    finally:
        with _lock:
            _pauses -= 1
            if _pauses == 0 and _was_enabled:
                gc.enable()


def _reset_in_child() -> None:
    global _lock, _pauses
    _lock = threading.Lock()
    if _pauses and _was_enabled:
        gc.enable()
    _pauses = 0


os.register_at_fork(after_in_child=_reset_in_child)
