"""The cyclic garbage collector paused around work that makes many objects at once (a tokenizer's JSON, its
vocabulary): with the hundreds of thousands of objects a training stack's imports leave alive, a full collection that
falls inside such work costs more than the work. Pauses nest and may overlap across threads; the collector resumes when
the last one ends, and only if it ran before the first. A forked child starts with no pause and the collector as it was."""

import contextlib
import gc
import os
import threading
from collections.abc import Iterator

from halo.env import GC_PAUSE, fast_path_on

_lock = threading.Lock()
_pauses = 0
_was_enabled = False


@contextlib.contextmanager
def cyclic_gc_paused() -> Iterator[None]:
    """The block runs with the cyclic garbage collector off; reference counting still frees what it can. Where
    ``HALO_GC_PAUSE`` is off, the block runs with the collector as it is."""
    global _pauses, _was_enabled
    if not fast_path_on(GC_PAUSE):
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
    """A forked child has none of the threads that held pauses: it starts with none, the collector as it was before."""
    global _lock, _pauses
    _lock = threading.Lock()
    if _pauses and _was_enabled:
        gc.enable()
    _pauses = 0


os.register_at_fork(after_in_child=_reset_in_child)
