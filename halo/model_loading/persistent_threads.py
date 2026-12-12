"""Persistent helper threads for model-loading work that idle between tasks instead of exiting mid-CPU-pin."""

import concurrent.futures
import os
import threading
from collections.abc import Callable
from typing import Any

_threads: concurrent.futures.ThreadPoolExecutor | None = None
_threads_lock = threading.Lock()


def _forget_in_child() -> None:
    global _threads, _threads_lock
    _threads, _threads_lock = None, threading.Lock()


os.register_at_fork(after_in_child=_forget_in_child)


def _run_named(name: str, function: Callable[..., Any], args: tuple) -> Any:
    thread = threading.current_thread()
    idle = thread.name
    thread.name = name
    try:
        return function(*args)
    finally:
        thread.name = idle


def run_on_persistent_thread(name: str, function: Callable[..., Any], *args: Any) -> concurrent.futures.Future:
    """Run ``function(*args)`` on an idle persistent thread named ``name`` during execution."""
    global _threads
    with _threads_lock:
        if _threads is None:
            _threads = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="persistent-helper")
        pool = _threads
    return pool.submit(_run_named, name, function, args)
