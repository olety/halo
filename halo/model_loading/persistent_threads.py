"""Daemon threads for the model-loading helpers that idle between tasks instead of ending, so a walk of
/proc/self/task (a CPU pin) never meets one that ends meanwhile. The first task starts the first thread; a task that
finds every thread busy starts one more. A forked child starts its own. The exit waits up to :data:`EXIT_WAIT_S`
for every task still queued or running: a daemon thread is otherwise cut off in the middle of a call while the exit
frees what it reads, as a C encoder prebuild that load_tokenizer started and no bake joined."""

import atexit
import concurrent.futures
import os
import queue
import threading
from collections.abc import Callable
from typing import Any

_IDLE_NAME = "persistent-helper"
EXIT_WAIT_S = 30.0


class _PersistentThreads:
    def __init__(self) -> None:
        self._tasks: queue.SimpleQueue = queue.SimpleQueue()
        self._idle = threading.Semaphore(0)
        self._started = 0
        self._start_lock = threading.Lock()
        self._unsettled: set[concurrent.futures.Future] = set()
        self._unsettled_lock = threading.Lock()

    def submit(self, name: str, function: Callable[..., Any], args: tuple) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        if not self._idle.acquire(blocking=False):
            # Started before the task is queued: a thread that fails to start leaves no task behind.
            with self._start_lock:
                self._started += 1
                thread = threading.Thread(target=self._work, name=f"{_IDLE_NAME}-{self._started}", daemon=True)
            thread.start()
        with self._unsettled_lock:
            self._unsettled.add(future)
        future.add_done_callback(self._settle)
        self._tasks.put((future, name, function, args))
        return future

    def _settle(self, future: concurrent.futures.Future) -> None:
        with self._unsettled_lock:
            self._unsettled.discard(future)

    def wait(self, timeout: float) -> None:
        """Waits up to ``timeout`` seconds for every task submitted so far to end."""
        with self._unsettled_lock:
            unsettled = list(self._unsettled)
        concurrent.futures.wait(unsettled, timeout=timeout)

    def _work(self) -> None:
        thread = threading.current_thread()
        idle_name = thread.name
        while True:
            task = self._tasks.get()
            _run(task, thread, idle_name)
            del task  # nothing of a finished task stays alive while the thread idles
            self._idle.release()


def _run(task: tuple, thread: threading.Thread, idle_name: str) -> None:
    future, name, function, args = task
    if not future.set_running_or_notify_cancel():
        return
    thread.name = name
    try:
        result = function(*args)
    except BaseException as error:
        thread.name = idle_name  # before the future settles: a caller it wakes finds the thread idle
        future.set_exception(error)
    else:
        thread.name = idle_name
        future.set_result(result)


_threads: _PersistentThreads | None = None
_threads_lock = threading.Lock()


def _forget_in_child() -> None:
    global _threads, _threads_lock
    _threads, _threads_lock = None, threading.Lock()


os.register_at_fork(after_in_child=_forget_in_child)


def _wait_at_exit() -> None:
    threads = _threads
    if threads is not None:
        threads.wait(EXIT_WAIT_S)


atexit.register(_wait_at_exit)


def run_on_persistent_thread(name: str, function: Callable[..., Any], *args: Any) -> concurrent.futures.Future:
    """``function(*args)`` on an idle persistent thread, renamed ``name`` while it runs; the future holds its result or
    its exception. Raises RuntimeError where no new thread can start (the interpreter is shutting down)."""
    global _threads
    with _threads_lock:
        if _threads is None:
            _threads = _PersistentThreads()
        threads = _threads
    return threads.submit(name, function, args)
