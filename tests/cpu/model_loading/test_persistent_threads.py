"""``run_on_persistent_thread``: results and errors reach the future, a thread idles between tasks under its own name
and is reused, a task waiting on a task it submitted gets a thread of its own, a forked child starts its own threads,
a CPU pin that walks /proc/self/task while helper tasks start and end never meets a helper that ended, and the
interpreter's exit waits for a task still running."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from halo.model_loading import persistent_threads
from halo.model_loading.persistent_threads import run_on_persistent_thread


def _helper_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name.startswith("persistent-helper")]


def _helper_ids() -> set[int]:
    """The native ids of the helper threads; a thread started but not yet running has none and is left out."""
    return {thread.native_id for thread in _helper_threads() if thread.native_id is not None}


def test_a_task_runs_under_its_name_and_its_thread_idles_and_is_reused():
    seen = []
    first = run_on_persistent_thread("a-named-task", lambda: seen.append(threading.current_thread()) or 7)
    assert first.result(timeout=10) == 7
    assert seen[0].name.startswith("persistent-helper") and seen[0].is_alive()
    names = []
    second = run_on_persistent_thread("a-second-task", lambda: names.append(threading.current_thread().name))
    second.result(timeout=10)
    assert names == ["a-second-task"]
    assert seen[0] in _helper_threads()


def test_an_error_reaches_the_future_and_the_thread_stays():
    def fail():
        raise KeyError("lost")

    future = run_on_persistent_thread("a-failing-task", fail)
    with pytest.raises(KeyError, match="lost"):
        future.result(timeout=10)
    assert run_on_persistent_thread("after-the-error", lambda: 3).result(timeout=10) == 3


def test_a_task_that_waits_on_one_it_submitted_gets_another_thread():
    def outer():
        inner = run_on_persistent_thread("inner", lambda: threading.current_thread())
        return threading.current_thread(), inner.result(timeout=10)

    outer_thread, inner_thread = run_on_persistent_thread("outer", outer).result(timeout=20)
    assert outer_thread is not inner_thread


def test_no_thread_starts_before_the_first_task(monkeypatch):
    monkeypatch.setattr(persistent_threads, "_threads", None)
    before = len(_helper_threads())
    assert persistent_threads._threads is None and len(_helper_threads()) == before
    run_on_persistent_thread("first", lambda: None).result(timeout=10)
    assert persistent_threads._threads is not None


def test_a_forked_child_forgets_its_parents_threads_and_starts_its_own(monkeypatch):
    run_on_persistent_thread("before-the-fork", lambda: None).result(timeout=10)
    parents = persistent_threads._threads
    monkeypatch.setattr(persistent_threads, "_threads", parents)
    persistent_threads._forget_in_child()  # what os.register_at_fork runs in a child
    assert persistent_threads._threads is None
    assert run_on_persistent_thread("in-the-child", lambda: 5).result(timeout=10) == 5
    assert persistent_threads._threads is not parents


def test_a_cpu_pin_walking_the_threads_meets_no_ended_helper():
    """The kit's apply_cpu_pin pins every task of /proc/self/task; a helper thread that ended between the listing and
    the pin raised ProcessLookupError. Short helper tasks, some waiting on one they submit, run throughout the walks; a
    thread of another test that ends meanwhile is not a helper's failure."""
    cpus = os.sched_getaffinity(0)
    stop = threading.Event()

    def nested() -> None:
        run_on_persistent_thread("inner", time.sleep, 0.0002).result(timeout=10)

    def submit_short_tasks() -> None:
        while not stop.is_set():
            run_on_persistent_thread("outer", nested).result(timeout=10)

    submitter = threading.Thread(target=submit_short_tasks)
    submitter.start()
    helpers: set[int] = set()
    vanished: set[int] = set()
    try:
        for _ in range(300):
            helpers |= _helper_ids()
            for task in map(int, os.listdir("/proc/self/task")):
                try:
                    os.sched_setaffinity(task, cpus)
                except ProcessLookupError:
                    vanished.add(task)
    finally:
        stop.set()
        submitter.join()
    helpers |= _helper_ids()
    assert helpers and not vanished & helpers
    assert helpers <= _helper_ids(), "a helper thread ended"


def test_the_exit_waits_for_a_task_still_running(tmp_path):
    """The main thread returns while a helper task sleeps, then writes its marker: a daemon thread cut off at exit
    never writes it."""
    marker = tmp_path / "ended"
    code = (
        "import time\n"
        "from halo.model_loading.persistent_threads import run_on_persistent_thread\n"
        "def task():\n"
        "    time.sleep(1.0)\n"
        f"    open({str(marker)!r}, 'w').close()\n"
        "run_on_persistent_thread('slow-task', task)\n"
    )
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))}
    done = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert marker.exists(), "the exit did not wait for the task"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
