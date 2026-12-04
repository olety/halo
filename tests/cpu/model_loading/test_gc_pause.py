"""``cyclic_gc_paused``: nested and overlapping pauses keep the collector off until the last ends, a collector that
was off stays off, and a child forked inside a pause starts with the collector as it was."""

import gc
import os
import threading

import pytest

from halo.model_loading.gc_pause import cyclic_gc_paused


@pytest.fixture(autouse=True)
def _collector_on():
    gc.enable()
    yield
    gc.enable()


def test_nested_pauses_resume_the_collector_after_the_last():
    with cyclic_gc_paused():
        assert not gc.isenabled()
        with cyclic_gc_paused():
            assert not gc.isenabled()
        assert not gc.isenabled()
    assert gc.isenabled()


def test_a_collector_that_was_off_stays_off():
    gc.disable()
    with cyclic_gc_paused():
        assert not gc.isenabled()
    assert not gc.isenabled()


def test_overlapping_pauses_on_two_threads_resume_after_both():
    entered, release = threading.Event(), threading.Event()

    def hold() -> None:
        with cyclic_gc_paused():
            entered.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    entered.wait(10)
    with cyclic_gc_paused():
        pass
    assert not gc.isenabled(), "the other thread's pause still holds"
    release.set()
    holder.join(10)
    assert gc.isenabled()


def test_a_child_forked_inside_a_pause_runs_the_collector():
    with cyclic_gc_paused():
        child = os.fork()
        if child == 0:
            code = 1
            try:
                code = 0 if gc.isenabled() else 2
                with cyclic_gc_paused():
                    code = code or (3 if gc.isenabled() else 0)
                code = code or (0 if gc.isenabled() else 4)
            finally:
                os._exit(code)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
