#!/usr/bin/env python
"""A multi-worker coordinated map or filter pickles its callable once (``datasets`` does per worker task, about a
second each for a captured tokenizer) and writes what a single-process run writes; a map that lends its callable to
forked workers hands them the callable itself. The cache name comes from the bare callable, so ranks at different
worker counts name one file."""

import functools
import json
import logging
import os
import pickle
import threading

import pytest
from accelerate import PartialState
from datasets import Dataset, DatasetDict
from multiprocess.reduction import ForkingPickler

import halo.data.pipeline.coordinated_map as coordination
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, map_cache_file_name
from tests.common.gloo import run_gloo_ranks

_ROWS = Dataset.from_dict({"x": list(range(32))})

_WORKERS = 4

_RANKS = 2

# Each rank its own node on its own storage.
_PER_NODE_ENV = {"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1", "DIST_SHARED_FILESYSTEM": "0"}


class _CountedState:
    """Stands in for a tokenizer: counts the times this process pickles it."""

    pickles = 0

    def __init__(self, scale: int):
        self.scale = scale

    def __reduce__(self):
        _CountedState.pickles += 1
        return _CountedState, (self.scale,)


def _scaled(batch, indices, state):
    return {"y": [x * state.scale + i for x, i in zip(batch["x"], indices, strict=True)]}


def _divisible(row, state):
    return row["x"] % state.scale == 0


def _below(x, bound):
    return x < bound


def _closure_adding(offset: int):
    def add(row):
        return {"y": row["x"] + offset}

    return add


def _copied(row):
    return {"z": row["y"]}


class _SelfZeroing:
    """Its own reduction drops its value; a reducer registered with the pool pickler keeps it."""

    def __init__(self, value: int):
        self.value = value

    def __reduce__(self):
        return _SelfZeroing, (0,)


def _plus(x, state):
    return x + state.value


def _locked_double(x, lock):
    with lock:
        return 2 * x


class _UnpickledMark:
    """Its unpickled copies say so, and keep its tag."""

    def __init__(self, unpickled: bool = False, tag: str = ""):
        self.unpickled = unpickled
        self.tag = tag

    def __reduce__(self):
        return _UnpickledMark, (True, self.tag)


def _marked(row, state):
    return {"unpickled": state.unpickled, "tag": state.tag}


def _failing(row):
    raise ValueError("a row the map refuses")


async def _even(row):
    return row["x"] % 2 == 0


async def _halved(row):
    return {"y": row["x"] // 2}


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    _CountedState.pickles = 0


@pytest.mark.parametrize("num_proc", [1, _WORKERS])
def test_a_map_pickles_its_state_once_whatever_the_worker_count(num_proc):
    mapped = coordinated_map(
        _ROWS,
        _scaled,
        desc="scale",
        num_proc=num_proc,
        batched=True,
        batch_size=5,
        with_indices=True,
        fn_kwargs={"state": _CountedState(3)},
    )
    assert mapped["y"] == [3 * x + x for x in _ROWS["x"]]
    assert _CountedState.pickles == 1


@pytest.mark.parametrize("lend", [False, True], ids=["unpickled", "lent"])
def test_a_forked_worker_takes_a_lent_callable_and_unpickles_any_other(monkeypatch, tmp_path, lend):
    """The cache name does not hold the choice: each case maps into its own cache."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    mapped = coordinated_map(
        _ROWS,
        _marked,
        desc="marked",
        num_proc=_WORKERS,
        fn_kwargs={"state": _UnpickledMark()},
        lend_to_forked_workers=lend,
    )
    assert mapped["unpickled"] == [not lend] * len(_ROWS)
    assert not coordination._lending_maps


@pytest.mark.parametrize("lend", [False, True], ids=["unpickled", "lent"])
def test_only_a_lending_map_takes_the_c_pickler(monkeypatch, tmp_path, lend):
    """dill and the C pickler rebuild some callables differently, so a map that does not lend keeps dill's bytes."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    c_pickled = []
    pickle_map_callable = coordination._pickle_map_callable

    def recording(fn):
        c_pickled.append(fn)
        return pickle_map_callable(fn)

    monkeypatch.setattr(coordination, "_pickle_map_callable", recording)
    coordinated_map(
        _ROWS,
        _marked,
        desc="marked",
        num_proc=_WORKERS,
        fn_kwargs={"state": _UnpickledMark()},
        lend_to_forked_workers=lend,
    )
    assert len(c_pickled) == lend


def test_a_failing_lent_map_withdraws_its_callable(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    with pytest.raises(ValueError, match="a row the map refuses"):
        coordinated_map(_ROWS, _failing, desc="failing", num_proc=_WORKERS, lend_to_forked_workers=True)
    assert not coordination._lending_maps


def test_a_map_alongside_under_a_lent_cache_name_leaves_the_lender_in_place():
    """Each map's tasks load its own callable, the lender's the lent one, though the two pickle to the same bytes."""
    first, second = (
        coordination._PickledOnceCallable(
            _marked, {"state": _UnpickledMark(tag="same")}, "one cache name", lendable=True
        )
        for _ in range(2)
    )
    with first.lent_to_forked_workers():
        with second.lent_to_forked_workers():
            assert pickle.loads(pickle.dumps(first)) is first._fn
            assert pickle.loads(pickle.dumps(second))({"x": 0}) == {"unpickled": True, "tag": "same"}
        assert pickle.loads(pickle.dumps(first)) is first._fn
    assert not coordination._lending_maps


@pytest.mark.parametrize("lend", [False, True], ids=["unpickled", "lent"])
def test_a_map_under_a_cache_name_another_map_lends_runs_its_own_callable(monkeypatch, lend):
    """Two maps under one cache name, as a collision of names gives it: while one lends, the other's workers return
    the other's values, whether or not it lends too."""
    monkeypatch.setattr(coordination, "map_cache_file_name", lambda *args, **kwargs: "one-cache-name.arrow")
    lender = coordination._PickledOnceCallable(
        _marked, {"state": _UnpickledMark(tag="lender")}, "one-cache-name.arrow", lendable=True
    )
    with lender.lent_to_forked_workers():
        mapped = coordinated_map(
            _ROWS,
            _marked,
            desc="marked",
            num_proc=_WORKERS,
            fn_kwargs={"state": _UnpickledMark(tag="own")},
            lend_to_forked_workers=lend,
        )
    assert mapped["tag"] == ["own"] * len(_ROWS)
    assert mapped["unpickled"] == [True] * len(_ROWS)


def test_every_split_of_a_dataset_dict_shares_the_one_pickle():
    splits = DatasetDict({"train": _ROWS, "test": _ROWS.select(range(8))})
    filtered = coordinated_filter(
        splits, _divisible, desc="divisible", num_proc=_WORKERS, fn_kwargs={"state": _CountedState(4)}
    )
    assert filtered["train"]["x"] == [x for x in _ROWS["x"] if x % 4 == 0]
    assert filtered["test"]["x"] == [0, 4]
    assert _CountedState.pickles == 1


def _rows_and_names(result: Dataset | DatasetDict) -> tuple:
    """The rows as Arrow tables (a filter's selection applied) and the stamped cache names, per split."""
    if isinstance(result, DatasetDict):
        return (
            {split: result[split].with_format("arrow")[:] for split in result},
            {split: getattr(result[split], CACHE_KEY_ATTR) for split in result},
        )
    return result.with_format("arrow")[:], getattr(result, CACHE_KEY_ATTR)


@pytest.mark.parametrize("as_splits", [False, True], ids=["dataset", "dataset-dict"])
@pytest.mark.parametrize(
    ("operation", "fn", "op_kwargs"),
    [
        (
            coordinated_map,
            _scaled,
            {"batched": True, "batch_size": 5, "with_indices": True, "fn_kwargs": {"state": _CountedState(3)}},
        ),
        (coordinated_map, _closure_adding(7), {}),
        (coordinated_filter, _divisible, {"fn_kwargs": {"state": _CountedState(4)}}),
        (coordinated_filter, functools.partial(_below, bound=20), {"input_columns": ["x"]}),
    ],
    ids=["batched-map-with-indices", "closure-map", "filter-with-fn-kwargs", "partial-filter-on-a-column"],
)
def test_workers_write_the_single_process_rows_under_its_cache_name(
    monkeypatch, tmp_path, as_splits, operation, fn, op_kwargs
):
    dataset = DatasetDict({"train": _ROWS, "test": _ROWS.select(range(8))}) if as_splits else _ROWS
    runs = []
    for num_proc in (1, _WORKERS):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"workers-{num_proc}"))
        runs.append(_rows_and_names(operation(dataset, fn, desc="shape", num_proc=num_proc, **op_kwargs)))
    (single_rows, single_names), (pooled_rows, pooled_names) = runs
    assert pooled_rows == single_rows
    assert pooled_names == single_names


def test_a_callable_without_a_closure_takes_the_c_pickler_and_a_closure_takes_dill(caplog):
    """The C pickler runs about ten times faster than dill on a captured tokenizer's vocabulary; dill alone pickles a
    closure, and the pool's unpickler reads both. The slower path names the callable."""
    caplog.set_level(logging.INFO, logger="halo.data.pipeline.coordinated_map")
    by_reference = functools.partial(_below, bound=3)
    payload = coordination._pickle_map_callable(by_reference)
    assert b"dill" not in payload
    assert pickle.loads(payload)(2) is True
    assert coordination._load_map_callable(payload, "key")(2) is True
    assert "with dill" not in caplog.text
    closure_payload = coordination._pickle_map_callable(_closure_adding(5))
    assert b"dill" in closure_payload
    assert coordination._load_map_callable(closure_payload, "key")({"x": 1}) == {"y": 6}
    assert "map callable _closure_adding.<locals>.add with dill" in caplog.text


@pytest.mark.parametrize(
    ("fn", "name"),
    [(lambda x: 2 * x, "<lambda>"), (functools.partial(_locked_double, lock=threading.Lock()), "_locked_double")],
    ids=["module-level-lambda", "unpicklable-state"],
)
def test_every_callable_the_c_pickler_refuses_goes_to_dill_by_name(caplog, fn, name):
    """A lambda fails the C pickler's lookup by name and a lock its reduction; dill pickles both."""
    caplog.set_level(logging.INFO, logger="halo.data.pipeline.coordinated_map")
    payload = coordination._pickle_map_callable(fn)
    assert b"dill" in payload
    assert coordination._load_map_callable(payload, "key")(3) == 6
    assert f"map callable {name} with dill" in caplog.text


def test_a_reducer_registered_with_the_pool_pickler_holds_under_the_c_pickler(monkeypatch):
    """``ForkingPickler.register`` gives a type the reduction every pool task uses; the C pickler takes it too."""
    monkeypatch.setitem(ForkingPickler._extra_reducers, _SelfZeroing, lambda state: (_SelfZeroing, (state.value,)))
    payload = coordination._pickle_map_callable(functools.partial(_plus, state=_SelfZeroing(7)))
    assert b"dill" not in payload
    assert coordination._load_map_callable(payload, "key")(1) == 8


def test_the_cache_name_keys_the_bare_callable_not_its_wrapper():
    """Two closures differing only in a captured value write two cache files, each named from the bare callable."""
    stamps = []
    for offset in (1, 2):
        fn = _closure_adding(offset)
        mapped = coordinated_map(_ROWS, fn, desc="add", num_proc=_WORKERS)
        assert mapped["y"] == [x + offset for x in _ROWS["x"]]
        assert getattr(mapped, CACHE_KEY_ATTR) == map_cache_file_name("map", fn, _ROWS, "add", {})
        stamps.append(getattr(mapped, CACHE_KEY_ATTR))
    assert stamps[0] != stamps[1]


def test_the_cache_name_enters_the_fingerprint_datasets_takes():
    """A later uncoordinated map caches by fingerprint beside its input, so on equal fingerprints the second would
    read the first's file."""
    add = _closure_adding(7)
    mapped = [
        coordinated_map(_ROWS, add, desc="extras", num_proc=_WORKERS, cache_key_extras={"variant": variant})
        for variant in ("a", "b")
    ]
    assert mapped[0]._fingerprint != mapped[1]._fingerprint
    copied = [result.map(_copied) for result in mapped]
    assert copied[0].cache_files != copied[1].cache_files


def _scale_on_rank(rank: int, out_dir: str, per_node: bool) -> None:
    """Map on this rank, from its node's cache dir under per-node storage; record the rows, name and pickles."""
    PartialState()
    if per_node:
        os.environ["HF_DATASETS_CACHE"] = os.path.join(out_dir, f"node-{rank}")
    mapped = coordinated_map(
        _ROWS,
        _scaled,
        desc="ranks",
        num_proc=_WORKERS,
        batched=True,
        batch_size=5,
        with_indices=True,
        fn_kwargs={"state": _CountedState(3)},
    )
    record = {"y": list(mapped["y"]), "name": getattr(mapped, CACHE_KEY_ATTR), "pickles": _CountedState.pickles}
    with open(os.path.join(out_dir, f"rank-{rank}.json"), "w") as fh:
        json.dump(record, fh)


@pytest.mark.parametrize("per_node", [False, True], ids=["shared-filesystem", "per-node-storage"])
def test_every_rank_holds_the_single_process_rows_under_its_cache_name(tmp_path, per_node):
    """Every rank, writing or reading, pickles the state once and ends on the rows and cache name one process
    writes without workers."""
    reference = coordinated_map(
        _ROWS,
        _scaled,
        desc="ranks",
        num_proc=1,
        batched=True,
        batch_size=5,
        with_indices=True,
        fn_kwargs={"state": _CountedState(3)},
    )
    env = {"HF_DATASETS_CACHE": str(tmp_path / "shared"), **(_PER_NODE_ENV if per_node else {})}
    run_gloo_ranks(_scale_on_rank, _RANKS, str(tmp_path), per_node, env=env)
    for rank in range(_RANKS):
        record = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert record == {"y": list(reference["y"]), "name": getattr(reference, CACHE_KEY_ATTR), "pickles": 1}


@pytest.mark.parametrize(
    "load_rank", [True, False], ids=["load-rank-across-workers", "follower-share-below-two-in-process"]
)
@pytest.mark.parametrize(
    ("operation", "fn", "column", "expected"),
    [
        (coordinated_map, _halved, "y", [x // 2 for x in _ROWS["x"]]),
        (coordinated_filter, _even, "x", [x for x in _ROWS["x"] if x % 2 == 0]),
    ],
    ids=["map", "filter"],
)
def test_a_coroutine_function_keeps_its_async_path(monkeypatch, load_rank, operation, fn, column, expected):
    """``datasets`` reads the coroutine flag off the callable it is handed; read off a wrapper, the map writes
    unawaited coroutines and the filter keeps every row."""
    monkeypatch.setattr(coordination, "is_fs_load_rank", lambda: load_rank)
    monkeypatch.setattr(coordination, "get_local_world_size", lambda: 2 * _WORKERS)
    assert operation(_ROWS, fn, desc="async", num_proc=_WORKERS)[column] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
