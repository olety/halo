"""``pack_split`` on the bake's pack pool: the rows, features and format coordinated_pack gives, in its order, for every
packer and for sizes under, at and over one batch and over the group count; the pool forks only while the process
holds no thread but the main one (a fresh interpreter proves it, every fork recorded); a live helper thread means no
pool; a failure in the pool and the switch off pack with coordinated_pack."""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from datasets import Dataset

from halo.data.pipeline import bake_pack_pool
from halo.data.pipeline.bake_pack_pool import _BakePackPool, pack_split
from halo.data.pipeline.bake_pack_pool import bake_pack_pool as pack_pool_scope
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.model_loading.persistent_threads import run_on_persistent_thread
from tests.common.repo import REPO_ROOT

_SEQ_LENGTH = 64


def _documents(path, count: int, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    lengths = np.where(rng.random(count) < 0.1, rng.integers(64, 200, count), rng.integers(0, 40, count))
    ids = [rng.integers(1, 1000, n).tolist() for n in lengths]
    Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}).save_to_disk(str(path))
    return Dataset.load_from_disk(str(path))


@pytest.fixture
def pool():
    """A pool started directly: pytest's own threads would keep the scope from starting one in this process."""
    started = _BakePackPool(2)
    bake_pack_pool._pool = started
    yield started
    bake_pack_pool._close_pool()


def _packed(dataset: Dataset):
    return dataset.with_format("arrow")[:], dataset.features, dataset.format, dataset.column_names


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("count", [1, 999, 1_000, 1_001, 2_503, 9_100])
def test_the_pool_packs_the_rows_coordinated_pack_packs_in_its_order(pool, tmp_path, monkeypatch, strategy, count):
    documents = _documents(tmp_path / "documents", count, seed=count)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, strategy, "train", 2)
    assert all("-pool-" in entry["filename"] for entry in pooled.cache_files), "the pool did not pack"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    mapped = coordinated_pack(documents, _SEQ_LENGTH, strategy, "train", 2)
    assert _packed(pooled) == _packed(mapped)


_FRESH_PROCESS = textwrap.dedent(
    """
    import json, os, sys, threading
    forks = []
    os.register_at_fork(before=lambda: forks.append(sorted(t.name for t in threading.enumerate())))
    from datasets import Dataset
    from halo.data.pipeline.bake_pack_pool import bake_pack_pool, pack_split
    from halo.data.pipeline.coordinated_map import coordinated_pack
    ids = [[1 + (i * 7 + j) % 900 for j in range(i % 37)] for i in range(2_500)]
    Dataset.from_dict({"input_ids": ids}).save_to_disk(sys.argv[1] + "/documents")
    documents = Dataset.load_from_disk(sys.argv[1] + "/documents")
    os.environ["HF_DATASETS_CACHE"] = sys.argv[1] + "/cache-pool"
    with bake_pack_pool(2):
        before = len(forks)
        pooled = pack_split(documents, 64, "bfd", "train", 2)
        pooled_rows = pooled.with_format("arrow")[:]
    os.environ["HF_DATASETS_CACHE"] = sys.argv[1] + "/cache-map"
    mapped = coordinated_pack(documents, 64, "bfd", "train", 2).with_format("arrow")[:]
    print(json.dumps({
        "pool_forks": forks[:before],
        "pooled": all("-pool-" in entry["filename"] for entry in pooled.cache_files),
        "equal": pooled_rows == mapped,
    }))
    """
)


def test_in_a_fresh_process_the_pool_forks_with_only_the_main_thread_alive(tmp_path):
    """Every fork the pool makes in the bake's process sees MainThread alone; the server forks its own workers."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("HALO_PACK_POOL", None)
    done = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS, str(tmp_path)], capture_output=True, text=True, env=env, cwd=REPO_ROOT
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout.strip().splitlines()[-1])
    assert report["pool_forks"] == [["MainThread"]], f"the pool forked beside another thread: {report['pool_forks']}"
    assert report["pooled"] and report["equal"], report


def test_a_live_helper_thread_keeps_the_pool_from_starting(tmp_path, monkeypatch):
    run_on_persistent_thread("a-helper", lambda: None).result(timeout=10)  # a persistent thread stays alive

    def never(*_args, **_kwargs):
        raise AssertionError("the pool forked beside a live thread")

    monkeypatch.setattr(bake_pack_pool, "_BakePackPool", never)
    documents = _documents(tmp_path / "documents", 1_500)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with pack_pool_scope(2):
        assert bake_pack_pool._pool is None
        packed = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    assert not any("-pool-" in entry["filename"] for entry in packed.cache_files)


def test_the_switch_off_starts_no_pool(monkeypatch):
    monkeypatch.setenv("HALO_PACK_POOL", "0")
    monkeypatch.setattr(bake_pack_pool.threading, "enumerate", lambda: [object()])
    with pack_pool_scope(4):
        assert bake_pack_pool._pool is None


@pytest.mark.parametrize("failure", ["raises", "server killed"])
def test_a_failure_in_the_pool_packs_with_coordinated_pack(pool, tmp_path, monkeypatch, failure):
    documents = _documents(tmp_path / "documents", 2_100)
    if failure == "raises":
        monkeypatch.setattr(_BakePackPool, "pack", lambda *args: (_ for _ in ()).throw(RuntimeError("lost")))
    else:
        pool._server.kill()
        pool._server.join()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-fallback"))
    packed = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    assert bake_pack_pool._pool is None, "a failed pool stays up"
    assert not any("-pool-" in entry["filename"] for entry in packed.cache_files)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(packed) == _packed(coordinated_pack(documents, _SEQ_LENGTH, "bfd", "train", 2))
    assert not [name for name in os.listdir(tmp_path / "cache-fallback") if "-pool-" in name]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
