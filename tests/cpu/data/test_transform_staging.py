#!/usr/bin/env python
"""``coordinated_dataset_transform`` stages its intermediate maps beside the published copy. With HF's map cache
off, ``datasets`` writes each into one process-lifetime ``$TMPDIR/hf_datasets-*`` directory, on the root
filesystem when only ``HF_DATASETS_CACHE`` moved."""

import os

import datasets
import pytest
from datasets import Dataset, load_from_disk
from datasets import fingerprint as hf_fingerprint

from halo.data.pipeline.coordinated_map import coordinated_dataset_transform, save_to_disk_on_threads
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR

ROWS = 8
MAPS = 3


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """``(source, tmpdir, cache)``: an on-disk source, an empty TMPDIR, and the datasets cache."""
    tmpdir, cache = tmp_path / "tmpdir", tmp_path / "hf_datasets"
    tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    # No directory opened yet: an unredirected uncached map would open its own under this TMPDIR.
    monkeypatch.setattr(hf_fingerprint, "_TEMP_DIR_FOR_TEMP_CACHE_FILES", None)
    Dataset.from_dict({"x": list(range(ROWS))}).save_to_disk(str(tmp_path / "source"))
    return load_from_disk(str(tmp_path / "source")), tmpdir, cache


def _mapping_transform(source: Dataset, written: list[str], *, fail: bool = False):
    """``MAPS`` chained maps over ``source``, recording the file each one wrote."""

    def transform() -> Dataset:
        rows = source
        for _ in range(MAPS):
            rows = rows.map(lambda row: {"x": row["x"] + 1})
            written.extend(entry["filename"] for entry in rows.cache_files)
        if fail:
            raise ValueError("preparation failed")
        return rows

    return transform


def _unlocked_entries(cache) -> list[str]:
    """What the datasets cache holds besides the publish lock (which filelock may remove on release)."""
    return sorted(name for name in os.listdir(cache) if not name.endswith(".lock"))


def _assert_staged_and_removed(written: list[str], tmpdir, cache) -> None:
    assert len(written) == MAPS, f"every map over an on-disk input writes a file: {written}"
    staging = {os.path.dirname(path) for path in written}
    assert len(staging) == 1, f"the maps of one transform share one staging directory: {staging}"
    (staging_dir,) = staging
    assert os.path.dirname(staging_dir) == str(cache), f"staged outside HF_DATASETS_CACHE: {staging_dir}"
    assert os.path.basename(staging_dir).startswith("transform-"), staging_dir
    assert not os.path.exists(staging_dir), f"the staging directory outlived the transform: {staging_dir}"
    assert list(tmpdir.iterdir()) == [], f"the maps wrote under TMPDIR: {list(tmpdir.iterdir())}"
    assert datasets.is_caching_enabled(), "the map cache stays off past the transform"
    assert hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES is None, "datasets' own temp directory was not restored"


def test_a_transform_stages_its_maps_in_the_datasets_cache_and_keeps_only_the_published_copy(dirs):
    source, tmpdir, cache = dirs
    written: list[str] = []

    prepared = coordinated_dataset_transform(source, _mapping_transform(source, written), "staging", {})

    assert prepared["x"] == [x + MAPS for x in range(ROWS)]
    _assert_staged_and_removed(written, tmpdir, cache)
    assert _unlocked_entries(cache) == [getattr(prepared, CACHE_KEY_ATTR)], os.listdir(cache)


def test_a_failing_transform_leaves_no_staged_maps_behind(dirs):
    source, tmpdir, cache = dirs
    written: list[str] = []

    with pytest.raises(ValueError, match="preparation failed"):
        coordinated_dataset_transform(source, _mapping_transform(source, written, fail=True), "staging", {})

    _assert_staged_and_removed(written, tmpdir, cache)
    assert _unlocked_entries(cache) == [], os.listdir(cache)


@pytest.mark.parametrize("num_shards", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("selected", [False, True])
def test_shards_written_on_threads_are_the_files_save_to_disk_writes(tmp_path, num_shards, selected):
    rows = 2500  # several of datasets' 1,000-row write batches in a shard
    source = Dataset.from_dict(
        {"ids": [[row] * (row % 7) for row in range(rows)], "text": [f"r{row}" for row in range(rows)]}
    )
    if selected:  # rows behind an indices mapping
        source = source.select(range(rows - 1, -1, -2))
    threaded, reference = tmp_path / "threaded", tmp_path / "reference"

    save_to_disk_on_threads(source, str(threaded), num_shards)
    source.save_to_disk(str(reference), num_shards=num_shards)

    names = sorted(os.listdir(reference))
    assert sorted(os.listdir(threaded)) == names and len(names) == num_shards + 2, names
    for name in names:
        assert (threaded / name).read_bytes() == (reference / name).read_bytes(), name
    assert load_from_disk(str(threaded)).with_format("arrow")[:] == source.with_format("arrow")[:]


@pytest.mark.parametrize(("write_shards", "files"), [(1, 1), (3, 3), (2 * ROWS, ROWS)])
def test_a_transform_written_in_shards_publishes_one_file_per_shard_and_at_most_one_per_row(dirs, write_shards, files):
    source, _, _ = dirs
    written: list[str] = []

    prepared = coordinated_dataset_transform(
        source, _mapping_transform(source, written), "staging", {}, write_shards=write_shards
    )

    assert prepared["x"] == [x + MAPS for x in range(ROWS)]
    assert len(prepared.cache_files) == files, prepared.cache_files


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
