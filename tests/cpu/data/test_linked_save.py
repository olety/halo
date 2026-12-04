"""``save_dataset_dict``: a packed split held whole in its map's cache files is saved as hard links to them, and reads
back as the copy ``save_to_disk`` writes (rows, features, format, split, fingerprint, info); a cache hit links the same
files and leaves them in the cache; the artifact outlives the cache; a split held otherwise, or a refused link, is
copied; an earlier save's linked file is never written through."""

import errno
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline import linked_save
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.linked_save import save_dataset_dict, save_to_disk_by_link

_DOCUMENTS = 2_503
_SEQ_LENGTH = 64


@pytest.fixture
def documents(tmp_path, monkeypatch) -> Dataset:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(0)
    lengths = rng.integers(0, 3 * _SEQ_LENGTH, _DOCUMENTS)
    ids = [rng.integers(1, 1000, n).tolist() for n in lengths]
    Dataset.from_dict({"input_ids": ids}).save_to_disk(str(tmp_path / "documents"))
    return Dataset.load_from_disk(str(tmp_path / "documents"))


def _rows(dataset: Dataset):
    return dataset.with_format("arrow")[:]


def _read(path: str) -> dict:
    with open(path) as source:
        return json.load(source)


def _assert_same_artifact(linked: str, copied: str) -> None:
    left, right = load_from_disk(linked)["train"], load_from_disk(copied)["train"]
    assert _rows(left) == _rows(right) and left.features == right.features
    assert left.format == right.format and left.split == right.split and left._fingerprint == right._fingerprint
    assert _read(f"{linked}/dataset_dict.json") == _read(f"{copied}/dataset_dict.json")
    assert Path(linked, "train/dataset_info.json").read_text() == Path(copied, "train/dataset_info.json").read_text()
    states = [_read(f"{path}/train/state.json") for path in (linked, copied)]
    assert [{key: value for key, value in state.items() if key != "_data_files"} for state in states][0] == {
        key: value for key, value in states[1].items() if key != "_data_files"
    }


def test_a_packed_split_is_linked_and_reads_as_the_copy(documents, tmp_path):
    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=2)
    cache_files = [entry["filename"] for entry in packed.cache_files]
    save_dataset_dict(DatasetDict({"train": packed}), str(tmp_path / "linked"), link=True)
    DatasetDict({"train": packed}).save_to_disk(str(tmp_path / "copied"))
    _assert_same_artifact(str(tmp_path / "linked"), str(tmp_path / "copied"))
    data_files = sorted(name for name in os.listdir(tmp_path / "linked/train") if name.endswith(".arrow"))
    assert data_files == [f"data-0000{index}-of-0000{len(cache_files)}.arrow" for index in range(len(cache_files))]
    for name, source in zip(data_files, cache_files, strict=True):
        assert os.stat(tmp_path / "linked/train" / name).st_ino == os.stat(source).st_ino, "copied, not linked"


def test_the_artifact_outlives_the_cache_and_a_cache_hit_links_the_same_files(documents, tmp_path):
    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=2)
    expected = _rows(packed)
    save_dataset_dict(DatasetDict({"train": packed}), str(tmp_path / "first"), link=True)
    cached = sorted(os.listdir(tmp_path / "cache"))
    hit = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=2)
    assert sorted(os.listdir(tmp_path / "cache")) == cached, "the second pack was not a cache hit"
    save_dataset_dict(DatasetDict({"train": hit}), str(tmp_path / "second"), link=True)
    assert sorted(os.listdir(tmp_path / "cache")) == cached, "linking moved or removed a cache file"
    first, second = (sorted(os.listdir(tmp_path / name / "train")) for name in ("first", "second"))
    assert first == second
    for name in (n for n in first if n.endswith(".arrow")):
        assert os.stat(tmp_path / "first/train" / name).st_ino == os.stat(tmp_path / "second/train" / name).st_ino
    del packed, hit
    shutil.rmtree(tmp_path / "cache")
    assert _rows(load_from_disk(str(tmp_path / "first"))["train"]) == expected


@pytest.mark.parametrize("held", ["a selection", "in memory", "a column removed"])
def test_a_split_not_held_whole_in_its_cache_files_is_copied(documents, tmp_path, held):
    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=2)
    split = {
        "a selection": lambda: packed.select(range(0, len(packed), 2)),
        "in memory": lambda: Dataset.from_dict(packed.to_dict()),
        "a column removed": lambda: packed.remove_columns("seq_lengths"),
    }[held]()
    assert not save_to_disk_by_link(split, str(tmp_path / "refused" / "train"))
    assert not os.path.exists(tmp_path / "refused" / "train") or not os.listdir(tmp_path / "refused" / "train")
    save_dataset_dict(DatasetDict({"train": split}), str(tmp_path / "linked"), link=True)
    DatasetDict({"train": split}).save_to_disk(str(tmp_path / "copied"))
    _assert_same_artifact(str(tmp_path / "linked"), str(tmp_path / "copied"))


def test_a_refused_link_leaves_no_data_file_and_the_split_is_copied(documents, tmp_path, monkeypatch):
    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=2)
    calls = []

    def link_once(source, target):
        calls.append(target)
        if len(calls) > 1:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        os.link(source, target)

    monkeypatch.setattr(linked_save.os, "link", link_once)
    assert not save_to_disk_by_link(packed, str(tmp_path / "refused"))
    assert not [name for name in os.listdir(tmp_path / "refused") if name.endswith(".arrow")]
    save_dataset_dict(DatasetDict({"train": packed}), str(tmp_path / "linked"), link=True)
    DatasetDict({"train": packed}).save_to_disk(str(tmp_path / "copied"))
    _assert_same_artifact(str(tmp_path / "linked"), str(tmp_path / "copied"))


def test_a_save_over_a_linked_artifact_never_writes_through_the_link(documents, tmp_path):
    """A copy saved where a linked artifact lies would open its data file for writing, rewriting the cache file it
    links; the old data files are unlinked first, so the cache file keeps its rows."""
    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=1)
    cache_file = packed.cache_files[0]["filename"]
    before = Path(cache_file).read_bytes()
    save_dataset_dict(DatasetDict({"train": packed}), str(tmp_path / "out"), link=True)
    assert os.stat(tmp_path / "out/train/data-00000-of-00001.arrow").st_ino == os.stat(cache_file).st_ino
    save_dataset_dict(DatasetDict({"train": packed.select(range(10))}), str(tmp_path / "out"), link=True)
    assert Path(cache_file).read_bytes() == before
    assert len(load_from_disk(str(tmp_path / "out"))["train"]) == 10


def test_link_off_copies_as_save_to_disk_does(documents, tmp_path):
    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=2)
    save_dataset_dict(DatasetDict({"train": packed}), str(tmp_path / "off"), link=False)
    assert sorted(os.listdir(tmp_path / "off/train")) == [
        "data-00000-of-00001.arrow",
        "dataset_info.json",
        "state.json",
    ]
    assert os.stat(tmp_path / "off/train/data-00000-of-00001.arrow").st_nlink == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
