"""``DatasetDict.save_to_disk``'s layout with the rows linked, not copied: a split held whole in memory-mapped cache
files (a map's output) gets hard links to those files as its data files, beside the state and info save_to_disk
writes. A split held otherwise, or a link the filesystem refuses, is saved by save_to_disk."""

import json
import os
import re
from pathlib import Path

from datasets import Dataset, DatasetDict, config
from datasets.table import ConcatenationTable, MemoryMappedTable
from datasets.utils.py_utils import asdict  # save_to_disk's own: it leaves out the fields that hold None

# The only replay that leaves a file's rows as they are: the features a concatenation writes into the schema metadata.
_METADATA_REPLAYS = frozenset({"replace_schema_metadata"})
_DATA_FILE = re.compile(r"data-\d{5}-of-\d{5}\.arrow")


def _whole_cache_files(dataset: Dataset) -> list[str] | None:
    """The files that hold ``dataset`` whole, in row order, each read entire; None for an indices mapping, a search
    index, rows held in memory, or a file sliced, cast or cut to some columns."""
    if dataset._indices is not None or dataset.list_indexes():
        return None
    table = dataset.data
    rows = table.blocks if isinstance(table, ConcatenationTable) else [[table]]
    files = []
    for row in rows:
        if len(row) != 1 or not isinstance(row[0], MemoryMappedTable):
            return None
        if any(name not in _METADATA_REPLAYS for name, _, _ in row[0].replays):
            return None
        files.append(row[0].path)
    return files if files and len(set(files)) == len(files) else None


def save_to_disk_by_link(dataset: Dataset, path: str) -> bool:
    """Writes ``dataset`` at ``path`` as ``Dataset.save_to_disk`` would, its data files hard links to the cache files
    that hold it whole, one per file; False, and no data file left at ``path``, where it is not held so or a link
    fails (another filesystem, one without hard links, a name already there)."""
    files = _whole_cache_files(dataset)
    if files is None or Path(path).resolve() in {Path(file).resolve().parent for file in files}:
        return False  # save_to_disk refuses a dataset saved over its own files, as it does today
    names = [f"data-{index:05d}-of-{len(files):05d}.arrow" for index in range(len(files))]
    os.makedirs(path, exist_ok=True)
    linked: list[str] = []
    try:
        for source, name in zip(files, names, strict=True):
            os.link(source, os.path.join(path, name))
            linked.append(name)
    except OSError:
        for name in linked:
            os.unlink(os.path.join(path, name))
        return False
    # The state and info as Dataset.save_to_disk (datasets 5) writes them.
    keys = ("_fingerprint", "_format_columns", "_format_kwargs", "_format_type", "_output_all_columns")
    state = {key: dataset.__dict__[key] for key in keys}
    state["_split"] = str(dataset.split) if dataset.split is not None else dataset.split
    state["_data_files"] = [{"filename": name} for name in names]
    with open(os.path.join(path, config.DATASET_STATE_JSON_FILENAME), "w", encoding="utf-8") as state_file:
        json.dump(state, state_file, indent=2, sort_keys=True)
    info = asdict(dataset._info)
    with open(os.path.join(path, config.DATASET_INFO_FILENAME), "w", encoding="utf-8") as info_file:
        json.dump({key: info[key] for key in sorted(info)}, info_file, indent=2)
    return True


def _remove_data_files(path: str, dataset: Dataset) -> None:
    """Unlinks the data files an earlier save left at ``path``, so no write truncates one: a data file may be a hard
    link to a cache file, which a write in place would rewrite. A dataset's own cache folder is left alone."""
    if not os.path.isdir(path) or Path(path).resolve() in {
        Path(f["filename"]).resolve().parent for f in dataset.cache_files
    }:
        return
    for name in os.listdir(path):
        if _DATA_FILE.fullmatch(name):
            os.unlink(os.path.join(path, name))


def save_dataset_dict(splits: DatasetDict, path: str, link: bool) -> None:
    """``splits.save_to_disk(path)`` for a local ``path``, each split linked by :func:`save_to_disk_by_link` where
    ``link`` is set and it can be, else saved by ``Dataset.save_to_disk``; the data files an earlier save left in a
    split's folder are unlinked first."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, config.DATASETDICT_JSON_FILENAME), "w", encoding="utf-8") as dict_file:
        json.dump({"splits": list(splits)}, dict_file)
    for name, dataset in splits.items():
        target = os.path.join(path, name)
        _remove_data_files(target, dataset)
        if not (link and save_to_disk_by_link(dataset, target)):
            dataset.save_to_disk(target)
