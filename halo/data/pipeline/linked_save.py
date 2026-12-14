"""``DatasetDict.save_to_disk`` layout with hard links to memory-mapped cache files instead of copying rows."""

import json
import os
import re
from pathlib import Path

from datasets import Dataset, DatasetDict, config
from datasets.table import ConcatenationTable, MemoryMappedTable
from datasets.utils.py_utils import asdict

from halo.env import ARTIFACT_HARDLINKS, env_flag

_METADATA_REPLAYS = frozenset({"replace_schema_metadata"})
_DATA_FILE = re.compile(r"data-\d{5}-of-\d{5}\.arrow")
_STATE_KEYS = ("_fingerprint", "_format_columns", "_format_kwargs", "_format_type", "_output_all_columns")


def _whole_cache_files(dataset: Dataset) -> list[str] | None:
    if dataset._indices is not None or dataset.list_indexes():
        return None
    rows = dataset.data.blocks if isinstance(dataset.data, ConcatenationTable) else [[dataset.data]]
    files = []
    for row in rows:
        if len(row) != 1 or not isinstance(row[0], MemoryMappedTable):
            return None
        if any(n not in _METADATA_REPLAYS for n, _, _ in row[0].replays):
            return None
        files.append(row[0].path)
    return files if files and len(set(files)) == len(files) else None


def save_to_disk_by_link(dataset: Dataset, path: str) -> bool:
    """Save ``dataset`` at ``path`` by hard-linking whole cache files; returns False and cleans up if refused."""
    files = _whole_cache_files(dataset)
    if files is None or Path(path).resolve() in {Path(f).resolve().parent for f in files}:
        return False
    names = [f"data-{i:05d}-of-{len(files):05d}.arrow" for i in range(len(files))]
    os.makedirs(path, exist_ok=True)
    linked: list[str] = []
    try:
        for src, name in zip(files, names, strict=True):
            os.link(src, os.path.join(path, name))
            linked.append(name)
    except OSError:
        for name in linked:
            os.unlink(os.path.join(path, name))
        return False
    state = {k: dataset.__dict__[k] for k in _STATE_KEYS}
    state["_split"] = str(dataset.split) if dataset.split is not None else None
    state["_data_files"] = [{"filename": name} for name in names]
    Path(path, config.DATASET_STATE_JSON_FILENAME).write_text(
        json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
    )
    info = asdict(dataset._info)
    Path(path, config.DATASET_INFO_FILENAME).write_text(
        json.dumps({k: info[k] for k in sorted(info)}, indent=2), encoding="utf-8"
    )
    return True


def save_dataset_dict(splits: DatasetDict, path: str, link: bool | None = None) -> None:
    """Save ``splits`` locally, hard-linking eligible cache files when ``link`` (or ``HALO_ARTIFACT_HARDLINKS``) is on."""
    use_link = env_flag(ARTIFACT_HARDLINKS, default=True) if link is None else link
    os.makedirs(path, exist_ok=True)
    Path(path, config.DATASETDICT_JSON_FILENAME).write_text(json.dumps({"splits": list(splits)}), encoding="utf-8")
    for name, dataset in splits.items():
        target = os.path.join(path, name)
        parents = {Path(f["filename"]).resolve().parent for f in dataset.cache_files}
        if os.path.isdir(target) and Path(target).resolve() not in parents:
            for entry in os.listdir(target):
                if _DATA_FILE.fullmatch(entry):
                    os.unlink(os.path.join(target, entry))
        if not (use_link and save_to_disk_by_link(dataset, target)):
            dataset.save_to_disk(target)
