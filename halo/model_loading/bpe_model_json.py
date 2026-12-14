"""Reads a tokenizers BPE model's vocabulary and merges from JSON via ``bpe_model_json.c`` outside Python,
falling back to ``json.loads`` when ``HALO_BPE_MODEL_JSON`` is off or the JSON is unsupported."""

import concurrent.futures
import ctypes
import json
import subprocess
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halo.env import BPE_MODEL_JSON, DP_COLD_COLLAPSE, env_flag
from halo.model_loading.native_build import bind_library, c_fields, find_native_bundle, start_c_library_compile

_SOURCE = Path(__file__).with_suffix(".c")
_READ, _NO_MEMORY = 0, -1


class _ModelJson(ctypes.Structure):
    _fields_ = c_fields(
        "vocab_start:q vocab_end:q merges_start:q merges_end:q n_entries:q names:p name_offsets:p "
        "code_points:p code_point_offsets:p ids:p n_merges:q merges:p first_missing_merge:q slots:p n_slots:q"
    )


_SIGNATURES = {"bpe_model_json_read": "i:sqip", "bpe_model_json_find": "i:psqp", "bpe_model_json_free": "v:p"}
_UNITS = tuple((f"-DBMJ_UNITS={1 << u}",) for u in (1, 2, 3, 4))


@dataclass(frozen=True)
class ParsedBpeModel:
    """Vocabulary in JSON order and merges in rank order; ``spec`` holds the rest of the tokenizer JSON."""

    spec: dict
    names: np.ndarray
    name_offsets: np.ndarray
    code_points: np.ndarray
    code_point_offsets: np.ndarray
    ids: np.ndarray
    merges: np.ndarray | None
    find: Callable[[str], int | None]


def start_bpe_model_json_compile() -> concurrent.futures.Future:
    """Starts compiling the 4-unit C JSON reader at ``-O1 -pipe`` once per process."""
    if env_flag(DP_COLD_COLLAPSE, default=False) and (bundled := find_native_bundle("bpe_model_json")) is not None:
        return bundled
    return start_c_library_compile("bpe_model_json", [_SOURCE], ("-O1", "-pipe"), _UNITS)


def parse_bpe_model(serialized: str, threads: int) -> ParsedBpeModel:
    """Parses a ``to_str()`` BPE tokenizer serialization via C or ``json.loads``."""
    return parse_bpe_model_bytes(serialized.encode("utf-8", "surrogatepass"), threads)


def parse_bpe_model_bytes(data: bytes, threads: int) -> ParsedBpeModel:
    """Parses raw UTF-8 ``tokenizer.json`` bytes via C or ``json.loads``."""
    if not env_flag(BPE_MODEL_JSON, default=True):
        return bpe_model_from_spec(json.loads(data))
    try:
        library = bind_library(start_bpe_model_json_compile().result(), _SIGNATURES)
    except (OSError, subprocess.CalledProcessError):
        library = None
    parsed = _read(library, data, threads) if library is not None else None
    return parsed if parsed is not None else bpe_model_from_spec(json.loads(data))


def bpe_model_from_spec(spec: dict) -> ParsedBpeModel:
    """Reference Python parser matching the C reader from an already-parsed ``spec`` dict."""
    model = spec.get("model") or {}
    vocab, merges = model.get("vocab"), model.get("merges")
    if not isinstance(vocab, dict) or not isinstance(merges, list):
        vocab, merges = {}, []
    encoded = [name.encode("utf-8", "surrogatepass") for name in vocab]
    pairs = [p.split(" ", 1) if isinstance(p, str) else p for p in merges]
    merge_ids = [vocab.get(name) for a, b in pairs for name in (a, b, a + b)]
    return ParsedBpeModel(
        spec=dict(spec, model=dict(model, vocab={}, merges=[])),
        names=np.frombuffer(b"".join(encoded), np.uint8),
        name_offsets=np.concatenate(([0], np.cumsum(np.fromiter(map(len, encoded), np.int64, len(encoded))))),
        code_points=np.frombuffer("".join(vocab).encode("utf-32-le", "surrogatepass"), np.uint32),
        code_point_offsets=np.concatenate(([0], np.cumsum(np.fromiter(map(len, vocab), np.int64, len(vocab))))),
        ids=np.fromiter(vocab.values(), np.int64, len(vocab)),
        merges=None if None in merge_ids else np.array(merge_ids, np.int64).reshape(-1, 3).T.copy(),
        find=vocab.get,
    )


class _Reading:
    def __init__(self, library: ctypes.CDLL, out: _ModelJson):
        self.library, self.out = library, out
        weakref.finalize(self, library.bpe_model_json_free, ctypes.byref(out)).atexit = False

    def find(self, name: str) -> int | None:
        data, found = name.encode("utf-8", "surrogatepass"), ctypes.c_int64()
        ok = self.library.bpe_model_json_find(ctypes.byref(self.out), data, len(data), ctypes.byref(found))
        return found.value if ok else None

    def array(self, address: int, dtype: type, count: int) -> np.ndarray:
        if not count:
            return np.zeros(0, dtype)
        raw = (ctypes.c_char * (count * np.dtype(dtype).itemsize)).from_address(address)
        if env_flag(DP_COLD_COLLAPSE, default=False):
            weakref.finalize(raw, lambda _owner=self: None).atexit = False
            view = np.frombuffer(raw, dtype)
            view.setflags(write=False)
            return view
        return np.frombuffer(raw, dtype).copy()


def _read(library: ctypes.CDLL, data: bytes, threads: int) -> ParsedBpeModel | None:
    out = _ModelJson()
    status = library.bpe_model_json_read(data, len(data), max(1, threads), ctypes.byref(out))
    if status == _NO_MEMORY:
        raise MemoryError("bpe_model_json_read could not allocate the vocabulary's arrays")
    if status != _READ:
        return None
    reading, count = _Reading(library, out), out.n_entries
    name_offsets = reading.array(out.name_offsets, np.int64, count + 1)
    cp_offsets = reading.array(out.code_point_offsets, np.int64, count + 1)
    (a, ae, af), (b, be, bf) = sorted(
        [(out.vocab_start, out.vocab_end, b"{}"), (out.merges_start, out.merges_end, b"[]")]
    )
    merges = (
        None if out.first_missing_merge >= 0 else reading.array(out.merges, np.int64, 3 * out.n_merges).reshape(3, -1)
    )
    return ParsedBpeModel(
        spec=json.loads(data[:a] + af + data[ae:b] + bf + data[be:]),
        names=reading.array(out.names, np.uint8, int(name_offsets[-1])),
        name_offsets=name_offsets,
        code_points=reading.array(out.code_points, np.uint32, int(cp_offsets[-1])),
        code_point_offsets=cp_offsets,
        ids=reading.array(out.ids, np.int64, count),
        merges=merges,
        find=reading.find,
    )
