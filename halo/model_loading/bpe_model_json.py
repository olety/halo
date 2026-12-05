"""A tokenizers BPE model's vocabulary and merges as the arrays the C encoders' tables are built from: read from the
tokenizer's serialization by ``bpe_model_json.c`` outside the interpreter, or from ``json.loads`` of it where that
reader does not take the JSON or does not build. Both give the same :class:`ParsedBpeModel`."""

import concurrent.futures
import ctypes
import json
import subprocess
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halo.env import BPE_MODEL_JSON, NATIVE_COMPILE_UNITS, fast_path_on
from halo.model_loading.native_build import start_c_library_compile

_SOURCE = Path(__file__).with_suffix(".c")
# bpe_model_json.h's return codes.
_READ = 0
_NO_MEMORY = -1
_P, _I32, _I64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64


class _ModelJson(ctypes.Structure):
    """bpe_model_json.h's bpe_model_json_t."""

    _fields_ = [
        ("vocab_start", _I64),
        ("vocab_end", _I64),
        ("merges_start", _I64),
        ("merges_end", _I64),
        ("n_entries", _I64),
        ("names", _P),
        ("name_offsets", _P),
        ("code_points", _P),
        ("code_point_offsets", _P),
        ("ids", _P),
        ("n_merges", _I64),
        ("merges", _P),
        ("first_missing_merge", _I64),
        ("slots", _P),
        ("n_slots", _I64),
    ]


_SIGNATURES = {
    "bpe_model_json_read": (_I32, [ctypes.c_char_p, _I64, _I32, _P]),
    "bpe_model_json_find": (_I32, [_P, ctypes.c_char_p, _I64, _P]),
    "bpe_model_json_free": (None, [_P]),
}


@dataclass(frozen=True)
class ParsedBpeModel:
    """A BPE model's vocabulary in its serialization's order and its merges in rank order: ``spec`` is the whole
    serialization parsed, but for the model's ``vocab`` and ``merges``, left empty; ``names`` and ``code_points`` hold
    each entry's name back to back (UTF-8, a lone surrogate as its own 3-byte sequence), cut by the offsets; ``merges``
    holds each merge's left, right and merged ids as three rows, or is None where a merge names a token outside the
    vocabulary; ``find`` gives a name's id, or None."""

    spec: dict
    names: np.ndarray
    name_offsets: np.ndarray
    code_points: np.ndarray
    code_point_offsets: np.ndarray
    ids: np.ndarray
    merges: np.ndarray | None
    find: Callable[[str], int | None]


# bpe_model_json.c's units (BMJ_UNITS), one compile each, all at once: the merges, the spans and the exported
# functions, the vocabulary, the string decoder.
_UNITS = tuple((f"-DBMJ_UNITS={1 << unit}",) for unit in (1, 2, 3, 4))


def start_bpe_model_json_compile() -> concurrent.futures.Future:
    """Starts compiling the JSON reader on a thread, once per process (:func:`start_c_library_compile`), in its units at
    once at -O1 where ``HALO_NATIVE_COMPILE_UNITS`` is on (the encoder waits for this compile), else whole at -O2; the
    future holds the loaded library, or the compile's OSError or CalledProcessError."""
    if fast_path_on(NATIVE_COMPILE_UNITS):
        return start_c_library_compile("bpe_model_json", [_SOURCE], ("-O1", "-pipe"), _UNITS)
    return start_c_library_compile("bpe_model_json", [_SOURCE], ("-O2", "-pipe"))


def parse_bpe_model(serialized: str, threads: int) -> ParsedBpeModel:
    """The model of the tokenizer serialized as ``serialized`` (a ``to_str()``), read by the C reader on ``threads``
    threads; where that reader does not build, or does not take this JSON, from ``json.loads`` of it
    (:func:`bpe_model_from_spec`), as also where ``HALO_BPE_MODEL_JSON`` is off."""
    return parse_bpe_model_bytes(serialized.encode("utf-8", "surrogatepass"), threads)


def parse_bpe_model_bytes(data: bytes, threads: int) -> ParsedBpeModel:
    """As :func:`parse_bpe_model`, from the serialization's UTF-8 bytes as a file holds them (``tokenizer.json``,
    white space and all), never decoded to a ``str`` first."""
    if not fast_path_on(BPE_MODEL_JSON):
        return bpe_model_from_spec(json.loads(data))
    try:
        library = _bound(start_bpe_model_json_compile().result())
    except (OSError, subprocess.CalledProcessError):
        library = None
    parsed = _read(library, data, threads) if library is not None else None
    return parsed if parsed is not None else bpe_model_from_spec(json.loads(data))


def bpe_model_from_spec(spec: dict) -> ParsedBpeModel:
    """The model of the serialization parsed as ``spec``, read from its dicts (the reference the C reader matches);
    empty for a model that holds no vocabulary object and merges list (not a BPE), which a gate refuses on its type."""
    model = spec.get("model") or {}
    vocab, merges = model.get("vocab"), model.get("merges")
    if not isinstance(vocab, dict) or not isinstance(merges, list):
        vocab, merges = {}, []
    encoded = [name.encode("utf-8", "surrogatepass") for name in vocab]
    code_points = np.frombuffer("".join(vocab).encode("utf-32-le", "surrogatepass"), np.uint32)
    pairs = [pair.split(" ", 1) if isinstance(pair, str) else pair for pair in merges]
    merge_ids = [vocab.get(name) for a, b in pairs for name in (a, b, a + b)]
    rest = dict(spec, model=dict(model, vocab={}, merges=[]))
    return ParsedBpeModel(
        spec=rest,
        names=np.frombuffer(b"".join(encoded), np.uint8),
        name_offsets=np.concatenate(([0], np.cumsum(np.fromiter(map(len, encoded), np.int64, len(encoded))))),
        code_points=code_points,
        code_point_offsets=np.concatenate(([0], np.cumsum(np.fromiter(map(len, vocab), np.int64, len(vocab))))),
        ids=np.fromiter(vocab.values(), np.int64, len(vocab)),
        merges=None if None in merge_ids else np.array(merge_ids, np.int64).reshape(-1, 3).T.copy(),
        find=vocab.get,
    )


def _bound(library: ctypes.CDLL) -> ctypes.CDLL:
    for name, (result, arguments) in _SIGNATURES.items():
        getattr(library, name).restype, getattr(library, name).argtypes = result, arguments
    return library


class _Reading:
    """The C reader's output for one serialization, freed when the last object holding it goes."""

    def __init__(self, library: ctypes.CDLL, out: _ModelJson):
        self.library, self.out = library, out
        # Not at exit: the memory goes with the process, and a build still running on a helper thread may hold it.
        weakref.finalize(self, library.bpe_model_json_free, ctypes.byref(out)).atexit = False

    def find(self, name: str) -> int | None:
        data = name.encode("utf-8", "surrogatepass")
        found = _I64()
        return (
            found.value
            if self.library.bpe_model_json_find(ctypes.byref(self.out), data, len(data), ctypes.byref(found))
            else None
        )

    def array(self, address: int, dtype: type, count: int) -> np.ndarray:
        """A copy of ``count`` items at ``address``."""
        if count == 0:
            return np.zeros(0, dtype)
        return np.frombuffer((ctypes.c_char * (count * np.dtype(dtype).itemsize)).from_address(address), dtype).copy()


def _read(library: ctypes.CDLL, data: bytes, threads: int) -> ParsedBpeModel | None:
    out = _ModelJson()
    status = library.bpe_model_json_read(data, len(data), max(1, threads), ctypes.byref(out))
    if status == _NO_MEMORY:
        raise MemoryError("bpe_model_json_read could not allocate the vocabulary's arrays")
    if status != _READ:
        return None
    reading = _Reading(library, out)
    count = out.n_entries
    name_offsets = reading.array(out.name_offsets, np.int64, count + 1)
    code_point_offsets = reading.array(out.code_point_offsets, np.int64, count + 1)
    (first, first_end, first_fill), (second, second_end, second_fill) = sorted(
        [(out.vocab_start, out.vocab_end, b"{}"), (out.merges_start, out.merges_end, b"[]")]
    )
    rest = json.loads(data[:first] + first_fill + data[first_end:second] + second_fill + data[second_end:])
    return ParsedBpeModel(
        spec=rest,
        names=reading.array(out.names, np.uint8, int(name_offsets[-1])),
        name_offsets=name_offsets,
        code_points=reading.array(out.code_points, np.uint32, int(code_point_offsets[-1])),
        code_point_offsets=code_point_offsets,
        ids=reading.array(out.ids, np.int64, count),
        merges=None
        if out.first_missing_merge >= 0
        else reading.array(out.merges, np.int64, 3 * out.n_merges).reshape(3, -1),
        find=reading.find,
    )
