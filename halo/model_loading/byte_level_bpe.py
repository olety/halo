"""A C encoder of byte-level BPE tokenizers whose pre-tokenizer is a regex Split it lexes, for the raw-text bake: the
ids :func:`encode_texts` gives, from ``byte_level_bpe.c``, on threads over an Arrow string column; a row it cannot
prove it reproduces (invalid UTF-8, an added token it does not match itself) goes whole through the Rust backend. A
tokenizer of Gemma's SentencePiece-style shape gets :mod:`gemma_spm_bpe`'s encoder; another keeps the Rust backend (at
INFO), as does a host where neither C library builds (a warning)."""

import concurrent.futures
import contextlib
import ctypes
import functools
import hashlib
import itertools
import json
import logging
import operator
import re
import subprocess
import threading
import unicodedata
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
from tokenizers import normalizers
from transformers import PreTrainedTokenizer

from halo.env import (
    BPE_MODEL_JSON,
    BYTE_LEVEL_BPE,
    BYTE_LEVEL_BPE_NFC_CHECK,
    BYTE_LEVEL_BPE_WORD_CACHE,
    ENCODER_PREBUILD,
    GEMMA_SPM_BPE,
    NATIVE_COMPILE_UNITS,
    fast_path_on,
)
from halo.hardware import available_cpu_count
from halo.model_loading.bpe_model_json import (
    ParsedBpeModel,
    bpe_model_from_spec,
    parse_bpe_model,
    parse_bpe_model_bytes,
    start_bpe_model_json_compile,
)
from halo.model_loading.bpe_unicode_tables import load_nfc_check_table, load_unicode_tables
from halo.model_loading.gc_pause import cyclic_gc_paused
from halo.model_loading.gemma_spm_bpe import GemmaSpmEncoder, build_gemma_spm_encoder, gemma_spm_unsupported_reason
from halo.model_loading.lazy_tokenizer import is_unmaterialized_lazy_tokenizer
from halo.model_loading.native_build import column_rows, id_buffer, row_texts, start_c_library_compile
from halo.model_loading.persistent_threads import run_on_persistent_thread
from halo.model_loading.tokenizer_backend import (
    encode_text_batches,
    expect_backend_signature,
    is_stock_fast_tokenizer,
    request_content_signature,
    sign_backend_ahead,
)

logger = logging.getLogger(__name__)

QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# o200k's Split regex (cased letter runs with marks, contractions after a word, up to three digits, "/" after
# punctuation), and Tekken's: the same without contractions, one digit at a time.
O200K_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TEKKEN_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Each Split regex the C encoder lexes: byte_level_bpe.h's pattern number and the Unicode class set it reads.
_SPLIT_PATTERNS = {
    QWEN2_SPLIT_PATTERN: (0, "qwen2"),
    O200K_SPLIT_PATTERN: (1, "cased"),
    TEKKEN_SPLIT_PATTERN: (2, "cased"),
}
# The two pre-tokenizer steps and the BPE settings the C encoder reproduces, key by key.
_SPLIT_STEP = {"type": "Split", "behavior": "Isolated", "invert": False}
_BYTE_LEVEL_STEP = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}
_BPE_SETTINGS = {"type": "BPE", "dropout": None, "byte_fallback": False}
# The longest vocabulary entry, in bytes, the C token table holds.
_LONGEST_TOKEN = 65535
# The head of a tokenizer.json read for its normalizer and pre-tokenizer, which only the added tokens come before.
_TOKENIZER_FILE_HEAD = 1 << 20
# How a build that could not compile the encoder says so: a warning, where a tokenizer it does not serve is told at INFO.
_BUILD_FAILED = "byte_level_bpe.c did not build"
# The reason either C encoder's build gives where its library does not build (byte_level_bpe.c, gemma_spm_bpe.c).
_A_BUILD_FAILED = re.compile(r"\w+\.c did not build \(")
_SOURCE = Path(__file__).with_suffix(".c")
# The compile's flags, and for each Unicode class set the lexers byte_level_bpe.c holds (the other family's left out).
_OPTIMIZATION = ("-O2", "-pipe")
_FAMILY_FLAGS = {
    "qwen2": ("-DBPE_FAMILY_QWEN2=1", "-DBPE_FAMILY_CASED=0"),
    "cased": ("-DBPE_FAMILY_QWEN2=0", "-DBPE_FAMILY_CASED=1"),
}
# The groups of translation units of a family's build (byte_level_bpe.c's BPE_UNITS), one compile per group, all at
# once: the range encoder and its pool, the model build, the family's lexers, the vocabulary's build and the merge; each
# at -O1, which encodes within a few per cent of -O2 and compiles in about 0.6 of its time.
_FAMILY_UNITS = {"qwen2": ((1,), (2,), (3,), (4,), (8,), (9,)), "cased": ((1,), (2,), (5,), (6,), (7,), (8,), (9,))}
_UNIT_OPTIMIZATION = "-O1"
# The encoder builds prebuild_byte_level_bpe_encoder started; the next resolve or join takes them.
_prebuilds: list["_Prebuild"] = []
# Builds an encoder was taken from that may still be signing; the next join waits for them.
_signing_prebuilds: list["_Prebuild"] = []
_P, _I64, _I32, _U32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_uint32
_SIGNATURES = {
    "bpe_model_create_ex": (_P, [_P, _P, _P, _P, _I64, _P, _P, _P, _P, _I32, _P, _P, _U32, _I32, _I32, _I32]),
    "bpe_model_build_vocab": (_I64, [_P, _P, _P, _P, _I64, _I32]),
    "bpe_model_free": (None, [_P]),
    "bpe_model_attach_nfc_check": (_I32, [_P, _P, _P, _U32, _P, _U32, _P, _U32]),
    "bpe_encode_chunks": (_I32, [_P, _P, _I32, _P, _P, _P, _I32]),
}
# byte_level_bpe.h's status codes, the fallback reason of a code point NFC may change, and added-token flags.
_STATUS_NO_MEMORY = -2
_FALLBACK_NFC_UNSAFE = 1
_ADDED_FLAGS = (("special", 1), ("normalized", 2), ("lstrip", 4), ("rstrip", 8), ("single_word", 16))
# Row ranges per thread an encode cuts its rows into; the threads take them in turn.
_RANGES_PER_THREAD = 4
# The most text bytes one row range holds: its ids and int32 offsets stay below 2**31.
_RANGE_BYTES = 1 << 30


class _EncodeOptions(ctypes.Structure):
    """byte_level_bpe.h's ``bpe_encode_opts_t``."""

    _fields_ = [
        ("eos", _P),
        ("n_eos", _I64),
        ("cap", _I64),
        ("has_cap", _I32),
        ("encode_special_tokens", _I32),
        ("text_is_nfc", _I32),
        ("use_word_cache", _I32),
    ]


class _RangeOutput(ctypes.Structure):
    """byte_level_bpe.h's ``bpe_chunk_out_t``: one row range's buffers, and what the encode wrote into them."""

    _fields_ = [
        ("row_begin", _I64),
        ("row_end", _I64),
        ("ids", _P),
        ("ids_cap", _I64),
        ("ids_len", _I64),
        ("offsets", _P),
        ("fallback_rows", _P),
        ("fallback_reasons", _P),
        ("fallback_cap", _I64),
        ("n_fallback", _I64),
        ("n_empty", _I64),
        ("rows_done", _I64),
        ("longest_uncut", _I64),
        ("has_invalid_utf8", _I32),
        ("status", _I32),
    ]


def _byte_characters() -> list[str]:
    """The character ByteLevel writes for each byte, GPT-2's table: printable Latin-1 bytes stand for themselves, the
    rest take code points from 256 up, in byte order."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    shifted = (byte for byte in range(256) if byte not in printable)
    characters = {byte: chr(byte) for byte in printable} | {byte: chr(256 + n) for n, byte in enumerate(shifted)}
    return [characters[byte] for byte in range(256)]


def _byte_of_code_point() -> np.ndarray:
    """Each code point up to the last byte character's: the byte it stands for, or -1."""
    characters = _byte_characters()
    table = np.full(max(map(ord, characters)) + 1, -1, np.int16)
    table[[ord(character) for character in characters]] = np.arange(256)
    return table


_BYTE_OF_CODE_POINT = _byte_of_code_point()


def _adds_ids_without_specials(processor: dict | None) -> bool:
    """Whether ``processor`` changes a single sequence's ids with special tokens off: ByteLevel, a template holding the
    sequence once, and a chain of them do not."""
    if processor is None or processor["type"] == "ByteLevel":
        return False
    if processor["type"] == "Sequence":
        return any(map(_adds_ids_without_specials, processor["processors"]))
    return (
        processor["type"] != "TemplateProcessing"
        or [list(piece) for piece in processor["single"]].count(["Sequence"]) != 1
    )


def _unsupported_reason(spec: dict) -> str | None:
    """Why the tokenizer serialized as ``spec`` is not one the C encoder reproduces id for id, or None."""
    return _gate(spec, bpe_model_from_spec(spec))


def _split_pattern(spec: dict) -> str | None:
    """The regex of the tokenizer's Split step where its pre-tokenizer is a Split the C encoder lexes followed by a
    ByteLevel without its own regex, else None."""
    pre = spec.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") or []
    if pre.get("type") != "Sequence" or len(steps) != 2:
        return None
    wanted = zip(steps, (_SPLIT_STEP, _BYTE_LEVEL_STEP), strict=True)
    if any(step.get(k) != v for step, want in wanted for k, v in want.items()):
        return None
    pattern = (steps[0].get("pattern") or {}).get("Regex")
    return pattern if pattern in _SPLIT_PATTERNS else None


def _gate(spec: dict, model: ParsedBpeModel) -> str | None:
    """:func:`_unsupported_reason` of the serialization parsed as ``spec``, its model's vocabulary and merges read from
    ``model``."""
    # Truncation and padding set on the backend need no refusal: encode_texts clears both before every encode.
    settings = spec["model"]
    if spec.get("normalizer") not in (None, {"type": "NFC"}):
        return f"its normalizer {spec['normalizer'].get('type')} is neither NFC nor absent"
    if _split_pattern(spec) is None:
        return "its pre-tokenizer is not a regex Split the C encoder lexes, then a ByteLevel without its own regex"
    if (
        any(settings.get(k) != v for k, v in _BPE_SETTINGS.items())
        or settings.get("continuing_subword_prefix")
        or not isinstance(settings.get("ignore_merges", False), bool)
    ):
        return "its model is not a plain BPE (dropout, byte fallback or a subword prefix)"
    if settings.get("ignore_merges") and np.diff(model.code_point_offsets).max(initial=0) > _LONGEST_TOKEN:
        return f"it ignores merges and holds a vocabulary entry past {_LONGEST_TOKEN} bytes"
    if settings.get("end_of_word_suffix") or any(model.find(character) is None for character in _byte_characters()):
        return "its BPE appends an end-of-word suffix or lacks a byte"
    if model.merges is None:
        return "a merge names a token outside its vocabulary"
    if any(added["normalized"] for added in spec["added_tokens"]):
        return "it matches an added token after normalization"
    if not 0 <= model.ids.min() <= model.ids.max() <= np.iinfo(np.int32).max:
        return "its vocabulary holds ids outside int32"
    if not all(0 <= added["id"] <= np.iinfo(np.int32).max for added in spec["added_tokens"]):
        return "an added token's id is outside int32"
    if _adds_ids_without_specials(spec.get("post_processor")):
        return "its post-processor changes a sequence's ids with special tokens off"
    return None


def start_byte_level_bpe_compile(classes: str) -> concurrent.futures.Future:
    """Starts compiling the C encoder with the lexers of the Split regexes that read the Unicode class set ``classes``
    ("qwen2", or "cased" for o200k's and Tekken's) and no others, on a thread, once per process and set
    (:func:`start_c_library_compile`), so a later build finds it compiled; the future holds the loaded library, or the
    compile's OSError or CalledProcessError. Its units compile at once (``HALO_NATIVE_COMPILE_UNITS`` off: as one)."""
    on = fast_path_on(NATIVE_COMPILE_UNITS)
    groups = _FAMILY_UNITS[classes] if on else ()
    masks = [functools.reduce(operator.or_, (1 << unit for unit in group)) for group in groups]
    units = [(f"-DBPE_UNITS={mask}", _UNIT_OPTIMIZATION) for mask in masks]
    return start_c_library_compile("byte_level_bpe", [_SOURCE], (*_OPTIMIZATION, *_FAMILY_FLAGS[classes]), units)


def _bound(library: ctypes.CDLL) -> ctypes.CDLL:
    for name, (result, arguments) in _SIGNATURES.items():
        getattr(library, name).restype, getattr(library, name).argtypes = result, arguments
    return library


def start_byte_level_bpe_compile_for(directory: str) -> None:
    """:func:`start_byte_level_bpe_compile` where ``directory``'s tokenizer.json names a normalizer and pre-tokenizer
    the C encoder serves, read from the file's head without parsing its vocabulary, for that regex's class set. Another
    tokenizer, or none there, compiles nothing; the gate still decides on the loaded tokenizer, and a build it admits
    compiles then."""
    classes = _served_classes(Path(directory) / "tokenizer.json") if fast_path_on(BYTE_LEVEL_BPE) else None
    if classes is not None:
        start_byte_level_bpe_compile(classes)
        if fast_path_on(BPE_MODEL_JSON):
            start_bpe_model_json_compile()


def _served_classes(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            head = handle.read(_TOKENIZER_FILE_HEAD).decode("utf-8", "ignore")
    except OSError:
        return None
    fields = {}
    for key in ("normalizer", "pre_tokenizer"):
        at = head.find(f'"{key}":')
        if at < 0:
            return None
        try:
            fields[key] = json.JSONDecoder().raw_decode(head[at + len(key) + 3 :].lstrip())[0]
        except ValueError:
            return None
    pattern = _split_pattern(fields)
    if fields["normalizer"] not in (None, {"type": "NFC"}) or pattern is None:
        return None
    return _SPLIT_PATTERNS[pattern][1]


def _added_tokens(tokenizer: PreTrainedTokenizer) -> list[tuple]:
    """The tokenizer's added tokens as the encoder reads them: id, content and every matching flag."""
    if is_unmaterialized_lazy_tokenizer(tokenizer):
        return tokenizer.halo_lazy_added_tokens_tuple()
    decoder = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    return sorted(
        (index, token.content, *(getattr(token, flag) for flag, _ in _ADDED_FLAGS)) for index, token in decoder.items()
    )


def _addresses(*arrays: np.ndarray) -> list[int]:
    return [array.ctypes.data for array in arrays]


def _token_table(model: ParsedBpeModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The vocabulary entries of two or more byte characters as their bytes back to back, their int64 offsets and their
    ids. An entry holding another character never comes out of the byte-level BPE, and is left out."""
    code_points, sizes = model.code_points, np.diff(model.code_point_offsets)
    known = code_points < len(_BYTE_OF_CODE_POINT)
    as_bytes = np.full(len(code_points), -1, np.int16)
    as_bytes[known] = _BYTE_OF_CODE_POINT[code_points[known]]
    clean = np.ones(len(sizes), bool)
    filled = sizes > 0
    clean[filled] = np.logical_and.reduceat(as_bytes >= 0, model.code_point_offsets[:-1][filled])
    keep = clean & (sizes > 1)
    tokens = as_bytes[np.repeat(keep, sizes)].astype(np.uint8)
    offsets = np.concatenate(([0], np.cumsum(sizes[keep])))
    return tokens, offsets, model.ids[keep].astype(np.int32)


def _encoder_tables(spec: dict, model: ParsedBpeModel | None = None) -> dict:
    """The arrays and settings the C model is built from, of a tokenizer serialization the gate passed: ``spec``, its
    model's vocabulary and merges read from ``model`` (from ``spec`` itself where none is given)."""
    model = bpe_model_from_spec(spec) if model is None else model
    added, settings = spec["added_tokens"], spec["model"]
    contents = [token["content"].encode() for token in added]
    flags = [sum(bit for flag, bit in _ADDED_FLAGS if token[flag]) for token in added]
    tokens, token_offsets, token_ids = _token_table(model)
    pattern, classes = _SPLIT_PATTERNS[_split_pattern(spec)]
    return {
        "byte_ids": np.array([model.find(character) for character in _byte_characters()], np.int32),
        "merges": model.merges.astype(np.int32),
        "added": np.frombuffer(b"".join(contents) + b"\0", np.uint8),
        "added_offsets": np.array([0, *itertools.accumulate(map(len, contents))], np.int32),
        "added_ids": np.array([token["id"] for token in added] or [0], np.int32),
        "added_flags": np.array(flags or [0], np.uint8),
        "has_nfc": spec.get("normalizer") == {"type": "NFC"},
        "pattern": pattern,
        "classes": classes,
        "ignore_merges": bool(settings.get("ignore_merges", False)),
        "tokens": np.concatenate((tokens, np.zeros(1, np.uint8))),
        "token_offsets": token_offsets,
        "token_ids": token_ids,
        "largest_id": max(int(model.ids.max(initial=0)), *(token["id"] for token in added), 0),
        "added_tokens": sorted(
            (token["id"], token["content"], *(token[flag] for flag, _ in _ADDED_FLAGS)) for token in added
        ),
    }


def _known_nfc(text: str) -> bool:
    """Whether ``text`` is NFC by this Python's Unicode database and holds no code point that database does not know.
    Then any version's NFC leaves it as it is, the tokenizer's included: NFC of an assigned code point never changes,
    and a version that knows fewer code points reorders and composes less."""
    return unicodedata.is_normalized("NFC", text) and all(unicodedata.category(c) != "Cn" for c in set(text))


def _row_ranges(sizes: np.ndarray, threads: int) -> list[int]:
    """Bounds of contiguous row ranges of about equal bytes, ``_RANGES_PER_THREAD`` per thread and none past
    ``_RANGE_BYTES`` (a single longer row keeps its own range)."""
    total = int(sizes.sum())
    parts = max(1, threads * _RANGES_PER_THREAD, -(-total // _RANGE_BYTES))
    cuts = np.searchsorted(np.cumsum(sizes), np.arange(1, parts) * (total / parts), side="right")
    return sorted({0, *cuts.tolist(), len(sizes)})


class ByteLevelBpeEncoder:
    """One tokenizer's C encoder in this process, from :func:`_encoder_tables` of its serialization, whose digest is
    ``identity``; ``largest_id`` is the largest id of its vocabulary and added tokens, the largest
    ``tokenizer.get_vocab()`` holds. Its tables are read only, so encodes may run at once. It pickles as the tokenizer,
    rebuilt where it is unpickled."""

    def __init__(self, tokenizer: PreTrainedTokenizer, tables: dict, library: ctypes.CDLL, identity: str):
        merges, added, added_offsets = tables["merges"], tables["added"], tables["added_offsets"]
        stage1, stage2, blocks = load_unicode_tables(tables["classes"])
        model = library.bpe_model_create_ex(
            *_addresses(tables["byte_ids"], *merges),
            merges.shape[1],
            *_addresses(added, added_offsets, tables["added_ids"], tables["added_flags"]),
            len(added_offsets) - 1,
            stage1,
            stage2,
            blocks,
            int(tables["has_nfc"]),
            tables["pattern"],
            int(tables["ignore_merges"]),
        )
        if not model:
            raise RuntimeError(
                "bpe_model_create_ex refused the encoder's tables: a pattern this build left out, or no memory for them"
            )
        # Not at exit: the memory goes with the process, and a build still running on a helper thread may hold it.
        weakref.finalize(self, library.bpe_model_free, model).atexit = False
        token_ids = tables["token_ids"]
        token_table = _addresses(tables["tokens"], tables["token_offsets"], token_ids)
        if library.bpe_model_build_vocab(model, *token_table, len(token_ids), available_cpu_count()) < 0:
            raise MemoryError("bpe_model_build_vocab could not allocate the encoder's token table")
        # A row holding a code point NFC may change stays in C where Unicode's NFC check proves it NFC already: the quick
        # check, and for a code point it calls Maybe, that nothing before it composes with it.
        if tables["has_nfc"] and fast_path_on(BYTE_LEVEL_BPE_NFC_CHECK):
            status = library.bpe_model_attach_nfc_check(model, *load_nfc_check_table())
            if status == _STATUS_NO_MEMORY:
                raise MemoryError("bpe_model_attach_nfc_check could not allocate the NFC check table")
            if status != 0:
                raise RuntimeError(f"bpe_model_attach_nfc_check refused the NFC check table (status {status})")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens, self.identity, self.largest_id = tables["added_tokens"], identity, tables["largest_id"]
        # A row the C side leaves for a code point NFC may change (one the quick check does not prove NFC) is normalized
        # here and encoded in C again, unless an added token occurs in it (the backend matches added tokens before it
        # normalizes, and NFC may join a token's last character to the one after it).
        if tables["has_nfc"]:
            if is_unmaterialized_lazy_tokenizer(tokenizer):
                self._normalizer = normalizers.NFC()
            else:
                self._normalizer = tokenizer.backend_tokenizer.normalizer
        else:
            self._normalizer = None
        self._added_contents = tuple(token[1] for token in self._added_tokens if token[1])
        self._added_first = frozenset(content[0] for content in self._added_contents)

    def encode_column(
        self,
        column: pa.Array | pa.ChunkedArray,
        eos: list[int],
        cap: int | None,
        threads: int,
        allocate: Callable[[int, type], np.ndarray] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each non-empty string of ``column`` encoded as :func:`encode_texts` encodes it, on ``threads`` threads, as
        ``ids[:cap] + eos``; a null, an empty string or a row left empty yields no row. Returns the kept rows in order
        as pieces, each its int32 ids back to back and their int32 offsets from 0 (see :meth:`_assemble`), in buffers
        ``allocate(count, np.int32)`` makes where it is given (an id buffer and np.empty's otherwise). Warns of a text
        over ``model_max_length`` as the tokenizer's call does;
        raises where the tokenizer's added tokens changed since the encoder was built, and UnicodeDecodeError where a
        row is not UTF-8."""
        if _added_tokens(self._tokenizer) != self._added_tokens:
            raise RuntimeError("the tokenizer's added tokens changed after its C encoder was built; build it again")
        # byte_level_bpe.h's bpe_str_t per row, into the chunks held until the encode returns.
        rows, _chunks = column_rows(column)
        if not len(rows):
            return []
        bounds, outputs, buffers = self._encode_rows(rows, eos, cap, threads, text_is_nfc=False, allocate=allocate)
        return self._assemble(rows, eos, cap, threads, bounds, outputs, buffers)

    def _encode_rows(
        self,
        rows: np.ndarray,
        eos: list[int],
        cap: int | None,
        threads: int,
        text_is_nfc: bool,
        allocate: Callable[[int, type], np.ndarray] | None = None,
    ) -> tuple[list[int], ctypes.Array, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
        """``rows`` (bpe_str_t pairs) encoded in C, in row ranges on ``threads`` threads: the ranges' bounds, their
        outputs, and their ids, offsets (in ``allocate``'s buffers where it is given), fallback rows and fallback
        reasons."""
        # Cut by bytes and EOS ids, as a range's capacity counts them: none passes _RANGE_BYTES but by a single row.
        bounds = _row_ranges(rows[:, 1] + len(eos), threads)
        outputs, buffers = (_RangeOutput * (len(bounds) - 1))(), []
        for index, (first, last) in enumerate(itertools.pairwise(bounds)):
            # Every byte gives at most one id, and every row its EOS ids: the range never outgrows its buffer.
            capacity = int(rows[first:last, 1].sum()) + (last - first) * len(eos)
            ids, row_offsets, fallback, reasons = (
                id_buffer(capacity) if allocate is None else allocate(capacity, np.int32),
                np.empty(last - first + 1, np.int32) if allocate is None else allocate(last - first + 1, np.int32),
                np.empty(last - first, np.int64),
                np.empty(last - first, np.uint8),
            )
            outputs[index] = _RangeOutput(
                first,
                last,
                ids.ctypes.data,
                capacity,
                0,
                row_offsets.ctypes.data,
                fallback.ctypes.data,
                reasons.ctypes.data,
                last - first,
            )
            buffers.append((ids, row_offsets, fallback, reasons))
        eos_ids = np.array(eos or [0], np.int32)
        bounded = 0 if cap is None else min(max(cap, -(2**62)), 2**62)
        special = int(bool(getattr(self._tokenizer, "split_special_tokens", False)))
        word_cache = fast_path_on(BYTE_LEVEL_BPE_WORD_CACHE)
        options = _EncodeOptions(
            eos_ids.ctypes.data, len(eos), bounded, cap is not None, special, text_is_nfc, word_cache
        )
        status = self._library.bpe_encode_chunks(
            self._model,
            None,
            threads,
            rows.ctypes.data,
            ctypes.addressof(options),
            ctypes.addressof(outputs),
            len(outputs),
        )
        if status == _STATUS_NO_MEMORY:
            raise MemoryError("the C encoder could not allocate its workers")
        if status < 0:
            raise RuntimeError(f"the C encoder refused a row range (status {status})")
        return bounds, outputs, buffers

    def _assemble(
        self,
        rows: np.ndarray,
        eos: list[int],
        cap: int | None,
        threads: int,
        bounds: list[int],
        outputs: ctypes.Array,
        buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """The kept rows as pieces, in order, none copied: a row range's own C buffers where it left no row to
        :meth:`_encode_fallbacks` and none empty; otherwise :func:`_range_pieces` around those rows."""
        longest = max(output.longest_uncut for output in outputs)
        fallback_rows, reasons = (
            np.concatenate([buffer[: output.n_fallback] for output, buffer in zip(outputs, column, strict=True)])
            for column in ([b[2] for b in buffers], [b[3] for b in buffers])
        )
        spliced = {}
        if len(fallback_rows):
            texts = row_texts(rows[fallback_rows])
            encoded, longest_left = self._encode_fallbacks(texts, reasons, eos, cap, threads)
            longest = max(longest, longest_left)
            spliced = dict(zip(fallback_rows.tolist(), encoded, strict=True))
        pieces = []
        for (first, last), (range_ids, row_offsets, _, _), output in zip(
            itertools.pairwise(bounds), buffers, outputs, strict=True
        ):
            if not output.n_fallback and not output.n_empty:
                pieces.append((range_ids[: output.ids_len], row_offsets))
            else:
                pieces += _range_pieces(range_ids, row_offsets[: last - first + 1], first, spliced)
        self._tokenizer._eventual_warn_about_too_long_sequence(range(longest), None, True)
        return pieces

    def _encode_fallbacks(
        self,
        texts: list[str],
        reasons: np.ndarray,
        eos: list[int],
        cap: int | None,
        threads: int,
    ) -> tuple[list[np.ndarray], int]:
        """The rows the C encode left, each as ``ids[:cap] + eos``, and the longest of their uncut encodes. A row left
        for a code point NFC may change, in which no added token occurs, is encoded in C again with the NFC check off,
        from its NFC text (the text the Rust backend lexes): its own where :func:`_known_nfc` holds, the tokenizer's
        normalizer's otherwise. NFC never makes an added token, ASCII as each one is, out of other characters. The rest,
        and any row the C side leaves again, go through the Rust backend."""
        normalized = {}
        if self._normalizer is not None:
            for index, (reason, text) in enumerate(zip(reasons.tolist(), texts, strict=True)):
                if reason == _FALLBACK_NFC_UNSAFE and not self._holds_added_token(text):
                    nfc = text if _known_nfc(text) else self._normalizer.normalize_str(text)
                    normalized[index] = nfc.encode()
        encoded, longest = [None] * len(texts), 0
        if normalized:
            data = np.frombuffer(b"".join(normalized.values()) + b"\0", np.uint8)
            sizes = np.fromiter(map(len, normalized.values()), np.int64, len(normalized))
            rows = np.empty((len(sizes), 2), np.int64)
            rows[:, 0], rows[:, 1] = data.ctypes.data + np.cumsum(sizes) - sizes, sizes
            bounds, outputs, buffers = self._encode_rows(rows, eos, cap, threads, text_is_nfc=True)
            left = {int(row) for output, b in zip(outputs, buffers, strict=True) for row in b[2][: output.n_fallback]}
            indexes = list(normalized)
            for (first, last), (ids, row_offsets, _, _) in zip(itertools.pairwise(bounds), buffers, strict=True):
                for position, index in enumerate(indexes[first:last], start=first):
                    if position not in left:
                        low, high = row_offsets[position - first], row_offsets[position - first + 1]
                        encoded[index] = ids[low:high].copy()
            longest = max(output.longest_uncut for output in outputs)
        rust = [index for index, kept in enumerate(encoded) if kept is None]
        if rust:
            step = -(-len(rust) // threads)
            batches = [[texts[index] for index in rust[at : at + step]] for at in range(0, len(rust), step)]
            whole = [ids for batch in encode_text_batches(self._tokenizer, batches, threads) for ids in batch]
            for index, full in zip(rust, whole, strict=True):
                longest = max(longest, len(full))
                encoded[index] = np.array((full if cap is None else full[:cap]) + eos, np.int32)
        return encoded, longest

    def _holds_added_token(self, text: str) -> bool:
        # A substring search per first character: set.isdisjoint would walk the text one character object at a time.
        if not any(first in text for first in self._added_first):
            return False
        return any(content in text for content in self._added_contents)

    def __reduce__(self):
        return resolve_byte_level_bpe_encoder, (self._tokenizer,)


def _range_pieces(
    range_ids: np.ndarray, row_offsets: np.ndarray, first: int, spliced: dict[int, np.ndarray]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The kept rows of the row range starting at row ``first`` as pieces, its ids uncopied: each run of rows the C side
    wrote is a view of ``range_ids`` with its offsets rebased to 0; a row it wrote no id for (one it left, or one left
    empty) is ``spliced``'s ids for that row as a piece of its own, or nothing where it has none."""
    pieces = []
    start = 0
    rows = len(row_offsets) - 1
    for row in [*np.flatnonzero(row_offsets[1:] == row_offsets[:-1]).tolist(), rows]:
        if row > start:
            low = row_offsets[start]
            pieces.append((range_ids[low : row_offsets[row]], row_offsets[start : row + 1] - low))
        ids = spliced.get(first + row) if row < rows else None
        if ids is not None and len(ids):
            pieces.append((ids, np.array([0, len(ids)], np.int32)))
        start = row + 1
    return pieces


def _build_encoder(
    tokenizer: PreTrainedTokenizer, serialized: str | None
) -> tuple[ByteLevelBpeEncoder | GemmaSpmEncoder | None, str]:
    """The encoder of ``tokenizer`` serialized as ``serialized`` (None: not a stock fast tokenizer), or why none. The
    gate runs first; then the tables, while the compile :func:`start_byte_level_bpe_compile` started (or starts now)
    runs on its thread. A tokenizer the gate refuses and :func:`gemma_spm_unsupported_reason` accepts gets
    :func:`build_gemma_spm_encoder`'s encoder, or its reason. Where both encoders' switches are off, nothing is read."""
    if not (fast_path_on(BYTE_LEVEL_BPE) or fast_path_on(GEMMA_SPM_BPE)):
        return None, f"{BYTE_LEVEL_BPE} and {GEMMA_SPM_BPE} are off"
    with cyclic_gc_paused():
        model = parse_bpe_model(serialized, available_cpu_count()) if serialized is not None else None
        return _build_encoder_from(tokenizer, serialized, model)


def _build_encoder_from(
    tokenizer: PreTrainedTokenizer,
    serialized: str | None,
    model: ParsedBpeModel | None,
    *,
    identity: str | None = None,
) -> tuple[ByteLevelBpeEncoder | GemmaSpmEncoder | None, str]:
    """The encoder of ``tokenizer`` serialized as ``serialized``, its model read as ``model``, or why none; its identity
    is ``identity`` where given (the SHA-256 of a lazy tokenizer's ``tokenizer.json``), else the MD5 of
    ``serialized``."""
    reason = _gate(model.spec, model) if model else f"{type(tokenizer).__name__} is not a stock fast tokenizer"
    if (
        reason is not None
        and model
        and (serialized is not None or identity is not None)
        and gemma_spm_unsupported_reason(model.spec, model) is None
    ):
        if not fast_path_on(GEMMA_SPM_BPE):
            return None, f"{GEMMA_SPM_BPE} is off"
        return build_gemma_spm_encoder(tokenizer, serialized, model, identity=identity)
    if reason is None and not fast_path_on(BYTE_LEVEL_BPE):
        reason = f"{BYTE_LEVEL_BPE} is off"
    if reason is not None:
        return None, reason
    library = start_byte_level_bpe_compile(_SPLIT_PATTERNS[_split_pattern(model.spec)][1])
    tables = _encoder_tables(model.spec, model)
    identity = identity if identity is not None else hashlib.md5(serialized.encode()).hexdigest()
    try:
        return ByteLevelBpeEncoder(tokenizer, tables, _bound(library.result()), identity), ""
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        lines = (getattr(exc, "stderr", None) or "").strip().splitlines()
        return None, f"{_BUILD_FAILED} ({lines[0] if lines else exc})"


def _serialized(tokenizer: PreTrainedTokenizer) -> str | None:
    return tokenizer.backend_tokenizer.to_str() if is_stock_fast_tokenizer(tokenizer) else None


class _Prebuild:
    """An encoder build on a persistent helper thread (:func:`run_on_persistent_thread`: none ends while a CPU pin walks
    the process's threads), from a serialization read before it started, or from the raw ``tokenizer.json`` bytes of an
    unmaterialized lazy tokenizer; it reads nothing else of the tokenizer. A build that raises leaves ``built`` None, and
    the caller builds again. ``ready`` is set once the build ends. For a serialization, its signature for the map cache
    name is asked of the signing process as the build starts (:func:`request_content_signature`, off this process's
    GIL) and kept once the build is ready; without that process the thread signs from the JSON the build parsed. A cache
    name asked for meanwhile waits for it (:func:`expect_backend_signature`). For raw bytes, the thread records their
    SHA-256 instead, the lazy tokenizer's term in the map cache name."""

    def __init__(self, tokenizer: PreTrainedTokenizer, serialized: str | None, *, raw_bytes: bytes | None = None):
        self.tokenizer, self.serialized, self.built, self.ready = tokenizer, serialized, None, threading.Event()
        self.raw_bytes, self.from_lazy = raw_bytes, raw_bytes is not None
        self._task: concurrent.futures.Future | None = None
        # A tokenizer class that is no weak dictionary key is signed when the cache name is computed.
        self.signed = None
        if serialized is not None:
            with contextlib.suppress(TypeError):
                self.signed = expect_backend_signature(tokenizer, serialized)

    def start(self) -> None:
        self._task = run_on_persistent_thread("byte-level-bpe-prebuild", self.run)

    def join(self) -> None:
        """Waits for the build and its signing; an error that escaped them is logged, as a thread's uncaught one was."""
        error = self._task.exception() if self._task is not None else None
        if error is not None:
            logger.warning("The C encoder's prebuild failed", exc_info=error)

    def run(self) -> None:
        if self.from_lazy:
            raw = self.raw_bytes
            try:
                with cyclic_gc_paused(), contextlib.suppress(Exception):
                    digest = hashlib.sha256(raw).hexdigest()
                    self.tokenizer.halo_lazy_set_file_sha256(digest)
                    model = parse_bpe_model_bytes(raw, available_cpu_count())
                    self.built = _build_encoder_from(self.tokenizer, None, model, identity=digest)
            finally:
                self.raw_bytes = None
                with contextlib.suppress(Exception):
                    self.tokenizer.halo_lazy_release_raw_json_bytes()
                self.ready.set()
            return

        request = request_content_signature(self.serialized) if self.signed is not None else None
        try:
            with cyclic_gc_paused(), contextlib.suppress(Exception):
                model = parse_bpe_model(self.serialized, available_cpu_count())
                self.built = _build_encoder_from(self.tokenizer, self.serialized, model)
        finally:
            self.ready.set()
        try:
            signature = request.result() if request is not None else None
            if signature is not None:
                sign_backend_ahead(self.tokenizer, self.serialized, signature=signature)
            elif self.signed is not None:
                with cyclic_gc_paused():
                    sign_backend_ahead(self.tokenizer, self.serialized)
        finally:
            if self.signed is not None:
                self.signed.set()


def join_byte_level_bpe_prebuilds(signing: bool = True) -> list[_Prebuild]:
    """Waits for every build :func:`prebuild_byte_level_bpe_encoder` started, its signing included, and hands them over,
    so none runs on. With ``signing`` False it waits for the builds alone, as :func:`_take_built_prebuilds`: a build
    still signing signs on, on its helper thread, for whoever reads that signature (:func:`backend_content_signature`
    waits for it), and the next join waits for it."""
    if not signing:
        return _take_built_prebuilds()
    joined = []
    while _prebuilds:
        joined.append(_prebuilds.pop())
        joined[-1].join()
    while _signing_prebuilds:
        _signing_prebuilds.pop().join()
    return joined


def _take_built_prebuilds() -> list[_Prebuild]:
    """Every started build once its encoder is ready; a build still signing finishes on its helper thread, and the next
    :func:`join_byte_level_bpe_prebuilds` joins it."""
    taken = []
    while _prebuilds:
        taken.append(_prebuilds.pop())
        taken[-1].ready.wait()
        _signing_prebuilds.append(taken[-1])
    return taken


def prebuild_byte_level_bpe_encoder(tokenizer: PreTrainedTokenizer) -> None:
    """Starts building the C encoder of a stock fast ``tokenizer`` on a thread, from its serialization read here (or the
    raw ``tokenizer.json`` bytes of an unmaterialized lazy tokenizer); the next :func:`resolve_byte_level_bpe_encoder` or
    :func:`join_byte_level_bpe_prebuilds` joins it. Where ``HALO_ENCODER_PREBUILD`` is off, nothing starts: the resolve
    builds the encoder when the bake asks for it."""
    join_byte_level_bpe_prebuilds()
    if is_stock_fast_tokenizer(tokenizer) and fast_path_on(ENCODER_PREBUILD):
        if fast_path_on(BPE_MODEL_JSON):
            start_bpe_model_json_compile()
        if is_unmaterialized_lazy_tokenizer(tokenizer):
            prebuild = _Prebuild(tokenizer, None, raw_bytes=tokenizer.halo_lazy_raw_json_bytes())
        else:
            prebuild = _Prebuild(tokenizer, tokenizer.backend_tokenizer.to_str())
        try:
            prebuild.start()
        except BaseException:
            if prebuild.signed is not None:  # nobody will sign: a cache name must not wait for it
                prebuild.signed.set()
            raise
        _prebuilds.append(prebuild)


def resolve_byte_level_bpe_encoder(tokenizer: PreTrainedTokenizer) -> ByteLevelBpeEncoder | GemmaSpmEncoder | None:
    """The C encoder of ``tokenizer`` (Gemma's for a tokenizer of that shape), or None where it cannot give the Rust
    backend's ids: a tokenizer neither encoder serves (logged at INFO), or no C compiler (a warning). Joins any
    prebuild first, and takes its encoder only where it built for this very tokenizer object, still serialized as it
    was when the build began."""
    if is_unmaterialized_lazy_tokenizer(tokenizer):
        joined = _take_built_prebuilds()
        built = [p.built for p in joined if p.tokenizer is tokenizer and p.from_lazy and p.built]
        if built:
            encoder, reason = built[0]
        else:
            raw_bytes = tokenizer.halo_lazy_raw_json_bytes()
            with cyclic_gc_paused():
                model = parse_bpe_model_bytes(raw_bytes, available_cpu_count())
                digest = hashlib.sha256(raw_bytes).hexdigest()
                encoder, reason = _build_encoder_from(tokenizer, None, model, identity=digest)
            tokenizer.halo_lazy_release_raw_json_bytes()
    else:
        serialized = _serialized(tokenizer)
        joined = _take_built_prebuilds()
        built = [p.built for p in joined if p.tokenizer is tokenizer and p.serialized == serialized and p.built]
        encoder, reason = built[0] if built else _build_encoder(tokenizer, serialized)
    if encoder is None:
        log = logger.warning if _A_BUILD_FAILED.match(reason) else logger.info
        log(f"Tokenizing raw text with the Rust backend alone: {reason}.")
    return encoder
