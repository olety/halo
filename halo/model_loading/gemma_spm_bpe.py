"""A C encoder for SentencePiece-style BPE of Gemma 4's shape (normalizer Replace(" " -> "▁"), the normalized text
kept whole, BPE with byte fallback and without ignore_merges, added tokens matched before normalization), giving the
ids encode_texts gives, row for row; a row it cannot prove goes whole to the Rust backend. The byte-level encoder's
build calls build_gemma_spm_encoder for a tokenizer gemma_spm_unsupported_reason accepts."""

import concurrent.futures
import ctypes
import hashlib
import itertools
import json
import re
import subprocess
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.env import (
    BPE_MODEL_JSON,
    GEMMA_PAIR_BARRIERS,
    GEMMA_PIECE_CACHE,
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
from halo.model_loading.lazy_tokenizer import is_unmaterialized_lazy_tokenizer
from halo.model_loading.native_build import (
    column_rows,
    id_buffer,
    row_ranges,
    row_texts,
    start_c_library_compile,
)
from halo.model_loading.tokenizer_backend import encode_text_batches

_SOURCE = Path(__file__).with_suffix(".c")
_NORMALIZER = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
_BYTE_FALLBACK_NAMES = [f"<0x{byte:02X}>" for byte in range(256)]
# The code point of "▁", which stands for the space in the C table of ASCII pieces (ASCII without the space, and "▁").
_SPACE_PIECE = 0x2581
_INT32_MAX = (1 << 31) - 1
# Threads that verify the ASCII pieces' own BPE while the encoder builds.
_BUILD_THREADS = 16
# The head of tokenizer.json read for its normalizer and pre-tokenizer, which precede the vocabulary.
_HEAD_BYTES = 1 << 20
# gemma_spm_bpe.h's statuses.
_STATUS_NO_MEMORY = -2

_P, _I64, _I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
_SIGNATURES = {
    "gemma_model_create": (_P, [_P, _P, _I32, _I32, _P, _P, _I64, _P, _P, _P, _I64, _P, _P, _P, _P, _I32]),
    "gemma_model_build_ascii_vocab": (_I64, [_P, _P, _P, _P, _I64, _I32]),
    "gemma_model_free": (None, [_P]),
    "gemma_encode_chunks": (_I32, [_P, _P, _I32, _P, _P, _P, _I32]),
}


class _EncodeOptions(ctypes.Structure):
    """gemma_spm_bpe.h's gemma_encode_opts_t."""

    _fields_ = [
        ("eos", _P),
        ("n_eos", _I64),
        ("cap", _I64),
        ("has_cap", _I32),
        ("encode_special_tokens", _I32),
        ("use_piece_cache", _I32),
        ("use_pair_barriers", _I32),
    ]


class _RangeOutput(ctypes.Structure):
    """gemma_spm_bpe.h's gemma_chunk_out_t: one range of rows, its ids, int32 offsets and the rows left to Rust."""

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


def _adds_ids_without_specials(processor: dict | None) -> bool:
    """Whether the post-processor adds ids even when special tokens are not added."""
    if processor is None or processor["type"] == "ByteLevel":
        return False
    if processor["type"] == "Sequence":
        return any(map(_adds_ids_without_specials, processor["processors"]))
    return (
        processor["type"] != "TemplateProcessing"
        or [list(piece) for piece in processor["single"]].count(["Sequence"]) != 1
    )


def _leaves_text_whole(pre_tokenizer: dict | None) -> bool:
    """None, or a split on the ASCII space: after the normalizer turns every space into "▁", neither splits."""
    if pre_tokenizer is None:
        return True
    split_on_space = pre_tokenizer.get("type") == "Split" and pre_tokenizer.get("pattern") == {"String": " "}
    return split_on_space and pre_tokenizer.get("invert") is False


def gemma_spm_unsupported_reason(spec: dict, model: ParsedBpeModel | None = None) -> str | None:
    """Why the C encoder does not take the tokenizer serialized as ``spec`` (its ``to_str()`` parsed), or None; its
    model's vocabulary and merges are read from ``model`` (:func:`parse_bpe_model`; from ``spec`` itself where none is
    given)."""
    settings = spec.get("model") or {}
    if settings.get("type") != "BPE":
        return f"its model is {settings.get('type')!r}, not BPE"
    if settings.get("dropout") not in (None, 0.0):
        return f"its BPE drops merges at random (dropout {settings.get('dropout')!r})"
    if settings.get("continuing_subword_prefix") or settings.get("end_of_word_suffix"):
        return "its BPE sets a continuing-subword prefix or an end-of-word suffix"
    if spec.get("normalizer") != _NORMALIZER:
        return f"its normalizer is {spec.get('normalizer')!r}, not Replace(' ' -> '▁')"
    if not _leaves_text_whole(spec.get("pre_tokenizer")):
        return f"its pre-tokenizer {spec.get('pre_tokenizer')!r} splits the normalized text"
    if settings.get("byte_fallback") is not True:
        return "its BPE has no byte fallback"
    if settings.get("ignore_merges", False) is not False:
        return "its BPE ignores merges for whole-word vocabulary hits"
    model = bpe_model_from_spec(spec) if model is None else model
    if not len(model.ids):
        return "its vocabulary is empty"
    added = spec.get("added_tokens") or []
    if not 0 <= model.ids.min() <= max([int(model.ids.max()), *(token["id"] for token in added)]) <= _INT32_MAX:
        return "its vocabulary or added tokens hold ids outside int32"
    if model.find("▁") is None:
        return "its vocabulary lacks '▁'"
    if any(model.find(name) is None for name in _BYTE_FALLBACK_NAMES):
        return "its vocabulary lacks one of the 256 byte tokens <0x00>..<0xFF>"
    if any(token.get("normalized") for token in added):
        return "it has an added token matched after normalization"
    if _adds_ids_without_specials(spec.get("post_processor")):
        return "its post-processor adds ids even without special tokens"
    if model.merges is None:
        return "a merge names a token outside the vocabulary"
    return None


def _added_tokens(tokenizer: PreTrainedTokenizer) -> list[tuple]:
    """The tokenizer's added tokens with every flag the C encoder reads; an unmaterialized lazy tokenizer's from its
    proven tokenizer.json, without loading the stock tokenizer."""
    if is_unmaterialized_lazy_tokenizer(tokenizer):
        return sorted(
            (index, content, normalized, lstrip, rstrip, single_word, special)
            for index, content, special, normalized, lstrip, rstrip, single_word in tokenizer.halo_lazy_added_tokens_tuple()
        )
    decoder = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    return sorted(
        (index, token.content, token.normalized, token.lstrip, token.rstrip, token.single_word, token.special)
        for index, token in decoder.items()
    )


def _encoder_tables(spec: dict, model: ParsedBpeModel) -> dict:
    """The C encoder's tables from ``spec`` and its model read as ``model``, which :func:`gemma_spm_unsupported_reason`
    accepted: each single code point past ASCII a character of the table, each name of two or more code points of
    ASCII but the space, or "▁", an ASCII piece (its "▁" stands for a space: no normalized text holds one), in the
    vocabulary's order."""
    added = spec.get("added_tokens") or []
    contents = [token["content"].encode() for token in added]
    points, sizes, first = model.code_points, np.diff(model.code_point_offsets), model.code_point_offsets[:-1]
    piece_points = ((points < 0x80) & (points != ord(" "))) | (points == _SPACE_PIECE)
    pieces_only = np.zeros(len(sizes), bool)
    filled = sizes > 0
    if filled.any():  # an empty name holds no code point, so the reductions cover each filled name's own points
        pieces_only[filled] = np.logical_and.reduceat(piece_points, first[filled])
    characters = np.zeros(len(sizes), bool)
    characters[sizes == 1] = points[first[sizes == 1]] >= 0x80
    pieces = (sizes >= 2) & pieces_only
    piece_bytes = points[np.repeat(pieces, sizes)]
    flags = [
        (token.get("special") and 1 or 0)
        | (token.get("normalized") and 2 or 0)
        | (token.get("lstrip") and 4 or 0)
        | (token.get("rstrip") and 8 or 0)
        | (token.get("single_word") and 16 or 0)
        for token in added
    ]
    byte_ids = np.array([model.find(name) for name in _BYTE_FALLBACK_NAMES], np.int32)
    newline = model.find("\n")
    return {
        "byte_ids": byte_ids,
        "ascii_ids": np.array([_or_absent(model.find(chr(code))) for code in range(128)], np.int32),
        "space_id": int(model.find("▁")),
        "newline_id": int(byte_ids[ord("\n")] if newline is None else newline),
        "char_codes": points[first[characters]].astype(np.uint32),
        "char_ids": model.ids[characters].astype(np.int32),
        "merges": model.merges.astype(np.int32),
        "added": np.frombuffer(b"".join(contents) + b"\0", np.uint8),
        "added_offsets": np.array([0, *itertools.accumulate(map(len, contents))], np.int32),
        "added_ids": np.array([token["id"] for token in added], np.int32),
        "added_flags": np.array(flags, np.uint8),
        "pieces": np.append(
            np.where(piece_bytes == _SPACE_PIECE, ord(" "), piece_bytes).astype(np.uint8), np.uint8(0)
        ),
        "piece_offsets": np.concatenate(([0], np.cumsum(sizes[pieces]))).astype(np.int64),
        "piece_ids": model.ids[pieces].astype(np.int32),
        "largest_id": max([int(model.ids.max()), *(token["id"] for token in added)]),
    }


def _or_absent(found: int | None) -> int:
    return -1 if found is None else found


def _bound(library: ctypes.CDLL) -> ctypes.CDLL:
    for name, (result, arguments) in _SIGNATURES.items():
        getattr(library, name).restype, getattr(library, name).argtypes = result, arguments
    return library


# gemma_spm_bpe.c's units (GEMMA_UNITS), one compile each, all at once: the encode path, the chunk workers, the model
# build, the vocabulary's self-check. The encode path is about two thirds of the whole file's compile.
_UNITS = tuple((f"-DGEMMA_UNITS={1 << unit}",) for unit in (1, 2, 3, 4))


def start_gemma_spm_compile() -> concurrent.futures.Future:
    """Starts compiling the C encoder on a thread, once per process, in its units at once at -O1 where
    ``HALO_NATIVE_COMPILE_UNITS`` is on (the encoder's build waits for this compile once the tokenizer loads lazily),
    else whole at -O3; the future holds the library, or the compile's OSError or CalledProcessError."""
    if fast_path_on(NATIVE_COMPILE_UNITS):
        return start_c_library_compile("gemma_spm_bpe", [_SOURCE], ("-O1", "-pipe"), _UNITS)
    return start_c_library_compile("gemma_spm_bpe", [_SOURCE], ("-O3",))


def start_gemma_spm_compile_for(tokenizer_json: Path) -> bool:
    """Starts the compile (:func:`start_gemma_spm_compile`, and the model reader's) when ``tokenizer_json`` has the
    normalizer and the pre-tokenizer this encoder takes, read from its first MiB without parsing its vocabulary; returns whether it
    started. An unreadable file, or one whose fields are not in that head, starts nothing."""
    try:
        with open(tokenizer_json, "rb") as handle:
            head = handle.read(_HEAD_BYTES).decode("utf-8", errors="ignore")
    except OSError:
        return False
    fields = {}
    for key in ("normalizer", "pre_tokenizer"):
        found = re.search(rf'"{key}"\s*:\s*', head)
        if found is None:
            return False
        try:
            fields[key] = json.JSONDecoder().raw_decode(head, found.end())[0]
        except json.JSONDecodeError:
            return False
    if fields["normalizer"] != _NORMALIZER or not _leaves_text_whole(fields["pre_tokenizer"]):
        return False
    if not fast_path_on(GEMMA_SPM_BPE):
        return False
    start_gemma_spm_compile()
    if fast_path_on(BPE_MODEL_JSON):
        start_bpe_model_json_compile()
    return True


def _build_threads() -> int:
    """The table build's threads: every CPU the process may use, as for each native step before the bake, at most
    :data:`_BUILD_THREADS`."""
    return min(_BUILD_THREADS, available_cpu_count())


def _address(array: np.ndarray) -> int:
    return array.ctypes.data if len(array) else 0


class GemmaSpmEncoder:
    """One tokenizer's C encoder in this process, from the tables of its serialization, whose digest is ``identity``;
    ``largest_id`` is the largest id of its vocabulary and added tokens. Its tables are read only, so encodes may run
    at once. It pickles as the tokenizer, rebuilt where it is unpickled."""

    def __init__(self, tokenizer: PreTrainedTokenizer, tables: dict, library: ctypes.CDLL, identity: str):
        merges, added_offsets = tables["merges"], tables["added_offsets"]
        model = library.gemma_model_create(
            tables["byte_ids"].ctypes.data,
            tables["ascii_ids"].ctypes.data,
            tables["space_id"],
            tables["newline_id"],
            _address(tables["char_codes"]),
            _address(tables["char_ids"]),
            len(tables["char_codes"]),
            *(row.ctypes.data for row in merges),
            merges.shape[1],
            tables["added"].ctypes.data,
            added_offsets.ctypes.data,
            _address(tables["added_ids"]),
            _address(tables["added_flags"]),
            len(added_offsets) - 1,
        )
        if not model:
            raise MemoryError("gemma_model_create could not allocate the encoder's tables")
        # Not at exit: the memory goes with the process, and a build still running on a helper thread may hold it.
        weakref.finalize(self, library.gemma_model_free, model).atexit = False
        pieces = (tables["pieces"], tables["piece_offsets"], tables["piece_ids"])
        built = library.gemma_model_build_ascii_vocab(
            model,
            *(_address(array) for array in pieces),
            len(tables["piece_ids"]),
            _build_threads(),
        )
        if built < 0:
            raise MemoryError(f"gemma_model_build_ascii_vocab could not build its piece table (status {built})")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens, self.identity, self.largest_id = _added_tokens(tokenizer), identity, tables["largest_id"]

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
        as pieces, each its int32 ids back to back and their int32 offsets from 0: a C row range's own buffers (made by
        ``allocate(count, np.int32)`` where it is given), uncopied, unless it left a row to the Rust backend or holds a
        row left empty.
        Warns of a text over ``model_max_length`` as the tokenizer's call does; raises where the tokenizer's added
        tokens changed since the encoder was built, and UnicodeDecodeError where a row is not UTF-8."""
        if _added_tokens(self._tokenizer) != self._added_tokens:
            raise RuntimeError("the tokenizer's added tokens changed after its C encoder was built; build it again")
        # gemma_spm_bpe.h's gemma_str_t per row, into the chunks held until the encode returns.
        rows, _chunks = column_rows(column)
        if not len(rows):
            return []
        # Cut by bytes and EOS ids, as a range's capacity counts them.
        bounds = row_ranges(rows[:, 1] + len(eos), threads)
        outputs, buffers = (_RangeOutput * (len(bounds) - 1))(), []
        for index, (first, last) in enumerate(itertools.pairwise(bounds)):
            # A byte gives at most one id (a character in the vocabulary, or a byte token), and a row its EOS ids.
            capacity = int(rows[first:last, 1].sum()) + (last - first) * len(eos)
            ids = id_buffer(capacity) if allocate is None else allocate(capacity, np.int32)
            row_offsets = (
                np.empty(last - first + 1, np.int32) if allocate is None else allocate(last - first + 1, np.int32)
            )
            fallback = np.empty(last - first, np.int64)
            outputs[index] = _RangeOutput(
                first,
                last,
                ids.ctypes.data,
                capacity,
                0,
                row_offsets.ctypes.data,
                fallback.ctypes.data,
                None,
                last - first,
            )
            buffers.append((ids, row_offsets, fallback))
        eos_ids = np.array(eos or [0], np.int32)
        bounded = 0 if cap is None else min(max(cap, -(2**62)), 2**62)
        special = int(bool(getattr(self._tokenizer, "split_special_tokens", False)))
        piece_cache = int(fast_path_on(GEMMA_PIECE_CACHE))
        pair_barriers = int(fast_path_on(GEMMA_PAIR_BARRIERS))
        options = _EncodeOptions(
            eos_ids.ctypes.data, len(eos), bounded, cap is not None, special, piece_cache, pair_barriers
        )
        status = self._library.gemma_encode_chunks(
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
        if status < 0 or any(output.status < 0 for output in outputs):
            raise RuntimeError(f"the C encoder refused a row range (status {status})")
        return self._pieces(rows, eos, cap, threads, outputs, buffers)

    def _pieces(
        self,
        rows: np.ndarray,
        eos: list[int],
        cap: int | None,
        threads: int,
        outputs: ctypes.Array,
        buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each C row range's ids and offsets, with the rows it left to the Rust backend spliced in and its empty rows
        left out; a range with neither is handed on as the C side wrote it."""
        longest = max(output.longest_uncut for output in outputs)
        fallback_rows = np.concatenate(
            [fallback[: output.n_fallback] for output, (_, _, fallback) in zip(outputs, buffers, strict=True)]
        )
        spliced = {}
        if len(fallback_rows):
            texts = row_texts(rows[fallback_rows])
            step = -(-len(texts) // threads)
            batches = [texts[index : index + step] for index in range(0, len(texts), step)]
            encoded = [ids for batch in encode_text_batches(self._tokenizer, batches, threads) for ids in batch]
            for row, full in zip(fallback_rows.tolist(), encoded, strict=True):
                longest = max(longest, len(full))
                spliced[row] = np.array((full if cap is None else full[:cap]) + eos, np.int32)
        pieces = []
        for output, (range_ids, row_offsets, fallback) in zip(outputs, buffers, strict=True):
            ids = range_ids[: output.ids_len]
            if not output.n_fallback and output.n_empty == 0:
                pieces.append((ids, row_offsets))
                continue
            left = set(fallback[: output.n_fallback].tolist())
            rows = [
                spliced[row] if row in left else ids[row_offsets[k] : row_offsets[k + 1]]
                for k, row in enumerate(range(output.row_begin, output.row_end))
            ]
            rows = [row for row in rows if len(row)]
            if rows:
                lengths = np.fromiter(map(len, rows), np.int64, len(rows))
                offsets = np.concatenate(([0], np.cumsum(lengths)))
                if offsets[-1] > _INT32_MAX:
                    raise OverflowError("a row range's ids pass int32 offsets: encode the column in smaller ranges")
                offsets = offsets.astype(np.int32)
                pieces.append((np.concatenate(rows).astype(np.int32, copy=False), offsets))
        self._tokenizer._eventual_warn_about_too_long_sequence(range(longest), None, True)
        return pieces

    def __reduce__(self):
        return rebuild_gemma_spm_encoder, (self._tokenizer,)


def build_gemma_spm_encoder(
    tokenizer: PreTrainedTokenizer, serialized: str | None, model: ParsedBpeModel, *, identity: str | None = None
) -> tuple[GemmaSpmEncoder | None, str]:
    """The C encoder of ``tokenizer``, serialized as ``serialized`` and its model read as ``model``
    (:func:`parse_bpe_model`), or None and why not: the shape :func:`gemma_spm_unsupported_reason` names, or a host
    where gemma_spm_bpe.c does not build. Its identity is ``identity`` where given (the SHA-256 of a lazy tokenizer's
    ``tokenizer.json``, whose model was read from those bytes), else the MD5 of ``serialized``."""
    reason = gemma_spm_unsupported_reason(model.spec, model)
    if reason is not None:
        return None, reason
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, "this host's pointers are not 64-bit, as the row views gemma_spm_bpe.c reads are laid out"
    compiled = start_gemma_spm_compile()
    tables = _encoder_tables(model.spec, model)
    identity = identity if identity is not None else hashlib.md5(serialized.encode()).hexdigest()
    try:
        return GemmaSpmEncoder(tokenizer, tables, _bound(compiled.result()), identity), ""
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        lines = (getattr(exc, "stderr", None) or "").strip().splitlines()
        return None, f"gemma_spm_bpe.c did not build ({lines[0] if lines else exc})"


def rebuild_gemma_spm_encoder(tokenizer: PreTrainedTokenizer) -> GemmaSpmEncoder:
    """The C encoder of ``tokenizer`` as it serializes now (an unmaterialized lazy tokenizer's from its tokenizer.json,
    still unloaded); raises where it no longer takes one."""
    if is_unmaterialized_lazy_tokenizer(tokenizer):
        raw = tokenizer.halo_lazy_raw_json_bytes()
        model = parse_bpe_model_bytes(raw, _build_threads())
        encoder, reason = build_gemma_spm_encoder(tokenizer, None, model, identity=hashlib.sha256(raw).hexdigest())
    else:
        serialized = tokenizer.backend_tokenizer.to_str()
        encoder, reason = build_gemma_spm_encoder(tokenizer, serialized, parse_bpe_model(serialized, _build_threads()))
    if encoder is None:
        raise RuntimeError(f"the Gemma C encoder cannot be rebuilt for this tokenizer: {reason}")
    return encoder
