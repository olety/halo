"""A C encoder for SentencePiece-style BPE of Gemma 4's shape (normalizer Replace(" " -> "▁"), the normalized text
kept whole, BPE with byte fallback and without ignore_merges, added tokens matched before normalization), giving the
ids encode_texts gives, row for row; a row it cannot prove goes whole to the Rust backend. The byte-level encoder's
build calls build_gemma_spm_encoder for a tokenizer gemma_spm_unsupported_reason accepts."""

import concurrent.futures
import ctypes
import hashlib
import itertools
import json
import os
import re
import subprocess
import weakref
from pathlib import Path

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.model_loading.native_build import row_ranges, start_c_library_compile
from halo.model_loading.tokenizer_backend import encode_text_batches

_SOURCE = Path(__file__).with_suffix(".c")
_NORMALIZER = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
_BYTE_FALLBACK_NAMES = [f"<0x{byte:02X}>" for byte in range(256)]
# The vocabulary pieces the C table of ASCII pieces holds: ASCII without the space, and "▁", which stands for it.
_ASCII_PIECE_CHARACTERS = frozenset(chr(code) for code in range(128) if code != ord(" ")) | {"▁"}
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

    _fields_ = [("eos", _P), ("n_eos", _I64), ("cap", _I64), ("has_cap", _I32), ("encode_special_tokens", _I32)]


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


def _merge_ids(model: dict) -> np.ndarray | None:
    """Each merge's left, right and merged ids, in rank order; None where a merge names a token outside the vocab."""
    vocab = model["vocab"]
    pairs = [pair.split(" ", 1) if isinstance(pair, str) else pair for pair in model["merges"]]
    ids = [vocab.get(name) for left, right in pairs for name in (left, right, left + right)]
    return None if None in ids else np.array(ids, np.int64).reshape(-1, 3).T.copy()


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


def gemma_spm_unsupported_reason(spec: dict) -> str | None:
    """Why the C encoder does not take the tokenizer serialized as ``spec`` (its ``to_str()`` parsed), or None. It
    reads no merge: :func:`build_gemma_spm_encoder` reads them once, for its tables, and refuses a merge naming a token
    outside the vocabulary there."""
    model = spec.get("model") or {}
    if model.get("type") != "BPE":
        return f"its model is {model.get('type')!r}, not BPE"
    if model.get("dropout") not in (None, 0.0):
        return f"its BPE drops merges at random (dropout {model.get('dropout')!r})"
    if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        return "its BPE sets a continuing-subword prefix or an end-of-word suffix"
    if spec.get("normalizer") != _NORMALIZER:
        return f"its normalizer is {spec.get('normalizer')!r}, not Replace(' ' -> '▁')"
    if not _leaves_text_whole(spec.get("pre_tokenizer")):
        return f"its pre-tokenizer {spec.get('pre_tokenizer')!r} splits the normalized text"
    if model.get("byte_fallback") is not True:
        return "its BPE has no byte fallback"
    if model.get("ignore_merges", False) is not False:
        return "its BPE ignores merges for whole-word vocabulary hits"
    vocab = model.get("vocab") or {}
    if not vocab:
        return "its vocabulary is empty"
    added = spec.get("added_tokens") or []
    if not 0 <= min(vocab.values()) <= max([*vocab.values(), *(token["id"] for token in added)]) <= _INT32_MAX:
        return "its vocabulary or added tokens hold ids outside int32"
    if "▁" not in vocab:
        return "its vocabulary lacks '▁'"
    if not all(name in vocab for name in _BYTE_FALLBACK_NAMES):
        return "its vocabulary lacks one of the 256 byte tokens <0x00>..<0xFF>"
    if any(token.get("normalized") for token in added):
        return "it has an added token matched after normalization"
    if _adds_ids_without_specials(spec.get("post_processor")):
        return "its post-processor adds ids even without special tokens"
    return None


def _added_tokens(tokenizer: PreTrainedTokenizer) -> list[tuple]:
    """The tokenizer's added tokens with every flag the C encoder reads."""
    decoder = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    return sorted(
        (index, token.content, token.normalized, token.lstrip, token.rstrip, token.single_word, token.special)
        for index, token in decoder.items()
    )


def _encoder_tables(spec: dict, merges: np.ndarray) -> dict:
    """The C encoder's tables from ``spec``, which :func:`gemma_spm_unsupported_reason` accepted, and its merge ids
    (:func:`_merge_ids`)."""
    model, added = spec["model"], spec.get("added_tokens") or []
    vocab = model["vocab"]
    contents = [token["content"].encode() for token in added]
    char_codes, char_ids, pieces, piece_ids = [], [], [], []
    for key, index in vocab.items():
        if len(key) == 1 and ord(key) >= 0x80:
            char_codes.append(ord(key))
            char_ids.append(index)
        elif len(key) >= 2 and _ASCII_PIECE_CHARACTERS.issuperset(key):
            # No normalized text holds an ASCII space, so the piece's "▁" stands for one without ambiguity.
            pieces.append(key.replace("▁", " ").encode("ascii"))
            piece_ids.append(index)
    flags = [
        (token.get("special") and 1 or 0)
        | (token.get("normalized") and 2 or 0)
        | (token.get("lstrip") and 4 or 0)
        | (token.get("rstrip") and 8 or 0)
        | (token.get("single_word") and 16 or 0)
        for token in added
    ]
    byte_ids = np.array([vocab[name] for name in _BYTE_FALLBACK_NAMES], np.int32)
    return {
        "byte_ids": byte_ids,
        "ascii_ids": np.array([vocab.get(chr(code), -1) for code in range(128)], np.int32),
        "space_id": int(vocab["▁"]),
        "newline_id": int(vocab.get("\n", byte_ids[ord("\n")])),
        "char_codes": np.array(char_codes, np.uint32),
        "char_ids": np.array(char_ids, np.int32),
        "merges": merges.astype(np.int32),
        "added": np.frombuffer(b"".join(contents) + b"\0", np.uint8),
        "added_offsets": np.array([0, *itertools.accumulate(map(len, contents))], np.int32),
        "added_ids": np.array([token["id"] for token in added], np.int32),
        "added_flags": np.array(flags, np.uint8),
        "pieces": np.frombuffer(b"".join(pieces) + b"\0", np.uint8),
        "piece_offsets": np.array([0, *itertools.accumulate(map(len, pieces))], np.int64),
        "piece_ids": np.array(piece_ids, np.int32),
        "largest_id": max([*vocab.values(), *(token["id"] for token in added)]),
    }


def _bound(library: ctypes.CDLL) -> ctypes.CDLL:
    for name, (result, arguments) in _SIGNATURES.items():
        getattr(library, name).restype, getattr(library, name).argtypes = result, arguments
    return library


def start_gemma_spm_compile() -> concurrent.futures.Future:
    """Starts compiling the C encoder on a thread, once per process; the future holds the library, or the compile's
    OSError or CalledProcessError."""
    return start_c_library_compile("gemma_spm_bpe", [_SOURCE])


def start_gemma_spm_compile_for(tokenizer_json: Path) -> bool:
    """Starts the compile (:func:`start_gemma_spm_compile`) when ``tokenizer_json`` has the normalizer and the
    pre-tokenizer this encoder takes, read from its first MiB without parsing its vocabulary; returns whether it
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
    start_gemma_spm_compile()
    return True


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
        weakref.finalize(self, library.gemma_model_free, model)
        pieces = (tables["pieces"], tables["piece_offsets"], tables["piece_ids"])
        built = library.gemma_model_build_ascii_vocab(
            model,
            *(_address(array) for array in pieces),
            len(tables["piece_ids"]),
            min(_BUILD_THREADS, len(os.sched_getaffinity(0))),
        )
        if built < 0:
            raise MemoryError(f"gemma_model_build_ascii_vocab could not build its piece table (status {built})")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens, self.identity, self.largest_id = _added_tokens(tokenizer), identity, tables["largest_id"]

    def encode_column(
        self, column: pa.Array | pa.ChunkedArray, eos: list[int], cap: int | None, threads: int
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each non-empty string of ``column`` encoded as :func:`encode_texts` encodes it, on ``threads`` threads, as
        ``ids[:cap] + eos``; a null, an empty string or a row left empty yields no row. Returns the kept rows in order
        as pieces, each its int32 ids back to back and their int32 offsets from 0: a C row range's own buffers,
        uncopied, unless it left a row to the Rust backend or holds a row left empty. Warns of a text over
        ``model_max_length`` as the tokenizer's call does; raises where the tokenizer's added tokens changed since
        the encoder was built, and UnicodeDecodeError where a row is not UTF-8."""
        if _added_tokens(self._tokenizer) != self._added_tokens:
            raise RuntimeError("the tokenizer's added tokens changed after its C encoder was built; build it again")
        chunks = (
            (pa.chunked_array([column]) if isinstance(column, pa.Array) else column).cast(pa.large_string()).chunks
        )
        array = chunks[0] if len(chunks) == 1 else pa.concat_arrays([pa.array([], pa.large_string()), *chunks])
        offsets = np.frombuffer(array.buffers()[1] or np.zeros(1, np.int64), np.int64)[array.offset :][
            : len(array) + 1
        ]
        data = np.frombuffer(array.buffers()[2] or b"\0", np.uint8)
        keep = offsets[1:] > offsets[:-1]
        if array.null_count:
            keep &= array.is_valid().to_numpy(zero_copy_only=False)
        starts, ends = offsets[:-1][keep], offsets[1:][keep]
        if not len(starts):
            return []
        # gemma_spm_bpe.h's gemma_str_t per row: its first byte's address and its length.
        rows = np.empty((len(starts), 2), np.int64)
        rows[:, 0], rows[:, 1] = data.ctypes.data + starts, ends - starts
        bounds = row_ranges(rows[:, 1], threads)
        outputs, buffers = (_RangeOutput * (len(bounds) - 1))(), []
        for index, (first, last) in enumerate(itertools.pairwise(bounds)):
            # A byte gives at most one id (a character in the vocabulary, or a byte token), and a row its EOS ids.
            capacity = int(rows[first:last, 1].sum()) + (last - first) * len(eos)
            ids = np.empty(capacity, np.int32)
            row_offsets, fallback = np.empty(last - first + 1, np.int32), np.empty(last - first, np.int64)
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
        options = _EncodeOptions(eos_ids.ctypes.data, len(eos), bounded, cap is not None, special)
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
        return self._pieces(data, starts, ends, eos, cap, threads, outputs, buffers)

    def _pieces(
        self,
        data: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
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
            texts = [
                data[a:b].tobytes().decode() for a, b in zip(starts[fallback_rows], ends[fallback_rows], strict=True)
            ]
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
                offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
                pieces.append((np.concatenate(rows).astype(np.int32, copy=False), offsets))
        self._tokenizer._eventual_warn_about_too_long_sequence(range(longest), None, True)
        return pieces

    def __reduce__(self):
        return rebuild_gemma_spm_encoder, (self._tokenizer,)


def build_gemma_spm_encoder(
    tokenizer: PreTrainedTokenizer, serialized: str, spec: dict
) -> tuple[GemmaSpmEncoder | None, str]:
    """The C encoder of ``tokenizer``, serialized as ``serialized`` and parsed as ``spec``, or None and why not: the
    shape :func:`gemma_spm_unsupported_reason` names, a merge naming a token outside the vocabulary, or a host where
    gemma_spm_bpe.c does not build. Every merge is read once, here."""
    reason = gemma_spm_unsupported_reason(spec)
    if reason is not None:
        return None, reason
    compiled = start_gemma_spm_compile()
    merges = _merge_ids(spec["model"])
    if merges is None:
        return None, "a merge names a token outside the vocabulary"
    tables, identity = _encoder_tables(spec, merges), hashlib.md5(serialized.encode()).hexdigest()
    try:
        return GemmaSpmEncoder(tokenizer, tables, _bound(compiled.result()), identity), ""
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        lines = (getattr(exc, "stderr", None) or "").strip().splitlines()
        return None, f"gemma_spm_bpe.c did not build ({lines[0] if lines else exc})"


def rebuild_gemma_spm_encoder(tokenizer: PreTrainedTokenizer) -> GemmaSpmEncoder:
    """The C encoder of ``tokenizer`` as it serializes now; raises where it no longer takes one."""
    serialized = tokenizer.backend_tokenizer.to_str()
    encoder, reason = build_gemma_spm_encoder(tokenizer, serialized, json.loads(serialized))
    if encoder is None:
        raise RuntimeError(f"the Gemma C encoder cannot be rebuilt for this tokenizer: {reason}")
    return encoder
