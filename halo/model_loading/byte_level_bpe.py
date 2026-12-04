"""A C encoder of byte-level BPE tokenizers with the Qwen2 pre-tokenizer, for the raw-text bake: the ids
:func:`encode_texts` gives, from ``byte_level_bpe.c`` compiled once per process into a temporary directory removed as
soon as the library is loaded. It encodes an Arrow string column on threads; a row it cannot prove it reproduces (a code
point NFC may change, invalid UTF-8, an added token it does not match itself) goes whole through the Rust backend. A
tokenizer it does not cover, or a host without a C compiler, keeps the Rust backend, with a warning."""

import concurrent.futures
import contextlib
import ctypes
import functools
import hashlib
import itertools
import json
import logging
import shutil
import subprocess
import tempfile
import threading
import weakref
from pathlib import Path

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.hardware import available_cpu_count
from halo.model_loading.bpe_unicode_tables import load_unicode_tables
from halo.model_loading.gc_pause import cyclic_gc_paused
from halo.model_loading.tokenizer_backend import (
    encode_text_batches,
    expect_backend_signature,
    is_stock_fast_tokenizer,
    sign_backend_ahead,
)

logger = logging.getLogger(__name__)

QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# The pre-tokenizer steps and BPE settings the C encoder reproduces, key by key.
_PRE_TOKENIZER_STEPS = (
    {"type": "Split", "pattern": {"Regex": QWEN2_SPLIT_PATTERN}, "behavior": "Isolated", "invert": False},
    {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
)
_BPE_SETTINGS = {"type": "BPE", "dropout": None, "byte_fallback": False, "ignore_merges": False}
_SOURCE = Path(__file__).with_suffix(".c")
# The encoder builds prebuild_byte_level_bpe_encoder started; the next resolve or join takes them.
_prebuilds: list["_Prebuild"] = []
# Builds an encoder was taken from that may still be signing; the next join waits for them.
_signing_prebuilds: list["_Prebuild"] = []
# The compile of byte_level_bpe.c: started once per process (start_byte_level_bpe_compile), read by every build.
_compile_lock = threading.Lock()
_compile: concurrent.futures.Future | None = None
_P, _I64, _I32, _U32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_uint32
_SIGNATURES = {
    "bpe_model_create": (_P, [_P, _P, _P, _P, _I64, _P, _P, _P, _P, _I32, _P, _P, _U32, _I32]),
    "bpe_model_build_vocab": (_I64, [_P, _P, _P, _P, _I64, _I32]),
    "bpe_model_free": (None, [_P]),
    "bpe_encode_chunks": (_I32, [_P, _P, _I32, _P, _P, _P, _I32]),
}
# byte_level_bpe.h's status codes and added-token flags.
_STATUS_NO_MEMORY = -2
_ADDED_FLAGS = (("special", 1), ("normalized", 2), ("lstrip", 4), ("rstrip", 8), ("single_word", 16))
# Row ranges per thread an encode cuts its rows into; the threads take them in turn.
_RANGES_PER_THREAD = 4
# The most text bytes one row range holds: its ids and int32 offsets stay below 2**31.
_RANGE_BYTES = 1 << 30


class _EncodeOptions(ctypes.Structure):
    """byte_level_bpe.h's ``bpe_encode_opts_t``."""

    _fields_ = [("eos", _P), ("n_eos", _I64), ("cap", _I64), ("has_cap", _I32), ("encode_special_tokens", _I32)]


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


# A vocabulary entry's characters back to its bytes, each as the Latin-1 character of that byte.
_BYTE_OF_CHARACTER = str.maketrans({character: chr(byte) for byte, character in enumerate(_byte_characters())})


def _merge_pairs(model: dict) -> list[list[str]]:
    return [pair.split(" ", 1) if isinstance(pair, str) else pair for pair in model["merges"]]


def _merge_ids(model: dict) -> np.ndarray | None:
    """Each merge's left, right and merged ids as three rows, or None where a merge names a token outside the
    vocabulary."""
    vocab = model["vocab"]
    ids = [vocab.get(name) for a, b in _merge_pairs(model) for name in (a, b, a + b)]
    return None if None in ids else np.array(ids, np.int64).reshape(-1, 3).T.copy()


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
    return _gate(spec)[0]


def _gate(spec: dict) -> tuple[str | None, np.ndarray | None]:
    """:func:`_unsupported_reason`, and the merge ids it read on the way (None until it reads them), so a build reads
    them once."""
    # Truncation and padding set on the backend need no refusal: encode_texts clears both before every encode.
    model, pre = spec["model"], spec.get("pre_tokenizer") or {}
    steps, vocab = pre.get("pretokenizers") or [], model["vocab"]
    if spec.get("normalizer") not in (None, {"type": "NFC"}):
        return f"its normalizer {spec['normalizer'].get('type')} is neither NFC nor absent", None
    shaped = pre.get("type") == "Sequence" and len(steps) == 2
    if not shaped or any(
        step.get(k) != v for step, want in zip(steps, _PRE_TOKENIZER_STEPS, strict=True) for k, v in want.items()
    ):
        return "its pre-tokenizer is not Qwen2's regex Split followed by a ByteLevel without its own regex", None
    if any(model.get(k) != v for k, v in _BPE_SETTINGS.items()) or model.get("continuing_subword_prefix"):
        return "its model is not a plain BPE (dropout, byte fallback, ignored merges or a subword prefix)", None
    if model.get("end_of_word_suffix") or not set(_byte_characters()) <= vocab.keys():
        return "its BPE appends an end-of-word suffix or lacks a byte", None
    merges = _merge_ids(model)
    if merges is None:
        return "a merge names a token outside its vocabulary", None
    if any(added["normalized"] for added in spec["added_tokens"]):
        return "it matches an added token after normalization", merges
    if not 0 <= min(vocab.values()) <= max(vocab.values()) <= np.iinfo(np.int32).max:
        return "its vocabulary holds ids outside int32", merges
    if not all(0 <= added["id"] <= np.iinfo(np.int32).max for added in spec["added_tokens"]):
        return "an added token's id is outside int32", merges
    if _adds_ids_without_specials(spec.get("post_processor")):
        return "its post-processor changes a sequence's ids with special tokens off", merges
    return None, merges


@functools.cache
def _compiled_library() -> ctypes.CDLL:
    """``byte_level_bpe.c`` built with the host's C compiler and loaded; raises OSError or CalledProcessError."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler (cc or gcc) on PATH")
    with tempfile.TemporaryDirectory(prefix="halo-byte-level-bpe-") as directory:
        target = str(Path(directory) / "byte_level_bpe.so")
        command = [compiler, "-O2", "-pipe", "-shared", "-fPIC", "-std=c11", "-pthread", "-o", target, str(_SOURCE)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        library = ctypes.CDLL(target)
    for name, (result, arguments) in _SIGNATURES.items():
        getattr(library, name).restype, getattr(library, name).argtypes = result, arguments
    return library


def start_byte_level_bpe_compile() -> concurrent.futures.Future:
    """Starts compiling the C encoder on a thread, once per process, so a later build finds it compiled; the future
    holds the library, or the compile's OSError or CalledProcessError."""
    global _compile
    with _compile_lock:
        if _compile is None:
            _compile = concurrent.futures.Future()
            threading.Thread(target=_run_compile, args=(_compile,), name="byte-level-bpe-compile", daemon=True).start()
        return _compile


def _run_compile(compiled: concurrent.futures.Future) -> None:
    try:
        compiled.set_result(_compiled_library())
    except (OSError, subprocess.CalledProcessError) as exc:
        compiled.set_exception(exc)


def _added_tokens(tokenizer: PreTrainedTokenizer) -> list[tuple]:
    """The tokenizer's added tokens as the encoder reads them: id, content and every matching flag."""
    decoder = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    return sorted(
        (index, token.content, *(getattr(token, flag) for flag, _ in _ADDED_FLAGS)) for index, token in decoder.items()
    )


def _addresses(*arrays: np.ndarray) -> list[int]:
    return [array.ctypes.data for array in arrays]


def _encoder_tables(spec: dict, merges: np.ndarray | None = None) -> dict:
    """The arrays the C model is built from, of a tokenizer serialization the gate passed. A vocabulary entry holding a
    character outside the byte table reads as other bytes; the C side keeps a token only where those bytes' own BPE
    gives its id, so the token table holds exact ids either way."""
    vocab, added = spec["model"]["vocab"], spec["added_tokens"]
    contents = [token["content"].encode() for token in added]
    tokens = "".join(vocab).translate(_BYTE_OF_CHARACTER).encode("latin-1", "replace")
    flags = [sum(bit for flag, bit in _ADDED_FLAGS if token[flag]) for token in added]
    return {
        "byte_ids": np.array([vocab[character] for character in _byte_characters()], np.int32),
        "merges": (_merge_ids(spec["model"]) if merges is None else merges).astype(np.int32),
        "added": np.frombuffer(b"".join(contents) + b"\0", np.uint8),
        "added_offsets": np.array([0, *itertools.accumulate(map(len, contents))], np.int32),
        "added_ids": np.array([token["id"] for token in added] or [0], np.int32),
        "added_flags": np.array(flags or [0], np.uint8),
        "has_nfc": spec.get("normalizer") == {"type": "NFC"},
        "tokens": np.frombuffer(tokens + b"\0", np.uint8),
        "token_offsets": np.array([0, *itertools.accumulate(map(len, vocab))], np.int64),
        "token_ids": np.fromiter(vocab.values(), np.int32, len(vocab)),
        "added_tokens": sorted(
            (token["id"], token["content"], *(token[flag] for flag, _ in _ADDED_FLAGS)) for token in added
        ),
    }


def _row_ranges(sizes: np.ndarray, threads: int) -> list[int]:
    """Bounds of contiguous row ranges of about equal bytes, ``_RANGES_PER_THREAD`` per thread and none past
    ``_RANGE_BYTES`` (a single longer row keeps its own range)."""
    total = int(sizes.sum())
    parts = max(1, threads * _RANGES_PER_THREAD, -(-total // _RANGE_BYTES))
    cuts = np.searchsorted(np.cumsum(sizes), np.arange(1, parts) * (total / parts), side="right")
    return sorted({0, *cuts.tolist(), len(sizes)})


def _copy_run(target: np.ndarray, position: int, source: np.ndarray, low: int, high: int) -> None:
    target[position : position + high - low] = source[low:high]


class ByteLevelBpeEncoder:
    """One tokenizer's C encoder in this process, from :func:`_encoder_tables` of its serialization, whose digest is
    ``identity``; ``largest_id`` is the largest id of its vocabulary and added tokens, the largest
    ``tokenizer.get_vocab()`` holds. Its tables are read only, so encodes may run at once. It pickles as the tokenizer,
    rebuilt where it is unpickled."""

    def __init__(self, tokenizer: PreTrainedTokenizer, tables: dict, library: ctypes.CDLL, identity: str):
        merges, added, added_offsets = tables["merges"], tables["added"], tables["added_offsets"]
        stage1, stage2, blocks = load_unicode_tables()
        model = library.bpe_model_create(
            *_addresses(tables["byte_ids"], *merges),
            merges.shape[1],
            *_addresses(added, added_offsets, tables["added_ids"], tables["added_flags"]),
            len(added_offsets) - 1,
            stage1,
            stage2,
            blocks,
            int(tables["has_nfc"]),
        )
        if not model:
            raise MemoryError("bpe_model_create could not allocate the encoder's tables")
        weakref.finalize(self, library.bpe_model_free, model)
        token_ids = tables["token_ids"]
        token_table = _addresses(tables["tokens"], tables["token_offsets"], token_ids)
        if library.bpe_model_build_vocab(model, *token_table, len(token_ids), available_cpu_count()) < 0:
            raise MemoryError("bpe_model_build_vocab could not allocate the encoder's token table")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens, self.identity = tables["added_tokens"], identity
        self.largest_id = max(int(token_ids.max(initial=0)), *(token[0] for token in self._added_tokens), 0)

    def encode_column(
        self, column: pa.Array | pa.ChunkedArray, eos: list[int], cap: int | None, threads: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each non-empty string of ``column`` encoded as :func:`encode_texts` encodes it, on ``threads`` threads, as
        ``ids[:cap] + eos``; a null, an empty string or a row left empty yields no row. Returns the kept rows' int32
        ids back to back and their int64 offsets. Warns of a text over ``model_max_length`` as the tokenizer's call
        does; raises where the tokenizer's added tokens changed since the encoder was built, and UnicodeDecodeError
        where a row is not UTF-8."""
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
            return np.zeros(0, np.int32), np.zeros(1, np.int64)
        # byte_level_bpe.h's bpe_str_t per row: its first byte's address and its length.
        rows = np.empty((len(starts), 2), np.int64)
        rows[:, 0], rows[:, 1] = data.ctypes.data + starts, ends - starts
        bounds = _row_ranges(rows[:, 1], threads)
        outputs, buffers = (_RangeOutput * (len(bounds) - 1))(), []
        for index, (first, last) in enumerate(itertools.pairwise(bounds)):
            # Every byte gives at most one id, and every row its EOS ids: the range never outgrows its buffer.
            capacity = int(rows[first:last, 1].sum()) + (last - first) * len(eos)
            ids, row_offsets, fallback = (
                np.empty(capacity, np.int32),
                np.empty(last - first + 1, np.int32),
                np.empty(last - first, np.int64),
            )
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
        return self._assemble(data, starts, ends, eos, cap, threads, bounds, outputs, buffers)

    def _assemble(
        self,
        data: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        eos: list[int],
        cap: int | None,
        threads: int,
        bounds: list[int],
        outputs: ctypes.Array,
        buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """The C rows and the rows it left to the Rust backend, in order, kept where not empty: ids back to back and
        int64 offsets. The C rows' runs are copied on threads (numpy releases the GIL for a plain copy)."""
        lengths = np.concatenate([np.diff(row_offsets).astype(np.int64) for _, row_offsets, _ in buffers])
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
                lengths[row] = len(spliced[row])
        out_offsets = np.concatenate(([0], np.cumsum(lengths[lengths > 0])))
        ids = np.empty(int(out_offsets[-1]), np.int32)
        copies, position = [], 0
        for (first, last), (range_ids, row_offsets, fallback), output in zip(
            itertools.pairwise(bounds), buffers, outputs, strict=True
        ):
            # The C rows between two rows the Rust backend took are one run of the range's ids.
            cursor = first
            for row in [*fallback[: output.n_fallback].tolist(), last]:
                low, high = int(row_offsets[cursor - first]), int(row_offsets[row - first])
                if high > low:
                    copies.append((position, range_ids, low, high))
                    position += high - low
                if row < last:
                    ids[position : position + len(spliced[row])] = spliced[row]
                    position += len(spliced[row])
                    cursor = row + 1
        with concurrent.futures.ThreadPoolExecutor(threads, thread_name_prefix="byte-level-bpe-copy") as pool:
            for done in [pool.submit(_copy_run, ids, *copy) for copy in copies]:
                done.result()
        self._tokenizer._eventual_warn_about_too_long_sequence(range(longest), None, True)
        return ids, out_offsets

    def __reduce__(self):
        return resolve_byte_level_bpe_encoder, (self._tokenizer,)


def _build_encoder(tokenizer: PreTrainedTokenizer, serialized: str | None) -> tuple[ByteLevelBpeEncoder | None, str]:
    """The encoder of ``tokenizer`` serialized as ``serialized`` (None: not a stock fast tokenizer), or why none. The
    gate runs first; then the tables, while the compile :func:`start_byte_level_bpe_compile` started (or starts now)
    runs on its thread."""
    with cyclic_gc_paused():
        return _build_encoder_from(tokenizer, serialized, json.loads(serialized) if serialized is not None else None)


def _build_encoder_from(
    tokenizer: PreTrainedTokenizer, serialized: str | None, spec: dict | None
) -> tuple[ByteLevelBpeEncoder | None, str]:
    reason, merges = _gate(spec) if spec else (f"{type(tokenizer).__name__} is not a stock fast tokenizer", None)
    if reason is not None:
        return None, reason
    library = start_byte_level_bpe_compile()
    tables, identity = _encoder_tables(spec, merges), hashlib.md5(serialized.encode()).hexdigest()
    try:
        return ByteLevelBpeEncoder(tokenizer, tables, library.result(), identity), ""
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        lines = (getattr(exc, "stderr", None) or "").strip().splitlines()
        return None, f"byte_level_bpe.c did not build ({lines[0] if lines else exc})"


def _serialized(tokenizer: PreTrainedTokenizer) -> str | None:
    return tokenizer.backend_tokenizer.to_str() if is_stock_fast_tokenizer(tokenizer) else None


class _Prebuild(threading.Thread):
    """An encoder build on its own thread, from a serialization read before it started; it reads nothing else of the
    tokenizer. A build that raises leaves ``built`` None, and the caller builds again. ``ready`` is set once the build
    ends; the thread then signs that serialization for the map cache name (:func:`sign_backend_ahead`) from the JSON the
    build parsed, and a cache name asked for meanwhile waits for it (:func:`expect_backend_signature`)."""

    def __init__(self, tokenizer: PreTrainedTokenizer, serialized: str):
        super().__init__(name="byte-level-bpe-prebuild")
        self.tokenizer, self.serialized, self.built, self.ready = tokenizer, serialized, None, threading.Event()
        # A tokenizer class that is no weak dictionary key is signed when the cache name is computed.
        self.signed = None
        with contextlib.suppress(TypeError):
            self.signed = expect_backend_signature(tokenizer, serialized)

    def run(self) -> None:
        spec = None
        try:
            with cyclic_gc_paused(), contextlib.suppress(Exception):
                spec = json.loads(self.serialized)
                self.built = _build_encoder_from(self.tokenizer, self.serialized, spec)
        finally:
            self.ready.set()
        try:
            if self.signed is not None and spec is not None:
                with cyclic_gc_paused():
                    sign_backend_ahead(self.tokenizer, self.serialized, spec)
        finally:
            if self.signed is not None:
                self.signed.set()


def join_byte_level_bpe_prebuilds() -> list[_Prebuild]:
    """Waits for every build :func:`prebuild_byte_level_bpe_encoder` started, its signing included, and hands them over,
    so none runs on."""
    joined = []
    while _prebuilds:
        joined.append(_prebuilds.pop())
        joined[-1].join()
    while _signing_prebuilds:
        _signing_prebuilds.pop().join()
    return joined


def _take_built_prebuilds() -> list[_Prebuild]:
    """Every started build once its encoder is ready; a build still signing finishes on its thread, and the next
    :func:`join_byte_level_bpe_prebuilds` joins it."""
    taken = []
    while _prebuilds:
        taken.append(_prebuilds.pop())
        taken[-1].ready.wait()
        _signing_prebuilds.append(taken[-1])
    return taken


def prebuild_byte_level_bpe_encoder(tokenizer: PreTrainedTokenizer) -> None:
    """Starts building the C encoder of a stock fast ``tokenizer`` on a thread, from its serialization read here; the
    next :func:`resolve_byte_level_bpe_encoder` or :func:`join_byte_level_bpe_prebuilds` joins it."""
    join_byte_level_bpe_prebuilds()
    if is_stock_fast_tokenizer(tokenizer):
        prebuild = _Prebuild(tokenizer, tokenizer.backend_tokenizer.to_str())
        try:
            prebuild.start()
        except BaseException:
            if prebuild.signed is not None:  # nobody will sign: a cache name must not wait for it
                prebuild.signed.set()
            raise
        _prebuilds.append(prebuild)


def resolve_byte_level_bpe_encoder(tokenizer: PreTrainedTokenizer) -> ByteLevelBpeEncoder | None:
    """The C encoder of ``tokenizer``, or None, with a warning, where it cannot give the Rust backend's ids: a tokenizer
    of another shape, or no C compiler. Joins any prebuild first, and takes its encoder only where it built for this
    very tokenizer object, still serialized as it was when the build began."""
    serialized = _serialized(tokenizer)
    joined = _take_built_prebuilds()
    built = [p.built for p in joined if p.tokenizer is tokenizer and p.serialized == serialized and p.built]
    encoder, reason = built[0] if built else _build_encoder(tokenizer, serialized)
    if encoder is None:
        logger.warning(f"Tokenizing raw text with the Rust backend alone: {reason}.")
    return encoder
