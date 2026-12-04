"""A C encoder of byte-level BPE tokenizers with the Qwen2 pre-tokenizer, for the raw-text bake: the ids
:func:`encode_texts` gives, from ``byte_level_bpe.c`` compiled once per process into a temporary directory removed as
soon as the library is loaded. It encodes an Arrow string column on threads; the spans it leaves go through the Rust
backend. A tokenizer it does not cover, or a host without a C compiler, keeps the Rust backend, with a warning."""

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
_P, _I64, _I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
_SIGNATURES = {
    "bpe_build": (_P, [_P, _P, _P, _P, _I64, _P, _P, _I32]),
    "bpe_free": (None, [_P]),
    "bpe_release": (None, [_P]),
    "bpe_add_self_tokens": (_I64, [_P, _P, _P, _P, _I64]),
    "bpe_encode": (_I64, [_P, _P, _P, _P, _I64, _I32]),
    "bpe_spans": (_I64, [_P, _I32, _P]),
    "bpe_gather": (_I64, [_P, _P, _P, _P, _I64, _I32, _P, _I64, _P, _P, _P]),
}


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
        command = [compiler, "-O3", "-shared", "-fPIC", "-std=c11", "-pthread", "-o", target, str(_SOURCE)]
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


def _added_tokens(tokenizer: PreTrainedTokenizer) -> list[tuple[int, str, bool]]:
    """The tokenizer's added tokens as the encoder reads them: id, content, and whether matched after normalization."""
    decoder = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    return sorted((index, token.content, token.normalized) for index, token in decoder.items())


def _addresses(*arrays: np.ndarray) -> list[int]:
    return [array.ctypes.data for array in arrays]


def _encoder_tables(spec: dict, merges: np.ndarray | None = None) -> dict:
    """The arrays the C model is built from, of a tokenizer serialization the gate passed. A vocabulary entry holding a
    character outside the byte table reads as other bytes; the C side keeps a token only where those bytes' own BPE
    gives its id, so the token table holds exact ids either way."""
    vocab, added = spec["model"]["vocab"], spec["added_tokens"]
    contents = [token["content"].encode() for token in added]
    tokens = "".join(vocab).translate(_BYTE_OF_CHARACTER).encode("latin-1", "replace")
    return {
        "byte_ids": np.array([vocab[character] for character in _byte_characters()], np.int32),
        "merges": (_merge_ids(spec["model"]) if merges is None else merges).astype(np.int32),
        "added": np.frombuffer(b"".join(contents) + b"\0", np.uint8),
        "added_offsets": np.array([0, *itertools.accumulate(map(len, contents))], np.int32),
        "tokens": np.frombuffer(tokens + b"\0", np.uint8),
        "token_offsets": np.array([0, *itertools.accumulate(map(len, vocab))], np.int64),
        "token_ids": np.fromiter(vocab.values(), np.int32, len(vocab)),
        "added_tokens": sorted((token["id"], token["content"], token["normalized"]) for token in added),
    }


class ByteLevelBpeEncoder:
    """One tokenizer's C encoder in this process, from :func:`_encoder_tables` of its serialization, whose digest is
    ``identity``; ``largest_id`` is the largest id of its vocabulary and added tokens, the largest
    ``tokenizer.get_vocab()`` holds. It pickles as the tokenizer, rebuilt where it is unpickled."""

    def __init__(self, tokenizer: PreTrainedTokenizer, tables: dict, library: ctypes.CDLL, identity: str):
        merges, added, added_offsets = tables["merges"], tables["added"], tables["added_offsets"]
        build = [*_addresses(tables["byte_ids"], *merges), merges.shape[1], *_addresses(added, added_offsets)]
        model = library.bpe_build(*build, len(added_offsets) - 1)
        if not model:
            raise MemoryError("bpe_build could not allocate the encoder's tables")
        weakref.finalize(self, library.bpe_free, model)
        token_ids = tables["token_ids"]
        token_table = _addresses(tables["tokens"], tables["token_offsets"], token_ids)
        if library.bpe_add_self_tokens(model, *token_table, len(token_ids)) < 0:
            raise MemoryError("bpe_add_self_tokens could not allocate the encoder's token table")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens, self.identity = tables["added_tokens"], identity
        self.largest_id = max(int(token_ids.max(initial=0)), *(index for index, _, _ in self._added_tokens), 0)
        self._lock = threading.Lock()

    def encode_column(
        self, column: pa.Array | pa.ChunkedArray, eos: list[int], cap: int | None, threads: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each non-empty string of ``column`` encoded as :func:`encode_texts` encodes it, on ``threads`` threads, as
        ``ids[:cap] + eos``; a null, an empty string or a row left empty yields no row. Returns the kept rows' int32
        ids back to back and their int64 offsets. Warns of a text over ``model_max_length`` as the tokenizer's call
        does; raises where the tokenizer's added tokens changed since the encoder was built."""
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
        starts, ends, eos_ids = offsets[:-1][keep], offsets[1:][keep], np.array(eos, np.int32)
        library, model, rows = self._library, self._model, len(starts)
        # The encode's row and span buffers are freed however the call ends: a span that is not valid UTF-8, a Rust
        # error or an allocation that fails after the C pass would otherwise keep them until the next encode.
        with self._lock:
            try:
                if library.bpe_encode(model, *_addresses(data, starts, ends), rows, threads) < 0:
                    raise MemoryError("the C encoder could not grow its buffers")
                spans = [np.empty(2 * library.bpe_spans(model, worker, None), np.int64) for worker in range(threads)]
                for worker, pairs in enumerate(spans):
                    library.bpe_spans(model, worker, pairs.ctypes.data)
                texts = [[data[a:b].tobytes().decode() for a, b in pairs.reshape(-1, 2).tolist()] for pairs in spans]
                span_rows = [ids for batch in encode_text_batches(self._tokenizer, texts, threads) for ids in batch]
                span_base = np.cumsum([0, *map(len, texts)], dtype=np.int64)
                span_offsets = np.cumsum([0, *map(len, span_rows)], dtype=np.int64)
                span_ids = np.fromiter(itertools.chain.from_iterable(span_rows), np.int32, int(span_offsets[-1]))
                bounded = 0 if cap is None else min(max(cap, -(2**62)), 2**62)
                arguments = [
                    *_addresses(span_base, span_offsets, span_ids),
                    bounded,
                    cap is not None,
                    eos_ids.ctypes.data,
                ]
                lengths = np.empty(rows, np.int64)
                longest = library.bpe_gather(model, *arguments, len(eos), lengths.ctypes.data, None, None)
                out_starts = np.concatenate(([0], np.cumsum(lengths)))
                ids = np.empty(int(out_starts[-1]), np.int32)
                library.bpe_gather(model, *arguments, len(eos), *_addresses(lengths, out_starts, ids))
            finally:
                library.bpe_release(model)
        self._tokenizer._eventual_warn_about_too_long_sequence(range(longest), None, True)
        return ids, np.concatenate(([0], np.cumsum(lengths[lengths > 0])))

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
