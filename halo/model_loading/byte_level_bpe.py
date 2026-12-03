"""A C encoder of byte-level BPE tokenizers with the Qwen2 pre-tokenizer, for the raw-text bake: the ids
:func:`encode_texts` gives, from ``byte_level_bpe.c`` compiled once per process into a temporary directory removed as
soon as the library is loaded. Its non-ASCII spans go through :func:`encode_texts`; a tokenizer it does not cover, or a
host without a C compiler, keeps the Rust backend, with a warning."""

import concurrent.futures
import ctypes
import functools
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

from halo.model_loading.tokenizer_backend import encode_texts, is_stock_fast_tokenizer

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
_P, _I64, _I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
_SIGNATURES = {
    "bpe_build": (_P, [_P, _P, _P, _P, _I64, _P, _P, _I32]),
    "bpe_free": (None, [_P]),
    "bpe_encode": (_I64, [_P, _P, _P, _I64]),
    "bpe_spans": (_I64, [_P, _P]),
    "bpe_gather": (_I64, [_P, _I64, _P, _P, _I64, _I32, _P, _I64, _P, _P, _P]),
}


def _byte_characters() -> list[str]:
    """The character ByteLevel writes for each byte, GPT-2's table: printable Latin-1 bytes stand for themselves, the
    rest take code points from 256 up, in byte order."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    shifted = (byte for byte in range(256) if byte not in printable)
    characters = {byte: chr(byte) for byte in printable} | {byte: chr(256 + n) for n, byte in enumerate(shifted)}
    return [characters[byte] for byte in range(256)]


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


def _unsupported_reason(spec: dict, merges: np.ndarray | None) -> str | None:
    """Why the tokenizer serialized as ``spec``, its merges' ids ``merges``, is not one the C encoder reproduces id for
    id, or None."""
    # Truncation and padding set on the backend need no refusal: encode_texts clears both before every encode.
    model, pre = spec["model"], spec.get("pre_tokenizer") or {}
    steps, vocab = pre.get("pretokenizers") or [], model["vocab"]
    if spec.get("normalizer") not in (None, {"type": "NFC"}):
        return f"its normalizer {spec['normalizer'].get('type')} is neither NFC nor absent"
    shaped = pre.get("type") == "Sequence" and len(steps) == 2
    if not shaped or any(
        step.get(k) != v for step, want in zip(steps, _PRE_TOKENIZER_STEPS, strict=True) for k, v in want.items()
    ):
        return "its pre-tokenizer is not Qwen2's regex Split followed by a ByteLevel without its own regex"
    if any(model.get(k) != v for k, v in _BPE_SETTINGS.items()) or model.get("continuing_subword_prefix"):
        return "its model is not a plain BPE (dropout, byte fallback, ignored merges or a subword prefix)"
    if model.get("end_of_word_suffix") or not set(_byte_characters()) <= vocab.keys():
        return "its BPE appends an end-of-word suffix or lacks a byte"
    if merges is None:
        return "a merge names a token outside its vocabulary"
    if any(added["normalized"] for added in spec["added_tokens"]):
        return "it matches an added token after normalization"
    if not 0 <= min(vocab.values()) <= max(vocab.values()) <= np.iinfo(np.int32).max:
        return "its vocabulary holds ids outside int32"
    if _adds_ids_without_specials(spec.get("post_processor")):
        return "its post-processor changes a sequence's ids with special tokens off"
    return None


@functools.cache
def _compiled_library() -> ctypes.CDLL:
    """``byte_level_bpe.c`` built with the host's C compiler and loaded; raises OSError or CalledProcessError."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise OSError("no C compiler (cc or gcc) on PATH")
    with tempfile.TemporaryDirectory(prefix="halo-byte-level-bpe-") as directory:
        target = str(Path(directory) / "byte_level_bpe.so")
        command = [compiler, "-O3", "-shared", "-fPIC", "-std=c11", "-o", target, str(_SOURCE)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        library = ctypes.CDLL(target)
    for name, (result, arguments) in _SIGNATURES.items():
        getattr(library, name).restype, getattr(library, name).argtypes = result, arguments
    return library


def _added_tokens(tokenizer: PreTrainedTokenizer) -> list[tuple[int, str, bool]]:
    """The tokenizer's added tokens as the encoder reads them: id, content, and whether matched after normalization."""
    decoder = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    return sorted((index, token.content, token.normalized) for index, token in decoder.items())


def _addresses(*arrays: np.ndarray) -> list[int]:
    return [array.ctypes.data for array in arrays]


class ByteLevelBpeEncoder:
    """One tokenizer's C encoder in this process. It pickles as the tokenizer, rebuilt where it is unpickled."""

    def __init__(self, tokenizer: PreTrainedTokenizer, spec: dict, merges: np.ndarray, library: ctypes.CDLL):
        vocab = spec["model"]["vocab"]
        byte_ids = np.array([vocab[character] for character in _byte_characters()], np.int32)
        merges = merges.astype(np.int32)
        added = [token["content"].encode() for token in spec["added_tokens"]]
        added_bytes = np.frombuffer(b"".join(added) + b"\0", np.uint8)
        added_offsets = np.array([0, *itertools.accumulate(map(len, added))], np.int32)
        tables = _addresses(byte_ids, *merges)
        model = library.bpe_build(*tables, merges.shape[1], *_addresses(added_bytes, added_offsets), len(added))
        if not model:
            raise MemoryError("bpe_build could not allocate the encoder's tables")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens = _added_tokens(tokenizer)
        self._lock = threading.Lock()
        weakref.finalize(self, library.bpe_free, model)

    def encode_rows(self, texts: list[str], eos: list[int], cap: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Each text's ids as :func:`encode_texts` gives them, as ``ids[:cap] + eos``, a row left empty dropped: the
        kept rows' int32 ids back to back and their int64 offsets. Warns of a text over ``model_max_length`` as the
        tokenizer's call does; raises where the tokenizer's added tokens changed since the encoder was built."""
        if _added_tokens(self._tokenizer) != self._added_tokens:
            raise RuntimeError("the tokenizer's added tokens changed after its C encoder was built; build it again")
        array = pa.array(texts, pa.large_string())
        offsets = np.frombuffer(array.buffers()[1], np.int64)[: len(texts) + 1]
        data = np.frombuffer(array.buffers()[2] or b"\0", np.uint8)
        library, model = self._library, self._model
        with self._lock:
            entries = library.bpe_encode(model, *_addresses(data, offsets), len(texts))
            spans = np.empty(2 * library.bpe_spans(model, None), np.int64)
            library.bpe_spans(model, spans.ctypes.data)
            span_texts = [data[start:end].tobytes().decode() for start, end in spans.reshape(-1, 2).tolist()]
            span_rows = encode_texts(self._tokenizer, span_texts)
            span_offsets = np.zeros(len(span_rows) + 1, np.int64)
            np.cumsum([len(row) for row in span_rows], out=span_offsets[1:])
            span_ids = np.fromiter(itertools.chain.from_iterable(span_rows), np.int32, int(span_offsets[-1]))
            eos_ids = np.array(eos, np.int32)
            ids = np.empty(entries - len(span_rows) + len(span_ids) + len(texts) * len(eos), np.int32)
            row_offsets, longest = np.empty(len(texts) + 1, np.int64), np.zeros(1, np.int64)
            bounded = 0 if cap is None else min(max(cap, -(2**62)), 2**62)
            arguments = [model, len(texts), *_addresses(span_offsets, span_ids), bounded, cap is not None]
            outputs = _addresses(ids, row_offsets, longest)
            kept = library.bpe_gather(*arguments, eos_ids.ctypes.data, len(eos), *outputs)
        self._tokenizer._eventual_warn_about_too_long_sequence(range(int(longest[0])), None, True)
        return ids[: row_offsets[kept]], row_offsets[: kept + 1]

    def __reduce__(self):
        return resolve_byte_level_bpe_encoder, (self._tokenizer,)


def resolve_byte_level_bpe_encoder(tokenizer: PreTrainedTokenizer) -> ByteLevelBpeEncoder | None:
    """The C encoder of ``tokenizer``, or None, with a warning, where it cannot give the Rust backend's ids: a tokenizer
    of another shape, or no C compiler. The compiler runs on a thread, joined before return, while the tokenizer is read."""
    stock = is_stock_fast_tokenizer(tokenizer)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        library = pool.submit(_compiled_library) if stock else None
        spec = json.loads(tokenizer.backend_tokenizer.to_str()) if stock else None
        merges = _merge_ids(spec["model"]) if spec else None
        reason = (
            _unsupported_reason(spec, merges) if spec else f"{type(tokenizer).__name__} is not a stock fast tokenizer"
        )
        if reason is None:
            try:
                return ByteLevelBpeEncoder(tokenizer, spec, merges, library.result())
            except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
                lines = (getattr(exc, "stderr", None) or "").strip().splitlines()
                reason = f"byte_level_bpe.c did not build ({lines[0] if lines else exc})"
    logger.warning(f"Tokenizing raw text with the Rust backend alone: {reason}.")
    return None
