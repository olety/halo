"""Exact C ByteLevel BPE encoder for Qwen2, O200K, and Tekken regex families (``HALO_BYTE_LEVEL_BPE``), with
Gemma 4 SPM dispatch and per-row Rust fallback for NFC-unsafe or unproved rows."""

import concurrent.futures
import contextlib
import ctypes
import functools
import hashlib
import itertools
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

from halo.env import BPE_MODEL_JSON, BYTE_LEVEL_BPE, DATA_PROCESSING_FAST, GEMMA_SPM_BPE, env_flag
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
from halo.model_loading.gemma_spm_bpe import (
    GemmaSpmEncoder,
    build_gemma_spm_encoder,
    gemma_spm_unsupported_reason,
)
from halo.model_loading.lazy_tokenizer import (
    ADDED_FLAGS,
    BPE_SETTINGS,
    O200K_SPLIT_PATTERN,
    QWEN2_SPLIT_PATTERN,
    SUPPORTED_SPLIT_PATTERNS,
    TEKKEN_SPLIT_PATTERN,
    added_tokens_snapshot,
    adds_ids_without_specials,
    extract_split_pattern,
    is_unmaterialized_lazy_tokenizer,
)
from halo.model_loading.native_build import (
    COMPACT_ID_MAX,
    COMPACT_RANK_MAX,
    assemble_range_pieces,
    bind_library,
    build_error_reason,
    column_rows,
    encode_rust_rows,
    pack_added_tokens,
    peek_tokenizer_json_fields,
    row_texts,
    run_chunk_encode,
    start_c_library_compile,
)
from halo.model_loading.persistent_threads import run_on_persistent_thread
from halo.model_loading.tokenizer_backend import encode_text_batches, is_stock_fast_tokenizer

logger = logging.getLogger(__name__)
_SPLIT_PATTERNS = {
    QWEN2_SPLIT_PATTERN: (0, "qwen2"),
    O200K_SPLIT_PATTERN: (1, "cased"),
    TEKKEN_SPLIT_PATTERN: (2, "cased"),
}
_LONGEST_TOKEN, _STATUS_NO_MEMORY, _FALLBACK_NFC_UNSAFE, _INT32_MAX = 65535, -2, 1, (1 << 31) - 1
_A_BUILD_FAILED = re.compile(r"\w+\.c did not build \(")
_SOURCE, _INCLUDE_FLAG = Path(__file__).with_suffix(".c"), f"-I{Path(__file__).parent}"
_FAMILY_FLAGS = {
    "qwen2": ("-DBPE_FAMILY_QWEN2=1", "-DBPE_FAMILY_CASED=0"),
    "cased": ("-DBPE_FAMILY_QWEN2=0", "-DBPE_FAMILY_CASED=1"),
    "o200k": ("-DBPE_FAMILY_QWEN2=0", "-DBPE_FAMILY_CASED=0", "-DBPE_FAMILY_O200K=1", "-DBPE_FAMILY_TEKKEN=0"),
    "tekken": ("-DBPE_FAMILY_QWEN2=0", "-DBPE_FAMILY_CASED=0", "-DBPE_FAMILY_O200K=0", "-DBPE_FAMILY_TEKKEN=1"),
}
_FAMILY_UNITS = {
    "qwen2": ((1,), (2,), (3,), (4,), (8,), (9,)),
    "cased": ((1,), (2,), (5,), (6,), (7,), (8,), (9,)),
    "o200k": ((1,), (2,), (5,), (6,), (8,), (9,)),
    "tekken": ((1,), (2,), (5,), (7,), (8,), (9,)),
}
_SIGNATURES = {
    "bpe_model_create_ex": "p:ppppqppppippuiii",
    "bpe_model_build_vocab": "q:ppppqi",
    "bpe_model_attach_nfc_check": "i:pppupu pu".replace(" ", ""),
    "bpe_model_free": "v:p",
    "bpe_encode_chunks": "i:pipppi",
}
_prebuilds: list["_Prebuild"] = []
_PRINTABLE = (*range(33, 127), *range(161, 173), *range(174, 256))
_BYTE_CHARACTERS = [
    chr(b) if b in _PRINTABLE else chr(256 + sum(x not in _PRINTABLE for x in range(b))) for b in range(256)
]
_BYTE_OF_CP = np.full(max(map(ord, _BYTE_CHARACTERS)) + 1, -1, np.int16)
_BYTE_OF_CP[[ord(c) for c in _BYTE_CHARACTERS]] = np.arange(256)


def _split_pattern(spec: dict) -> str | None:
    pat = extract_split_pattern(spec)
    return pat if pat in SUPPORTED_SPLIT_PATTERNS else None


def _unsupported_reason(spec: dict) -> str | None:
    return _gate(spec, bpe_model_from_spec(spec))


def _gate(spec: dict, model: ParsedBpeModel) -> str | None:
    s, added = spec["model"], spec["added_tokens"]
    if spec.get("normalizer") not in (None, {"type": "NFC"}):
        return f"its normalizer {(spec.get('normalizer') or {}).get('type')} is neither NFC nor absent"
    if _split_pattern(spec) is None:
        return "its pre-tokenizer is not a regex Split the C encoder lexes, then a ByteLevel without its own regex"
    if (
        any(s.get(k) != v for k, v in BPE_SETTINGS.items())
        or s.get("continuing_subword_prefix")
        or not isinstance(s.get("ignore_merges", False), bool)
    ):
        return "its model is not a plain BPE (dropout, byte fallback or a subword prefix)"
    if s.get("ignore_merges") and np.diff(model.code_point_offsets).max(initial=0) > _LONGEST_TOKEN:
        return f"it ignores merges and holds a vocabulary entry past {_LONGEST_TOKEN} bytes"
    if s.get("end_of_word_suffix") or any(model.find(c) is None for c in _BYTE_CHARACTERS):
        return "its BPE appends an end-of-word suffix or lacks a byte"
    if model.merges is None:
        return "a merge names a token outside its vocabulary"
    if any(a["normalized"] for a in added):
        return "it matches an added token after normalization"
    if not len(model.ids) or not (0 <= model.ids.min() <= model.ids.max() <= _INT32_MAX):
        return "its vocabulary holds ids outside int32"
    if not all(0 <= a["id"] <= _INT32_MAX for a in added):
        return "an added token's id is outside int32"
    if model.ids.max() > COMPACT_ID_MAX or model.merges.shape[1] > COMPACT_RANK_MAX:
        return "its vocabulary or merges exceed the compact C merge table"
    if adds_ids_without_specials(spec.get("post_processor")):
        return "its post-processor changes a sequence's ids with special tokens off"
    return None


def _compile_family(pat: str) -> str:
    if env_flag(DATA_PROCESSING_FAST, default=False):
        if pat == O200K_SPLIT_PATTERN:
            return "o200k"
        if pat == TEKKEN_SPLIT_PATTERN:
            return "tekken"
    return _SPLIT_PATTERNS[pat][1]


def start_byte_level_bpe_compile(classes: str) -> concurrent.futures.Future:
    """Starts compiling the family-pruned C encoder in parallel units at ``-O1 -pipe`` once per process."""
    units = [(f"-DBPE_UNITS={functools.reduce(operator.or_, (1 << u for u in g))}",) for g in _FAMILY_UNITS[classes]]
    flags = ("-O1", "-pipe", _INCLUDE_FLAG, *_FAMILY_FLAGS[classes])
    return start_c_library_compile("byte_level_bpe", [_SOURCE], flags, units)


def start_byte_level_bpe_compile_for(directory: str, *, fields: dict | None = None) -> None:
    """Starts compiling the C encoder (and JSON parser) if ``directory/tokenizer.json`` matches a served family."""
    if not env_flag(BYTE_LEVEL_BPE, default=True):
        return
    if fields is None:
        fields = peek_tokenizer_json_fields(Path(directory) / "tokenizer.json", ("normalizer", "pre_tokenizer"))
    if (
        fields is None
        or fields["normalizer"] not in (None, {"type": "NFC"})
        or (pat := _split_pattern(fields)) is None
    ):
        return
    start_byte_level_bpe_compile(_compile_family(pat))
    if env_flag(BPE_MODEL_JSON, default=True):
        start_bpe_model_json_compile()


def _token_table(model: ParsedBpeModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cps, sizes = model.code_points, np.diff(model.code_point_offsets)
    as_bytes, known = np.full(len(cps), -1, np.int16), cps < len(_BYTE_OF_CP)
    as_bytes[known] = _BYTE_OF_CP[cps[known]]
    clean, filled = np.ones(len(sizes), bool), sizes > 0
    clean[filled] = np.logical_and.reduceat(as_bytes >= 0, model.code_point_offsets[:-1][filled])
    keep = clean & (sizes > 1)
    return (
        as_bytes[np.repeat(keep, sizes)].astype(np.uint8),
        np.concatenate(([0], np.cumsum(sizes[keep]))),
        model.ids[keep].astype(np.int32),
    )


def _encoder_tables(spec: dict, model: ParsedBpeModel | None = None) -> dict:
    model = bpe_model_from_spec(spec) if model is None else model
    added, settings = spec["added_tokens"], spec["model"]
    ab, ao, ai, af = pack_added_tokens(added, ADDED_FLAGS)
    tokens, token_offsets, token_ids = _token_table(model)
    pattern, classes = _SPLIT_PATTERNS[_split_pattern(spec)]
    return {
        "byte_ids": np.array([model.find(c) for c in _BYTE_CHARACTERS], np.int32),
        "merges": model.merges.astype(np.int32),
        "added": ab,
        "added_offsets": ao,
        "added_ids": ai,
        "added_flags": af,
        "has_nfc": spec.get("normalizer") == {"type": "NFC"},
        "pattern": pattern,
        "classes": classes,
        "ignore_merges": bool(settings.get("ignore_merges", False)),
        "tokens": np.append(tokens, np.uint8(0)),
        "token_offsets": token_offsets,
        "token_ids": token_ids,
        "largest_id": max(int(model.ids.max(initial=0)), *(t["id"] for t in added), 0),
        "added_tokens": sorted((t["id"], t["content"], *(t[f] for f in ADDED_FLAGS)) for t in added),
    }


def _known_nfc(text: str) -> bool:
    return unicodedata.is_normalized("NFC", text) and all(unicodedata.category(c) != "Cn" for c in set(text))


class ByteLevelBpeEncoder:
    """Thread-safe C ByteLevel BPE encoder for one tokenizer; pickles as the tokenizer."""

    def __init__(self, tokenizer: PreTrainedTokenizer, tables: dict, library: ctypes.CDLL, identity: str):
        merges, ao = tables["merges"], tables["added_offsets"]
        model = library.bpe_model_create_ex(
            tables["byte_ids"].ctypes.data,
            *(r.ctypes.data for r in merges),
            merges.shape[1],
            tables["added"].ctypes.data,
            ao.ctypes.data,
            tables["added_ids"].ctypes.data,
            tables["added_flags"].ctypes.data,
            len(ao) - 1,
            *load_unicode_tables(tables["classes"]),
            int(tables["has_nfc"]),
            tables["pattern"],
            int(tables["ignore_merges"]),
        )
        if not model:
            raise RuntimeError(
                "bpe_model_create_ex refused the encoder's tables: a pattern this build left out or no memory"
            )
        weakref.finalize(self, library.bpe_model_free, model).atexit = False
        tids = tables["token_ids"]
        built = library.bpe_model_build_vocab(
            model,
            tables["tokens"].ctypes.data,
            tables["token_offsets"].ctypes.data,
            tids.ctypes.data,
            len(tids),
            available_cpu_count(),
        )
        if built < 0:
            raise MemoryError("bpe_model_build_vocab could not allocate the encoder's token table")
        if tables["has_nfc"]:
            status = library.bpe_model_attach_nfc_check(model, *load_nfc_check_table())
            if status == _STATUS_NO_MEMORY:
                raise MemoryError("bpe_model_attach_nfc_check could not allocate the NFC check table")
            if status != 0:
                raise RuntimeError(f"bpe_model_attach_nfc_check refused the NFC check table (status {status})")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens, self.identity, self.largest_id = tables["added_tokens"], identity, tables["largest_id"]
        lazy = is_unmaterialized_lazy_tokenizer(tokenizer)
        self._normalizer = (
            (normalizers.NFC() if lazy else tokenizer.backend_tokenizer.normalizer) if tables["has_nfc"] else None
        )
        self._added_contents = tuple(t[1] for t in self._added_tokens if t[1])
        self._added_first = frozenset(c[0] for c in self._added_contents)

    def encode_column(
        self,
        column: pa.Array | pa.ChunkedArray,
        eos: list[int],
        cap: int | None,
        threads: int,
        allocate: Callable[[int, type], np.ndarray] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Encodes every non-empty string of ``column`` into ``(ids, offsets)`` pieces on ``threads`` threads."""
        if added_tokens_snapshot(self._tokenizer) != self._added_tokens:
            raise RuntimeError("the tokenizer's added tokens changed after its C encoder was built; build it again")
        rows, _chunks = column_rows(column)
        if not len(rows):
            return []
        split_special = bool(getattr(self._tokenizer, "split_special_tokens", False))
        bounds, outputs, buffers = run_chunk_encode(
            self._library.bpe_encode_chunks,
            self._model,
            rows,
            eos,
            cap,
            threads,
            split_special,
            allocate,
            with_reasons=True,
        )
        longest = max(o.longest_uncut for o in outputs)
        fb_rows = np.concatenate([b[2][: o.n_fallback] for o, b in zip(outputs, buffers, strict=True)])
        reasons = np.concatenate([b[3][: o.n_fallback] for o, b in zip(outputs, buffers, strict=True)])
        spliced = {}
        if len(fb_rows):
            encoded, longest_fb = self._encode_fallbacks(
                row_texts(rows[fb_rows]), reasons, eos, cap, threads, split_special
            )
            longest = max(longest, longest_fb)
            spliced = dict(zip(fb_rows.tolist(), encoded, strict=True))
        self._tokenizer._eventual_warn_about_too_long_sequence(range(longest), None, True)
        return assemble_range_pieces(bounds, outputs, buffers, spliced)

    def _encode_fallbacks(
        self, texts: list[str], reasons: np.ndarray, eos: list[int], cap: int | None, threads: int, split_special: bool
    ) -> tuple[list[np.ndarray], int]:
        normalized = {}
        if self._normalizer is not None:
            for i, (reason, text) in enumerate(zip(reasons.tolist(), texts, strict=True)):
                has_added = any(f in text for f in self._added_first) and any(c in text for c in self._added_contents)
                if reason == _FALLBACK_NFC_UNSAFE and not has_added:
                    normalized[i] = (text if _known_nfc(text) else self._normalizer.normalize_str(text)).encode()
        encoded: list[np.ndarray | None] = [None] * len(texts)
        longest = 0
        if normalized:
            data = np.frombuffer(b"".join(normalized.values()) + b"\0", np.uint8)
            sizes = np.fromiter(map(len, normalized.values()), np.int64, len(normalized))
            rows = np.column_stack((data.ctypes.data + np.cumsum(sizes) - sizes, sizes))
            bounds, outputs, buffers = run_chunk_encode(
                self._library.bpe_encode_chunks,
                self._model,
                rows,
                eos,
                cap,
                threads,
                split_special,
                text_is_nfc=True,
                with_reasons=True,
            )
            left = {int(r) for o, b in zip(outputs, buffers, strict=True) for r in b[2][: o.n_fallback]}
            indexes = list(normalized)
            for (first, last), (ids, ro, _, _) in zip(itertools.pairwise(bounds), buffers, strict=True):
                for pos, idx in enumerate(indexes[first:last], start=first):
                    if pos not in left:
                        encoded[idx] = ids[ro[pos - first] : ro[pos - first + 1]].copy()
            longest = max(o.longest_uncut for o in outputs)
        if rust := [i for i, kept in enumerate(encoded) if kept is None]:
            rust_ids, rust_max = encode_rust_rows(
                encode_text_batches, self._tokenizer, [texts[i] for i in rust], eos, cap, threads
            )
            longest = max(longest, rust_max)
            for idx, ids in zip(rust, rust_ids, strict=True):
                encoded[idx] = ids
        return encoded, longest  # type: ignore[return-value]

    def __reduce__(self):
        return resolve_byte_level_bpe_encoder, (self._tokenizer,)


def _build_encoder_from(
    tokenizer: PreTrainedTokenizer,
    serialized: str | None,
    model: ParsedBpeModel | None,
    *,
    identity: str | None = None,
) -> tuple[ByteLevelBpeEncoder | GemmaSpmEncoder | None, str]:
    reason = _gate(model.spec, model) if model else f"{type(tokenizer).__name__} is not a stock fast tokenizer"
    if (
        reason is not None
        and model
        and (serialized is not None or identity is not None)
        and gemma_spm_unsupported_reason(model.spec, model) is None
    ):
        if not env_flag(GEMMA_SPM_BPE, default=True):
            return None, f"{GEMMA_SPM_BPE} is off"
        return build_gemma_spm_encoder(tokenizer, serialized, model, identity=identity)
    if reason is None and not env_flag(BYTE_LEVEL_BPE, default=True):
        reason = f"{BYTE_LEVEL_BPE} is off"
    if reason is not None:
        return None, reason
    compiled = start_byte_level_bpe_compile(_compile_family(_split_pattern(model.spec)))
    tables = _encoder_tables(model.spec, model)
    ident = identity if identity is not None else hashlib.md5(serialized.encode()).hexdigest()
    try:
        return ByteLevelBpeEncoder(tokenizer, tables, bind_library(compiled.result(), _SIGNATURES), ident), ""
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        return None, build_error_reason("byte_level_bpe.c", exc)


def _build_from_lazy(
    tokenizer: PreTrainedTokenizer, raw: bytes
) -> tuple[ByteLevelBpeEncoder | GemmaSpmEncoder | None, str]:
    try:
        if not (env_flag(BYTE_LEVEL_BPE, default=True) or env_flag(GEMMA_SPM_BPE, default=True)):
            return None, f"{BYTE_LEVEL_BPE} and {GEMMA_SPM_BPE} are off"
        with cyclic_gc_paused():
            if env_flag(DATA_PROCESSING_FAST, default=False):
                digest_box: list[str] = []

                def _hash_raw() -> None:
                    digest_box.append(hashlib.sha256(raw).hexdigest())

                hasher = threading.Thread(target=_hash_raw, name="halo-tokenizer-sha256", daemon=True)
                hasher.start()
                try:
                    model = parse_bpe_model_bytes(raw, available_cpu_count())
                finally:
                    hasher.join()
                digest = digest_box[0] if digest_box else hashlib.sha256(raw).hexdigest()
                tokenizer.halo_lazy_set_file_sha256(digest)
            else:
                digest = hashlib.sha256(raw).hexdigest()
                tokenizer.halo_lazy_set_file_sha256(digest)
                model = parse_bpe_model_bytes(raw, available_cpu_count())
            return _build_encoder_from(tokenizer, None, model, identity=digest)
    finally:
        with contextlib.suppress(Exception):
            tokenizer.halo_lazy_release_raw_json_bytes()


class _Prebuild:
    def __init__(self, tokenizer: PreTrainedTokenizer, serialized: str | None, *, raw_bytes: bytes | None = None):
        self.tokenizer, self.serialized, self.built, self.ready = tokenizer, serialized, None, threading.Event()
        self.raw_bytes, self.from_lazy, self._task = raw_bytes, raw_bytes is not None, None

    def start(self) -> None:
        self._task = run_on_persistent_thread("byte-level-bpe-prebuild", self.run)

    def join(self) -> None:
        if self._task is not None and (err := self._task.exception()) is not None:
            logger.warning("The C encoder's prebuild failed", exc_info=err)

    def run(self) -> None:
        try:
            with contextlib.suppress(Exception):
                if self.from_lazy:
                    raw, self.raw_bytes = self.raw_bytes, None
                    self.built = _build_from_lazy(self.tokenizer, raw)
                else:
                    with cyclic_gc_paused():
                        model = parse_bpe_model(self.serialized, available_cpu_count())
                        self.built = _build_encoder_from(self.tokenizer, self.serialized, model)
        finally:
            self.ready.set()


def join_byte_level_bpe_prebuilds() -> list[_Prebuild]:
    """Waits for every started encoder prebuild and clears the queue."""
    joined = []
    while _prebuilds:
        joined.append(_prebuilds.pop())
        joined[-1].join()
    return joined


def prebuild_byte_level_bpe_encoder(tokenizer: PreTrainedTokenizer) -> None:
    """Starts building the C encoder of a stock fast ``tokenizer`` on a persistent helper thread."""
    join_byte_level_bpe_prebuilds()
    enabled = env_flag(BYTE_LEVEL_BPE, default=True) or env_flag(GEMMA_SPM_BPE, default=True)
    if not (is_stock_fast_tokenizer(tokenizer) and enabled):
        return
    if env_flag(BPE_MODEL_JSON, default=True):
        start_bpe_model_json_compile()
    prebuild = (
        _Prebuild(tokenizer, None, raw_bytes=tokenizer.halo_lazy_raw_json_bytes())
        if is_unmaterialized_lazy_tokenizer(tokenizer)
        else _Prebuild(tokenizer, tokenizer.backend_tokenizer.to_str())
    )
    prebuild.start()
    _prebuilds.append(prebuild)


def resolve_byte_level_bpe_encoder(tokenizer: PreTrainedTokenizer) -> ByteLevelBpeEncoder | GemmaSpmEncoder | None:
    """Returns the C encoder for ``tokenizer`` (ByteLevel or Gemma SPM), or ``None`` if unsupported or unbuilt."""
    joined = join_byte_level_bpe_prebuilds()
    if is_unmaterialized_lazy_tokenizer(tokenizer):
        built = [p.built for p in joined if p.tokenizer is tokenizer and p.from_lazy and p.built]
        encoder, reason = built[0] if built else _build_from_lazy(tokenizer, tokenizer.halo_lazy_raw_json_bytes())
    else:
        serialized = tokenizer.backend_tokenizer.to_str() if is_stock_fast_tokenizer(tokenizer) else None
        built = [p.built for p in joined if p.tokenizer is tokenizer and p.serialized == serialized and p.built]
        if built:
            encoder, reason = built[0]
        elif not (env_flag(BYTE_LEVEL_BPE, default=True) or env_flag(GEMMA_SPM_BPE, default=True)):
            encoder, reason = None, f"{BYTE_LEVEL_BPE} and {GEMMA_SPM_BPE} are off"
        else:
            with cyclic_gc_paused():
                model = parse_bpe_model(serialized, available_cpu_count()) if serialized is not None else None
                encoder, reason = _build_encoder_from(tokenizer, serialized, model)
    if encoder is None:
        log = logger.warning if _A_BUILD_FAILED.match(reason) else logger.info
        log(f"Tokenizing raw text with the Rust backend alone: {reason}.")
    return encoder
