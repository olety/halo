"""A tokenizer for raw-text preparation from a local byte-level BPE checkpoint whose ``tokenizer.json`` and
``tokenizer_config.json`` are proven to load as a stock fast tokenizer the C encoder serves: it serves what the bake reads
(length, special tokens and ids, limits, added tokens) from those files, and any other attribute, call or change loads
the stock ``AutoTokenizer`` first (``HALO_LAZY_TOKENIZER`` off: always). Entry: :func:`maybe_load_lazy_tokenizer`."""

from __future__ import annotations

import fnmatch
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import weakref
from pathlib import Path
from typing import Any

import numpy as np
from packaging.version import InvalidVersion, Version
from tokenizers import AddedToken, Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.auto.tokenization_auto import (
    MODEL_IDS_TO_TOKENIZERS_BACKEND,
    MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS,
    TOKENIZER_MAPPING_NAMES,
    tokenizer_class_from_name,
)

from halo.env import LAZY_TOKENIZER, fast_path_on
from halo.model_loading.tokenizer_backend import is_stock_fast_tokenizer, is_stock_fast_tokenizer_class

logger = logging.getLogger(__name__)

# PreTrainedTokenizerBase.SPECIAL_TOKENS_ATTRIBUTES in transformers 5.24.1 (order defines all_special_tokens).
_SPECIAL_TOKENS_ATTRIBUTES: tuple[str, ...] = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
)
# PreTrainedTokenizerBase default when model_max_length / max_len is omitted.
_VERY_LARGE_INTEGER = int(1e30)
_INT32_MAX = int(np.iinfo(np.int32).max)

# Regex patterns supported by halo.model_loading.byte_level_bpe (kept in sync with byte_level_bpe._SPLIT_PATTERNS).
_QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_O200K_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_TEKKEN_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SUPPORTED_SPLIT_PATTERNS = frozenset({_QWEN2_SPLIT_PATTERN, _O200K_SPLIT_PATTERN, _TEKKEN_SPLIT_PATTERN})

_SPLIT_STEP = {"type": "Split", "behavior": "Isolated", "invert": False}
_BYTE_LEVEL_STEP = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}
_BPE_SETTINGS = {"type": "BPE", "dropout": None, "byte_fallback": False}
# What GemmaTokenizer.__init__ (transformers 5.24.1, models/gemma/tokenization_gemma.py) builds its backend's steps and
# BPE as, around the vocabulary, merges, post-processor and added tokens it keeps from tokenizer.json: a file whose own
# steps are these is what the stock load holds.
_GEMMA_STEPS = {
    "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
    "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
    "decoder": {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
        ],
    },
}
_GEMMA_BPE_SETTINGS = {
    "type": "BPE",
    "dropout": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "fuse_unk": True,
    "byte_fallback": True,
    "ignore_merges": False,
}
_ADDED_FLAGS = ("special", "normalized", "lstrip", "rstrip", "single_word")

# Model types where TokenizersBackend._patch_mistral_regex can warn or rewrite pre_tokenizer in transformers 5.24.1.
_MISTRAL_PATCH_MODEL_TYPES = frozenset({"mistral", "mistral3", "voxtral", "ministral", "pixtral"})
# Processor / slow-tokenizer probes that do not exist on stock fast tokenizers; short-circuit AttributeError without
# materializing when verified absent on target_cls.
_ABSENT_ON_STOCK_FAST = frozenset({"tokenizer", "_switch_to_input_mode", "image_processor", "feature_extractor"})
# Prefix scan limit for finding top-level "model" and "vocab" keys before the large vocab/merges arrays.
_HEAD_SCAN_BYTES = 1 << 20

_MERGES_KEY_RE = re.compile(rb'"merges"\s*:\s*\[')
_COMMA_WS_RE = re.compile(rb"\s*,\s*")
_TAIL_MERGES_RE = re.compile(rb"\]\s*\}\s*\}\s*\Z")
_ASCII_UNICODE_ESCAPE_RE = re.compile(rb"\\(?:u00[2-7][0-9a-fA-F]|/)")
_UPPER_HEX_ESCAPE_RE = re.compile(rb"\\u[0-9a-fA-F]*[A-F]")

# Live lazy tokenizers whose locks must be renewed after os.fork() in child processes.
_live_lazy_tokenizers: weakref.WeakSet[LazyByteLevelBpeTokenizer] = weakref.WeakSet()
_live_set_lock = threading.Lock()


def _reset_lazy_locks_in_child() -> None:
    """Renew per-instance locks in a forked child so a lock held by another parent thread cannot deadlock."""
    global _live_set_lock
    _live_set_lock = threading.Lock()
    for tok in list(_live_lazy_tokenizers):
        object.__setattr__(tok, "_lock", threading.RLock())


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lazy_locks_in_child)


def is_lazy_byte_level_bpe_tokenizer(tokenizer: Any) -> bool:
    """True for :class:`LazyByteLevelBpeTokenizer` without triggering ``__getattr__`` on proxies."""
    return bool(getattr(type(tokenizer), "halo_lazy_bpe_proxy", False))


def is_unmaterialized_lazy_tokenizer(tokenizer: Any) -> bool:
    """A :class:`LazyByteLevelBpeTokenizer` that has not loaded its stock tokenizer yet."""
    return is_lazy_byte_level_bpe_tokenizer(tokenizer) and tokenizer.halo_lazy_is_unmaterialized()


def _adds_ids_without_specials(processor: dict | None) -> bool:
    """Same post-processor check as :func:`halo.model_loading.byte_level_bpe._adds_ids_without_specials`."""
    if processor is None or processor.get("type") == "ByteLevel":
        return False
    if processor.get("type") == "Sequence":
        return any(_adds_ids_without_specials(step) for step in (processor.get("processors") or ()))
    return (
        processor.get("type") != "TemplateProcessing"
        or [list(piece) for piece in (processor.get("single") or ())].count(["Sequence"]) != 1
    )


def _extract_split_pattern(spec: dict) -> str | None:
    """The regex of the Split step where pre_tokenizer is a supported Split followed by ByteLevel(use_regex=False)."""
    pre = spec.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") or []
    if pre.get("type") != "Sequence" or len(steps) != 2:
        return None
    if any(
        step.get(k) != v
        for step, want in zip(steps, (_SPLIT_STEP, _BYTE_LEVEL_STEP), strict=True)
        for k, v in want.items()
    ):
        return None
    pattern = (steps[0].get("pattern") or {}).get("Regex")
    return pattern if pattern in _SUPPORTED_SPLIT_PATTERNS else None


def _strip_tokenizer_json_header(raw: bytes) -> tuple[dict, bytes, bytes, int] | None:
    """Parse ``tokenizer.json`` without decoding its large ``vocab`` or ``merges`` tables.

    Returns ``(spec_without_vocab_merges, vocab_raw, vocab_cleaned, vocab_count)`` where ``vocab_cleaned`` has
    ``\\\\`` and ``\\"`` replaced by two spaces (preserving every byte offset and leaving only true JSON string
    delimiters), or ``None`` if the file layout does not match standard HF ``tokenizer.json`` structure.
    """
    n = len(raw)
    ws = b" \t\r\n"

    def skip_ws(pos: int) -> int:
        while pos < n and raw[pos] in ws:
            pos += 1
        return pos

    head_limit = min(n, _HEAD_SCAN_BYTES)
    m_pos = raw.find(b'"model"', 0, head_limit)
    if m_pos < 0:
        return None
    m_colon = skip_ws(m_pos + 7)
    if m_colon >= n or raw[m_colon] != ord(":"):
        return None
    model_brace = skip_ws(m_colon + 1)
    if model_brace >= n or raw[model_brace] != ord("{"):
        return None

    v_key = raw.find(b'"vocab"', model_brace, head_limit)
    if v_key < 0:
        return None
    v_colon = skip_ws(v_key + 7)
    if v_colon >= n or raw[v_colon] != ord(":"):
        return None
    v_start = skip_ws(v_colon + 1)
    if v_start >= n or raw[v_start] != ord("{"):
        return None

    tail_match = _TAIL_MERGES_RE.search(raw, max(v_start, n - 64))
    if tail_match is None:
        return None
    mg_end = tail_match.start() + 1

    for match in _MERGES_KEY_RE.finditer(raw, v_start):
        mg_key_start = match.start()
        mg_start = match.end() - 1
        if mg_start >= mg_end:
            break
        vocab_slice = raw[v_start:mg_key_start]
        # Replace \\ then \" with two spaces: byte offsets stay identical and every remaining " is a string delimiter.
        vocab_cleaned = vocab_slice.replace(b"\\\\", b"  ").replace(b'\\"', b"  ")
        close_rel = vocab_cleaned.rfind(b"}")
        if close_rel <= 0:
            continue
        if not _COMMA_WS_RE.fullmatch(vocab_slice[close_rel + 1 :]):
            continue
        quotes = vocab_cleaned.count(b'"', 0, close_rel)
        if quotes % 2 != 0:
            continue
        v_end = v_start + close_rel + 1
        stripped = raw[:v_start] + b"{}" + raw[v_end:mg_start] + b"[]" + raw[mg_end:]
        try:
            spec = json.loads(stripped)
        except ValueError:
            continue
        if (
            isinstance(spec, dict)
            and isinstance(spec.get("model"), dict)
            and spec["model"].get("vocab") == {}
            and spec["model"].get("merges") == []
        ):
            return spec, raw[v_start:v_end], vocab_cleaned[: close_rel + 1], quotes // 2
    return None


def _find_added_in_vocab_bytes(vocab_raw: bytes, vocab_cleaned: bytes, contents: list[str]) -> set[str] | None:
    """Return the subset of ``contents`` that appear as exact JSON keys in ``vocab_raw``, or None if ambiguous."""
    if not contents:
        return set()
    if _ASCII_UNICODE_ESCAPE_RE.search(vocab_cleaned):
        return None
    has_non_ascii = any(not c.isascii() for c in contents)
    has_upper_hex = bool(has_non_ascii and _UPPER_HEX_ESCAPE_RE.search(vocab_cleaned))
    if has_non_ascii and has_upper_hex:
        return None

    found: set[str] = set()
    needle_to_content: dict[bytes, str] = {}
    escaped_contents: list[str] = []
    for content in contents:
        if '"' in content or "\\" in content:
            escaped_contents.append(content)
            continue
        utf8_needle = json.dumps(content, ensure_ascii=False).encode("utf-8")
        needle_to_content[utf8_needle] = content
        if not content.isascii():
            ascii_needle = json.dumps(content, ensure_ascii=True).encode("ascii")
            if ascii_needle != utf8_needle:
                needle_to_content[ascii_needle] = content

    if needle_to_content:
        # The vocab's keys in one split, then a set lookup: linear in the vocab however many tokens are added (an
        # alternation of 1,000 needles took 0.76 s, holding the GIL the compile threads wait on). vocab_cleaned starts
        # at the vocab's '{', every '"' left in it is a delimiter and every value is an integer, so the quotes alternate
        # open and close: the odd pieces of the split are exactly the keys, whatever bytes they begin with.
        keys = set(vocab_cleaned.split(b'"')[1::2])
        found.update(content for needle, content in needle_to_content.items() if needle[1:-1] in keys)

    ws = b" \t\r\n"
    hlen = len(vocab_raw)
    for content in escaped_contents:
        candidates = [json.dumps(content, ensure_ascii=False).encode("utf-8")]
        if not content.isascii():
            ascii_needle = json.dumps(content, ensure_ascii=True).encode("ascii")
            if ascii_needle != candidates[0]:
                candidates.append(ascii_needle)
        for needle in candidates:
            pos = 0
            matched = False
            while True:
                idx = vocab_raw.find(needle, pos)
                if idx < 0:
                    break
                bs = 0
                j = idx - 1
                while j >= 0 and vocab_raw[j] == ord("\\"):
                    bs += 1
                    j -= 1
                if (bs % 2) == 0:
                    after = idx + len(needle)
                    while after < hlen and vocab_raw[after] in ws:
                        after += 1
                    if after < hlen and vocab_raw[after] == ord(":"):
                        found.add(content)
                        matched = True
                        break
                pos = idx + 1
            if matched:
                break
    return found


def _parse_token_entry(value: Any) -> tuple[str, dict[str, bool] | None] | None:
    """Parse a special token entry from ``tokenizer_config.json`` (None, str, or serialized AddedToken dict).

    Returns ``(content, flags_dict_or_none)`` or ``None`` if value is None; raises ValueError on unrecognized shape.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value, None
    if isinstance(value, dict) and value.get("__type") == "AddedToken" and isinstance(value.get("content"), str):
        special = bool(value.get("special", False))
        normalized = value.get("normalized")
        flags = {
            "special": special,
            "normalized": (not special) if normalized is None else bool(normalized),
            "lstrip": bool(value.get("lstrip", False)),
            "rstrip": bool(value.get("rstrip", False)),
            "single_word": bool(value.get("single_word", False)),
        }
        return value["content"], flags
    raise ValueError(f"unsupported special token descriptor {type(value).__name__}")


def _saved_by_transformers_5(model_config: dict) -> bool:
    """TokenizersBackend._patch_mistral_regex returns the tokenizer untouched for a config.json saved by transformers
    5.0.0 or later; one older or unversioned of Mistral's model types is warned about or patched (5.24.1)."""
    try:
        return Version(str(model_config.get("transformers_version") or "0")) >= Version("5.0.0")
    except InvalidVersion:
        return False


def _resolve_local_tokenizer_class(directory: Path, tokenizer_config: dict) -> tuple[type | None, str]:
    """Mirror ``AutoTokenizer.from_pretrained`` class selection for a local directory with ``trust_remote_code=False``.

    Returns ``(target_cls, "")`` only when ``target_cls`` is a verified stock fast tokenizer class whose runtime
    pipeline matches ``tokenizer.json`` (``TokenizersBackend`` / ``PreTrainedTokenizerFast`` or ``Qwen2Tokenizer``).
    """
    if "auto_map" in tokenizer_config:
        return None, "tokenizer_config.json declares auto_map"
    if tokenizer_config.get("fix_mistral_regex", False) is not False:
        # Only True makes TokenizersBackend._patch_mistral_regex rewrite the split; False (Inkling 2 writes it) never
        # changes the tokenizer, and the model_type check below still sends older Mistral configs to the stock load.
        return None, "tokenizer_config.json sets fix_mistral_regex"

    model_config: dict[str, Any] = {}
    config_path = directory / "config.json"
    if config_path.is_file():
        try:
            model_config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"config.json unreadable ({exc})"
        if not isinstance(model_config, dict):
            return None, "config.json is not a JSON object"
        if "auto_map" in model_config:
            return None, "config.json declares auto_map"
        if model_config.get("is_encoder_decoder") or model_config.get("model_type") == "encoder-decoder":
            return None, "encoder-decoder model config"

    model_type = model_config.get("model_type")
    model_name = model_config.get("model_name")
    if model_type in _MISTRAL_PATCH_MODEL_TYPES and not _saved_by_transformers_5(model_config):
        return None, f"model_type={model_type!r} may invoke Mistral regex patching"

    TokenizersBackend = PreTrainedTokenizerFast
    tok_cfg_class = tokenizer_config.get("tokenizer_class")
    cfg_tok_class = model_config.get("tokenizer_class")
    hub_class = tok_cfg_class or cfg_tok_class
    cfg_name_or_path = name.lower() if isinstance((name := model_config.get("_name_or_path")), str) else ""

    resolved: type | None = None
    if any(fnmatch.fnmatch(cfg_name_or_path, pat) for pat in MODEL_IDS_TO_TOKENIZERS_BACKEND):
        resolved = TokenizersBackend
    elif (
        hub_class is not None
        and hub_class.removesuffix("Fast") == "LlamaTokenizer"
        and (TOKENIZER_MAPPING_NAMES.get(model_type) or "").removesuffix("Fast") != "MistralCommonBackend"
        and model_type not in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
        and model_name not in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
    ):
        # ByteLevel tokenizer.json is checked by the header gate right after; LlamaTokenizer + ByteLevel -> TokenizersBackend.
        resolved = TokenizersBackend
    elif (
        hub_class is not None
        and model_type is not None
        and model_type != ""
        and TOKENIZER_MAPPING_NAMES.get(model_type) is not None
        and TOKENIZER_MAPPING_NAMES[model_type].removesuffix("Fast") != hub_class.removesuffix("Fast")
    ):
        reg_name = TOKENIZER_MAPPING_NAMES[model_type].removesuffix("Fast")
        if reg_name not in ("TokenizersBackend", "PythonBackend", "PreTrainedTokenizerFast", "MistralCommonBackend"):
            pick = (
                reg_name
                if (
                    model_type in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
                    or model_name in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
                )
                else hub_class
            )
            cand = tokenizer_class_from_name(pick)
            if cand is not None and cand.__name__ not in (
                "TokenizersBackend",
                "PythonBackend",
                "PreTrainedTokenizerFast",
            ):
                resolved = cand
        if resolved is None:
            if reg_name == "MistralCommonBackend":
                return None, "MistralCommonBackend model_type"
            resolved = TokenizersBackend
    elif tok_cfg_class is not None:
        if tok_cfg_class in ("TokenizersBackend", "PreTrainedTokenizerFast"):
            cand = TokenizersBackend
        else:
            cand_name = tok_cfg_class[:-4] if tok_cfg_class.endswith("Fast") else tok_cfg_class
            cand = tokenizer_class_from_name(cand_name)
            if cand is None and not cand_name.endswith("Fast"):
                cand = tokenizer_class_from_name(cand_name + "Fast")
            if cand is None or cand.__name__ == "PythonBackend":
                cand = TokenizersBackend
        resolved = cand
    elif cfg_tok_class is not None:
        if cfg_tok_class in ("TokenizersBackend", "PreTrainedTokenizerFast"):
            resolved = TokenizersBackend
        else:
            cand_name = cfg_tok_class[:-4] if cfg_tok_class.endswith("Fast") else cfg_tok_class
            resolved = tokenizer_class_from_name(cand_name)
    elif model_type is not None:
        mapped = TOKENIZER_MAPPING_NAMES.get(model_type)
        if mapped == "MistralCommonBackend":
            return None, "MistralCommonBackend model_type"
        resolved = tokenizer_class_from_name(mapped) if mapped is not None else TokenizersBackend

    if resolved is None:
        return None, "could not resolve tokenizer class from local config"

    is_plain_backend = resolved is TokenizersBackend or (
        issubclass(resolved, TokenizersBackend)
        and "__init__" not in resolved.__dict__
        and resolved.__module__.startswith("transformers.")
    )
    is_stock_qwen2 = (
        resolved.__name__ == "Qwen2Tokenizer"
        and resolved.__module__ == "transformers.models.qwen2.tokenization_qwen2"
        and issubclass(resolved, TokenizersBackend)
    )
    is_stock_gemma = (
        resolved.__name__ == "GemmaTokenizer"
        and resolved.__module__ == "transformers.models.gemma.tokenization_gemma"
        and issubclass(resolved, TokenizersBackend)
    )
    if not (is_plain_backend or is_stock_qwen2 or is_stock_gemma):
        return None, f"tokenizer class {resolved.__module__}.{resolved.__name__} has custom __init__"
    if not is_stock_fast_tokenizer_class(resolved):
        return None, f"{resolved.__name__} failed stock fast tokenizer class checks"
    return resolved, ""


def _class_special_defaults(target_cls: type) -> dict[str, Any]:
    """Default values of SPECIAL_TOKENS_ATTRIBUTES from ``target_cls.__init__`` (e.g. Qwen2Tokenizer defaults)."""
    defaults: dict[str, Any] = dict.fromkeys(_SPECIAL_TOKENS_ATTRIBUTES)
    try:
        sig = inspect.signature(target_cls.__init__)
    except (TypeError, ValueError):
        return defaults
    for key in _SPECIAL_TOKENS_ATTRIBUTES:
        param = sig.parameters.get(key)
        if param is not None and param.default is not inspect.Parameter.empty:
            defaults[key] = param.default
    return defaults


def _gemma_steps_reason(spec: dict, tokenizer_config: dict, target_cls: type) -> str | None:
    """Why the stock GemmaTokenizer's backend would not be ``spec`` itself, or None: its __init__ builds the normalizer,
    pre-tokenizer, decoder and BPE settings afresh (the BPE's unknown token from the config) and keeps only the file's
    vocabulary, merges, post-processor and added tokens, so the file's own steps must be those it builds."""
    for key, built in _GEMMA_STEPS.items():
        if spec.get(key) != built:
            return f"tokenizer.json's {key} is not the one GemmaTokenizer builds"
    settings = spec.get("model") or {}
    if any(settings.get(key) != value for key, value in _GEMMA_BPE_SETTINGS.items()):
        return "tokenizer.json's model is not the BPE GemmaTokenizer builds"
    raw_unk = (
        tokenizer_config["unk_token"]
        if "unk_token" in tokenizer_config
        else _class_special_defaults(target_cls)["unk_token"]
    )
    try:
        unk = _parse_token_entry(raw_unk)
    except ValueError as exc:
        return str(exc)
    if unk is None or settings.get("unk_token") != unk[0]:
        return "tokenizer.json's BPE unk_token is not the config's, which GemmaTokenizer builds its BPE with"
    return None


def _verify_and_build_state(
    model_name_or_path: str | os.PathLike[str],
    directory: Path,
    tokenizer_config: dict[str, Any],
    target_cls: type,
    raw_bytes: bytes,
) -> tuple[dict[str, Any] | None, str]:
    """Verify every gate invariant against ``tokenizer.json`` + ``tokenizer_config.json`` and build lazy state."""
    stripped = _strip_tokenizer_json_header(raw_bytes)
    if stripped is None:
        return None, "tokenizer.json layout not supported by fast header scanner"
    spec, vocab_raw, vocab_cleaned, vocab_size = stripped

    if vocab_size < 256:
        return None, f"vocab size {vocab_size} < 256 (not a full byte-level BPE)"
    if spec.get("padding") is not None or spec.get("truncation") is not None:
        return None, "tokenizer.json defines non-null padding or truncation"

    is_qwen2 = target_cls.__name__ == "Qwen2Tokenizer"
    is_gemma = target_cls.__name__ == "GemmaTokenizer"
    if is_gemma:
        gemma_reason = _gemma_steps_reason(spec, tokenizer_config, target_cls)
        if gemma_reason is not None:
            return None, gemma_reason
    else:
        normalizer = spec.get("normalizer")
        if is_qwen2:
            if normalizer != {"type": "NFC"}:
                return None, f"Qwen2Tokenizer requires NFC normalizer, got {normalizer!r}"
            if bool(tokenizer_config.get("add_prefix_space", False)):
                return None, "Qwen2Tokenizer add_prefix_space=True not served by C encoder"
        elif normalizer not in (None, {"type": "NFC"}):
            return None, f"normalizer {normalizer!r} is neither NFC nor absent"

        split_pattern = _extract_split_pattern(spec)
        if split_pattern is None:
            return None, "pre_tokenizer is not a supported Split + ByteLevel(use_regex=False)"
        if is_qwen2 and split_pattern != _QWEN2_SPLIT_PATTERN:
            return None, "Qwen2Tokenizer tokenizer.json pre_tokenizer differs from Qwen2 regex"

        model_settings = spec.get("model") or {}
        if (
            any(model_settings.get(k) != v for k, v in _BPE_SETTINGS.items())
            or model_settings.get("continuing_subword_prefix")
            or model_settings.get("end_of_word_suffix")
            or not isinstance(model_settings.get("ignore_merges", False), bool)
        ):
            return None, "model is not a plain BPE without dropout/byte_fallback/subword affixes"
        if is_qwen2 and (
            model_settings.get("unk_token") is not None
            or bool(model_settings.get("fuse_unk", False))
            or bool(model_settings.get("ignore_merges", False))
        ):
            return None, "Qwen2Tokenizer model settings differ from stock Qwen2 BPE defaults"
    if _adds_ids_without_specials(spec.get("post_processor")):
        return None, "post_processor changes sequence ids with add_special_tokens=False"

    # Validate added_tokens in tokenizer.json.
    spec_added = spec.get("added_tokens")
    if not isinstance(spec_added, list):
        return None, "tokenizer.json added_tokens is not a list"

    spec_by_id: dict[int, dict[str, Any]] = {}
    spec_by_content: dict[str, dict[str, Any]] = {}
    for entry in spec_added:
        if not isinstance(entry, dict):
            return None, "malformed added_tokens entry"
        idx = entry.get("id")
        content = entry.get("content")
        if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx <= _INT32_MAX):
            return None, f"added token id {idx!r} outside int32"
        if not isinstance(content, str) or not content:
            return None, "empty or non-string added token content"
        if not all(isinstance(entry.get(flag), bool) for flag in _ADDED_FLAGS):
            return None, f"added token {content!r} missing boolean flags"
        if entry["normalized"]:
            return None, "added token has normalized=True (not served by C encoder)"
        if idx in spec_by_id or content in spec_by_content:
            return None, f"duplicate added token id or content ({idx}, {content!r})"
        spec_by_id[idx] = entry
        spec_by_content[content] = entry

    # Reconcile tokenizer_config.json added_tokens_decoder with tokenizer.json added_tokens.
    if "added_tokens_decoder" in tokenizer_config:
        cfg_decoder = tokenizer_config["added_tokens_decoder"]
        if not isinstance(cfg_decoder, dict) or len(cfg_decoder) != len(spec_by_id):
            return None, "tokenizer_config.json added_tokens_decoder differs in size from tokenizer.json"
        for raw_idx, raw_tok in cfg_decoder.items():
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                return None, f"non-integer added_tokens_decoder key {raw_idx!r}"
            if idx not in spec_by_id or not isinstance(raw_tok, dict):
                return None, f"added_tokens_decoder id {idx} missing or malformed"
            ref = spec_by_id[idx]
            special = bool(raw_tok.get("special", False))
            norm = raw_tok.get("normalized")
            norm_val = (not special) if norm is None else bool(norm)
            if (
                raw_tok.get("content") != ref["content"]
                or special != ref["special"]
                or norm_val != ref["normalized"]
                or bool(raw_tok.get("lstrip", False)) != ref["lstrip"]
                or bool(raw_tok.get("rstrip", False)) != ref["rstrip"]
                or bool(raw_tok.get("single_word", False)) != ref["single_word"]
            ):
                return None, f"added_tokens_decoder entry {idx} disagrees with tokenizer.json"

    # Determine which added tokens are outside model.vocab for exact len(tokenizer) and Qwen2 ID contiguity.
    sorted_ids = sorted(spec_by_id)
    in_vocab_contents = _find_added_in_vocab_bytes(
        vocab_raw, vocab_cleaned, [spec_by_id[idx]["content"] for idx in sorted_ids]
    )
    if in_vocab_contents is None:
        return None, "ambiguous JSON escaping while verifying added tokens against vocab"
    in_vocab_ids = [idx for idx in sorted_ids if spec_by_id[idx]["content"] in in_vocab_contents]
    outside_vocab_ids = [idx for idx in sorted_ids if spec_by_id[idx]["content"] not in in_vocab_contents]

    # Qwen2Tokenizer and GemmaTokenizer rebuild the backend around the vocabulary and add the added tokens to it, so one
    # outside the vocabulary gets the next free id: the file's ids must be those.
    if is_qwen2 or is_gemma:
        if any(idx >= vocab_size for idx in in_vocab_ids):
            return None, f"{target_cls.__name__} in-vocab added token has id >= vocab_size"
        if outside_vocab_ids:
            expected_ids = list(range(vocab_size, vocab_size + len(outside_vocab_ids)))
            if outside_vocab_ids != expected_ids:
                return None, f"{target_cls.__name__} non-vocab added token IDs are not contiguous after vocab_size"

    # Custom *_token keys name model-specific special tokens: from_pretrained moves each string one to
    # model_specific_special_tokens in the file's order, before a mapping in extra_special_tokens (transformers 5.24.1,
    # tokenization_utils_base.py:1857-1863); any other value is left to the stock load.
    custom_named: dict[str, str] = {}
    for key, val in tokenizer_config.items():
        if key in ("add_bos_token", "add_eos_token"):
            # from_pretrained drops both when tokenizer.json is present (transformers 5.24.1,
            # tokenization_utils_base.py:1818-1820): the stock tokenizer never sees them (Muse Spark sets add_bos_token).
            continue
        if key not in _SPECIAL_TOKENS_ATTRIBUTES and key.endswith("_token") and val is not None:
            if not isinstance(val, str) or hasattr(LazyByteLevelBpeTokenizer, key):
                return None, f"custom special token attribute {key!r} present in tokenizer_config.json"
            custom_named[key] = val

    raw_extra = tokenizer_config.get("extra_special_tokens")
    if raw_extra == {}:
        raw_extra = None  # an empty mapping names no extra token (gpt-oss writes one)
    named_extra: dict[str, str] = {}
    if isinstance(raw_extra, dict):
        # A mapping names model-specific special tokens (Inkling 2 writes one). The stock load moves it to
        # model_specific_special_tokens, and __init__ appends its names to the instance's SPECIAL_TOKENS_ATTRIBUTES and
        # its tokens to the named map, so they follow the standard ones in all_special_tokens and extra_special_tokens
        # stays empty (transformers 5.24.1, PreTrainedTokenizerBase.from_pretrained and _set_model_specific_special_tokens).
        if "additional_special_tokens" in tokenizer_config:
            return None, "extra_special_tokens mapping beside additional_special_tokens"
        for name, value in raw_extra.items():
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or name in _SPECIAL_TOKENS_ATTRIBUTES
                or name.endswith(("_id", "_ids"))
                or hasattr(LazyByteLevelBpeTokenizer, name)
                or not isinstance(value, str)
            ):
                return None, f"extra_special_tokens entry {name!r} is not a new name for a token string"
        named_extra, raw_extra = dict(raw_extra), None
    named_extra = {**custom_named, **named_extra}
    if raw_extra is None and "additional_special_tokens" in tokenizer_config:
        raw_extra = tokenizer_config.get("additional_special_tokens")
    if raw_extra is None:
        extra_entries: list[Any] = []
    elif isinstance(raw_extra, (list, tuple)):
        extra_entries = list(raw_extra)
    else:
        return None, f"extra_special_tokens has unsupported type {type(raw_extra).__name__}"

    # Resolve named special tokens (falling back to target_cls.__init__ defaults when absent from config).
    class_defaults = _class_special_defaults(target_cls)
    special_map: dict[str, str | None] = {}
    special_ids: dict[str, int | None] = {}
    try:
        for attr in (*_SPECIAL_TOKENS_ATTRIBUTES, *named_extra):
            if attr in named_extra:
                raw_val = named_extra[attr]
            else:
                raw_val = tokenizer_config[attr] if attr in tokenizer_config else class_defaults[attr]
            parsed = _parse_token_entry(raw_val)
            if parsed is None:
                special_map[attr] = None
                special_ids[attr] = None
                continue
            content, flags = parsed
            ref = spec_by_content.get(content)
            if ref is None:
                return None, f"special token {attr}={content!r} not in tokenizer.json added_tokens"
            if not ref["special"] or ref["normalized"]:
                return None, f"special token {attr}={content!r} flags would be mutated by TokenizersBackend.__init__"
            if is_qwen2 and (ref["lstrip"] or ref["rstrip"] or ref["single_word"]):
                return None, f"Qwen2Tokenizer.__init__ would reset strip/single_word flags on {attr}={content!r}"
            if flags is not None and any(
                flags[f] != ref[f] for f in ("lstrip", "rstrip", "single_word", "normalized")
            ):
                return None, f"special token {attr}={content!r} flags disagree with tokenizer.json"
            special_map[attr] = content
            special_ids[attr] = ref["id"]

        extra_special_tokens: list[str] = []
        for item in extra_entries:
            parsed = _parse_token_entry(item)
            if parsed is None:
                continue
            content, flags = parsed
            ref = spec_by_content.get(content)
            if ref is None or not ref["special"] or ref["normalized"]:
                return None, f"extra special token {content!r} not reconciled with tokenizer.json added_tokens"
            if is_qwen2 and (ref["lstrip"] or ref["rstrip"] or ref["single_word"]):
                return None, f"Qwen2Tokenizer.__init__ would reset flags on extra special token {content!r}"
            if flags is not None and any(
                flags[f] != ref[f] for f in ("lstrip", "rstrip", "single_word", "normalized")
            ):
                return None, f"extra special token {content!r} flags disagree with tokenizer.json"
            extra_special_tokens.append(content)
    except ValueError as exc:
        return None, str(exc)

    # Validate model_max_length, padding_side, truncation_side, model_input_names, chat_template.
    model_max_length = tokenizer_config.get("model_max_length", tokenizer_config.get("max_len"))
    if model_max_length is None:
        max_sizes = getattr(target_cls, "max_model_input_sizes", None) or {}
        model_max_length = max_sizes.get(str(model_name_or_path), _VERY_LARGE_INTEGER)
    if not isinstance(model_max_length, int) or isinstance(model_max_length, bool):
        return None, f"non-integer model_max_length {model_max_length!r}"

    padding_side = tokenizer_config.get("padding_side", getattr(target_cls, "padding_side", "right"))
    truncation_side = tokenizer_config.get("truncation_side", getattr(target_cls, "truncation_side", "right"))
    if padding_side not in ("right", "left") or truncation_side not in ("right", "left"):
        return None, f"invalid padding_side={padding_side!r} or truncation_side={truncation_side!r}"

    model_input_names = list(
        tokenizer_config.get(
            "model_input_names", getattr(target_cls, "model_input_names", ["input_ids", "attention_mask"])
        )
    )

    # A lone chat_template.jinja is the template, read as the stock load reads it; any other template file, or one beside
    # a template in tokenizer_config.json, is left to the stock load (read on the first ask).
    has_external_chat_template = (directory / "chat_template.json").exists() or (
        directory / "additional_chat_templates"
    ).exists()
    chat_template = tokenizer_config.get("chat_template")
    if (directory / "chat_template.jinja").exists():
        if chat_template is None:
            chat_template = (directory / "chat_template.jinja").read_text(encoding="utf-8")
        else:
            has_external_chat_template = True
    if isinstance(chat_template, (list, tuple)):
        try:
            chat_template = {item["name"]: item["template"] for item in chat_template}
        except (TypeError, KeyError):
            return None, "unrecognized list chat_template format"

    added_tokens_tuple = sorted(
        (idx, entry["content"], *(entry[flag] for flag in _ADDED_FLAGS)) for idx, entry in spec_by_id.items()
    )
    eos_content = special_map["eos_token"]
    eos_ref = spec_by_content.get(eos_content) if eos_content is not None else None
    eos_is_plain_special = bool(
        eos_ref is not None
        and eos_ref["special"]
        and not eos_ref["normalized"]
        and not eos_ref["lstrip"]
        and not eos_ref["rstrip"]
        and not eos_ref["single_word"]
    )

    return (
        {
            "model_name_or_path": str(model_name_or_path),
            "tokenizer_file": directory / "tokenizer.json",
            "target_cls": target_cls,
            "vocab_size": vocab_size,
            "total_len": vocab_size + len(outside_vocab_ids),
            "special_map": special_map,
            "special_ids": special_ids,
            "special_attributes": (*_SPECIAL_TOKENS_ATTRIBUTES, *named_extra),
            "extra_special_tokens": extra_special_tokens,
            "spec_by_id": spec_by_id,
            "spec_by_content": spec_by_content,
            "added_tokens_tuple": added_tokens_tuple,
            "eos_is_plain_special": eos_is_plain_special,
            "model_max_length": model_max_length,
            "padding_side": padding_side,
            "truncation_side": truncation_side,
            "model_input_names": model_input_names,
            "split_special_tokens": bool(tokenizer_config.get("split_special_tokens", False)),
            "verbose": bool(tokenizer_config.get("verbose", False)),
            "clean_up_tokenization_spaces": bool(tokenizer_config.get("clean_up_tokenization_spaces", False)),
            "has_external_chat_template": has_external_chat_template,
            "chat_template": chat_template,
            "raw_json_bytes": raw_bytes,
        },
        "",
    )


def _rebuild_lazy_tokenizer(
    model_name_or_path: str | os.PathLike[str],
    deferred_pad_equals_eos: bool,
    deprecation_warnings: dict[str, bool],
) -> Any:
    """Pickle reconstruction hook for an unmaterialized :class:`LazyByteLevelBpeTokenizer`."""
    tok = try_load_lazy_tokenizer_from_dir(model_name_or_path)
    if tok is None:
        tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
        if deferred_pad_equals_eos and tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.deprecation_warnings.update(deprecation_warnings)
        return tok
    if deferred_pad_equals_eos and tok.pad_token is None:
        tok.pad_token = tok.eos_token
    object.__getattribute__(tok, "_deprecation_warnings").update(deprecation_warnings)
    return tok


def _identity_unpickle(obj: Any) -> Any:
    return obj


class LazyByteLevelBpeTokenizer:
    """Lazy proxy for a verified local stock fast byte-level BPE tokenizer.

    Serves every attribute read by the raw-text tokenization fast path directly from verified local metadata while
    ``ByteLevelBpeEncoder`` encodes from ``tokenizer.json``. Any unserved attribute, method, mutation, or
    ``backend_tokenizer`` access transparently materializes the stock ``AutoTokenizer`` on first touch.
    """

    halo_lazy_bpe_proxy = True

    def __init__(self, state: dict[str, Any]) -> None:
        set_attr = object.__setattr__
        set_attr(self, "_lock", threading.RLock())
        set_attr(self, "_materialized", None)
        set_attr(self, "_raw_rust_backend", None)
        set_attr(self, "_file_sha256", None)
        set_attr(self, "_deferred_pad_equals_eos", False)
        set_attr(self, "_deprecation_warnings", {})
        set_attr(self, "_added_tokens_decoder_cache", None)
        for key, value in state.items():
            set_attr(self, f"_{key}", value)
        with _live_set_lock:
            _live_lazy_tokenizers.add(self)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return type(materialized)
        return object.__getattribute__(self, "_target_cls")

    def _materialize(self) -> Any:
        """Build and cache the stock ``AutoTokenizer`` once (thread-safe), replaying any deferred state."""
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized
        lock = object.__getattribute__(self, "_lock")
        with lock:
            materialized = object.__getattribute__(self, "_materialized")
            if materialized is not None:
                return materialized
            path = object.__getattribute__(self, "_model_name_or_path")
            logger.debug("Materializing stock AutoTokenizer for %s", path)
            real = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
            if object.__getattribute__(self, "_deferred_pad_equals_eos") and real.pad_token is None:
                real.pad_token = real.eos_token
            warnings_state = object.__getattribute__(self, "_deprecation_warnings")
            if warnings_state:
                real.deprecation_warnings.update(warnings_state)
            object.__setattr__(self, "_materialized", real)
            object.__setattr__(self, "_raw_json_bytes", None)
            object.__setattr__(self, "_raw_rust_backend", None)
            return real

    # --- What tokenizer_backend, byte_level_bpe and map_cache_key read of an unmaterialized proxy ---

    def halo_lazy_is_unmaterialized(self) -> bool:
        return object.__getattribute__(self, "_materialized") is None

    def halo_lazy_is_stock_fast_tokenizer(self) -> bool:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return is_stock_fast_tokenizer(materialized)
        return is_stock_fast_tokenizer_class(object.__getattribute__(self, "_target_cls"))

    def halo_lazy_raw_json_bytes(self) -> bytes:
        cached = object.__getattribute__(self, "_raw_json_bytes")
        if cached is not None:
            return cached
        return Path(object.__getattribute__(self, "_tokenizer_file")).read_bytes()

    def halo_lazy_release_raw_json_bytes(self) -> None:
        object.__setattr__(self, "_raw_json_bytes", None)

    def halo_lazy_set_file_sha256(self, digest: str) -> None:
        object.__setattr__(self, "_file_sha256", digest)

    def halo_lazy_added_tokens_tuple(self) -> list[tuple]:
        return list(object.__getattribute__(self, "_added_tokens_tuple"))

    def halo_lazy_untruncated_rust_backend(self) -> Any:
        """Load raw ``tokenizers.Tokenizer`` from ``tokenizer.json`` on demand for rare C-encoder fallback rows."""
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            backend = materialized.backend_tokenizer
        else:
            backend = object.__getattribute__(self, "_raw_rust_backend")
            if backend is None:
                lock = object.__getattribute__(self, "_lock")
                with lock:
                    backend = object.__getattribute__(self, "_raw_rust_backend")
                    if backend is None:
                        tok_file = str(object.__getattribute__(self, "_tokenizer_file"))
                        backend = Tokenizer.from_file(tok_file)
                        object.__setattr__(self, "_raw_rust_backend", backend)
        if backend.truncation is not None:
            backend.no_truncation()
        if backend.padding is not None:
            backend.no_padding()
        backend.encode_special_tokens = self.split_special_tokens
        return backend

    def halo_lazy_content_signature(self) -> str:
        """The map cache key's content term for this proxy, read without materializing: the SHA-256 of its
        ``tokenizer.json`` (proven to be all the stock backend holds), taken on the encoder's prebuild thread or here."""
        digest = object.__getattribute__(self, "_file_sha256")
        if digest is None:
            digest = hashlib.sha256(self.halo_lazy_raw_json_bytes()).hexdigest()
            object.__setattr__(self, "_file_sha256", digest)
        return f"lazy-tokenizer-json:{digest}"

    # --- Natively served PreTrainedTokenizerBase / TokenizersBackend API ---

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return len(materialized)
        return object.__getattribute__(self, "_total_len")

    def __repr__(self) -> str:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return repr(materialized)
        cls_name = object.__getattribute__(self, "_target_cls").__name__
        path = object.__getattribute__(self, "_model_name_or_path")
        total = object.__getattribute__(self, "_total_len")
        return f"LazyByteLevelBpeTokenizer(target={cls_name}, name_or_path={path!r}, len={total})"

    @property
    def is_fast(self) -> bool:
        materialized = object.__getattribute__(self, "_materialized")
        return materialized.is_fast if materialized is not None else True

    @property
    def backend(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return materialized.backend if materialized is not None else "tokenizers"

    @property
    def name_or_path(self) -> str | os.PathLike[str]:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.name_or_path
            if materialized is not None
            else object.__getattribute__(self, "_model_name_or_path")
        )

    @property
    def vocab_size(self) -> int:
        materialized = object.__getattribute__(self, "_materialized")
        return materialized.vocab_size if materialized is not None else object.__getattribute__(self, "_vocab_size")

    @property
    def model_max_length(self) -> int:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.model_max_length
            if materialized is not None
            else object.__getattribute__(self, "_model_max_length")
        )

    @property
    def padding_side(self) -> str:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.padding_side if materialized is not None else object.__getattribute__(self, "_padding_side")
        )

    @property
    def truncation_side(self) -> str:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.truncation_side
            if materialized is not None
            else object.__getattribute__(self, "_truncation_side")
        )

    @property
    def model_input_names(self) -> list[str]:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.model_input_names
            if materialized is not None
            else object.__getattribute__(self, "_model_input_names")
        )

    @property
    def split_special_tokens(self) -> bool:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.split_special_tokens
            if materialized is not None
            else object.__getattribute__(self, "_split_special_tokens")
        )

    @property
    def verbose(self) -> bool:
        materialized = object.__getattribute__(self, "_materialized")
        return materialized.verbose if materialized is not None else object.__getattribute__(self, "_verbose")

    @property
    def clean_up_tokenization_spaces(self) -> bool:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.clean_up_tokenization_spaces
            if materialized is not None
            else object.__getattribute__(self, "_clean_up_tokenization_spaces")
        )

    @property
    def deprecation_warnings(self) -> dict[str, bool]:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.deprecation_warnings
            if materialized is not None
            else object.__getattribute__(self, "_deprecation_warnings")
        )

    @property
    def pad_token_type_id(self) -> int:
        materialized = object.__getattribute__(self, "_materialized")
        return materialized.pad_token_type_id if materialized is not None else 0

    @property
    def bos_token(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.bos_token
            if materialized is not None
            else object.__getattribute__(self, "_special_map")["bos_token"]
        )

    @property
    def bos_token_id(self) -> int | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.bos_token_id
            if materialized is not None
            else object.__getattribute__(self, "_special_ids")["bos_token"]
        )

    @property
    def eos_token(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.eos_token
            if materialized is not None
            else object.__getattribute__(self, "_special_map")["eos_token"]
        )

    @property
    def eos_token_id(self) -> int | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.eos_token_id
            if materialized is not None
            else object.__getattribute__(self, "_special_ids")["eos_token"]
        )

    @property
    def unk_token(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.unk_token
            if materialized is not None
            else object.__getattribute__(self, "_special_map")["unk_token"]
        )

    @property
    def unk_token_id(self) -> int | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.unk_token_id
            if materialized is not None
            else object.__getattribute__(self, "_special_ids")["unk_token"]
        )

    @property
    def sep_token(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.sep_token
            if materialized is not None
            else object.__getattribute__(self, "_special_map")["sep_token"]
        )

    @property
    def sep_token_id(self) -> int | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.sep_token_id
            if materialized is not None
            else object.__getattribute__(self, "_special_ids")["sep_token"]
        )

    @property
    def pad_token(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.pad_token
            if materialized is not None
            else object.__getattribute__(self, "_special_map")["pad_token"]
        )

    @property
    def pad_token_id(self) -> int | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.pad_token_id
            if materialized is not None
            else object.__getattribute__(self, "_special_ids")["pad_token"]
        )

    @property
    def cls_token(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.cls_token
            if materialized is not None
            else object.__getattribute__(self, "_special_map")["cls_token"]
        )

    @property
    def cls_token_id(self) -> int | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.cls_token_id
            if materialized is not None
            else object.__getattribute__(self, "_special_ids")["cls_token"]
        )

    @property
    def mask_token(self) -> str | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.mask_token
            if materialized is not None
            else object.__getattribute__(self, "_special_map")["mask_token"]
        )

    @property
    def mask_token_id(self) -> int | None:
        materialized = object.__getattribute__(self, "_materialized")
        return (
            materialized.mask_token_id
            if materialized is not None
            else object.__getattribute__(self, "_special_ids")["mask_token"]
        )

    @property
    def extra_special_tokens(self) -> list[str]:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized.extra_special_tokens
        return list(object.__getattribute__(self, "_extra_special_tokens"))

    @property
    def all_special_tokens(self) -> list[str]:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized.all_special_tokens
        special_map = object.__getattribute__(self, "_special_map")
        extras = object.__getattribute__(self, "_extra_special_tokens")
        seen: list[str] = []
        for attr in object.__getattribute__(self, "_special_attributes"):
            tok = special_map[attr]
            if tok is not None and tok not in seen:
                seen.append(tok)
        for tok in extras:
            if tok not in seen:
                seen.append(tok)
        return seen

    @property
    def all_special_ids(self) -> list[int]:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized.all_special_ids
        by_content = object.__getattribute__(self, "_spec_by_content")
        return [by_content[tok]["id"] for tok in self.all_special_tokens]

    @property
    def added_tokens_decoder(self) -> dict[int, Any]:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized.added_tokens_decoder
        cached = object.__getattribute__(self, "_added_tokens_decoder_cache")
        if cached is None:
            spec_by_id = object.__getattribute__(self, "_spec_by_id")
            cached = {
                idx: AddedToken(
                    entry["content"],
                    single_word=entry["single_word"],
                    lstrip=entry["lstrip"],
                    rstrip=entry["rstrip"],
                    normalized=entry["normalized"],
                    special=entry["special"],
                )
                for idx, entry in sorted(spec_by_id.items())
            }
            object.__setattr__(self, "_added_tokens_decoder_cache", cached)
        return dict(cached)

    @property
    def added_tokens_encoder(self) -> dict[str, int]:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized.added_tokens_encoder
        spec_by_id = object.__getattribute__(self, "_spec_by_id")
        return {entry["content"]: idx for idx, entry in sorted(spec_by_id.items())}

    def get_added_vocab(self) -> dict[str, int]:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized.get_added_vocab()
        return self.added_tokens_encoder

    @property
    def chat_template(self) -> Any:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return materialized.chat_template
        if object.__getattribute__(self, "_has_external_chat_template"):
            return self._materialize().chat_template
        return object.__getattribute__(self, "_chat_template")

    def _eventual_warn_about_too_long_sequence(self, ids: Any, max_length: int | None, verbose: bool) -> None:
        """Exact mirror of ``PreTrainedTokenizerBase._eventual_warn_about_too_long_sequence``."""
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            materialized._eventual_warn_about_too_long_sequence(ids, max_length, verbose)
            return
        max_len = self.model_max_length
        if max_length is None and len(ids) > max_len and verbose and max_len != 0:
            warnings_state = object.__getattribute__(self, "_deprecation_warnings")
            if not warnings_state.get("sequence-length-is-longer-than-the-specified-maximum", False):
                logger.warning(
                    "Token indices sequence length is longer than the specified maximum sequence length "
                    f"for this model ({len(ids)} > {max_len}). Running this sequence through the model "
                    "will result in indexing errors"
                )
            warnings_state["sequence-length-is-longer-than-the-specified-maximum"] = True

    # --- Delegation & transparent materialization ---

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._materialize()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return getattr(materialized, name)
        if name in _ABSENT_ON_STOCK_FAST and not hasattr(object.__getattribute__(self, "_target_cls"), name):
            raise AttributeError(name)
        return getattr(self._materialize(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            setattr(materialized, name, value)
            return
        # Safe non-materializing fast path for apply_tokenizer_overrides setting pad_token = eos_token when pad_token
        # is unset and eos_token is already an exact plain special token in added_tokens.
        if (
            name == "pad_token"
            and value is not None
            and object.__getattribute__(self, "_special_map")["pad_token"] is None
            and object.__getattribute__(self, "_eos_is_plain_special")
            and str(value) == object.__getattribute__(self, "_special_map")["eos_token"]
        ):
            eos_tok = object.__getattribute__(self, "_special_map")["eos_token"]
            eos_id = object.__getattribute__(self, "_special_ids")["eos_token"]
            object.__getattribute__(self, "_special_map")["pad_token"] = eos_tok
            object.__getattribute__(self, "_special_ids")["pad_token"] = eos_id
            object.__setattr__(self, "_deferred_pad_equals_eos", True)
            return
        setattr(self._materialize(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self._materialize(), name)

    def __reduce__(self):
        materialized = object.__getattribute__(self, "_materialized")
        if materialized is not None:
            return (_identity_unpickle, (materialized,))
        path = object.__getattribute__(self, "_model_name_or_path")
        if not Path(path).is_dir():
            return (_identity_unpickle, (self._materialize(),))
        return (
            _rebuild_lazy_tokenizer,
            (
                path,
                object.__getattribute__(self, "_deferred_pad_equals_eos"),
                dict(object.__getattribute__(self, "_deprecation_warnings")),
            ),
        )


def try_load_lazy_tokenizer_from_dir(model_name_or_path: str | os.PathLike[str]) -> LazyByteLevelBpeTokenizer | None:
    """Attempt to construct a :class:`LazyByteLevelBpeTokenizer` for a local checkpoint directory.

    Returns ``None`` (logging loudly at INFO why the stock path is taken) whenever the switch is off or any gate
    invariant cannot be proven.
    """
    if not fast_path_on(LAZY_TOKENIZER):
        return None

    directory = Path(model_name_or_path)
    if not directory.is_dir():
        logger.info("Using stock AutoTokenizer for %s: not a local directory.", model_name_or_path)
        return None

    tok_json_path = directory / "tokenizer.json"
    tok_cfg_path = directory / "tokenizer_config.json"
    if not tok_json_path.is_file() or not tok_cfg_path.is_file():
        logger.info(
            "Using stock AutoTokenizer for %s: missing tokenizer.json or tokenizer_config.json.", model_name_or_path
        )
        return None

    try:
        tokenizer_config = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.info(
            "Using stock AutoTokenizer for %s: tokenizer_config.json unreadable (%s).", model_name_or_path, exc
        )
        return None
    if not isinstance(tokenizer_config, dict):
        logger.info("Using stock AutoTokenizer for %s: tokenizer_config.json is not an object.", model_name_or_path)
        return None
    if "fast_tokenizer_files" in tokenizer_config:
        logger.info("Using stock AutoTokenizer for %s: versioned fast_tokenizer_files configured.", model_name_or_path)
        return None
    if "added_tokens_decoder" not in tokenizer_config and (
        (directory / "added_tokens.json").exists() or (directory / "special_tokens_map.json").exists()
    ):
        logger.info(
            "Using stock AutoTokenizer for %s: legacy added_tokens.json/special_tokens_map.json without added_tokens_decoder.",
            model_name_or_path,
        )
        return None

    target_cls, cls_reason = _resolve_local_tokenizer_class(directory, tokenizer_config)
    if target_cls is None:
        logger.info("Using stock AutoTokenizer for %s: %s.", model_name_or_path, cls_reason)
        return None

    try:
        raw_bytes = tok_json_path.read_bytes()
    except OSError as exc:
        logger.info("Using stock AutoTokenizer for %s: tokenizer.json unreadable (%s).", model_name_or_path, exc)
        return None

    state, reason = _verify_and_build_state(model_name_or_path, directory, tokenizer_config, target_cls, raw_bytes)
    if state is None:
        logger.info("Using stock AutoTokenizer for %s: %s.", model_name_or_path, reason)
        return None

    logger.info("Using lazy byte-level BPE tokenizer (%s) for %s.", target_cls.__name__, model_name_or_path)
    return LazyByteLevelBpeTokenizer(state)


def maybe_load_lazy_tokenizer(config: Any) -> LazyByteLevelBpeTokenizer | None:
    """Fast-path entry for :func:`halo.data.preprocessed.prepare_dataset_tool.load_tokenizer`.

    Engages only for local raw-text HF-backend runs without ``trust_remote_code`` or explicit token/template overrides;
    everything else logs loudly and returns ``None`` so the caller loads the stock ``AutoTokenizer``.
    """
    if not fast_path_on(LAZY_TOKENIZER):
        return None
    if getattr(config, "mode", None) != "text":
        logger.info(
            "Using stock AutoTokenizer for %s: mode=%r is not 'text'.",
            config.model_name_or_path,
            getattr(config, "mode", None),
        )
        return None
    if getattr(config, "tokenizer_backend", "hf") != "hf":
        logger.info(
            "Using stock AutoTokenizer for %s: tokenizer_backend=%r is not 'hf'.",
            config.model_name_or_path,
            getattr(config, "tokenizer_backend", None),
        )
        return None
    if getattr(config, "trust_remote_code", False):
        logger.info("Using stock AutoTokenizer for %s: trust_remote_code=True.", config.model_name_or_path)
        return None
    if any(getattr(config, attr, None) for attr in ("pad_token", "eos_token", "bos_token", "chat_template")):
        logger.info(
            "Using stock AutoTokenizer for %s: explicit tokenizer overrides configured.", config.model_name_or_path
        )
        return None
    return try_load_lazy_tokenizer_from_dir(config.model_name_or_path)
