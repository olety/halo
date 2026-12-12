"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default) or ``gigatoken`` (optional extra), plus
stock-fast batch encoding for raw texts."""

from __future__ import annotations

import concurrent.futures
import functools
import io
import logging
from typing import TYPE_CHECKING, Any, Literal, get_args

from multiprocess.reduction import ForkingPickler
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
_FAST_ENCODE_STEPS = (
    (
        PreTrainedTokenizerBase,
        ("__call__", "_get_padding_truncation_strategies", "_eventual_warn_about_too_long_sequence"),
    ),
    (
        PreTrainedTokenizerFast,
        ("_encode_plus", "set_truncation_and_padding", "_convert_encoding", "backend_tokenizer"),
    ),
)
_FAST_PICKLE_HOOKS = (PreTrainedTokenizerFast, ("__reduce__", "__reduce_ex__", "__getstate__", "__setstate__"))
_FAST_HOOKS = tuple((owner, name) for owner, names in (*_FAST_ENCODE_STEPS, _FAST_PICKLE_HOOKS) for name in names)


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


def _has_registered_reducer(kind: type) -> bool:
    pool_pickler = ForkingPickler(io.BytesIO())
    return kind in pool_pickler.dispatch_table or kind in pool_pickler.dispatch


def is_stock_fast_tokenizer_class(kind: type) -> bool:
    """Whether ``kind`` is an unoverridden ``PreTrainedTokenizerFast`` subclass without custom pickle reducers."""
    if not issubclass(kind, PreTrainedTokenizerFast) or hasattr(kind, "_switch_to_input_mode"):
        return False
    if not all(getattr(kind, name, None) is getattr(owner, name, None) for owner, name in _FAST_HOOKS):
        return False
    return not (_has_registered_reducer(kind) or _has_registered_reducer(Tokenizer))


def is_stock_fast_tokenizer(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether ``tokenizer`` uses transformers' stock fast encode and pickle path."""
    kind = type(tokenizer)
    if getattr(kind, "halo_lazy_bpe_proxy", False):
        return tokenizer.halo_lazy_is_stock_fast_tokenizer()
    if not is_stock_fast_tokenizer_class(kind) or hasattr(tokenizer, "_switch_to_input_mode"):
        return False
    if any(name in vars(tokenizer) for _, name in _FAST_HOOKS):
        return False
    return not _has_registered_reducer(type(tokenizer.backend_tokenizer))


def _untruncated_backend(tokenizer: PreTrainedTokenizerFast) -> Tokenizer:
    if getattr(type(tokenizer), "halo_lazy_bpe_proxy", False) and tokenizer.halo_lazy_is_unmaterialized():
        return tokenizer.halo_lazy_untruncated_rust_backend()
    backend = tokenizer.backend_tokenizer
    if backend.truncation is not None:
        backend.no_truncation()
    if backend.padding is not None:
        backend.no_padding()
    backend.encode_special_tokens = tokenizer.split_special_tokens
    return backend


def encode_texts(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[list[int]]:
    """Each text's ids as ``tokenizer(text, add_special_tokens=False, truncation=False)`` gives them."""
    if not texts:
        return []
    if not is_stock_fast_tokenizer(tokenizer):
        return [list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]) for text in texts]
    batch = _untruncated_backend(tokenizer).encode_batch_fast(texts, add_special_tokens=False)
    ids = [encoding.ids for encoding in batch]
    tokenizer._eventual_warn_about_too_long_sequence(max(ids, key=len), None, True)
    return ids


def encode_text_batches(
    tokenizer: PreTrainedTokenizerFast, batches: list[list[str]], threads: int
) -> list[list[list[int]]]:
    """Encode batches through the untruncated Rust backend across up to ``threads`` worker threads."""
    if not any(batches):
        return [[] for _ in batches]
    encode = functools.partial(_untruncated_backend(tokenizer).encode_batch_fast, add_special_tokens=False)
    with concurrent.futures.ThreadPoolExecutor(max(1, min(threads, len(batches)))) as pool:
        return [[encoding.ids for encoding in batch] for batch in pool.map(encode, batches)]
