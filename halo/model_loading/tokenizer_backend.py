"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids; the encode
of a batch of raw texts, each with the ids of its own call; and the content signature a map cache name keys a fast
tokenizer's backend by."""

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import functools
import io
import logging
import os
import select
import struct
import subprocess
import sys
import threading
import weakref
from typing import TYPE_CHECKING, Any, Literal, get_args

from multiprocess.reduction import ForkingPickler
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.env import TOKENIZER_SIGNER_PROCESS, fast_path_on
from halo.model_loading import content_signature
from halo.model_loading.persistent_threads import run_on_persistent_thread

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
# The steps of transformers' own encode of a text with a fast tokenizer, at the classes that define them: a subclass
# that overrides one may change ids, so it encodes through its call.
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
# The hooks pickle reads before an object's defaults: an override may rebuild a tokenizer other than the one pickled,
# which a worker handed the mapping process's tokenizer would not see.
_FAST_PICKLE_HOOKS = (PreTrainedTokenizerFast, ("__reduce__", "__reduce_ex__", "__getstate__", "__setstate__"))
# Content signatures computed ahead, by tokenizer object: the serialization signed and its signature. Weak keys, so a
# signature keeps no tokenizer alive.
_signed_ahead: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Signatures being computed ahead, by tokenizer object: the serialization and an event set once it is signed (or not).
_signing: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_signed_ahead_lock = threading.Lock()
# The signing process (content_signature.py run as a script) its requests use in turn under the lock; started by the
# first request, never in a forked child, and not again once it failed.
_signer: subprocess.Popen | None = None
_signer_usable = True
_signer_lock = threading.Lock()
# How long a request waits for the signing process's answer before signing in this process.
_SIGNER_TIMEOUT_S = 60.0
_SIGNER_SCRIPT = content_signature.__file__


def _renew_signed_ahead_lock() -> None:
    """In a forked child: a fresh lock, since a parent thread the child does not have may have held the one copied."""
    global _signed_ahead_lock, _signing, _signer, _signer_usable, _signer_lock
    _signed_ahead_lock = threading.Lock()
    # The threads that would set these events are not in the child, and the signing process's pipes are the parent's.
    _signing = weakref.WeakKeyDictionary()
    _signer, _signer_usable, _signer_lock = None, False, threading.Lock()


os.register_at_fork(after_in_child=_renew_signed_ahead_lock)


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
    """A reduction registered for ``kind`` with copyreg, the pool pickler (``ForkingPickler.register``) or dill, which a
    map task's pickle takes over the class's own."""
    pool_pickler = ForkingPickler(io.BytesIO())
    return kind in pool_pickler.dispatch_table or kind in pool_pickler.dispatch


def is_stock_fast_tokenizer_class(kind: type) -> bool:
    """What :func:`is_stock_fast_tokenizer` asks of a tokenizer's class (and of the Rust backend's), for a tokenizer
    that has no instance yet: the lazy tokenizer's stock class."""
    if not issubclass(kind, PreTrainedTokenizerFast) or hasattr(kind, "_switch_to_input_mode"):
        return False
    hooks = [(owner, name) for owner, names in (*_FAST_ENCODE_STEPS, _FAST_PICKLE_HOOKS) for name in names]
    if not all(getattr(kind, name, None) is getattr(owner, name, None) for owner, name in hooks):
        return False
    return not (_has_registered_reducer(kind) or _has_registered_reducer(Tokenizer))


def is_stock_fast_tokenizer(tokenizer: PreTrainedTokenizer) -> bool:
    """A fast tokenizer whose call takes transformers' own steps to its Rust backend and that pickles as transformers
    pickles it; not a subclass or an instance that overrides a step, switches an input mode or changes how it pickles, a
    tokenizer or backend type with a registered reducer, a slow or custom tokenizer, or the gigatoken proxy."""
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    kind = type(tokenizer)
    if getattr(kind, "halo_lazy_bpe_proxy", False):
        return tokenizer.halo_lazy_is_stock_fast_tokenizer()
    if not issubclass(kind, PreTrainedTokenizerFast) or hasattr(tokenizer, "_switch_to_input_mode"):
        return False
    hooks = [(owner, name) for owner, names in (*_FAST_ENCODE_STEPS, _FAST_PICKLE_HOOKS) for name in names]
    if not all(
        getattr(kind, name, None) is getattr(owner, name, None) and name not in vars(tokenizer)
        for owner, name in hooks
    ):
        return False
    return not (_has_registered_reducer(kind) or _has_registered_reducer(type(tokenizer.backend_tokenizer)))


def _untruncated_backend(tokenizer: PreTrainedTokenizerFast) -> Tokenizer:
    """The Rust backend, set up as the tokenizer's call sets it up for untruncated, unpadded text."""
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
    """Each text's ids as ``tokenizer(text, add_special_tokens=False, truncation=False)`` gives them; no tokenizer call
    for no text. A stock fast tokenizer encodes all the texts in one batch call of its Rust backend, without the
    per-text work of that call, and warns of a text over ``model_max_length`` as the call does. Any other tokenizer gets
    the call once per text: on a list it may take another path (a custom ``__call__``, gigatoken's parallel splitter);
    each result is copied, as a call may hand back a list it reuses."""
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
    """Each batch's ids as :func:`encode_texts` gives them for a stock fast tokenizer, without its warning, on up to
    ``threads`` threads: the backend is set up once, before any thread encodes, and its batch call releases the GIL."""
    if not any(batches):
        return [[] for _ in batches]
    encode = functools.partial(_untruncated_backend(tokenizer).encode_batch_fast, add_special_tokens=False)
    with concurrent.futures.ThreadPoolExecutor(max(1, min(threads, len(batches)))) as pool:
        return [[encoding.ids for encoding in batch] for batch in pool.map(encode, batches)]


def backend_content_signature(tokenizer: PreTrainedTokenizerFast, serialized: str) -> str:
    """What ``tokenizer``'s Rust backend does to text, from ``serialized``, its ``to_str()``: an md5 prefix of that JSON
    without the per-call padding and truncation, its keys sorted. The signature :func:`sign_backend_ahead` computed for
    this object from this very string is read back instead of computed again, after waiting for one being computed."""
    try:
        with _signed_ahead_lock:
            signed, pending = _signed_ahead.get(tokenizer), _signing.get(tokenizer)
    except TypeError:  # a tokenizer that cannot be a weak dictionary key, so never signed ahead
        signed = pending = None
    if (signed is None or signed[0] != serialized) and pending is not None and pending[0] == serialized:
        pending[1].wait()
        with _signed_ahead_lock:
            signed = _signed_ahead.get(tokenizer)
    if signed is not None and signed[0] == serialized:
        return signed[1]
    return _content_signature(serialized)


def expect_backend_signature(tokenizer: PreTrainedTokenizerFast, serialized: str) -> threading.Event:
    """Announces that :func:`sign_backend_ahead` will sign ``serialized`` for ``tokenizer``: a cache name asked for it
    meanwhile waits for that signature instead of computing it again. The caller sets the returned event once the
    signing ends, signed or not. Raises TypeError for a tokenizer that cannot be a weak dictionary key."""
    done = threading.Event()
    with _signed_ahead_lock:
        _signing[tokenizer] = (serialized, done)
    return done


def sign_backend_ahead(
    tokenizer: PreTrainedTokenizerFast, serialized: str, state: dict | None = None, signature: str | None = None
) -> None:
    """Computes :func:`backend_content_signature` of ``serialized`` for ``tokenizer`` now, on a thread with time to
    spare, for a map cache name to read back while the tokenizer still serializes as ``serialized``; ``state``, that
    string already parsed, is read (and its per-call keys dropped) instead of parsing it again, and ``signature``, one
    :func:`request_content_signature` returned, is kept as it is. Raises TypeError for a tokenizer that cannot be a
    weak dictionary key."""
    if signature is None:
        signature = _content_signature(serialized) if state is None else _parsed_content_signature(state)
    with _signed_ahead_lock:
        _signed_ahead[tokenizer] = (serialized, signature)


def request_content_signature(serialized: str) -> concurrent.futures.Future:
    """The content signature of ``serialized`` from the signing process, waited for on a persistent helper thread
    (:func:`run_on_persistent_thread`) that holds no GIL while the process works: the json.loads and sorted json.dumps
    of a tokenizer's serialization (0.2-0.3 s) leave this process's GIL to its other threads. The future holds None
    where that process cannot start, fails or does not answer in time, where the wait itself raises, or where
    ``HALO_TOKENIZER_SIGNER_PROCESS`` is off; the caller then signs in this process."""
    future: concurrent.futures.Future = concurrent.futures.Future()
    if not fast_path_on(TOKENIZER_SIGNER_PROCESS):
        future.set_result(None)
        return future
    request = run_on_persistent_thread("content-signature-request", _run_signature_request, serialized, future)
    request.add_done_callback(lambda ended: ended.exception() is None or future.done() or future.set_result(None))
    return future


def _run_signature_request(serialized: str, future: concurrent.futures.Future) -> None:
    global _signer, _signer_usable
    data = serialized.encode()
    answer = b""
    with _signer_lock:
        try:
            if _signer is None and _signer_usable:
                command = [sys.executable, "-I", "-S", _SIGNER_SCRIPT]
                _signer = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            if _signer is not None:
                _signer.stdin.write(struct.pack("<Q", len(data)))
                _signer.stdin.write(data)
                _signer.stdin.flush()
                if select.select([_signer.stdout], [], [], _SIGNER_TIMEOUT_S)[0]:
                    answer = _signer.stdout.readline()
        except OSError as exc:
            logger.warning(f"Signing tokenizer serializations in this process: the signing process failed ({exc}).")
        signed = len(answer) == 17 and answer.endswith(b"\n") and all(c in b"0123456789abcdef" for c in answer[:16])
        if not signed and _signer is not None:
            _stop_signer()
            _signer, _signer_usable = None, False
    future.set_result(answer[:16].decode() if signed else None)


def _stop_signer() -> None:
    """Ends the signing process: its stdin closed, then killed if it does not exit."""
    signer = _signer
    if signer is None:
        return
    with contextlib.suppress(OSError):
        signer.stdin.close()
    try:
        signer.wait(timeout=2)
    except subprocess.TimeoutExpired:
        signer.kill()
        signer.wait()


atexit.register(_stop_signer)


def _content_signature(serialized: str) -> str:
    return content_signature.content_signature(serialized)


def _parsed_content_signature(state: dict) -> str:
    return content_signature.parsed_content_signature(state)
