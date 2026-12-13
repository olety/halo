"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def adamw_bf16_multi_tensor_enabled() -> bool:
    """Whether AdamWBF16 runs its opt-in zero-spill multi-tensor launch and fused deferred clipping path."""
    return env_flag("HALO_ADAMW_BF16_MULTI_TENSOR")


def ep_step_fast_enabled() -> bool:
    """Whether the opt-in fixed-per-step-work elimination path (host-loop cache, single-sync logging,
    async H2D prefetch hints, text-only FSDP2 post-backward fast path, paired clip-to-step handoff, and
    budget-gated activation trimming) is enabled (default off)."""
    return env_flag("HALO_EP_STEP_FAST")


NEMOTRON_FAST_PATH_ENV = "HALO_NEMOTRON_FAST_PATH"
NEMOTRON_ASYNC_PRECOMPILE_ENV = "HALO_NEMOTRON_ASYNC_PRECOMPILE"
NEMOTRON_COLD_STEP1_OPT_ENV = "HALO_NEMOTRON_COLD_STEP1_OPT"
NEMOTRON_LAUNCH_FAST_ENV = "HALO_NEMOTRON_LAUNCH_FAST"

# Removed competition-sweep switches: silently accepted when unset or 0/off, refused loudly when enabled.
REMOVED_NEMOTRON_SWITCHES: dict[str, str] = {
    "HALO_NEMOTRON_FP8_GEMM": "blockwise FP8 GEMM (removed; off on card)",
    "HALO_NEMOTRON_FP8_SAVED_MOE": "FP8 saved MoE activations (removed; off on card)",
    "HALO_NEMOTRON_TUNABLE_GEMM": "tunable CUDA GEMM backend (removed; off on card)",
    "HALO_NEMOTRON_EP_OVERLAP": "EP overlap / wire kernels (removed; off on card)",
    "HALO_NEMOTRON_COMPACT_SINGLE_PASS": "compact single-pass tiers (removed; off on card)",
    "HALO_SFT_MICRO_BATCH_TOKENS": "SFT micro-batched forward (removed; unset on card)",
}

_OFF_SWITCH_VALUES = frozenset({"0", "false", "no", "off"})


def nemotron_fast_path_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_FAST_PATH`` is enabled (default off = exact base behavior)."""
    return env_flag(NEMOTRON_FAST_PATH_ENV, False)


def nemotron_async_precompile_enabled() -> bool:
    """Whether Nemotron-H runs opt-in parallel CPU-only Triton precompilation with warm-cache skipping and
    Step-1 expert-warmup deduplication beside model load (default off)."""
    return env_flag(NEMOTRON_ASYNC_PRECOMPILE_ENV)


def nemotron_cold_step1_opt_enabled() -> bool:
    """Whether Nemotron-H runs opt-in cold Step-1 Triton specialization pruning and background spec-packing
    overlap beside dataset and model load (default off)."""
    return env_flag(NEMOTRON_COLD_STEP1_OPT_ENV)


def nemotron_launch_fast_enabled() -> bool:
    """Whether Nemotron-H runs opt-in cold-launch overlap optimizations (wave-1 self-block fix, pruned bytecode
    and lazy-import closures, zero-import Liger/FLA dispatch, fast config-only meta shell, multi-threaded safetensors
    streaming, pre-import shard prefetch + CPU-only Triton precompile, and worker CUDA context pre-init; default
    off)."""
    return env_flag(NEMOTRON_LAUNCH_FAST_ENV)


PARALLEL_PYCACHE_ENV = "HALO_PARALLEL_PYCACHE"
LAZY_IMPORTS_ENV = "HALO_LAZY_IMPORTS"


def parallel_pycache_enabled() -> bool:
    """Whether ``HALO_PARALLEL_PYCACHE`` compiles uncached Python imports in parallel worker processes at startup."""
    return env_flag(PARALLEL_PYCACHE_ENV, False)


def lazy_imports_enabled() -> bool:
    """Whether ``HALO_LAZY_IMPORTS`` enables demand-loaded imports and fast metadata discovery at startup."""
    return env_flag(LAZY_IMPORTS_ENV, False)


def validate_removed_nemotron_switches() -> None:
    """Accept removed switches when unset, blank, or false/0; raise ``ValueError`` naming the switch when enabled."""
    for name, reason in REMOVED_NEMOTRON_SWITCHES.items():
        raw = env_str(name)
        if raw is None:
            continue
        text = raw.strip().lower()
        if not text or text in _OFF_SWITCH_VALUES:
            continue
        raise ValueError(f"{name}={raw!r} is not supported: {reason}. Leave {name} unset or set it to 0.")


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()
