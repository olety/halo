"""Launch-start overlap coordinator behind ``HALO_NEMOTRON_LAUNCH_FAST`` (default off): stdlib launch hint parsing,
pre-import checkpoint shard read-ahead, pre-``torch`` CPU-only multi-process Triton precompilation, and worker
post-``torch`` 0-byte CUDA context pre-initialization."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import importlib
import json
import math
import os
import re
import signal
import struct
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_EARLY_STATE_ENV = "_HALO_EARLY_PRECOMPILE_STATE"
_SKIP_NESTED_PYCACHE_ENV = "_HALO_SKIP_NESTED_PYCACHE"
_SKIP_EARLY_CUDA_INIT_ENV = "_HALO_SKIP_EARLY_CUDA_INIT"
_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE = frozenset({"0", "false", "no", "off"})
_STOCK_ADAMW_OPTIMS = frozenset(
    {
        "adamw_torch",
        "adamw_torch_fused",
        "adamw_torch_xla",
        "adamw_torch_npu_fused",
        "adamw_apex_fused",
        "adamw_anyprecision",
        "adamw_hf",
        "adamw_bnb_8bit",
        "adamw_8bit",
        "paged_adamw_8bit",
        "paged_adamw_32bit",
    }
)
_WARM_CUBIN_THRESHOLD = 18
_MAX_TRITON_PROCS = 12
_HELPER_JOIN_TIMEOUT_S = 120.0

_spawned_child_pid: int | None = None
_spawned_done_file: str | None = None
_spawned_owner_pid: int = 0
_atexit_registered = False

_cuda_init_lock = threading.Lock()
_cuda_init_thread: threading.Thread | None = None
_cuda_init_owner_pid: int = 0


@dataclass(frozen=True)
class LaunchHints:
    """Minimal Nemotron-H launch parameters extracted from YAML + CLI + checkpoint ``config.json``."""

    checkpoint_dir: str
    checkpoint_cfg: dict[str, Any]
    is_sft: bool
    use_cpu: bool
    batch_size: int
    max_length: int | None
    ep_size: int
    has_seq_idx: bool | None
    use_peft: bool
    max_grad_norm: float | None
    use_liger_kernel: bool
    use_adamw_bf16: bool
    average_tokens_across_devices: bool
    bf16: bool


def _parse_bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in _BOOL_TRUE:
        return True
    if text in _BOOL_FALSE:
        return False
    return default


def _parse_opt_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in _BOOL_TRUE:
        return True
    if text in _BOOL_FALSE:
        return False
    return None


def _parse_int(raw: Any, default: int | None) -> int | None:
    if raw is None:
        return default
    text = str(raw).strip()
    if not text or text.lower() in ("null", "none", "~"):
        return default
    try:
        return int(text)
    except ValueError:
        return default


def _parse_float(raw: Any, default: float | None) -> float | None:
    if raw is None:
        return default
    text = str(raw).strip()
    if not text or text.lower() in ("null", "none", "~"):
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _expand_env_vars(value: str) -> str:
    return _VAR_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


def _strip_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if not val:
        return ""
    if val[0] in ("'", '"') and len(val) >= 2 and val[-1] == val[0]:
        val = val[1:-1]
    else:
        hash_idx = val.find(" #")
        if hash_idx != -1:
            val = val[:hash_idx].strip()
    return _expand_env_vars(val)


def _read_simple_yaml(path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line or line[0] in (" ", "\t", "#", "-", "\n", "\r"):
                    continue
                colon = line.find(":")
                if colon <= 0:
                    continue
                key = line[:colon].strip()
                if not key or " " in key:
                    continue
                val = _strip_yaml_scalar(line[colon + 1 :])
                if val:
                    values[key] = val
    except OSError:
        return {}
    return values


def _parse_cli_overrides(args: Sequence[str]) -> tuple[str | None, dict[str, str]]:
    yaml_path: str | None = None
    overrides: dict[str, str] = {}
    idx = 0
    n = len(args)
    while idx < n:
        arg = args[idx]
        if yaml_path is None and arg.endswith((".yaml", ".yml")) and os.path.isfile(arg):
            yaml_path = arg
        elif arg.startswith("--"):
            body = arg[2:]
            if "=" in body:
                k, v = body.split("=", 1)
                overrides[k.replace("-", "_")] = _expand_env_vars(v)
            elif idx + 1 < n and not args[idx + 1].startswith("--"):
                overrides[body.replace("-", "_")] = _expand_env_vars(args[idx + 1])
                idx += 1
            else:
                overrides[body.replace("-", "_")] = "true"
        idx += 1
    return yaml_path, overrides


def _hf_hub_cache_dir() -> str:
    explicit = os.environ.get("HF_HUB_CACHE", "").strip()
    if explicit:
        return explicit
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return os.path.join(hf_home, "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def resolve_cached_checkpoint_dir(model_name_or_path: str, revision: str | None = None) -> str | None:
    """Resolve a local path or locally cached HuggingFace Hub snapshot directory in pure stdlib."""
    if not model_name_or_path:
        return None
    if os.path.isdir(model_name_or_path) and os.path.isfile(os.path.join(model_name_or_path, "config.json")):
        return os.path.abspath(model_name_or_path)
    if "/" not in model_name_or_path or model_name_or_path.startswith(("/", ".")):
        return None
    repo_dir = os.path.join(_hf_hub_cache_dir(), f"models--{model_name_or_path.replace('/', '--')}")
    snapshots_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snapshots_dir):
        return None
    candidates: list[str] = []
    if revision:
        candidates.append(os.path.join(snapshots_dir, revision))
        ref_file = os.path.join(repo_dir, "refs", revision)
        if os.path.isfile(ref_file):
            try:
                with open(ref_file, encoding="utf-8") as fh:
                    resolved_ref = fh.read().strip()
                if resolved_ref:
                    candidates.append(os.path.join(snapshots_dir, resolved_ref))
            except OSError:
                pass
    else:
        main_ref = os.path.join(repo_dir, "refs", "main")
        if os.path.isfile(main_ref):
            try:
                with open(main_ref, encoding="utf-8") as fh:
                    resolved_ref = fh.read().strip()
                if resolved_ref:
                    candidates.append(os.path.join(snapshots_dir, resolved_ref))
            except OSError:
                pass
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "config.json")):
            return os.path.abspath(cand)
    return None


def _is_nemotron_h_config(cfg: dict[str, Any]) -> bool:
    if str(cfg.get("model_type", "")).lower() == "nemotron_h":
        return True
    tcfg = cfg.get("text_config")
    return isinstance(tcfg, dict) and str(tcfg.get("model_type", "")).lower() == "nemotron_h"


def _resolve_sft_has_seq_idx(values: dict[str, str], *, cold_step1_opt: bool) -> bool | None:
    """Mirror ``scripts/training/sft.py``'s ``has_seq_idx_hint`` computation using stdlib only."""
    token_run = bool(values.get("token_sources"))
    packing = _parse_bool(values.get("packing"), False)
    padding_free = _parse_bool(values.get("padding_free"), False)
    tree_packing = _parse_bool(values.get("tree_packing"), False)
    if token_run or packing or padding_free or tree_packing:
        return True
    dataset = values.get("dataset", "")
    meta_path = os.path.join(dataset, "metadata.json") if dataset else ""
    if meta_path and os.path.isfile(meta_path):
        if not cold_step1_opt:
            return None
        try:
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            if isinstance(meta, dict):
                return bool(meta.get("packed", False))
        except (OSError, ValueError):
            return None
        return None
    return False


def _resolve_bf16_optimizer_hint(values: dict[str, str], *, bf16: bool) -> bool:
    explicit = _parse_opt_bool(values.get("bf16_optimizer"))
    if explicit is not None:
        return explicit
    if not bf16:
        return False
    optim = str(values.get("optim", "adamw_torch")).strip().lower()
    return optim in _STOCK_ADAMW_OPTIMS


def extract_launch_hints(cmdline: Sequence[str], *, cold_step1_opt: bool = False) -> LaunchHints | None:
    """Extract Nemotron-H launch hints from ``cmdline`` + YAML + local/cached checkpoint ``config.json``."""
    if not cmdline:
        return None
    joined = " ".join(cmdline).lower()
    is_sft = "scripts/training/sft.py" in joined or "sft.py" in joined
    if not is_sft:
        return None

    yaml_path, overrides = _parse_cli_overrides(cmdline)
    values = _read_simple_yaml(yaml_path) if yaml_path else {}
    values.update(overrides)

    use_cpu = _parse_bool(values.get("use_cpu"), False)
    if use_cpu:
        return None

    model_ref = values.get("model_name_or_path", "")
    revision = values.get("model_revision")
    ckpt_dir = resolve_cached_checkpoint_dir(model_ref, revision=revision)
    if ckpt_dir is None:
        return None

    cfg_path = os.path.join(ckpt_dir, "config.json")
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            ckpt_cfg = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(ckpt_cfg, dict) or not _is_nemotron_h_config(ckpt_cfg):
        return None

    batch_size = _parse_int(values.get("per_device_train_batch_size"), 1) or 1
    max_length = _parse_int(values.get("max_length"), None)
    ep_size = _parse_int(values.get("expert_parallel_size"), 1) or 1
    use_peft = _parse_bool(values.get("use_peft"), False)
    max_grad_norm = _parse_float(values.get("max_grad_norm"), 1.0)
    use_liger = _parse_bool(values.get("use_liger_kernel"), True)
    avg_tokens = _parse_bool(values.get("average_tokens_across_devices"), True)
    # TRL SFTConfig defaults bf16=True on CUDA when neither bf16 nor fp16 is explicitly forced off.
    fp16 = _parse_bool(values.get("fp16"), False)
    bf16 = _parse_bool(values.get("bf16"), not fp16)
    use_adamw_bf16 = _resolve_bf16_optimizer_hint(values, bf16=bf16)
    has_seq_idx = _resolve_sft_has_seq_idx(values, cold_step1_opt=cold_step1_opt)

    return LaunchHints(
        checkpoint_dir=ckpt_dir,
        checkpoint_cfg=ckpt_cfg,
        is_sft=is_sft,
        use_cpu=False,
        batch_size=batch_size,
        max_length=max_length,
        ep_size=ep_size,
        has_seq_idx=has_seq_idx,
        use_peft=use_peft,
        max_grad_norm=max_grad_norm,
        use_liger_kernel=use_liger,
        use_adamw_bf16=use_adamw_bf16,
        average_tokens_across_devices=avg_tokens,
        bf16=bf16,
    )


def resolve_triton_cache_dir() -> str:
    """Resolve ``TRITON_CACHE_DIR`` matching ``halo.kernels.jit_cache.anchor_jit_cache_dir``."""
    raw = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if raw:
        return raw
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return os.path.join(hf_home, "triton_cache")
    return os.path.join(tempfile.gettempdir(), "triton_cache")


def _count_cubins_up_to(cache_dir: str, limit: int) -> int:
    if not os.path.isdir(cache_dir):
        return 0
    count = 0
    try:
        with os.scandir(cache_dir) as top:
            for entry in top:
                if entry.is_dir(follow_symlinks=False):
                    try:
                        with os.scandir(entry.path) as sub:
                            for f in sub:
                                if f.name.endswith(".cubin"):
                                    count += 1
                                    if count >= limit:
                                        return count
                    except OSError:
                        continue
                elif entry.name.endswith(".cubin"):
                    count += 1
                    if count >= limit:
                        return count
    except OSError:
        return 0
    return count


def prefetch_checkpoint_shards(checkpoint_dir: str, *, local_rank: int = 0, local_world_size: int = 1) -> int:
    """Issue asynchronous OS page-cache read-ahead (``POSIX_FADV_WILLNEED``) over this rank's shard slice (< 1 ms)."""
    fadvise = getattr(os, "posix_fadvise", None)
    willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
    if fadvise is None or willneed is None or not os.path.isdir(checkpoint_dir):
        return 0
    try:
        shards = sorted(
            os.path.join(checkpoint_dir, name) for name in os.listdir(checkpoint_dir) if name.endswith(".safetensors")
        )
    except OSError:
        return 0
    if not shards:
        return 0
    world = max(1, int(local_world_size))
    rank = int(local_rank) % world
    selected = shards[rank::world] if world > 1 else shards
    advised = 0
    for path in selected:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            fadvise(fd, 0, 0, willneed)
            advised += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return advised


def _probe_cuda_sm_and_name_via_fork() -> tuple[int, str] | None:
    """Read device 0 compute capability ``(sm, name)`` inside a short-lived forked child so the calling helper
    process never calls ``cuInit`` before forking its CPU-only Triton compiler workers."""
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            lib = ctypes.CDLL("libcuda.so.1")
            if lib.cuInit(0) != 0:
                os._exit(1)
            dev = ctypes.c_int(0)
            if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
                os._exit(1)
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
            if lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) != 0:
                os._exit(1)
            if lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev) != 0:
                os._exit(1)
            buf = ctypes.create_string_buffer(256)
            name = ""
            if lib.cuDeviceGetName(buf, 256, dev) == 0:
                name = buf.value.decode("utf-8", errors="replace")
            payload = json.dumps([major.value * 10 + minor.value, name]).encode("utf-8")
            os.write(w_fd, payload)
        except BaseException:
            os._exit(1)
        finally:
            with contextlib.suppress(OSError):
                os.close(w_fd)
        os._exit(0)
    os.close(w_fd)
    chunks: list[bytes] = []
    try:
        while True:
            chunk = os.read(r_fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(r_fd)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
    if not chunks:
        return None
    try:
        sm, name = json.loads(b"".join(chunks).decode("utf-8"))
        return int(sm), str(name)
    except (ValueError, TypeError):
        return None


def _write_done_file(done_file: str, status: str) -> None:
    tmp = f"{done_file}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(status)
        os.replace(tmp, done_file)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def _resolve_gpu_key_from_name(gpu_name: str, forward_kernel_configs: dict) -> str:
    words = gpu_name.split()
    tuned = sorted({gpu for by_gpu in forward_kernel_configs.values() for gpu in by_gpu} - {"default"})
    return next((gpu for gpu in tuned if gpu in words), "default")


def _max_grad_norm_bucket(max_grad_norm: float | None) -> str:
    if max_grad_norm is None:
        return "none"
    val = float(max_grad_norm)
    if 0.0 < val < math.inf:
        return "pos"
    if val <= 0.0:
        return "zero"
    return "inf"


def early_precompile_signature(
    *,
    sm: int,
    gpu_key: str,
    dtype_name: str,
    hidden_size: int,
    vocab_size: int,
    num_experts: int | None,
    top_k: int | None,
    ep_size: int,
    has_seq_idx: bool | None,
    max_length: int | None,
    fast_path: bool,
    cold_step1_opt: bool,
    use_multi_tensor: bool,
    use_adamw_bf16: bool,
    use_liger_kernel: bool,
    max_grad_norm: float | None,
    average_tokens_across_devices: bool | None,
) -> str:
    """Compact deterministic signature of the exact Triton spec set compiled by the early launch helper."""
    return (
        f"sm={sm}|gpu={gpu_key}|dt={dtype_name}|h={hidden_size}|v={vocab_size}|e={num_experts}|k={top_k}"
        f"|ep={ep_size}|seq={has_seq_idx}|ml={max_length}|fp={int(fast_path)}|c1={int(cold_step1_opt)}"
        f"|mt={int(use_multi_tensor)}|adamw={int(use_adamw_bf16)}|liger={int(use_liger_kernel)}"
        f"|gn={_max_grad_norm_bucket(max_grad_norm)}|avg={average_tokens_across_devices}"
    )


def _build_adamw_specs_light(
    torch_mod,
    kern_mod,
    sm: int,
    *,
    use_multi_tensor: bool,
    ep_size: int,
    max_grad_norm: float | None,
    cold_step1_opt: bool,
) -> list[Any]:
    """Build exact ``AdamWBF16`` Triton specs importing only ``halo.optimizers.adamw_bf16*`` (no ``transformers``)."""
    adamw_mod = importlib.import_module("halo.optimizers.adamw_bf16")
    emit, specs = kern_mod.build_spec_emitter(sm)
    bf16 = kern_mod.AlignedPointerStub(torch_mod.bfloat16)
    fp32 = kern_mod.AlignedPointerStub(torch_mod.float32)
    i64 = kern_mod.AlignedPointerStub(torch_mod.int64)
    b1 = kern_mod.AlignedPointerStub(torch_mod.bool)

    base = adamw_mod.get_adamw_bf16_triton_kernels()
    blocks_per_prog = int(base["blocks_per_program"])
    block_size = int(base["block_size"])
    adam_warps = int(base["num_warps"])

    if cold_step1_opt:
        skip_modes: tuple[bool, ...] = (False,)
        if max_grad_norm is not None and 0.0 < float(max_grad_norm) < math.inf:
            gs_modes: tuple[tuple[Any, str], ...] = (
                ((fp32, "fp32"),) if ep_size > 1 else ((fp32, "fp32"), (bf16, "bf16"))
            )
        elif max_grad_norm is not None and float(max_grad_norm) <= 0.0:
            gs_modes = ((None, "none"),)
        else:
            gs_modes = ((fp32, "fp32"), (bf16, "bf16"), (None, "none"))
        numel_div_modes: tuple[bool, ...] = (True, False) if ep_size > 1 else (True,)
    else:
        skip_modes = (True, False)
        gs_modes = ((fp32, "fp32"), (bf16, "bf16"), (None, "none"))
        numel_div_modes = (True, False)

    if use_multi_tensor:
        mt_mod = importlib.import_module("halo.optimizers.adamw_bf16_multi_tensor")
        mt = mt_mod.get_adamw_bf16_multi_tensor_triton_kernels()
        table_size = int(mt["table_size"])
        maxnreg = int(mt["maxnreg"])
        pre_modes: tuple[bool, ...] = (False, True) if ep_size > 1 else (False,)
        for has_pre in pre_modes:
            for numel_div in numel_div_modes:
                emit(
                    f"adamw_norm_sq_t{table_size}_pre{int(has_pre)}_d{int(numel_div)}",
                    mt["norm_sq"],
                    bf16,
                    i64,
                    i64,
                    fp32,
                    300,
                    fp32,
                    HAS_GRAD_PRE_SCALE=has_pre,
                    NUMEL_DIVISIBLE=numel_div,
                    GRAD_ALIGNED=True,
                    TABLE_SIZE=table_size,
                    BLOCKS_PER_PROGRAM=int(mt["norm_blocks_per_program"]),
                    BLOCK_SIZE=block_size,
                    num_warps=int(mt["norm_num_warps"]),
                )
        if ep_size > 1:
            for gs_stub, gs_tag in gs_modes:
                has_gs = gs_stub is not None
                for has_skip in skip_modes:
                    for numel_div in numel_div_modes:
                        emit(
                            f"adamw_prescaled_t{table_size}_gs{gs_tag}_sk{int(has_skip)}_d{int(numel_div)}",
                            mt["adam_bf16_sr_prescaled"],
                            bf16,
                            bf16,
                            bf16,
                            bf16,
                            i64,
                            fp32,
                            fp32,
                            300,
                            gs_stub if has_gs else bf16,
                            b1 if has_skip else bf16,
                            HAS_GRAD_SCALE=has_gs,
                            HAS_SKIP=has_skip,
                            NUMEL_DIVISIBLE=numel_div,
                            P_ALIGNED=True,
                            GRAD_ALIGNED=True,
                            EA_ALIGNED=True,
                            EASQ_ALIGNED=True,
                            TABLE_SIZE=table_size,
                            BLOCKS_PER_PROGRAM=blocks_per_prog,
                            BLOCK_SIZE=block_size,
                            num_warps=adam_warps,
                            maxnreg=maxnreg,
                        )
    else:
        cap = (sm // 10, sm % 10)
        table_size = int(base["max_tensors_per_launch"]) if cap in base["multi_tensor_caps"] else 1
        maxnreg = int(base["max_registers"])

    for gs_stub, gs_tag in gs_modes:
        has_gs = gs_stub is not None
        for has_skip in skip_modes:
            for numel_div in numel_div_modes:
                emit(
                    f"adamw_sr_t{table_size}_gs{gs_tag}_sk{int(has_skip)}_d{int(numel_div)}",
                    base["adam_bf16_sr"],
                    bf16,
                    bf16,
                    bf16,
                    bf16,
                    i64,
                    fp32,
                    300,
                    gs_stub if has_gs else bf16,
                    b1 if has_skip else bf16,
                    HAS_GRAD_SCALE=has_gs,
                    HAS_SKIP=has_skip,
                    NUMEL_DIVISIBLE=numel_div,
                    P_ALIGNED=True,
                    GRAD_ALIGNED=True,
                    EA_ALIGNED=True,
                    EASQ_ALIGNED=True,
                    TABLE_SIZE=table_size,
                    BLOCKS_PER_PROGRAM=blocks_per_prog,
                    BLOCK_SIZE=block_size,
                    num_warps=adam_warps,
                    maxnreg=maxnreg,
                )
    return specs


def _spec_compile_priority(spec: Any) -> tuple[int, str]:
    """Longest-processing-time-first ordering so slow Mamba-2 backward kernels start at t=0, eliminating tail lag."""
    label = str(getattr(spec, "label", ""))
    if "bwd_" in label or "mamba_bwd" in label:
        return (0, label)
    if "mamba_" in label or "adamw_" in label:
        return (1, label)
    if "moe_" in label or "ce_" in label or "liger_" in label:
        return (2, label)
    return (3, label)


def _run_early_precompile_child(
    hints: LaunchHints,
    *,
    repo_root: str,
    done_file: str,
    triton_cache_dir: str,
    fast_path: bool,
    cold_step1_opt: bool,
    use_multi_tensor: bool,
) -> None:
    """Low-priority CPU-only child process (runs before ``import torch`` in parent): forks GIL-free Triton compiler
    workers without ever creating a CUDA context or importing ``transformers``/``liger_kernel``/``halo.trainers``."""
    child_pids: list[int] = []
    try:
        with contextlib.suppress(OSError):
            os.nice(10)
        os.environ[_SKIP_NESTED_PYCACHE_ENV] = "1"
        os.environ[_SKIP_EARLY_CUDA_INIT_ENV] = "1"
        early_lazy = sys.modules.get("_halo_lazy_imports_bootstrap")
        if early_lazy is not None:
            early_lazy.install_lazy_imports(launch_fast=True)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        os.environ.setdefault("TRITON_CACHE_DIR", triton_cache_dir)
        os.makedirs(triton_cache_dir, exist_ok=True)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        probe = _probe_cuda_sm_and_name_via_fork()
        if probe is None:
            _write_done_file(done_file, "no_cuda")
            return
        sm, gpu_name = probe

        # Import only torch + pure kernel spec builders (NO CUDA calls, NO transformers, NO liger_kernel, NO trainers).
        torch = importlib.import_module("torch")
        fwd_mod = importlib.import_module("halo.kernels.mamba2_scan.forward")
        kern_mod = importlib.import_module("halo.kernels.nemotron_precompile")

        gpu_key = _resolve_gpu_key_from_name(gpu_name, fwd_mod.FORWARD_KERNEL_CONFIGS)
        tcfg = (
            hints.checkpoint_cfg.get("text_config")
            if isinstance(hints.checkpoint_cfg.get("text_config"), dict)
            else hints.checkpoint_cfg
        )
        layers_block_type = tcfg.get("layers_block_type")
        pattern = str(tcfg.get("hybrid_override_pattern") or "")
        has_mamba = (
            any(b in ("mamba", "linear_attention", "M") for b in layers_block_type)
            if isinstance(layers_block_type, list)
            else ("M" in pattern if pattern else True)
        )
        dtype = torch.bfloat16 if hints.bf16 else torch.float32
        param_dtypes = (
            (torch.bfloat16,) if (cold_step1_opt and dtype == torch.bfloat16) else (torch.bfloat16, torch.float32)
        )
        cfg = kern_mod.NemotronTritonConfig(
            sm=sm,
            dtype=dtype,
            hidden_size=int(tcfg.get("hidden_size", 2688)),
            vocab_size=int(tcfg.get("vocab_size", 131072)),
            mamba_heads=int(tcfg.get("mamba_num_heads", 64)),
            mamba_head_dim=int(tcfg.get("mamba_head_dim", 64)),
            ssm_state_size=int(tcfg.get("ssm_state_size", 128)),
            mamba_groups=int(tcfg.get("n_groups", 8)),
            chunk_size=int(tcfg.get("chunk_size", 128)),
            has_mamba=has_mamba,
            conv_bias=bool(tcfg.get("use_conv_bias", True)),
            num_experts=tcfg.get("n_routed_experts"),
            top_k=tcfg.get("num_experts_per_tok"),
            norm_topk_prob=bool(tcfg.get("norm_topk_prob", True)),
            has_router_bias=True,
            fast_path=fast_path,
            use_liger_kernel=hints.use_liger_kernel,
            ep_size=hints.ep_size,
            gpu_key=gpu_key,
            param_dtypes=param_dtypes,
            max_length=hints.max_length,
            has_seq_idx=hints.has_seq_idx,
            cold_step1_opt=cold_step1_opt,
        )

        specs = list(kern_mod.build_nemotron_triton_compile_specs(cfg))
        if hints.use_adamw_bf16:
            specs.extend(
                _build_adamw_specs_light(
                    torch,
                    kern_mod,
                    sm,
                    use_multi_tensor=use_multi_tensor,
                    ep_size=hints.ep_size,
                    max_grad_norm=hints.max_grad_norm if cold_step1_opt else None,
                    cold_step1_opt=cold_step1_opt,
                )
            )
        if hints.use_liger_kernel and not fast_path:
            ep_mod = importlib.import_module("halo.entrypoints.nemotron_precompile")
            specs.extend(
                ep_mod.build_liger_ce_compile_specs(
                    sm,
                    dtype=dtype,
                    hidden_size=cfg.hidden_size,
                    vocab_size=cfg.vocab_size,
                    average_tokens_across_devices=hints.average_tokens_across_devices if cold_step1_opt else None,
                    cold_step1_opt=cold_step1_opt,
                )
            )

        seen_keys: set[str] = set()
        missing = []
        for spec in specs:
            if spec.cache_key not in seen_keys:
                seen_keys.add(spec.cache_key)
                if not kern_mod.is_triton_spec_disk_cached(spec):
                    missing.append(spec)

        all_ok = True
        if missing:
            missing.sort(key=_spec_compile_priority)
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
            n_workers = max(1, min(len(missing), _MAX_TRITON_PROCS, max(2, cpus - 1)))
            if n_workers == 1:
                for spec in missing:
                    try:
                        kern_mod.compile_triton_spec_offline(spec)
                    except BaseException:
                        all_ok = False
            else:
                # Single-page write (2 bytes per spec, ~70 bytes total << 4096B page): Linux pipe_read holds the kernel
                # pipe mutex per read, so every 2-byte os.read(q_read, 2) atomically claims one unique spec index.
                q_read, q_write = os.pipe()
                try:
                    payload = b"".join(struct.pack("<H", idx) for idx in range(len(missing)))
                    view = memoryview(payload)
                    written = 0
                    while written < len(payload):
                        written += os.write(q_write, view[written:])
                finally:
                    os.close(q_write)

                try:
                    for _ in range(n_workers):
                        wpid = os.fork()
                        if wpid == 0:
                            rc = 0
                            try:
                                while True:
                                    chunk = os.read(q_read, 2)
                                    if len(chunk) < 2:
                                        break
                                    spec_idx = struct.unpack("<H", chunk)[0]
                                    try:
                                        kern_mod.compile_triton_spec_offline(missing[spec_idx])
                                    except BaseException:
                                        rc = 1
                            finally:
                                with contextlib.suppress(OSError):
                                    os.close(q_read)
                            os._exit(rc)
                        child_pids.append(wpid)
                finally:
                    with contextlib.suppress(OSError):
                        os.close(q_read)

                for wpid in child_pids:
                    try:
                        _, wstatus = os.waitpid(wpid, 0)
                        if not (os.WIFEXITED(wstatus) and os.WEXITSTATUS(wstatus) == 0):
                            all_ok = False
                    except ChildProcessError:
                        all_ok = False
                child_pids.clear()

        sig = early_precompile_signature(
            sm=sm,
            gpu_key=gpu_key,
            dtype_name=str(dtype),
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k,
            ep_size=hints.ep_size,
            has_seq_idx=hints.has_seq_idx,
            max_length=hints.max_length,
            fast_path=fast_path,
            cold_step1_opt=cold_step1_opt,
            use_multi_tensor=use_multi_tensor,
            use_adamw_bf16=hints.use_adamw_bf16,
            use_liger_kernel=hints.use_liger_kernel,
            max_grad_norm=hints.max_grad_norm if cold_step1_opt else None,
            average_tokens_across_devices=hints.average_tokens_across_devices if cold_step1_opt else None,
        )
        _write_done_file(done_file, f"ok:{sig}" if all_ok else "partial")
    except BaseException:
        for wpid in child_pids:
            try:
                os.kill(wpid, signal.SIGTERM)
                os.waitpid(wpid, 0)
            except OSError:
                pass
        _write_done_file(done_file, "err")


def _cleanup_spawned_helper() -> None:
    global _spawned_child_pid, _spawned_done_file
    if os.getpid() != _spawned_owner_pid:
        return
    pid = _spawned_child_pid
    done_file = _spawned_done_file
    _spawned_child_pid = None
    _spawned_done_file = None
    if pid is not None:
        try:
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            if waited_pid == 0:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    waited_pid, _ = os.waitpid(pid, os.WNOHANG)
                    if waited_pid != 0:
                        break
                    time.sleep(0.02)
                else:
                    with contextlib.suppress(OSError):
                        os.kill(pid, signal.SIGTERM)
                    with contextlib.suppress(ChildProcessError):
                        os.waitpid(pid, 0)
        except ChildProcessError:
            pass
    if done_file is not None:
        with contextlib.suppress(OSError):
            os.unlink(done_file)


def start_early_cuda_init(torch_mod: Any) -> bool:
    """Spawn a single 0-byte CUDA primary-context warm thread right after ``import torch`` in worker processes."""
    global _cuda_init_thread, _cuda_init_owner_pid
    if os.environ.get(_SKIP_EARLY_CUDA_INIT_ENV) == "1" or not os.path.exists("/dev/nvidiactl"):
        return False
    with _cuda_init_lock:
        if _cuda_init_thread is not None and _cuda_init_owner_pid == os.getpid():
            return False
        try:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        except ValueError:
            local_rank = 0

        def _warm() -> None:
            try:
                if torch_mod.cuda.is_available() and 0 <= local_rank < torch_mod.cuda.device_count():
                    torch_mod.cuda.set_device(local_rank)
                    torch_mod.empty(0, device=f"cuda:{local_rank}")
            except BaseException:
                pass

        thread = threading.Thread(target=_warm, name="halo-early-cuda-init", daemon=True)
        _cuda_init_owner_pid = os.getpid()
        _cuda_init_thread = thread
        thread.start()
        return True


def join_early_cuda_init(timeout_s: float = 30.0) -> None:
    """Wait for any worker post-``torch`` CUDA context pre-init thread before ``init_distributed()``."""
    global _cuda_init_thread
    with _cuda_init_lock:
        if _cuda_init_owner_pid != os.getpid():
            _cuda_init_thread = None
            return
        thread = _cuda_init_thread
        _cuda_init_thread = None
    if thread is not None and thread.is_alive():
        thread.join(timeout=timeout_s)


def activate_nemotron_launch_fast(
    *,
    repo_root: str,
    mode: str,
    cmdline: Sequence[str],
    fast_path: bool,
    cold_step1_opt: bool,
    use_multi_tensor: bool,
    async_precompile: bool,
    lazy_module: Any = None,
) -> bool:
    """Called from ``sitecustomize.py`` before ``import torch`` when ``HALO_NEMOTRON_LAUNCH_FAST=1``.
    Returns ``True`` if an early precompile helper was spawned."""
    global _spawned_child_pid, _spawned_done_file, _spawned_owner_pid, _atexit_registered
    if mode == "skip":
        return False
    hints = extract_launch_hints(cmdline, cold_step1_opt=cold_step1_opt)
    if hints is None:
        return False

    if mode == "worker":
        try:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        except ValueError:
            local_rank, local_world = 0, 1
        prefetch_checkpoint_shards(hints.checkpoint_dir, local_rank=local_rank, local_world_size=local_world)
        if (
            lazy_module is not None
            and os.environ.get(_SKIP_EARLY_CUDA_INIT_ENV) != "1"
            and os.path.exists("/dev/nvidiactl")
        ):
            register = getattr(lazy_module, "register_post_import_hook", None)
            if callable(register):
                register("torch", start_early_cuda_init)

    if not async_precompile:
        return False
    should_spawn = mode == "launcher_parent" or (mode == "worker" and "LOCAL_RANK" not in os.environ)
    if not should_spawn or _EARLY_STATE_ENV in os.environ:
        return False
    if not os.path.exists("/dev/nvidiactl"):
        return False

    triton_cache_dir = resolve_triton_cache_dir()
    if _count_cubins_up_to(triton_cache_dir, _WARM_CUBIN_THRESHOLD) >= _WARM_CUBIN_THRESHOLD:
        return False

    done_file = os.path.join(
        tempfile.gettempdir(),
        f"halo-early-precompile-{os.getpid()}-{time.time_ns()}.done",
    )
    os.environ[_EARLY_STATE_ENV] = f"0:{done_file}"
    pid = os.fork()
    if pid == 0:
        _run_early_precompile_child(
            hints,
            repo_root=repo_root,
            done_file=done_file,
            triton_cache_dir=triton_cache_dir,
            fast_path=fast_path,
            cold_step1_opt=cold_step1_opt,
            use_multi_tensor=use_multi_tensor,
        )
        os._exit(0)
    os.environ[_EARLY_STATE_ENV] = f"{pid}:{done_file}"
    _spawned_child_pid = pid
    _spawned_done_file = done_file
    _spawned_owner_pid = os.getpid()
    if not _atexit_registered:
        atexit.register(_cleanup_spawned_helper)
        _atexit_registered = True
    return True


def has_early_precompile_helper() -> bool:
    """Whether an early pre-``torch`` Triton precompile helper was launched for this process tree."""
    return bool(os.environ.get(_EARLY_STATE_ENV))


def wait_early_precompile_helper(timeout_s: float = _HELPER_JOIN_TIMEOUT_S) -> str | None:
    """Wait for the early pre-``torch`` Triton precompile helper to finish and return its status string
    (``'ok:<sig>'``, ``'partial'``, ``'err'``, ``'no_cuda'``), or ``None`` if no helper was launched."""
    raw = os.environ.get(_EARLY_STATE_ENV)
    if not raw or ":" not in raw:
        return None
    pid_str, done_file = raw.split(":", 1)
    try:
        helper_pid = int(pid_str)
    except ValueError:
        helper_pid = 0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if os.path.isfile(done_file):
            try:
                with open(done_file, encoding="utf-8") as fh:
                    return fh.read().strip()
            except OSError:
                pass
        if helper_pid > 0:
            try:
                os.kill(helper_pid, 0)
            except ProcessLookupError:
                if os.path.isfile(done_file):
                    try:
                        with open(done_file, encoding="utf-8") as fh:
                            return fh.read().strip()
                    except OSError:
                        pass
                return "exited"
            except PermissionError:
                pass
        time.sleep(0.01)
    return "timeout"
