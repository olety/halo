"""Parallel launch-scoped Python bytecode precompilation for uncached imports.

Spawns lightweight forked worker processes before heavy imports to compile uncached runtime source trees in two
pipelined waves into a per-launch temporary shard folder, serving verified bytecode through read-only ``mmap`` in
``SourceFileLoader.get_code`` without touching the repository, base tree, or container image.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib._bootstrap_external as _bootstrap_external
import json
import marshal
import math
import mmap
import os
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
import types
from collections.abc import Sequence

_STATE_MODULE_NAME = "_halo_bytecode_cache_state"
_SHARD_MAGIC = b"HPYC\x01"
_HEADER_STRUCT = struct.Struct("<5sB")
_RECORD_STRUCT = struct.Struct("<IqqI")
_PLAN_VERSION = 1
_PLAN_MAX_AGE_S = 600.0
_MAX_SINGLE_RANK_WORKERS = 12
_MAX_MULTI_RANK_WORKERS = 4
_WAVE_WAIT_TIMEOUT_S = 8.0
_PEER_WAIT_TIMEOUT_S = 8.0

_SKIP_DIRS = frozenset(
    {
        "__pycache__",
        "tests",
        "test",
        "testing",
        "_tests",
        "benchmarks",
        "examples",
        "docs",
        "doc",
    }
)

# Runtime packages imported across Halo training launches; each is skipped automatically if native __pycache__ exists.
_RUNTIME_PACKAGES = frozenset(
    {
        "torch",
        "triton",
        "sympy",
        "scipy",
        "flash_attn",
        "transformers",
        "trl",
        "peft",
        "datasets",
        "accelerate",
        "huggingface_hub",
        "safetensors",
        "tokenizers",
        "numpy",
        "pandas",
        "pyarrow",
        "torchvision",
        "liger_kernel",
        "fla",
        "bitsandbytes",
        "einops",
        "tiktoken",
        "sentencepiece",
        "opt_einsum",
        "ml_dtypes",
        "wandb",
        "clearml",
        "pydantic",
        "pydantic_core",
        "rich",
        "botocore",
        "boto3",
        "aiobotocore",
        "aiohttp",
        "s3fs",
        "s3transfer",
        "fsspec",
        "cryptography",
        "urllib3",
        "ruamel",
        "PIL",
        "requests",
        "httpx",
        "httpcore",
        "anyio",
        "jsonschema",
        "jsonschema_specifications",
        "referencing",
        "rfc3987_syntax",
        "google",
        "yaml",
        "filelock",
        "packaging",
        "typing_extensions",
        "typing_inspection",
        "annotated_types",
        "jinja2",
        "markupsafe",
        "networkx",
        "regex",
        "dill",
        "xxhash",
        "multiprocess",
        "tqdm",
        "psutil",
        "dateutil",
        "pytz",
        "attrs",
        "jmespath",
        "multidict",
        "yarl",
        "frozenlist",
        "aiosignal",
        "propcache",
        "aiohappyeyeballs",
        "h2",
        "hpack",
        "hyperframe",
        "h11",
        "sniffio",
        "certifi",
        "charset_normalizer",
        "idna",
        "six",
        "decorator",
        "wrapt",
        "cloudpickle",
        "cffi",
        "pycparser",
        "furl",
        "orderedmultidict",
        "pathlib2",
        "rpds",
        "mpmath",
        "platformdirs",
        "colorama",
        "wcwidth",
        "rsa",
        "cachetools",
        "oauthlib",
        "jwt",
        "aioitertools",
        "awscrt",
        "blinker",
        "deprecated",
        "eval_type_backport",
        "click",
        "pygments",
        "flashoptim",
        "tabulate",
        "gigatoken",
        "gram_newton_schulz",
        "socksio",
        "brotli",
        "orjson",
    }
)

# Wave 0 compiles first (overlapped with `import torch` or `torchrun` startup) so early imports start with zero wait;
# Wave 1 compiles in the shadow of `import transformers` before `halo` / `trl` / `peft` / `datasets` import.
_WAVE0_PACKAGES = frozenset(
    {
        "torch",
        "triton",
        "sympy",
        "scipy",
        "flash_attn",
        "numpy",
        "packaging",
        "filelock",
        "typing_extensions",
        "six",
        "platformdirs",
        "transformers",
        "huggingface_hub",
        "safetensors",
        "tokenizers",
        "yaml",
        "requests",
        "urllib3",
        "certifi",
        "charset_normalizer",
        "idna",
        "tqdm",
        "regex",
    }
)

# Packages imported inside `import torch` itself; skipped in single-rank mode when torch already has native .pyc,
# but compiled in Wave 0 by a `torchrun` launcher parent before any rank starts `import torch`.
_TORCH_PREIMPORT_PACKAGES = frozenset({"numpy", "packaging", "filelock", "typing_extensions", "six", "platformdirs"})

# Large packages split by immediate subdirectories so worker shards balance without walking in the main process.
_SPLIT_PACKAGES = frozenset(
    {
        "halo",
        "torch",
        "sympy",
        "scipy",
        "wandb",
        "fla",
        "pandas",
        "peft",
        "clearml",
        "liger_kernel",
        "torchvision",
        "numpy",
        "datasets",
        "huggingface_hub",
        "accelerate",
        "trl",
        "botocore",
        "pydantic",
        "pyarrow",
    }
)

_WAVE0_TRIGGER_PACKAGES = frozenset({"transformers", "huggingface_hub"})
_WAVE1_TRIGGER_PACKAGES = frozenset(
    {"halo", "trl", "peft", "datasets", "accelerate", "wandb", "clearml", "fla", "liger_kernel"}
)

# Packages deferred by ``HALO_LAZY_IMPORTS=1`` on standard SFT launches; skipped by parallel bytecode compilation
# only when ``lazy_imports=True`` so worker CPUs spend zero time compiling dead modules.
_LAZY_SKIP_PACKAGES = frozenset(
    {
        "clearml",
        "wandb",
        "rich",
        "fla",
        "scipy",
        "bitsandbytes",
        "networkx",
        "flashoptim",
        "gram_newton_schulz",
        "torchvision",
        "boto3",
        "botocore",
        "aiobotocore",
        "s3fs",
        "s3transfer",
        "aiohttp",
        "multidict",
        "yarl",
        "frozenlist",
        "aiosignal",
        "propcache",
        "aiohappyeyeballs",
        "jmespath",
        "jsonschema",
        "jsonschema_specifications",
        "referencing",
        "rfc3987_syntax",
        "cryptography",
        "rsa",
        "oauthlib",
        "jwt",
        "aioitertools",
        "awscrt",
        "furl",
        "orderedmultidict",
        "pathlib2",
        "pygments",
        "colorama",
        "wcwidth",
        "blinker",
        "deprecated",
        "tabulate",
    }
)

_WANDB_SKIP_SUBDIRS = frozenset({"old", "plot", "sweeps", "cli", "integration", "testing", "vendor", "automations"})
_WANDB_PROTO_SKIP = frozenset({"v3"})
_PKG_SKIP_SUBDIRS: dict[str, frozenset[str]] = {
    "transformers": frozenset({"pipelines", "exporters", "cli", "commands", "onnx", "sagemaker", "benchmark"}),
    "huggingface_hub": frozenset({"inference", "cli", "commands"}),
    "trl": frozenset({"experimental", "scripts", "commands"}),
    "pydantic": frozenset({"v1"}),
    "accelerate": frozenset({"test_utils", "commands"}),
    "rich": frozenset({"_unicode_data"}),
    "fsspec": frozenset({"implementations"}),
    "wandb": _WANDB_SKIP_SUBDIRS,
}
_HALO_SFT_SKIP_SUBDIRS = frozenset({"environments", "rewards"})
_HALO_SFT_SKIP_TRAINERS = frozenset({"grpo", "preference", "distillation", "reward", "classification", "embedding"})
# Subdirectories expanded one extra level so giant trees shard evenly across few workers without stragglers.
_DEEP_SPLIT_SUBDIRS = frozenset(
    {
        "clearml.backend_api",
        "fla.ops",
        "liger_kernel.ops",
        "wandb.sdk",
        "halo.kernels",
        "halo.models",
        "halo.trainers",
        "pandas.core",
        "peft.tuners",
    }
)

_MODEL_FAMILY_HINTS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("inkling2", "inkling-2"), ("inkling2", "inkling2_loop")),
    (("qwen3_5", "qwen3.5"), ("qwen3_5", "qwen3_5_moe", "qwen3", "qwen3_moe", "qwen2")),
    (("qwen3_next", "qwen3-next"), ("qwen3_next", "qwen3", "qwen3_moe", "qwen2")),
    (("qwen3",), ("qwen3", "qwen3_moe", "qwen2", "qwen2_vl")),
    (("gemma4", "gemma-4"), ("gemma4", "gemma3", "gemma2", "gemma")),
    (("gpt_oss", "gpt-oss", "gptoss"), ("gpt_oss",)),
    (("mistral",), ("mistral", "mistral3", "mistral4", "pixtral")),
    (("nemotron",), ("nemotron", "nemotron_h", "nemotron_h_omni", "nemotron_vl", "radio")),
    (("muse", "glimmer", "spark"), ("muse", "muse_glimmer", "muse_spark", "llama", "llama4")),
    (("glm",), ("glm", "glm4", "glm4_moe", "glm4v_moe", "glm5", "glm5_next")),
    (("deepseek",), ("deepseek_v3", "deepseek_v4", "llama")),
    (("llama",), ("llama", "llama4")),
)

# `transformers/models/` families Halo's registry and dispatch modules import unconditionally on every SFT launch.
_ALWAYS_TF_MODELS = frozenset(
    {
        "auto",
        "bloom",
        "cohere2_moe",
        "deepseek_v4",
        "encoder_decoder",
        "gemma3",
        "gemma4",
        "glm4v_moe",
        "glm5_next",
        "gpt_oss",
        "inkling2",
        "inkling2_loop",
        "internvl",
        "llama",
        "llava",
        "mistral4",
        "mixtral",
        "muse_glimmer",
        "muse_spark",
        "nemotron_h",
        "nemotron_h_omni",
        "paligemma",
        "qwen2_5_vl",
        "qwen2_vl",
        "qwen3",
        "qwen3_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "radio",
        "smolvlm",
        "zaya",
    }
)

_DEFAULT_TF_MODELS = _ALWAYS_TF_MODELS | frozenset({"mistral"})


class _CacheState:
    """Process-singleton state shared between early ``sitecustomize`` bootstrap and normal package imports."""

    def __init__(self) -> None:
        self.active: bool = False
        self.is_launcher_parent: bool = False
        self.attached_parent: bool = False
        self.wave0_loaded: bool = False
        self.joined: bool = False
        self.owner_pid: int = 0
        self.tmpdir: str | None = None
        self.shared_tmpdir: bool = False
        self.local_rank: int = 0
        self.local_world_size: int = 1
        self.launch_time: float = 0.0
        self.optimize: int = 0
        self.pids: list[int] = []
        self.local_shards: list[str] = []
        self.wave0_shards: list[str] = []
        self.wave1_shards: list[str] = []
        self.wave0_triggers: tuple[str, ...] = ()
        self.wave1_triggers: tuple[str, ...] = ()
        self.orig_get_code = None
        self.mmaps: list[mmap.mmap] = []
        self.mvs: list[memoryview] = []
        self.entries: dict[str, tuple[int, int, int, int, int]] = {}
        self.fork_s: float = 0.0
        self.join_s: float = 0.0
        self.index_s: float = 0.0
        self.compiled_count: int = 0
        self.hit_count: int = 0
        self.worker_count: int = 0
        self.atexit_registered: bool = False


def _state() -> _CacheState:
    holder = sys.modules.get(_STATE_MODULE_NAME)
    if holder is None:
        holder = types.ModuleType(_STATE_MODULE_NAME)
        holder.state = _CacheState()  # type: ignore[attr-defined]
        sys.modules[_STATE_MODULE_NAME] = holder
    return holder.state  # type: ignore[attr-defined]


def _parent_plan_dir(parent_pid: int) -> str:
    return os.path.join(tempfile.gettempdir(), f"halo-pycache-p{parent_pid}-u{os.geteuid()}")


def _write_parent_plan(tmpdir: str, plan: dict[str, object]) -> None:
    plan_path = os.path.join(tmpdir, "plan.json")
    tmp_path = f"{plan_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as wf:
        json.dump(plan, wf)
    os.replace(tmp_path, plan_path)


def _try_load_parent_plan(parent_pid: int, optimize: int, *, lazy_imports: bool = False) -> dict[str, object] | None:
    if parent_pid <= 1:
        return None
    plan_dir = _parent_plan_dir(parent_pid)
    plan_path = os.path.join(plan_dir, "plan.json")
    if not os.path.isfile(plan_path):
        return None
    try:
        with open(plan_path, encoding="utf-8") as rf:
            plan = json.load(rf)
    except (OSError, ValueError):
        return None
    if not isinstance(plan, dict):
        return None
    if plan.get("version") != _PLAN_VERSION or plan.get("parent_pid") != parent_pid:
        return None
    if plan.get("optimize") != optimize:
        return None
    if bool(plan.get("lazy_imports", False)) != lazy_imports:
        return None
    launch_time = plan.get("launch_time")
    if not isinstance(launch_time, (int, float)) or abs(time.time() - float(launch_time)) > _PLAN_MAX_AGE_S:
        return None
    prefix = os.path.abspath(plan_dir) + os.sep
    for key in ("wave0_shards", "wave1_shards"):
        shards = plan.get(key)
        if not isinstance(shards, list) or not all(isinstance(p, str) and p.startswith(prefix) for p in shards):
            return None
    for key in ("wave0_triggers", "wave1_triggers"):
        triggers = plan.get(key)
        if not isinstance(triggers, list) or not all(isinstance(p, str) for p in triggers):
            return None
    return plan


def _read_cgroup_quota(directory: str) -> int | None:
    try:
        with open(os.path.join(directory, "cpu.max"), encoding="utf-8") as fh:
            raw_q, raw_p = fh.read().strip().split()
        if raw_q == "max" or int(raw_q) <= 0:
            return None
        return max(1, math.ceil(int(raw_q) / int(raw_p)))
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(directory, "cpu.cfs_quota_us"), encoding="utf-8") as fq:
            q = int(fq.read().strip())
        with open(os.path.join(directory, "cpu.cfs_period_us"), encoding="utf-8") as fp:
            p = int(fp.read().strip())
        if q <= 0 or p <= 0:
            return None
        return max(1, math.ceil(q / p))
    except (OSError, ValueError):
        return None


def _usable_cpu_count() -> int:
    """Affinity set capped by cgroup v2/v1 CPU quota, using stdlib only."""
    count = max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quotas: list[int] = []
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return count
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, rel_path = parts
        if controllers and "cpu" not in controllers.split(","):
            continue
        mount = "/sys/fs/cgroup/cpu" if controllers else "/sys/fs/cgroup"
        segs = [s for s in rel_path.split("/") if s]
        for depth in range(len(segs) + 1):
            directory = os.path.join(mount, *segs[:depth])
            quota = _read_cgroup_quota(directory)
            if quota is not None:
                quotas.append(quota)
    return min(count, min(quotas)) if quotas else count


def _detect_tf_model_dirs(argv: Sequence[str]) -> frozenset[str]:
    """Narrow ``transformers/models/`` from any YAML config or CLI argument on ``argv`` without importing yaml."""
    text_parts = [arg.lower() for arg in argv]
    for arg in argv[1:]:
        if arg.endswith((".yaml", ".yml")) and os.path.isfile(arg):
            try:
                with open(arg, encoding="utf-8", errors="ignore") as fh:
                    text_parts.append(fh.read(8192).lower())
            except OSError:
                pass
    haystack = "\n".join(text_parts)
    matched: set[str] = {"auto"}
    for needles, dirs in _MODEL_FAMILY_HINTS:
        if any(needle in haystack for needle in needles):
            matched.update(dirs)
    return frozenset(matched) if len(matched) > 1 else _DEFAULT_TF_MODELS


def _package_has_native_pycache(path: str) -> bool:
    if os.path.isfile(path):
        saved = sys.pycache_prefix
        sys.pycache_prefix = None
        try:
            cfile = _bootstrap_external.cache_from_source(path)
        finally:
            sys.pycache_prefix = saved
        return os.path.isfile(cfile)
    pycache = os.path.join(path, "__pycache__")
    if not os.path.isdir(pycache):
        return False
    try:
        with os.scandir(pycache) as it:
            return any(entry.name.endswith(".pyc") for entry in it)
    except OSError:
        return False


def _discover_roots(repo_root: str | None, extra_roots: Sequence[str] | None) -> list[tuple[str, str]]:
    """Return ``(package_name, abs_path)`` entries lacking native ``__pycache__``."""
    roots: list[tuple[str, str]] = []
    seen_paths: set[str] = set()

    if extra_roots is not None:
        for idx, raw in enumerate(extra_roots):
            abs_p = os.path.abspath(raw)
            if abs_p not in seen_paths and os.path.exists(abs_p):
                seen_paths.add(abs_p)
                roots.append((f"extra_{idx}", abs_p))
        return roots

    if repo_root:
        halo_dir = os.path.abspath(os.path.join(repo_root, "halo"))
        if os.path.isdir(halo_dir) and not _package_has_native_pycache(halo_dir):
            seen_paths.add(halo_dir)
            roots.append(("halo", halo_dir))

    seen_sp: set[str] = set()
    for sp in sys.path:
        if not sp or sp in seen_sp or not ("dist-packages" in sp or "site-packages" in sp):
            continue
        if not os.path.isdir(sp):
            continue
        seen_sp.add(sp)
        try:
            with os.scandir(sp) as it:
                for entry in it:
                    name = entry.name
                    pkg_key = name[:-3] if name.endswith(".py") else name
                    if pkg_key not in _RUNTIME_PACKAGES:
                        continue
                    abs_p = os.path.abspath(entry.path)
                    if abs_p in seen_paths:
                        continue
                    is_target = entry.is_dir() or (entry.is_file() and name.endswith(".py"))
                    if is_target and not _package_has_native_pycache(abs_p):
                        seen_paths.add(abs_p)
                        roots.append((pkg_key, abs_p))
        except OSError:
            pass
    return roots


def _is_sft_invocation(argv: Sequence[str]) -> bool:
    return any("sft" in arg.lower() for arg in argv)


def _is_non_peft_invocation(argv: Sequence[str]) -> bool:
    """Whether ``argv`` names a YAML setting ``use_peft: false`` without a CLI override turning PEFT on."""
    for arg in argv[1:]:
        low = arg.lower()
        if "use_peft" in low and any(tok in low for tok in ("=true", "=1", "=yes", "=on")):
            return False
    for arg in argv[1:]:
        if arg.endswith((".yaml", ".yml")) and os.path.isfile(arg):
            try:
                with open(arg, encoding="utf-8", errors="ignore") as fh:
                    text = fh.read(8192).lower()
            except OSError:
                continue
            for line in text.splitlines():
                stripped = line.split("#", 1)[0].strip()
                if stripped.startswith("use_peft:"):
                    val = stripped.split(":", 1)[1].strip()
                    return val in ("false", "0", "no", "off")
    return False


def _append_subdir_tasks(
    tasks: list[tuple[str, str]],
    pkg_name: str,
    dir_path: str,
    skip_names: frozenset[str],
    *,
    is_sft: bool,
) -> None:
    try:
        with os.scandir(dir_path) as it:
            for sub in it:
                if sub.name in _SKIP_DIRS or sub.name in skip_names:
                    continue
                if sub.is_file() and sub.name.endswith(".py"):
                    tasks.append((pkg_name, sub.path))
                elif sub.is_dir():
                    full_key = f"{pkg_name}.{sub.name}"
                    if full_key in _DEEP_SPLIT_SUBDIRS:
                        sub_skip = _HALO_SFT_SKIP_TRAINERS if (is_sft and full_key == "halo.trainers") else frozenset()
                        _append_subdir_tasks(tasks, full_key, sub.path, sub_skip, is_sft=is_sft)
                    else:
                        tasks.append((full_key, sub.path))
    except OSError:
        tasks.append((pkg_name, dir_path))


def _expand_tasks(
    roots: Sequence[tuple[str, str]],
    tf_model_dirs: frozenset[str],
    *,
    is_sft: bool = False,
    lazy_imports: bool = False,
) -> list[tuple[str, str]]:
    """Expand heavy top-level packages into pruned subtrees for balanced worker sharding."""
    tasks: list[tuple[str, str]] = []
    effective_tf_dirs = tf_model_dirs if lazy_imports else (tf_model_dirs | _ALWAYS_TF_MODELS)
    for name, path in roots:
        if os.path.isfile(path):
            tasks.append((name, path))
        elif name == "transformers":
            skip = _PKG_SKIP_SUBDIRS.get(name, frozenset())
            if lazy_imports:
                skip = skip | frozenset({"quantizers"})
            try:
                with os.scandir(path) as it:
                    for sub in it:
                        if sub.name in _SKIP_DIRS or sub.name in skip:
                            continue
                        if sub.is_file() and sub.name.endswith(".py"):
                            tasks.append((name, sub.path))
                        elif sub.is_dir():
                            if sub.name == "models":
                                with os.scandir(sub.path) as mit:
                                    for msub in mit:
                                        if (msub.is_dir() and msub.name in effective_tf_dirs) or (
                                            msub.is_file() and msub.name.endswith(".py")
                                        ):
                                            tasks.append(("transformers.models", msub.path))
                            else:
                                tasks.append((f"transformers.{sub.name}", sub.path))
            except OSError:
                tasks.append((name, path))
        elif name == "google":
            protobuf_dir = os.path.join(path, "protobuf")
            if os.path.isdir(protobuf_dir):
                tasks.append(("google.protobuf", protobuf_dir))
        elif name == "halo":
            skip = _HALO_SFT_SKIP_SUBDIRS if is_sft else frozenset()
            _append_subdir_tasks(tasks, name, path, skip, is_sft=is_sft)
        elif name in _SPLIT_PACKAGES or name in _PKG_SKIP_SUBDIRS:
            skip = _PKG_SKIP_SUBDIRS.get(name, frozenset())
            _append_subdir_tasks(tasks, name, path, skip, is_sft=is_sft)
        else:
            tasks.append((name, path))
    tasks.sort(key=lambda item: item[1])
    return tasks


def _walk_task_files(name: str, path: str) -> list[str]:
    if path.endswith(".py"):
        return [path]
    found: list[str] = []
    wandb_proto = name == "wandb.proto"
    is_pil = name == "PIL"
    for root, dirs, files in os.walk(path):
        if wandb_proto and root == path:
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and d not in _WANDB_PROTO_SKIP]
        else:
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fn in files:
            if not fn.endswith(".py"):
                continue
            if is_pil and fn.endswith("ImagePlugin.py") and fn not in ("PngImagePlugin.py", "JpegImagePlugin.py"):
                continue
            found.append(os.path.join(root, fn))
    return found


def _write_shard(tasks: Sequence[tuple[str, str]], out_path: str, optimize: int) -> None:
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as wf:
            wf.write(_HEADER_STRUCT.pack(_SHARD_MAGIC, optimize))
            for tname, tpath in tasks:
                for py_path in _walk_task_files(tname, tpath):
                    try:
                        st = os.stat(py_path)
                        with open(py_path, "rb") as rf:
                            src = rf.read()
                        code_obj = compile(src, py_path, "exec", dont_inherit=True, optimize=optimize)
                        blob = marshal.dumps(code_obj)
                        path_bytes = py_path.encode("utf-8")
                        wf.write(_RECORD_STRUCT.pack(len(path_bytes), st.st_mtime_ns, st.st_size, len(blob)))
                        wf.write(path_bytes)
                        wf.write(blob)
                    except Exception:
                        continue
        os.replace(tmp_path, out_path)
    except Exception:
        with contextlib.suppress(OSError):
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


def _compile_worker(
    wave0_tasks: Sequence[tuple[str, str]],
    wave0_out: str | None,
    wave1_tasks: Sequence[tuple[str, str]],
    wave1_out: str | None,
    optimize: int,
) -> None:
    with contextlib.suppress(OSError):
        os.nice(10)
    if wave0_out is not None:
        _write_shard(wave0_tasks, wave0_out, optimize)
    if wave1_out is not None:
        _write_shard(wave1_tasks, wave1_out, optimize)


def _close_buffers(state: _CacheState) -> None:
    for mv in state.mvs:
        with contextlib.suppress(Exception):
            mv.release()
    state.mvs.clear()
    for mm in state.mmaps:
        with contextlib.suppress(Exception):
            mm.close()
    state.mmaps.clear()


def _load_shard_file(state: _CacheState, path: str) -> None:
    header_size = _HEADER_STRUCT.size
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            st = os.fstat(fd)
            if state.shared_tmpdir and st.st_mtime < state.launch_time - 5.0:
                return
            if st.st_size < header_size:
                return
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
    except (OSError, ValueError):
        return
    magic, opt = _HEADER_STRUCT.unpack_from(mm, 0)
    if magic != _SHARD_MAGIC or opt != state.optimize:
        mm.close()
        return
    buf_idx = len(state.mmaps)
    mv = memoryview(mm)
    state.mmaps.append(mm)
    state.mvs.append(mv)
    pos = header_size
    total = len(mm)
    rec_size = _RECORD_STRUCT.size
    entries = state.entries
    while pos + rec_size <= total:
        path_len, mtime_ns, file_size, blob_len = _RECORD_STRUCT.unpack_from(mv, pos)
        pos += rec_size
        end_path = pos + path_len
        end_blob = end_path + blob_len
        if end_blob > total:
            break
        py_path = bytes(mv[pos:end_path]).decode("utf-8")
        entries[py_path] = (mtime_ns, file_size, buf_idx, end_path, blob_len)
        pos = end_blob


def _reap_local_workers(state: _CacheState, *, terminate: bool = False) -> None:
    if not state.pids:
        return
    pids = list(state.pids)
    state.pids.clear()
    if terminate:
        for pid in pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
    for pid in pids:
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pid, 0)


def _wait_for_files(paths: Sequence[str], timeout_s: float) -> None:
    if not paths or all(os.path.isfile(p) for p in paths):
        return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(os.path.isfile(p) for p in paths):
            return
        time.sleep(0.004)


def _load_wave0_shards(state: _CacheState) -> None:
    if state.wave0_loaded:
        return
    state.wave0_loaded = True
    if not state.wave0_shards:
        return
    tj0 = time.perf_counter()
    timeout = _PEER_WAIT_TIMEOUT_S if state.shared_tmpdir else _WAVE_WAIT_TIMEOUT_S
    _wait_for_files(state.wave0_shards, timeout)
    tj1 = time.perf_counter()
    before = len(state.entries)
    for sf in state.wave0_shards:
        if os.path.isfile(sf):
            _load_shard_file(state, sf)
    tj2 = time.perf_counter()
    state.join_s += tj1 - tj0
    state.index_s += tj2 - tj1
    state.compiled_count += len(state.entries) - before


def _join_and_load_all(state: _CacheState) -> None:
    if state.joined:
        return
    if not state.wave0_loaded:
        _load_wave0_shards(state)
    state.joined = True
    tj0 = time.perf_counter()
    _reap_local_workers(state)
    if state.shared_tmpdir and state.wave1_shards:
        _wait_for_files(state.wave1_shards, _PEER_WAIT_TIMEOUT_S)
    tj1 = time.perf_counter()
    before = len(state.entries)
    for sf in state.wave1_shards:
        if os.path.isfile(sf):
            _load_shard_file(state, sf)
    if not state.shared_tmpdir and state.tmpdir:
        shutil.rmtree(state.tmpdir, ignore_errors=True)
        state.tmpdir = None
    tj2 = time.perf_counter()
    state.join_s += tj1 - tj0
    state.index_s += tj2 - tj1
    state.compiled_count += len(state.entries) - before


def _install_loader_hook(state: _CacheState) -> None:
    orig_get_code = _bootstrap_external.SourceLoader.get_code
    state.orig_get_code = orig_get_code
    source_file_loader = _bootstrap_external.SourceFileLoader

    def _cached_get_code(self, fullname: str):
        if type(self) is source_file_loader and state.active and os.getpid() == state.owner_pid:
            try:
                path = self.get_filename(fullname)
                if not state.joined:
                    norm = path if os.path.isabs(path) else os.path.abspath(path)
                    if not state.wave0_loaded and (not state.wave0_triggers or norm.startswith(state.wave0_triggers)):
                        _load_wave0_shards(state)
                    if not state.joined and (not state.wave1_triggers or norm.startswith(state.wave1_triggers)):
                        _join_and_load_all(state)
                entries = state.entries
                if entries:
                    entry = entries.pop(path, None)
                    if entry is None:
                        abs_p = os.path.abspath(path)
                        entry = entries.pop(abs_p, None)
                        check_path = abs_p
                    else:
                        check_path = path
                    if entry is not None:
                        mtime_ns, file_size, buf_idx, offset, blob_len = entry
                        st = os.stat(check_path)
                        if st.st_mtime_ns == mtime_ns and st.st_size == file_size:
                            code_obj = marshal.loads(state.mvs[buf_idx][offset : offset + blob_len])
                            state.hit_count += 1
                            if state.joined and not entries:
                                _close_buffers(state)
                            return code_obj
            except Exception:
                pass
        return orig_get_code(self, fullname)

    _bootstrap_external.SourceLoader.get_code = _cached_get_code  # type: ignore[method-assign]


def _parse_local_rank_world() -> tuple[int, int]:
    try:
        world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        rank = int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        return 0, 1
    if world < 1 or rank < 0 or rank >= world:
        return 0, 1
    return rank, world


def _resolve_repo_root(repo_root: str | None) -> str | None:
    if repo_root and os.path.isdir(os.path.join(repo_root, "halo")):
        return os.path.abspath(repo_root)
    candidate = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if os.path.isdir(os.path.join(candidate, "halo")):
        return candidate
    cwd = os.getcwd()
    return cwd if os.path.isdir(os.path.join(cwd, "halo")) else None


def _atexit_cleanup() -> None:
    state = _state()
    if os.getpid() != state.owner_pid:
        return
    release_parallel_pycache()


def _attach_to_parent_plan(state: _CacheState, plan: dict[str, object], *, sync: bool) -> bool:
    t0 = time.perf_counter()
    local_rank, local_world = _parse_local_rank_world()
    state.local_rank = local_rank
    state.local_world_size = local_world
    state.is_launcher_parent = False
    state.attached_parent = True
    state.shared_tmpdir = True
    state.tmpdir = None
    state.launch_time = float(plan["launch_time"])  # type: ignore[arg-type]
    state.optimize = int(plan["optimize"])  # type: ignore[arg-type]
    state.owner_pid = os.getpid()
    state.local_shards = []
    state.wave0_shards = list(plan["wave0_shards"])  # type: ignore[arg-type]
    state.wave1_shards = list(plan["wave1_shards"])  # type: ignore[arg-type]
    state.wave0_triggers = tuple(plan["wave0_triggers"])  # type: ignore[arg-type]
    state.wave1_triggers = tuple(plan["wave1_triggers"])  # type: ignore[arg-type]
    state.wave0_loaded = not state.wave0_shards
    state.joined = not state.wave1_shards and state.wave0_loaded
    state.worker_count = 0
    state.fork_s = time.perf_counter() - t0
    state.active = True
    _install_loader_hook(state)
    if not state.atexit_registered:
        atexit.register(_atexit_cleanup)
        state.atexit_registered = True
    if sync:
        _join_and_load_all(state)
    return True


def activate_parallel_pycache(
    *,
    repo_root: str | None = None,
    extra_roots: Sequence[str] | None = None,
    max_workers: int | None = None,
    sync: bool = False,
    launcher_parent: bool = False,
    lazy_imports: bool = False,
) -> bool:
    """Start launch-scoped parallel compilation of uncached Python modules.

    Under ``launcher_parent=True`` (a ``torchrun`` parent process), compiles once across parallel workers into a
    parent-scoped temp directory with an atomic ``plan.json`` and owns cleanup at exit; child ranks attach read-only
    with zero worker forks. Returns ``True`` when activated in this call, ``False`` if already active or unsafe to fork.
    Idempotent across repeated calls.
    """
    state = _state()
    if state.active:
        return False
    if os.name != "posix" or not hasattr(os, "fork"):
        return False

    # Child ranks under a torchrun launcher parent attach read-only to the parent's one compile without forking.
    if not launcher_parent and extra_roots is None:
        parent_plan = _try_load_parent_plan(os.getppid(), sys.flags.optimize, lazy_imports=lazy_imports)
        if parent_plan is not None:
            return _attach_to_parent_plan(state, parent_plan, sync=sync)

    if extra_roots is None and ("torch" in sys.modules or threading.active_count() != 1):
        return False
    if threading.active_count() != 1:
        return False

    usable_cpus = _usable_cpu_count()
    if usable_cpus < 2 and extra_roots is None:
        return False

    t0 = time.perf_counter()
    resolved_repo = _resolve_repo_root(repo_root)
    roots = _discover_roots(resolved_repo, extra_roots)
    if not roots:
        return False

    uncached_names = {name for name, _ in roots}
    torch_uncached = "torch" in uncached_names
    if extra_roots is None and not torch_uncached and not launcher_parent:
        roots = [(n, p) for n, p in roots if n not in _TORCH_PREIMPORT_PACKAGES]
    if extra_roots is None and lazy_imports:
        lazy_skip = _LAZY_SKIP_PACKAGES | (frozenset({"peft"}) if _is_non_peft_invocation(sys.argv) else frozenset())
        roots = [(n, p) for n, p in roots if n not in lazy_skip]
        if not roots:
            return False

    tf_model_dirs = _detect_tf_model_dirs(sys.argv)
    all_tasks = _expand_tasks(
        roots,
        tf_model_dirs,
        is_sft=_is_sft_invocation(sys.argv),
        lazy_imports=lazy_imports,
    )
    if not all_tasks:
        return False

    if extra_roots is not None:
        wave0_tasks: list[tuple[str, str]] = []
        wave1_tasks: list[tuple[str, str]] = list(all_tasks)
    else:
        wave0_tasks = [t for t in all_tasks if t[0].partition(".")[0] in _WAVE0_PACKAGES]
        wave1_tasks = [t for t in all_tasks if t[0].partition(".")[0] not in _WAVE0_PACKAGES]

    local_rank, local_world = (0, 1) if (extra_roots is not None or launcher_parent) else _parse_local_rank_world()
    state.local_rank = local_rank
    state.local_world_size = local_world
    state.is_launcher_parent = launcher_parent
    state.attached_parent = False
    state.launch_time = time.time()
    state.optimize = sys.flags.optimize
    state.owner_pid = os.getpid()

    has_w0 = bool(wave0_tasks)
    has_w1 = bool(wave1_tasks)

    if launcher_parent:
        tmpdir = _parent_plan_dir(state.owner_pid)
        shutil.rmtree(tmpdir, ignore_errors=True)
        os.makedirs(tmpdir, mode=0o700, exist_ok=True)
        state.shared_tmpdir = True
        rank_w0 = wave0_tasks
        rank_w1 = wave1_tasks
        if usable_cpus <= 6:
            default_nw = max(1, usable_cpus)
        else:
            default_nw = max(1, min(usable_cpus - 1, _MAX_SINGLE_RANK_WORKERS))
        nw = max(1, min(max_workers if max_workers is not None else default_nw, len(all_tasks)))
        local_w0 = [os.path.join(tmpdir, f"w0_w{wi}.bin") for wi in range(nw)] if has_w0 else []
        local_w1 = [os.path.join(tmpdir, f"w1_w{wi}.bin") for wi in range(nw)] if has_w1 else []
        expected_w0 = list(local_w0)
        expected_w1 = list(local_w1)
    elif local_world > 1:
        master_port = os.environ.get("MASTER_PORT", "0")
        tmpdir = os.path.join(
            tempfile.gettempdir(),
            f"halo-pycache-{os.getppid()}-{master_port}-{os.geteuid()}",
        )
        os.makedirs(tmpdir, exist_ok=True)
        state.shared_tmpdir = True
        rank_w0 = wave0_tasks[local_rank::local_world]
        rank_w1 = wave1_tasks[local_rank::local_world]
        per_rank = max(1, min(usable_cpus // local_world or 1, _MAX_MULTI_RANK_WORKERS))
        if max_workers is not None:
            per_rank = max(1, min(per_rank, max_workers))
        nw = max(1, min(per_rank, max(1, len(all_tasks) // local_world)))
        local_w0 = [os.path.join(tmpdir, f"w0_r{local_rank}_w{wi}.bin") for wi in range(nw)] if has_w0 else []
        local_w1 = [os.path.join(tmpdir, f"w1_r{local_rank}_w{wi}.bin") for wi in range(nw)] if has_w1 else []
        expected_w0 = (
            [os.path.join(tmpdir, f"w0_r{r}_w{wi}.bin") for r in range(local_world) for wi in range(nw)]
            if has_w0
            else []
        )
        expected_w1 = (
            [os.path.join(tmpdir, f"w1_r{r}_w{wi}.bin") for r in range(local_world) for wi in range(nw)]
            if has_w1
            else []
        )
    else:
        tmpdir = tempfile.mkdtemp(prefix="halo-pycache-")
        state.shared_tmpdir = False
        rank_w0 = wave0_tasks
        rank_w1 = wave1_tasks
        # Saturate small containers (<=6 CPUs, nice=10 keeps main responsive); preserve turbo headroom on larger hosts.
        if torch_uncached or sync:
            default_nw = max(1, min(usable_cpus - 1, _MAX_SINGLE_RANK_WORKERS))
        elif usable_cpus <= 6:
            default_nw = max(1, usable_cpus)
        else:
            default_nw = max(6, min(usable_cpus // 2, _MAX_SINGLE_RANK_WORKERS))
        nw = max(1, min(max_workers if max_workers is not None else default_nw, len(all_tasks)))
        local_w0 = [os.path.join(tmpdir, f"w0_w{wi}.bin") for wi in range(nw)] if has_w0 else []
        local_w1 = [os.path.join(tmpdir, f"w1_w{wi}.bin") for wi in range(nw)] if has_w1 else []
        expected_w0 = list(local_w0)
        expected_w1 = list(local_w1)

    state.tmpdir = tmpdir
    state.local_shards = [*local_w0, *local_w1]
    state.wave0_shards = expected_w0
    state.wave1_shards = expected_w1
    state.worker_count = nw
    state.wave0_loaded = not has_w0

    if extra_roots is not None:
        all_prefixes = tuple(
            (os.path.abspath(p) + os.sep) if os.path.isdir(p) else os.path.abspath(p) for _, p in roots
        )
        state.wave0_triggers = ()
        state.wave1_triggers = all_prefixes
    else:
        w0_names = set(_WAVE0_TRIGGER_PACKAGES)
        if torch_uncached:
            w0_names.add("torch")
        if launcher_parent:
            w0_names.update(_TORCH_PREIMPORT_PACKAGES)
        state.wave0_triggers = tuple(
            (os.path.abspath(p) + os.sep) if os.path.isdir(p) else os.path.abspath(p)
            for name, p in roots
            if name in w0_names
        )
        state.wave1_triggers = tuple(
            (os.path.abspath(p) + os.sep) if os.path.isdir(p) else os.path.abspath(p)
            for name, p in roots
            if name in _WAVE1_TRIGGER_PACKAGES
        )

    if launcher_parent:
        _write_parent_plan(
            tmpdir,
            {
                "version": _PLAN_VERSION,
                "parent_pid": state.owner_pid,
                "optimize": state.optimize,
                "lazy_imports": lazy_imports,
                "launch_time": state.launch_time,
                "wave0_shards": expected_w0,
                "wave1_shards": expected_w1,
                "wave0_triggers": list(state.wave0_triggers),
                "wave1_triggers": list(state.wave1_triggers),
                "workers": nw,
            },
        )

    for wi in range(nw):
        my_w0 = rank_w0[wi::nw] if has_w0 else ()
        my_w1 = rank_w1[wi::nw] if has_w1 else ()
        out_w0 = local_w0[wi] if has_w0 else None
        out_w1 = local_w1[wi] if has_w1 else None
        pid = os.fork()
        if pid == 0:
            try:
                _compile_worker(my_w0, out_w0, my_w1, out_w1, state.optimize)
            finally:
                os._exit(0)
        state.pids.append(pid)

    state.fork_s = time.perf_counter() - t0
    state.active = True
    if not launcher_parent:
        _install_loader_hook(state)

    if not state.atexit_registered:
        atexit.register(_atexit_cleanup)
        state.atexit_registered = True

    if sync and not launcher_parent:
        _join_and_load_all(state)
    elif sync and launcher_parent:
        _reap_local_workers(state)
        state.joined = True
    return True


def is_parallel_pycache_active() -> bool:
    """Whether launch-scoped parallel bytecode precompilation is currently installed."""
    return _state().active


def get_parallel_pycache_stats() -> dict[str, int | float | bool]:
    """Diagnostic timing and hit counters for the current process's parallel pycache."""
    state = _state()
    return {
        "active": state.active,
        "attached_parent": state.attached_parent,
        "joined": state.joined,
        "workers": state.worker_count,
        "compiled": state.compiled_count,
        "hits": state.hit_count,
        "remaining": len(state.entries),
        "fork_s": round(state.fork_s, 4),
        "join_s": round(state.join_s, 4),
        "index_s": round(state.index_s, 4),
    }


def release_parallel_pycache() -> None:
    """Reap any unjoined workers, restore ``SourceLoader.get_code``, and free buffers and temp files."""
    state = _state()
    if state.orig_get_code is not None:
        _bootstrap_external.SourceLoader.get_code = state.orig_get_code  # type: ignore[method-assign]
        state.orig_get_code = None
    _reap_local_workers(state, terminate=True)
    _close_buffers(state)
    if state.tmpdir and not state.attached_parent:
        if state.is_launcher_parent or not state.shared_tmpdir:
            shutil.rmtree(state.tmpdir, ignore_errors=True)
        else:
            for sf in state.local_shards:
                with contextlib.suppress(OSError):
                    os.unlink(sf)
            with contextlib.suppress(OSError):
                os.rmdir(state.tmpdir)
        state.tmpdir = None
    state.entries.clear()
    state.active = False
    state.is_launcher_parent = False
    state.attached_parent = False
    state.wave0_loaded = False
    state.joined = False
    state.local_shards.clear()
    state.wave0_shards.clear()
    state.wave1_shards.clear()
