"""Tests for launch-scoped parallel bytecode precompilation (``HALO_PARALLEL_PYCACHE``)."""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from halo.entrypoints.bytecode_cache import (
    _CacheState,
    _detect_tf_model_dirs,
    _load_shard_file,
    _write_shard,
    get_parallel_pycache_stats,
    is_parallel_pycache_active,
    release_parallel_pycache,
)
from halo.env import PARALLEL_PYCACHE_ENV, parallel_pycache_enabled
from tests.common.repo import REPO_ROOT


def _run_python(code: str, env_updates: dict[str, str | None], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    for key, value in env_updates.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_env_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv(PARALLEL_PYCACHE_ENV, raising=False)
    assert parallel_pycache_enabled() is False
    monkeypatch.setenv(PARALLEL_PYCACHE_ENV, "0")
    assert parallel_pycache_enabled() is False
    monkeypatch.setenv(PARALLEL_PYCACHE_ENV, "1")
    assert parallel_pycache_enabled() is True


def test_sitecustomize_is_noop_when_switch_off():
    """With HALO_PARALLEL_PYCACHE unset or 0, sitecustomize leaves imports and SourceLoader untouched."""
    code = (
        "import importlib._bootstrap_external as be, json, sys; "
        "print(json.dumps({'has_state': '_halo_bytecode_cache_state' in sys.modules, "
        "'has_torch': 'torch' in sys.modules, 'loader': be.SourceLoader.get_code.__name__}))"
    )
    for val in (None, "0", "false"):
        res = _run_python(code, {PARALLEL_PYCACHE_ENV: val})
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        assert payload == {"has_state": False, "has_torch": False, "loader": "get_code"}


def test_sitecustomize_invocation_mode_classification():
    """Verify -m torch.distributed.run, torchrun, -m pytest/pip, compare.py, and workers classify cleanly."""
    spec = importlib.util.spec_from_file_location("_test_sitecustomize_cls", str(REPO_ROOT / "sitecustomize.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved = os.environ.pop(PARALLEL_PYCACHE_ENV, None)
    try:
        spec.loader.exec_module(mod)
    finally:
        if saved is not None:
            os.environ[PARALLEL_PYCACHE_ENV] = saved

    detect = mod._detect_invocation_mode
    # CPython strips the module name after -m before sitecustomize runs, so /proc/self/cmdline disambiguates.
    assert (
        detect(
            ["-m", "--nproc_per_node=8", "scripts/benchmarks/reference/recording.py", "scripts/training/sft.py"],
            [
                "python3",
                "-m",
                "torch.distributed.run",
                "--nproc_per_node=8",
                "scripts/benchmarks/reference/recording.py",
                "scripts/training/sft.py",
            ],
        )
        == "launcher_parent"
    )
    assert (
        detect(
            ["/usr/local/bin/torchrun", "--nproc_per_node=8", "scripts/training/sft.py", "cfg.yaml"],
            ["python3", "/usr/local/bin/torchrun", "--nproc_per_node=8", "scripts/training/sft.py", "cfg.yaml"],
        )
        == "launcher_parent"
    )
    assert (
        detect(
            ["-m", "--nproc_per_node=2", "-m", "pytest", "tests/cpu/test_bytecode_cache.py"],
            [
                "python3",
                "-m",
                "torch.distributed.run",
                "--nproc_per_node=2",
                "-m",
                "pytest",
                "tests/cpu/test_bytecode_cache.py",
            ],
        )
        == "skip"
    )
    assert detect(["-m", "tests/cpu"], ["python3", "-m", "pytest", "tests/cpu"]) == "skip"
    assert detect(["-m", "install", "foo"], ["python3", "-m", "pip", "install", "foo"]) == "skip"
    assert detect(["scripts/benchmarks/reference/compare.py", "run"], ["python3", "compare.py", "run"]) == "skip"
    assert (
        detect(["-c", "from multiprocessing.spawn import spawn_main; spawn_main()"], ["python3", "-c", "..."])
        == "skip"
    )
    assert (
        detect(
            ["scripts/benchmarks/reference/recording.py", "scripts/training/sft.py", "cfg.yaml"],
            ["python3", "-u", "scripts/benchmarks/reference/recording.py", "scripts/training/sft.py", "cfg.yaml"],
        )
        == "worker"
    )


def test_parallel_pycache_serves_verified_bytecode_and_respects_staleness_and_syntax_errors(tmp_path):
    """Compiled bytecode preserves inspect.getsource/co_filename, invalidates on edit, and keeps SyntaxError intact."""
    pkg = tmp_path / "sample_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_ok = pkg / "mod_ok.py"
    mod_ok.write_text("def compute(x):\n    return x * 3 + 1\n", encoding="utf-8")
    mod_stale = pkg / "mod_stale.py"
    mod_stale.write_text("VALUE = 10\n", encoding="utf-8")
    mod_bad = pkg / "mod_bad.py"
    mod_bad.write_text("def broken(:\n    pass\n", encoding="utf-8")

    # Run inside a clean single-threaded subprocess so os.fork() is guaranteed safe even under pytest plugins.
    code = f"""
import importlib.machinery, importlib.util, inspect, json, os, sys
from pathlib import Path
from halo.entrypoints.bytecode_cache import (
    activate_parallel_pycache,
    get_parallel_pycache_stats,
    is_parallel_pycache_active,
    release_parallel_pycache,
)

pkg_dir = Path({str(pkg)!r})
ok = activate_parallel_pycache(extra_roots=[str(pkg_dir)], max_workers=2, sync=True)
assert ok is True
assert is_parallel_pycache_active() is True
# Idempotent second call
assert activate_parallel_pycache(extra_roots=[str(pkg_dir)], max_workers=2, sync=True) is False

stats_before = get_parallel_pycache_stats()

# 1. Verified bytecode hit with exact metadata and inspect.getsource
spec = importlib.util.spec_from_file_location("sample_pkg.mod_ok", str(pkg_dir / "mod_ok.py"))
m_ok = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m_ok)
assert m_ok.compute(7) == 22
assert m_ok.compute.__code__.co_filename == str(pkg_dir / "mod_ok.py")
assert "return x * 3 + 1" in inspect.getsource(m_ok.compute)

# 2. Staleness invalidation: modify mod_stale after compilation -> must load updated value
stale_path = pkg_dir / "mod_stale.py"
stale_path.write_text("VALUE = 99999\\n", encoding="utf-8")
spec_s = importlib.util.spec_from_file_location("sample_pkg.mod_stale", str(stale_path))
m_stale = importlib.util.module_from_spec(spec_s)
spec_s.loader.exec_module(m_stale)
assert m_stale.VALUE == 99999

# 3. SyntaxError file skipped in workers must still raise SyntaxError on import
bad_raised = False
try:
    spec_b = importlib.util.spec_from_file_location("sample_pkg.mod_bad", str(pkg_dir / "mod_bad.py"))
    m_bad = importlib.util.module_from_spec(spec_b)
    spec_b.loader.exec_module(m_bad)
except SyntaxError:
    bad_raised = True
assert bad_raised is True

# 4. Custom SourceFileLoader subclass must never be intercepted
custom_called = [False]
class CustomLoader(importlib.machinery.SourceFileLoader):
    def source_to_code(self, data, path, *, _optimize=-1):
        custom_called[0] = True
        return super().source_to_code(data, path, _optimize=_optimize)

cl = CustomLoader("sample_pkg.mod_ok_custom", str(pkg_dir / "mod_ok.py"))
cl.get_code("sample_pkg.mod_ok_custom")
assert custom_called[0] is True

stats_after = get_parallel_pycache_stats()
release_parallel_pycache()
assert is_parallel_pycache_active() is False
assert not any(pkg_dir.rglob("*.pyc")), "must never write .pyc into source tree"
print(json.dumps({{"before": stats_before, "after": stats_after}}))
"""
    res = _run_python(code, {PARALLEL_PYCACHE_ENV: "0"})
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["before"]["compiled"] == 3  # __init__, mod_ok, mod_stale (mod_bad skipped)
    assert payload["after"]["hits"] == 1  # mod_ok hit; mod_stale fell back on mismatch


def test_atomic_shard_write_and_corrupt_shard_rejection(tmp_path):
    """Shards publish atomically without leaving .tmp files and malformed shards are ignored safely."""
    src = tmp_path / "good.py"
    src.write_text("X = 42\n", encoding="utf-8")
    shard = tmp_path / "out.bin"
    _write_shard([("good", str(src))], str(shard), optimize=0)
    assert shard.is_file()
    assert not list(tmp_path.glob("*.tmp.*"))

    st_ok = _CacheState()
    _load_shard_file(st_ok, str(shard))
    assert str(src) in st_ok.entries
    assert len(st_ok.mmaps) == 1
    for mv in st_ok.mvs:
        mv.release()
    for mm in st_ok.mmaps:
        mm.close()

    # Truncated, empty, and wrong-magic files must never raise or pollute entries.
    for name, content in (("empty.bin", b""), ("short.bin", b"HP"), ("bad_magic.bin", b"NOPE\x01\x00extra")):
        bad = tmp_path / name
        bad.write_bytes(content)
        st_bad = _CacheState()
        _load_shard_file(st_bad, str(bad))
        assert not st_bad.entries
        assert not st_bad.mmaps


def test_sitecustomize_activates_before_torch_and_cleans_up():
    """End-to-end subprocess check: HALO_PARALLEL_PYCACHE=1 hooks via sitecustomize, hits halo + transformers, cleans up."""
    code = (
        "import json, os, sys; "
        "from halo.entrypoints.bytecode_cache import get_parallel_pycache_stats, is_parallel_pycache_active; "
        "import transformers.models.gemma4.configuration_gemma4; "
        "stats = get_parallel_pycache_stats(); "
        "print(json.dumps({'active': is_parallel_pycache_active(), 'stats': stats}))"
    )
    res = _run_python(code, {PARALLEL_PYCACHE_ENV: "1"})
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["active"] is True
    assert payload["stats"]["joined"] is True
    assert payload["stats"]["compiled"] > 500
    assert payload["stats"]["hits"] > 200


def test_model_family_detection_narrows_transformers_models(tmp_path):
    cfg = tmp_path / "mini.yaml"
    cfg.write_text("model_name_or_path: thinkingmachines/Inkling-2-Mini\n", encoding="utf-8")
    detected = _detect_tf_model_dirs(["sft.py", str(cfg)])
    assert detected == frozenset({"auto", "inkling2", "inkling2_loop"})

    nem_cfg = tmp_path / "nemotron.yaml"
    nem_cfg.write_text("model_name_or_path: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16\n", encoding="utf-8")
    nem_detected = _detect_tf_model_dirs(["sft.py", str(nem_cfg)])
    assert {"auto", "nemotron_h", "nemotron_h_omni", "radio"} <= nem_detected

    gemma_cfg = tmp_path / "gemma4.yaml"
    gemma_cfg.write_text("model_name_or_path: google/gemma-4-26B-A4B-it\n", encoding="utf-8")
    gemma_detected = _detect_tf_model_dirs(["sft.py", str(gemma_cfg)])
    assert gemma_detected == frozenset({"auto", "gemma4", "gemma3", "gemma2", "gemma"})

    gpt_cfg = tmp_path / "gptoss.yaml"
    gpt_cfg.write_text("model_name_or_path: openai/gpt-oss-20b\n", encoding="utf-8")
    gpt_detected = _detect_tf_model_dirs(["sft.py", str(gpt_cfg)])
    assert gpt_detected == frozenset({"auto", "gpt_oss"})


def test_torchrun_parent_compiles_once_for_all_ranks_and_cleans_up(tmp_path):
    """Real multi-rank python -m torch.distributed.run: parent compiles once, ranks attach with 0 workers, cleans up."""
    out_dir = tmp_path / "rank_out"
    out_dir.mkdir()
    worker_script = tmp_path / "rank_worker.py"
    worker_script.write_text(
        """
import json, os, sys
from pathlib import Path
import torch
import transformers
import transformers.models.gemma4.configuration_gemma4
from halo.entrypoints.bytecode_cache import get_parallel_pycache_stats, is_parallel_pycache_active

stats = get_parallel_pycache_stats()
rec = {
    "rank": int(os.environ["LOCAL_RANK"]),
    "ppid": os.getppid(),
    "active": is_parallel_pycache_active(),
    "stats": stats,
}
Path(os.environ["TEST_RANK_OUT"], f"r{rec['rank']}.json").write_text(json.dumps(rec), encoding="utf-8")
""",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        PARALLEL_PYCACHE_ENV: "1",
        "TEST_RANK_OUT": str(out_dir),
    }
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--master_addr=127.0.0.1",
        f"--master_port={_free_port()}",
        str(worker_script),
        "scripts/training/sft.py",
        "scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep8.yaml",
    ]
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, text=True, capture_output=True, timeout=120, check=False)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"

    recs = [json.loads((out_dir / f"r{r}.json").read_text(encoding="utf-8")) for r in (0, 1)]
    assert recs[0]["ppid"] == recs[1]["ppid"]
    parent_pid = recs[0]["ppid"]
    for rec in recs:
        assert rec["active"] is True
        assert rec["stats"]["attached_parent"] is True
        assert rec["stats"]["workers"] == 0
        assert rec["stats"]["joined"] is True
        assert rec["stats"]["compiled"] > 500
        assert rec["stats"]["hits"] > 200

    # Parent's atexit must remove the shared pycache folder completely after all ranks exit.
    parent_dir = Path(tempfile.gettempdir()) / f"halo-pycache-p{parent_pid}-u{os.geteuid()}"
    assert not parent_dir.exists(), f"stale parent pycache dir remained: {parent_dir}"


def test_multi_rank_sharding_shares_compiled_shards(tmp_path):
    """Fallback when launched without a torchrun parent plan: peer ranks compile disjoint shards and read all."""
    pkg = tmp_path / "peer_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for idx in range(6):
        (pkg / f"m{idx}.py").write_text(f"VAL = {idx * 10}\n", encoding="utf-8")

    # Spawn two sibling children from the same parent process so os.getppid() matches across ranks.
    driver = f"""
import json, os, subprocess, sys
from pathlib import Path

pkg = Path({str(pkg)!r})
bc_path = Path({str(REPO_ROOT / "halo/entrypoints/bytecode_cache.py")!r})
worker_code = '''
import importlib.util, json, os
from pathlib import Path

spec_bc = importlib.util.spec_from_file_location("_test_early_bc", os.environ["TEST_BC_PATH"])
bc = importlib.util.module_from_spec(spec_bc)
spec_bc.loader.exec_module(bc)

pkg = Path(os.environ["TEST_PKG_DIR"])
def fake_discover(_repo, _extra):
    return [(f"m{{i}}", str(pkg / f"m{{i}}.py")) for i in range(6)]
bc._discover_roots = fake_discover
ok = bc.activate_parallel_pycache(max_workers=1, sync=True)
assert ok is True
vals = []
for i in range(6):
    p = pkg / f"m{{i}}.py"
    spec = importlib.util.spec_from_file_location(f"peer_pkg.m{{i}}", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    vals.append(m.VAL)
stats = bc.get_parallel_pycache_stats()
# Wait for peer rank to finish reading shared shards before unlinking own shard on exit.
done_dir = pkg / "done"
done_dir.mkdir(exist_ok=True)
(done_dir / f"r{{os.environ['LOCAL_RANK']}}").write_text("1", encoding="utf-8")
import time
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline and not ((done_dir / "r0").exists() and (done_dir / "r1").exists()):
    time.sleep(0.01)
bc.release_parallel_pycache()
print(json.dumps({{"vals": vals, "stats": stats}}))
'''
procs = []
for rank in (0, 1):
    env = {{
        **os.environ,
        "LOCAL_WORLD_SIZE": "2",
        "LOCAL_RANK": str(rank),
        "MASTER_PORT": "29547",
        "TEST_PKG_DIR": str(pkg),
        "TEST_BC_PATH": str(bc_path),
        "HALO_PARALLEL_PYCACHE": "0",
    }}
    procs.append(subprocess.Popen([sys.executable, "-c", worker_code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
outs = []
for p in procs:
    out, err = p.communicate(timeout=30)
    assert p.returncode == 0, err
    outs.append(json.loads(out.strip().splitlines()[-1]))
print(json.dumps(outs))
"""
    res = _run_python(driver, {PARALLEL_PYCACHE_ENV: "0"})
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    outs = json.loads(res.stdout.strip().splitlines()[-1])
    for item in outs:
        assert item["vals"] == [0, 10, 20, 30, 40, 50]
        assert item["stats"]["attached_parent"] is False
        assert item["stats"]["compiled"] == 6
        assert item["stats"]["hits"] == 6


def test_release_is_safe_when_inactive():
    release_parallel_pycache()
    assert is_parallel_pycache_active() is False
    stats = get_parallel_pycache_stats()
    assert stats["active"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
