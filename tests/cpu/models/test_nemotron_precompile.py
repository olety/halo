"""CPU tests for opt-in Nemotron-H async parallel Triton precompilation (``HALO_NEMOTRON_ASYNC_PRECOMPILE``):
default-off invariance, dead-variant pruning, 67988838 signature alignment, multi-rank cache sharding,
MoE expert-warmup deduplication, offline SM89/SM90 compilation + warm disk-cache skip, and fork-safe join order."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import socket
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import triton
from transformers import NemotronHConfig
from triton.runtime.cache import get_cache_manager

import halo.entrypoints.nemotron_precompile as ep_precompile
import halo.models.families.nemotron_fast as nemotron_fast
from halo.entrypoints.nemotron_precompile import (
    build_adamw_bf16_compile_specs,
    build_liger_ce_compile_specs,
    reset_nemotron_async_precompile_state,
    start_nemotron_async_precompile_from_config,
    wait_nemotron_async_precompile,
)
from halo.env import NEMOTRON_ASYNC_PRECOMPILE_ENV, nemotron_async_precompile_enabled
from halo.kernels.nemotron_precompile import (
    NemotronTritonConfig,
    build_nemotron_triton_compile_specs,
    is_triton_spec_disk_cached,
    register_post_wait_hook,
    reset_nemotron_triton_precompile_state,
    run_post_wait_hooks,
    set_early_precompile_active,
    shard_triton_specs,
    start_nemotron_triton_precompile,
    submit_nemotron_triton_specs,
    wait_nemotron_triton_precompile,
    warm_nemotron_expert_kernels_once,
)


def _lightning_triton_cfg(
    *,
    sm: int = 89,
    has_seq_idx: bool | None = True,
    include_frozen_param_variants: bool = False,
    include_non_pipelined_fallback: bool = True,
    max_length: int | None = None,
    param_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
) -> NemotronTritonConfig:
    return NemotronTritonConfig(
        sm=sm,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        mamba_heads=64,
        mamba_head_dim=64,
        ssm_state_size=128,
        mamba_groups=8,
        chunk_size=128,
        has_mamba=True,
        conv_bias=True,
        num_experts=128,
        top_k=6,
        norm_topk_prob=True,
        has_router_bias=True,
        fast_path=True,
        compact_moe=True,
        mamba2_scan_pipelined=True,
        include_non_pipelined_fallback=include_non_pipelined_fallback,
        include_frozen_param_variants=include_frozen_param_variants,
        ep_size=8,
        gpu_key="default",
        param_dtypes=param_dtypes,
        max_length=max_length,
        has_seq_idx=has_seq_idx,
    )


@pytest.fixture(autouse=True)
def _clean_precompile_state():
    reset_nemotron_async_precompile_state()
    yield
    reset_nemotron_async_precompile_state()


def test_switch_defaults_off_and_entrypoint_is_noop(monkeypatch):
    monkeypatch.delenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, raising=False)
    assert not nemotron_async_precompile_enabled()

    cfg = NemotronHConfig(
        hidden_size=2688,
        vocab_size=131072,
        mamba_num_heads=64,
        mamba_head_dim=64,
        ssm_state_size=128,
        n_groups=8,
        chunk_size=128,
        n_routed_experts=128,
        num_experts_per_tok=6,
        hybrid_override_pattern="MEM*",
    )
    assert start_nemotron_async_precompile_from_config(cfg, sm=89) == 0
    stats = wait_nemotron_async_precompile()
    assert stats.triton_submitted == 0
    assert stats.triton_completed == 0
    assert stats.triton_failed == 0

    monkeypatch.setenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, "0")
    assert not nemotron_async_precompile_enabled()
    assert start_nemotron_async_precompile_from_config(cfg, sm=89) == 0


def test_spec_pruning_and_67988838_signature_alignment():
    full_ft_specs = build_nemotron_triton_compile_specs(
        _lightning_triton_cfg(sm=89, has_seq_idx=True, include_frozen_param_variants=False)
    )
    labels = {s.label for s in full_ft_specs}
    assert len({s.cache_key for s in full_ft_specs}) == len(full_ft_specs)

    # has_seq_idx=True must prune seq0 variants and select BC=8 on state_passing_bwd.
    assert not any(label.endswith("_seq0") for label in labels)
    assert "mamba_pipe_sp_bwd_bc8_seq1" in labels
    assert "mamba_pipe_sp_bwd_bc16_seq1" not in labels

    # Full FT prunes frozen-param variants (dd0, dw0); LoRA keeps them.
    assert not any("_dd0_" in label or "_dw0" in label for label in labels)
    lora_labels = {
        s.label
        for s in build_nemotron_triton_compile_specs(
            _lightning_triton_cfg(sm=89, has_seq_idx=True, include_frozen_param_variants=True)
        )
    }
    assert any("_dd0_" in label for label in lora_labels)
    assert any("_dw0" in label for label in lora_labels)

    def _cx(spec, name: str):
        idx = spec.jit_fn.arg_names.index(name)
        return spec.constexprs[(idx,)]

    by_label = {s.label: s for s in full_ft_specs}
    # 67988838 spill-free BK=32 on chunk_state_fwd and bwd_dstates.
    assert _cx(by_label["mamba_pipe_chunk_state_fwd_seq1"], "BLOCK_SIZE_K") == 32
    assert _cx(by_label["mamba_pipe_bwd_dstates_seq1"], "BLOCK_SIZE_K") == 32

    # 67988838 gated_rms_norm_bwd passes y_out_ptr=None when EMIT_Y=False.
    gated_bwd = by_label["gated_rmsnorm_bwd_bf16_dw1"]
    assert _cx(gated_bwd, "EMIT_Y") is False
    assert _cx(gated_bwd, "y_out_ptr") is None

    # 67988838 state_passing_fwd/bwd receive dA_cumsum[:, :, :, -1] with 4-byte alignment (not 16-byte).
    sp_fwd = by_label["mamba_pipe_sp_fwd_seq1"]
    assert (1,) not in sp_fwd.attrs or "tt.divisibility" not in str(sp_fwd.attrs.get((1,), ""))

    # AdamWBF16 uses TABLE_SIZE=1 on sm89 and TABLE_SIZE=256 on sm90, and drops dead bf16 grad_scale.
    adam_89 = build_adamw_bf16_compile_specs(89)
    adam_90 = build_adamw_bf16_compile_specs(90)
    assert all(_cx(s, "TABLE_SIZE") == 1 for s in adam_89)
    assert all(_cx(s, "TABLE_SIZE") == 256 for s in adam_90)
    assert not any("gsbf16" in s.label for s in adam_89)

    liger_specs = build_liger_ce_compile_specs(89, dtype=torch.bfloat16, hidden_size=2688, vocab_size=131072)
    assert len(liger_specs) > 0
    assert len({s.cache_key for s in liger_specs}) == len(liger_specs)


def test_shard_triton_specs_disjoint_partition():
    specs = build_nemotron_triton_compile_specs(_lightning_triton_cfg(sm=90))
    shards = [shard_triton_specs(specs, shard_rank=r, shard_world=8) for r in range(8)]
    flattened = [s for shard in shards for s in shard]
    assert len(flattened) == len(specs)
    assert {s.cache_key for s in flattened} == {s.cache_key for s in specs}
    sizes = [len(shard) for shard in shards]
    assert max(sizes) - min(sizes) <= 1


def test_warm_nemotron_expert_kernels_once_deduplicates_by_geometry():
    calls: list[tuple] = []

    def _make_mixer(*, ep_size: int, experts_per_rank: int, grouped: bool) -> SimpleNamespace:
        m = SimpleNamespace(
            _expert_kernels_warmed=False,
            _use_grouped_mm=grouped,
            ep_size=ep_size,
            experts_per_rank=experts_per_rank,
        )

        def _warm(device, dtype, hidden, top_k):
            calls.append((device, dtype, hidden, top_k, ep_size, experts_per_rank, grouped))
            m._expert_kernels_warmed = True

        m._warm_expert_kernels = _warm
        return m

    dev = torch.device("cpu")
    m0 = _make_mixer(ep_size=8, experts_per_rank=16, grouped=True)
    m1 = _make_mixer(ep_size=8, experts_per_rank=16, grouped=True)
    m2 = _make_mixer(ep_size=1, experts_per_rank=128, grouped=True)

    assert warm_nemotron_expert_kernels_once(m0, dev, torch.bfloat16, 2688, 6) is True
    assert warm_nemotron_expert_kernels_once(m1, dev, torch.bfloat16, 2688, 6) is False
    assert m1._expert_kernels_warmed is True
    assert warm_nemotron_expert_kernels_once(m2, dev, torch.bfloat16, 2688, 6) is True
    assert len(calls) == 2


@pytest.mark.parametrize("sm", [89, 90])
def test_offline_triton_precompile_succeeds_and_warm_cache_skips_all(tmp_path, monkeypatch, sm):
    cache_dir = tmp_path / f"triton_sm{sm}"
    cache_dir.mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))

    cfg = _lightning_triton_cfg(
        sm=sm,
        has_seq_idx=True,
        include_frozen_param_variants=False,
        include_non_pipelined_fallback=True,
        param_dtypes=(torch.bfloat16,),
    )
    model_specs = build_nemotron_triton_compile_specs(cfg)
    adam_specs = build_adamw_bf16_compile_specs(sm)

    queued = start_nemotron_triton_precompile(cfg, max_workers=4)
    queued += submit_nemotron_triton_specs(adam_specs, max_workers=4)
    stats = wait_nemotron_triton_precompile(run_hooks=False)

    assert queued == len(model_specs) + len(adam_specs)
    assert stats.failed == 0
    assert stats.completed == queued
    assert stats.skipped_cached == 0

    # Zero lingering daemon precompile threads after wait().
    lingering = [t.name for t in threading.enumerate() if t.name.startswith("halo-nemotron-triton-")]
    assert lingering == []

    # Every compiled spec must report disk-cached and a fresh process pool must skip 100% of them.
    assert all(is_triton_spec_disk_cached(s) for s in (*model_specs, *adam_specs))
    reset_nemotron_triton_precompile_state()
    queued_warm = start_nemotron_triton_precompile(cfg, max_workers=4)
    queued_warm += submit_nemotron_triton_specs(adam_specs, max_workers=4)
    warm_stats = wait_nemotron_triton_precompile(run_hooks=False)
    assert queued_warm == 0
    assert warm_stats.submitted == 0
    assert warm_stats.skipped_cached == len(model_specs) + len(adam_specs)


def test_entrypoints_join_precompile_threads_before_forking_dataset_map():
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    offline_src = (repo_root / "scripts/training/grpo/offline.py").read_text()
    assert offline_src.index("start_nemotron_async_precompile_from_config(") < offline_src.index(
        "load_model_and_tokenizer("
    )
    assert offline_src.index("wait_nemotron_async_precompile(") < offline_src.index("coordinated_map(")

    sft_src = (repo_root / "scripts/training/sft.py").read_text()
    assert sft_src.index("start_nemotron_async_precompile_from_config(") < sft_src.index("load_policy_model(")
    assert sft_src.index("wait_nemotron_async_precompile(") < sft_src.index("= _prepare_text_data(")


def test_triton_cache_requires_nonempty_cubin_and_deferred_hooks(monkeypatch, tmp_path):
    cache_dir = tmp_path / "triton_partial"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    reset_nemotron_triton_precompile_state()

    specs = build_adamw_bf16_compile_specs(89)
    spec = specs[0]
    key_hash = hashlib.sha256(spec.cache_key.encode("utf-8")).hexdigest()
    meta_name = f"{spec.kernel_name[:150]}.json"
    cubin_name = f"{spec.kernel_name[:150]}.cubin"
    cm = get_cache_manager(key_hash)
    meta_path = cm.put("{}", meta_name, binary=False)
    cm.put_group(meta_name, {meta_name: meta_path})
    # Metadata without a .cubin must not be treated as a warm disk cache hit.
    assert not is_triton_spec_disk_cached(spec)

    # A 0-byte truncated .cubin must not be treated as a warm disk cache hit either.
    empty_cubin = cm.put(b"", cubin_name, binary=True)
    cm.put_group(meta_name, {meta_name: meta_path, cubin_name: empty_cubin})
    assert not is_triton_spec_disk_cached(spec)

    # A non-empty .cubin alongside non-empty metadata counts as warm.
    valid_cubin = cm.put(b"\x7fELF", cubin_name, binary=True)
    cm.put_group(meta_name, {meta_name: meta_path, cubin_name: valid_cubin})
    assert is_triton_spec_disk_cached(spec)

    hook_calls: list[int] = []
    register_post_wait_hook(lambda: hook_calls.append(1))
    wait_nemotron_triton_precompile(run_hooks=False)
    assert hook_calls == []
    run_post_wait_hooks()
    assert hook_calls == [1]
    run_post_wait_hooks()
    assert hook_calls == [1]
    reset_nemotron_triton_precompile_state()


def test_async_precompile_finalize_discovers_ep_layers_attached_after_load(monkeypatch):
    reset_nemotron_triton_precompile_state()
    set_early_precompile_active(True)
    warmed: list[tuple[int, int]] = []

    class _FakeCudaTensor:
        dtype = torch.bfloat16
        device = SimpleNamespace(type="cuda", index=0)
        shape = (16, 2688, 1856)

    class _FakeEPMixer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 6
            self.up_proj = _FakeCudaTensor()
            self.down_proj = _FakeCudaTensor()
            self.ep_size = 1
            self.experts_per_rank = 16
            self._use_grouped_mm = True
            self._expert_kernels_warmed = False

        def _warm_expert_kernels(self, device, dtype, hidden: int, top_k: int) -> None:
            warmed.append((hidden, top_k))
            self._expert_kernels_warmed = True

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = nn.Identity()

    model = _FakeModel()
    tcfg = SimpleNamespace(hidden_size=2688, num_experts_per_tok=6)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    monkeypatch.setattr(nemotron_fast, "mark_nemotron_moe_warmed", lambda *_a, **_kw: None)

    # Simulate _load_undistributed_model calling finalize_loaded_model BEFORE apply_ep_layers attaches EPMixer.
    nemotron_fast._warm_nemotron_model_kernels_async(model, tcfg, _FakeCudaTensor())
    model.moe = _FakeEPMixer()

    assert warmed == []
    run_post_wait_hooks()
    assert warmed == [(2688, 6)]
    assert model.moe._expert_kernels_warmed is True
    reset_nemotron_triton_precompile_state()


def test_fsdp2_multirank_retains_adamw_non_div16_and_rotates_rank0_tail(monkeypatch):
    monkeypatch.setenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, "1")
    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    monkeypatch.setenv("HALO_NEMOTRON_COMPACT_MOE", "1")
    monkeypatch.setenv("HALO_MAMBA2_SCAN_PIPELINED", "1")
    lightning_cfg_path = pathlib.Path(__file__).resolve().parents[2] / "common/nemotron_h_lightning_config.json"
    cfg = NemotronHConfig(**json.loads(lightning_cfg_path.read_text(encoding="utf-8")))

    captured: list[tuple[list, int, int]] = []

    def _capture_submit(specs, *, shard_rank=0, shard_world=1, max_workers=None):
        captured.append((list(specs), shard_rank, shard_world))
        return len(shard_triton_specs(specs, shard_rank=shard_rank, shard_world=shard_world))

    monkeypatch.setattr(ep_precompile, "submit_nemotron_triton_specs", _capture_submit)

    # 1-rank: mamba_heads=64 % 16 == 0 -> NUMEL_DIVISIBLE=False is pruned.
    monkeypatch.setattr(ep_precompile, "_is_shared_dir_across_ranks", lambda *_a: False)
    monkeypatch.setattr(ep_precompile, "is_multi_rank_run", lambda: False)
    start_nemotron_async_precompile_from_config(
        cfg,
        dtype=torch.bfloat16,
        use_adamw_bf16=True,
        ep_size=1,
        local_rank=0,
        local_world_size=1,
        has_seq_idx=True,
        max_grad_norm=1.0,
        sm=90,
        gpu_key="default",
    )
    specs_1r, sr_1r, sw_1r = captured[-1]
    assert (sr_1r, sw_1r) == (0, 1)
    adam_labels_1r = {s.label for s in specs_1r if s.label.startswith("adamw_sr_")}
    assert any("_d1" in lbl for lbl in adam_labels_1r)
    assert not any("_d0" in lbl for lbl in adam_labels_1r)

    # 8-rank FSDP2: mamba_heads=64 sharded /8 -> 8 elements/rank (% 16 != 0) -> retains NUMEL_DIVISIBLE=False,
    # and rotates local_rank=0 to tail shard (7/8).
    monkeypatch.setattr(ep_precompile, "_is_shared_dir_across_ranks", lambda *_a: True)
    monkeypatch.setattr(ep_precompile, "is_multi_rank_run", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    start_nemotron_async_precompile_from_config(
        cfg,
        dtype=torch.bfloat16,
        use_adamw_bf16=True,
        ep_size=8,
        local_rank=0,
        local_world_size=8,
        has_seq_idx=True,
        max_grad_norm=1.0,
        sm=90,
        gpu_key="default",
    )
    specs_8r, sr_8r, sw_8r = captured[-1]
    assert (sr_8r, sw_8r) == (7, 8)
    adam_labels_8r = {s.label for s in specs_8r if s.label.startswith("adamw_sr_")}
    assert any("_d1" in lbl for lbl in adam_labels_8r)
    assert any("_d0" in lbl for lbl in adam_labels_8r)


def _eight_rank_worker(rank: int, world_size: int, port: int, cache_dir: str, out_dir: str) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["TRITON_CACHE_DIR"] = cache_dir
    os.environ[NEMOTRON_ASYNC_PRECOMPILE_ENV] = "1"
    os.environ["HALO_NEMOTRON_FAST_PATH"] = "1"
    os.environ["HALO_NEMOTRON_COMPACT_MOE"] = "1"
    os.environ["HALO_MAMBA2_SCAN_PIPELINED"] = "1"
    sentinel_arch = "8.0 8.9 9.0"
    os.environ["TORCH_CUDA_ARCH_LIST"] = sentinel_arch
    os.environ.pop("MAX_JOBS", None)

    compile_hashes: list[str] = []
    compile_lock = threading.Lock()
    orig_compile = triton.compile

    def _traced_compile(src, *args, **kwargs):
        res = orig_compile(src, *args, **kwargs)
        with compile_lock:
            compile_hashes.append(str(getattr(res, "hash", "")))
        return res

    triton.compile = _traced_compile

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        reset_nemotron_async_precompile_state()
        lightning_cfg_path = pathlib.Path(__file__).resolve().parents[2] / "common/nemotron_h_lightning_config.json"
        cfg = NemotronHConfig(**json.loads(lightning_cfg_path.read_text(encoding="utf-8")))
        queued = start_nemotron_async_precompile_from_config(
            cfg,
            dtype=torch.bfloat16,
            use_liger_kernel=False,
            use_adamw_bf16=True,
            use_chunked_grpo_logprobs=False,
            use_peft=False,
            fp32_non_ep_params=False,
            ep_size=8,
            local_rank=rank,
            local_world_size=world_size,
            has_seq_idx=True,
            include_non_pipelined_fallback=True,
            max_grad_norm=1.0,
            sm=90,
            gpu_key="default",
        )
        hook_ts_box: list[float] = []

        def _order_hook() -> None:
            ts = time.perf_counter()
            if rank == 0:
                time.sleep(0.03)
            hook_ts_box.append(ts)

        register_post_wait_hook(_order_hook)
        stats = wait_nemotron_async_precompile(local_rank=rank, local_world_size=world_size)
        cold_compile_hashes = list(compile_hashes)

        # Second pass on warm cache must skip 100% of specs across all 8 ranks.
        reset_nemotron_async_precompile_state()
        queued_warm = start_nemotron_async_precompile_from_config(
            cfg,
            dtype=torch.bfloat16,
            use_liger_kernel=False,
            use_adamw_bf16=True,
            use_chunked_grpo_logprobs=False,
            use_peft=False,
            fp32_non_ep_params=False,
            ep_size=8,
            local_rank=rank,
            local_world_size=world_size,
            has_seq_idx=True,
            include_non_pipelined_fallback=True,
            max_grad_norm=1.0,
            sm=90,
            gpu_key="default",
        )
        warm_stats = wait_nemotron_async_precompile(local_rank=rank, local_world_size=world_size)
        warm_compile_count = len(compile_hashes) - len(cold_compile_hashes)
        lingering = [t.name for t in threading.enumerate() if t.name.startswith("halo-nemotron-triton-")]
        payload = {
            "rank": rank,
            "queued": queued,
            "completed": stats.triton_completed,
            "failed": stats.triton_failed,
            "skipped": stats.triton_skipped_cached,
            "cold_compile_hashes": cold_compile_hashes,
            "warm_queued": queued_warm,
            "warm_skipped": warm_stats.triton_skipped_cached,
            "warm_compile_count": warm_compile_count,
            "hook_ts": hook_ts_box[0] if hook_ts_box else None,
            "env_preserved": os.environ.get("TORCH_CUDA_ARCH_LIST") == sentinel_arch and "MAX_JOBS" not in os.environ,
            "lingering": lingering,
        }
        (pathlib.Path(out_dir) / f"rank{rank}.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        triton.compile = orig_compile
        dist.destroy_process_group()


def test_eight_rank_shared_cache_sm90_sharding_and_warm_skip(tmp_path):
    cache_dir = tmp_path / "shared_triton_sm90"
    out_dir = tmp_path / "out"
    cache_dir.mkdir()
    out_dir.mkdir()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    world_size = 8
    mp.spawn(_eight_rank_worker, args=(world_size, port, str(cache_dir), str(out_dir)), nprocs=world_size, join=True)
    ranks = [json.loads((out_dir / f"rank{r}.json").read_text(encoding="utf-8")) for r in range(world_size)]

    expected_model = build_nemotron_triton_compile_specs(_lightning_triton_cfg(sm=90, param_dtypes=(torch.bfloat16,)))
    expected_adam = build_adamw_bf16_compile_specs(90, has_skip_modes=(True,), numel_divisible_modes=(True, False))
    expected_unique = len({s.cache_key for s in (*expected_model, *expected_adam)})

    all_cold_hashes = [h for r in ranks for h in r["cold_compile_hashes"]]
    assert all(r["failed"] == 0 for r in ranks)
    assert all(r["env_preserved"] for r in ranks)
    assert all(r["lingering"] == [] for r in ranks)
    assert sum(r["completed"] for r in ranks) == expected_unique
    assert sum(r["queued"] for r in ranks) == expected_unique
    assert len(all_cold_hashes) == expected_unique
    assert len(set(all_cold_hashes)) == expected_unique
    # Rank 0 takes the tail shard (floor(expected_unique / 8)), never heavier than peer shards.
    assert ranks[0]["queued"] == expected_unique // world_size
    # Local rank 0 executes its post-wait hook strictly before every peer rank.
    assert all(ranks[0]["hook_ts"] < ranks[r]["hook_ts"] for r in range(1, world_size))
    assert all(r["warm_queued"] == 0 for r in ranks)
    assert all(r["warm_compile_count"] == 0 for r in ranks)
    assert sum(r["warm_skipped"] for r in ranks) == expected_unique
