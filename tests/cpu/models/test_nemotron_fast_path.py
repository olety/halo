"""CPU tests for the opt-in Nemotron-H FSDP2-safe fast path (``HALO_NEMOTRON_FAST_PATH``):
switch-off identity, idempotent ``patch_layer_forward`` install, signature guard, block plans, CPU/reentrant-GC
fallback, dynamic FSDP2 subclass patching, and loud rejection of removed competition switches."""

from types import SimpleNamespace

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.env import (
    NEMOTRON_FAST_PATH_ENV,
    REMOVED_NEMOTRON_SWITCHES,
    nemotron_fast_path_enabled,
    validate_removed_nemotron_switches,
)
from halo.kernels.nemotron_mamba_scan import collapsed_shared_mlp_add, linear_add_residual
from halo.models.families import nemotron_fast
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.models import TINY_NEMOTRON_H_CONFIG

_STOCK_BLOCK_FORWARD = nemotron_modeling.NemotronHBlock.forward
_STOCK_MODEL_FORWARD = nemotron_modeling.NemotronHModel.forward
_SEED = 777


@pytest.fixture
def stock_fast_forwards(monkeypatch):
    monkeypatch.setattr(nemotron_modeling.NemotronHBlock, "forward", _STOCK_BLOCK_FORWARD)
    monkeypatch.setattr(nemotron_modeling.NemotronHModel, "forward", _STOCK_MODEL_FORWARD)
    nemotron_fast.reset_nemotron_fast_path_stats()


def _tiny_model() -> NemotronHForCausalLM:
    torch.manual_seed(_SEED)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG))
    model.config._attn_implementation = "sdpa"
    return model


def test_switch_defaults_off_and_leaves_forwards_untouched(stock_fast_forwards, monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_FAST_PATH", raising=False)
    assert not nemotron_fast.nemotron_fast_path_enabled()
    apply_nemotron_h_patches()
    assert not getattr(nemotron_modeling.NemotronHBlock.forward, nemotron_fast._PATCHED_ATTR, False)
    assert not getattr(nemotron_modeling.NemotronHModel.forward, nemotron_fast._PATCHED_ATTR, False)


def test_install_is_idempotent_and_reinstalls_after_restore(stock_fast_forwards, monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    apply_nemotron_h_patches()
    first = (nemotron_modeling.NemotronHBlock.forward, nemotron_modeling.NemotronHModel.forward)
    assert first[0] is not _STOCK_BLOCK_FORWARD and first[1] is not _STOCK_MODEL_FORWARD
    assert getattr(first[0], nemotron_fast._PATCHED_ATTR, False)
    assert getattr(first[1], nemotron_fast._PATCHED_ATTR, False)

    nemotron_fast.install_nemotron_fast_path()
    assert (nemotron_modeling.NemotronHBlock.forward, nemotron_modeling.NemotronHModel.forward) == first


def test_moved_upstream_signature_refuses_install(stock_fast_forwards, monkeypatch):
    def moved(moved_argument):
        return moved_argument

    monkeypatch.setattr(nemotron_modeling.NemotronHModel, "forward", moved)
    with pytest.raises(RuntimeError, match="re-derive"):
        nemotron_fast.install_nemotron_fast_path()
    assert nemotron_modeling.NemotronHBlock.forward is _STOCK_BLOCK_FORWARD


def test_cpu_fallback_and_reentrant_gc_match_stock(stock_fast_forwards, monkeypatch):
    ids = torch.randint(4, 128, (1, 24), generator=torch.Generator().manual_seed(_SEED))
    seq_idx = torch.cat([torch.zeros(1, 10, dtype=torch.int32), torch.ones(1, 14, dtype=torch.int32)], dim=1)
    pos_ids = torch.cat([torch.arange(10), torch.arange(14)]).unsqueeze(0)

    monkeypatch.delenv("HALO_NEMOTRON_FAST_PATH", raising=False)
    apply_nemotron_h_patches()
    stock_model = _tiny_model().train()
    stock_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    stock_out = stock_model(input_ids=ids, position_ids=pos_ids, seq_idx=seq_idx, labels=ids, use_cache=False)
    stock_out.loss.backward()
    stock_grads = {n: p.grad.clone() for n, p in stock_model.named_parameters() if p.grad is not None}

    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    apply_nemotron_h_patches()
    nemotron_fast.reset_nemotron_fast_path_stats()
    fast_model = _tiny_model().train()
    fast_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    fast_out = fast_model(input_ids=ids, position_ids=pos_ids, seq_idx=seq_idx, labels=ids, use_cache=False)
    fast_out.loss.backward()
    fast_grads = {n: p.grad.clone() for n, p in fast_model.named_parameters() if p.grad is not None}

    stats = nemotron_fast.get_nemotron_fast_path_stats()
    assert stats["backbone_fallback"] >= 1
    assert stats["block_fallback"] >= 1
    assert stats["fsdp_layers_acted"] == 0
    torch.testing.assert_close(fast_out.loss, stock_out.loss, rtol=1e-5, atol=1e-5)
    assert fast_grads.keys() == stock_grads.keys()
    for name, ref in stock_grads.items():
        torch.testing.assert_close(fast_grads[name], ref, rtol=1e-5, atol=1e-5)

    nemotron_fast.reset_nemotron_fast_path_stats()
    assert all(v == 0 for v in nemotron_fast.get_nemotron_fast_path_stats().values())


def test_block_plan_classifies_layers_and_invalidates_on_mixer_swap():
    model = _tiny_model()
    kinds = {layer.block_type: nemotron_fast._get_block_plan(layer).kind for layer in model.model.layers}
    assert kinds["linear_attention"] == nemotron_fast._KIND_MAMBA
    assert kinds["full_attention"] == nemotron_fast._KIND_ATTENTION

    first = model.model.layers[0]
    first.mixer = torch.nn.Identity()
    assert nemotron_fast._get_block_plan(first).kind == nemotron_fast._KIND_FALLBACK


def test_existing_dynamic_subclass_is_patched_on_late_install(stock_fast_forwards, monkeypatch):
    """Simulates FSDP2 creating ``FSDPNemotronHBlock`` before ``install_nemotron_fast_path`` runs."""

    class _DynamicBlock(nemotron_modeling.NemotronHBlock):
        pass

    assert not getattr(_DynamicBlock.forward, nemotron_fast._PATCHED_ATTR, False)
    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    nemotron_fast.install_nemotron_fast_path()
    assert getattr(_DynamicBlock.forward, nemotron_fast._PATCHED_ATTR, False)


def test_fsdp_reshard_guard_allows_shard_grad_op_and_blocks_full_shard():
    class _FakeFSDPBlock(torch.nn.Module):
        def __init__(self, reshard: bool, mesh_size: int):
            super().__init__()
            self._state = SimpleNamespace(
                _fsdp_param_group=SimpleNamespace(
                    _reshard_after_forward=reshard,
                    mesh_info=SimpleNamespace(shard_mesh_size=mesh_size),
                )
            )

        def _get_fsdp_state(self):
            return self._state

    assert not nemotron_fast._fsdp_reshards_after_forward(torch.nn.Identity())
    assert not nemotron_fast._fsdp_reshards_after_forward(_FakeFSDPBlock(False, 8))
    assert not nemotron_fast._fsdp_reshards_after_forward(_FakeFSDPBlock(True, 1))
    assert nemotron_fast._fsdp_reshards_after_forward(_FakeFSDPBlock(True, 8))


def test_shared_mlp_and_linear_add_residual_cpu():
    torch.manual_seed(_SEED + 1)
    x = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    up_w = (torch.randn(64, 32) * 0.2).to(torch.bfloat16)
    down_w = (torch.randn(32, 64) * 0.2).to(torch.bfloat16)
    res = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    routed = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    g_sh = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    sh_inps = [t.clone().requires_grad_(True) for t in (x, up_w, down_w, res, routed)]
    collapsed_shared_mlp_add(*sh_inps).backward(g_sh)
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in sh_inps)

    lr_inps = [t.clone().requires_grad_(True) for t in (x, up_w.t().contiguous()[:32, :32], res)]
    linear_add_residual(*lr_inps).backward(g_sh)
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in lr_inps)


def test_removed_switches_accept_off_and_fail_loud_when_enabled(monkeypatch):
    for name in REMOVED_NEMOTRON_SWITCHES:
        monkeypatch.delenv(name, raising=False)
    validate_removed_nemotron_switches()

    for off_val in ("", " ", "0", "false", "FALSE", "off", "no"):
        for name in REMOVED_NEMOTRON_SWITCHES:
            monkeypatch.setenv(name, off_val)
        validate_removed_nemotron_switches()

    for name in REMOVED_NEMOTRON_SWITCHES:
        monkeypatch.delenv(name, raising=False)
    for name in REMOVED_NEMOTRON_SWITCHES:
        monkeypatch.setenv(name, "1")
        with pytest.raises(ValueError, match=name):
            validate_removed_nemotron_switches()
        with pytest.raises(ValueError, match=name):
            apply_nemotron_h_patches()
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("HALO_SFT_MICRO_BATCH_TOKENS", "24576")
    with pytest.raises(ValueError, match="HALO_SFT_MICRO_BATCH_TOKENS"):
        validate_removed_nemotron_switches()
    monkeypatch.delenv("HALO_SFT_MICRO_BATCH_TOKENS", raising=False)


def test_empty_ep_rank_anchor_produces_zero_grads_for_all_active_inputs():
    recv_x = torch.zeros((0, 16), dtype=torch.bfloat16, requires_grad=True)
    recv_w = torch.zeros((0, 2), dtype=torch.float32, requires_grad=True)
    up_proj = torch.randn((4, 16, 32), dtype=torch.bfloat16, requires_grad=True)
    down_proj = torch.randn((4, 32, 16), dtype=torch.bfloat16, requires_grad=True)

    out = nemotron_fast._EmptyEPRankAnchor.apply(recv_x, recv_w, up_proj, down_proj, torch.bfloat16)
    assert out.shape == (0, 16)
    assert out.dtype == torch.bfloat16
    assert out.requires_grad
    out.backward(torch.zeros_like(out))

    assert recv_x.grad is not None and recv_x.grad.shape == (0, 16)
    assert recv_w.grad is not None and recv_w.grad.shape == (0, 2)
    assert up_proj.grad is not None and up_proj.grad.shape == up_proj.shape and torch.count_nonzero(up_proj.grad) == 0
    assert (
        down_proj.grad is not None
        and down_proj.grad.shape == down_proj.shape
        and torch.count_nonzero(down_proj.grad) == 0
    )

    frozen_up = up_proj.detach().clone().requires_grad_(False)
    recv_x2 = torch.zeros((0, 16), dtype=torch.bfloat16, requires_grad=True)
    recv_w2 = torch.zeros((0, 2), dtype=torch.float32, requires_grad=True)
    down_proj2 = down_proj.detach().clone().requires_grad_(True)
    out2 = nemotron_fast._EmptyEPRankAnchor.apply(recv_x2, recv_w2, frozen_up, down_proj2, torch.bfloat16)
    out2.backward(torch.zeros_like(out2))
    assert frozen_up.grad is None
    assert down_proj2.grad is not None


def test_single_doc_varlen_guard_rejects_multi_doc_truncated_and_alt_keys():
    cu_ok = torch.tensor([0, 32], dtype=torch.int32)
    cu_two = torch.tensor([0, 16, 32], dtype=torch.int32)
    assert nemotron_fast._is_single_doc_varlen_kwargs(
        1, 32, {"cu_seq_lens_q": cu_ok, "cu_seq_lens_k": cu_ok, "max_length_q": 32, "max_length_k": 32}
    )
    assert not nemotron_fast._is_single_doc_varlen_kwargs(2, 32, {"cu_seq_lens_q": cu_ok, "max_length_q": 32})
    assert not nemotron_fast._is_single_doc_varlen_kwargs(1, 32, {"cu_seq_lens_q": cu_two, "max_length_q": 32})
    assert not nemotron_fast._is_single_doc_varlen_kwargs(
        1, 32, {"cu_seq_lens_q": torch.tensor([0, 24], dtype=torch.int32), "max_length_q": 32}
    )
    assert not nemotron_fast._is_single_doc_varlen_kwargs(
        1, 32, {"cu_seq_lens_q": cu_ok, "cu_seq_lens_k": cu_two, "max_length_q": 32}
    )
    assert not nemotron_fast._is_single_doc_varlen_kwargs(
        1, 32, {"cu_seq_lens_q": cu_ok, "cu_seqlens_k": cu_ok, "max_length_q": 32}
    )
    assert not nemotron_fast._is_single_doc_varlen_kwargs(1, 32, {"cu_seq_lens_q": cu_ok, "max_length_q": 31})
    assert not nemotron_fast._is_single_doc_varlen_kwargs(
        1, 32, {"cu_seq_lens_q": cu_ok, "max_length_q": 32, "seq_idx": torch.zeros((1, 32), dtype=torch.int32)}
    )


def test_fast_path_and_single_pass_default_false(monkeypatch):
    monkeypatch.delenv(NEMOTRON_FAST_PATH_ENV, raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SINGLE_PASS", raising=False)
    assert nemotron_fast_path_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
