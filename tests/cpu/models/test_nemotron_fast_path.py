"""CPU tests for the opt-in Nemotron-H FSDP2-safe fast path (``HALO_NEMOTRON_FAST_PATH``):
switch-off identity, idempotent ``patch_layer_forward`` install, signature guard, block plans, CPU/reentrant-GC
fallback, and dynamic FSDP2 subclass patching."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.nemotron_h_moe import compact_adjoint_moe
from halo.models.families import nemotron_fast
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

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
    monkeypatch.delenv("HALO_NEMOTRON_COMPACT_MOE", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FAST_ATTENTION", raising=False)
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


def test_compact_adjoint_moe_readonly_h_matches_inplace(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(_SEED)
    recv_x = torch.randn(6, 16)
    weights = torch.rand(12)
    up_proj = torch.randn(4, 16, 24) * 0.2
    down_proj = torch.randn(4, 24, 16) * 0.2
    sorted_idx = torch.tensor([0, 2, 4, 1, 3, 5, 0, 1, 2, 3, 4, 5], dtype=torch.long)
    inv_map = torch.tensor([[0, 6], [3, 7], [1, 8], [4, 9], [2, 10], [5, 11]], dtype=torch.long)
    offs = torch.tensor([3, 6, 9, 12], dtype=torch.int32)
    grad_out = torch.randn(6, 16)

    inp_a = [t.clone().requires_grad_(True) for t in (recv_x, weights, up_proj, down_proj)]
    out_a = compact_adjoint_moe(*inp_a, sorted_idx, inv_map, offs, readonly_h=False)
    out_a.backward(grad_out)

    inp_b = [t.clone().requires_grad_(True) for t in (recv_x, weights, up_proj, down_proj)]
    out_b = compact_adjoint_moe(*inp_b, sorted_idx, inv_map, offs, readonly_h=True)
    out_b.backward(grad_out)

    torch.testing.assert_close(out_b, out_a, rtol=1e-6, atol=1e-6)
    for a, b in zip(inp_a, inp_b, strict=True):
        torch.testing.assert_close(b.grad, a.grad, rtol=1e-6, atol=1e-6)


def test_build_unpad_plan_left_right_padded_rows():
    # Offline GRPO layout: left-padded prompts joined with right-padded completions.
    mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 0, 0, 0],  # span [2, 7), len 5
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],  # span [0, 9), len 9
            [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],  # span [1, 4), len 3
        ],
        dtype=torch.long,
    )
    ok, plan = nemotron_fast._build_unpad_plan(mask)
    assert ok and plan is not None
    assert (plan.batch_size, plan.padded_len, plan.n_real, plan.max_seqlen) == (3, 10, 17, 9)
    assert plan.cu_seqlens.tolist() == [0, 5, 14, 17]
    assert plan.cu_seqlens.dtype == torch.int32
    assert plan.seq_idx.shape == (1, 17)
    assert plan.seq_idx.dtype == torch.int32
    assert plan.seq_idx[0].tolist() == [0] * 5 + [1] * 9 + [2] * 3
    expected_flat = list(range(2, 7)) + list(range(10, 19)) + list(range(21, 24))
    assert plan.flat_indices.tolist() == expected_flat


def test_build_unpad_plan_all_attended_and_malformed_masks():
    all_ones = torch.ones((2, 6), dtype=torch.long)
    assert nemotron_fast._build_unpad_plan(all_ones) == (True, None)

    with_hole = torch.tensor([[1, 1, 0, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
    assert nemotron_fast._build_unpad_plan(with_hole) == (False, None)

    empty_row = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.long)
    assert nemotron_fast._build_unpad_plan(empty_row) == (False, None)


def test_unpad_and_repad_tokens_autograd_exact():
    torch.manual_seed(_SEED)
    mask = torch.tensor([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    ok, plan = nemotron_fast._build_unpad_plan(mask)
    assert ok and plan is not None

    x = torch.randn(2, 5, 8, requires_grad=True)
    grad_out = torch.randn(2, 5, 8)

    packed = nemotron_fast._UnpadTokens.apply(x, plan.flat_indices)
    assert packed.shape == (1, 8, 8)
    repadded = nemotron_fast._RepadTokens.apply(packed * 2.0, plan.flat_indices, 2, 5)
    assert repadded.shape == (2, 5, 8)
    # Padded positions must be strictly zero; attended positions exact.
    mask_3d = mask.bool().unsqueeze(-1)
    torch.testing.assert_close(repadded, torch.where(mask_3d, x * 2.0, torch.zeros_like(x)))

    repadded.backward(grad_out)
    expected_grad = torch.where(mask_3d, grad_out * 2.0, torch.zeros_like(grad_out))
    torch.testing.assert_close(x.grad, expected_grad)


def test_unpad_padded_switch_respects_env(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_UNPAD_PADDED", raising=False)
    assert nemotron_fast.nemotron_unpad_padded_enabled() is True
    monkeypatch.setenv("HALO_NEMOTRON_UNPAD_PADDED", "0")
    assert nemotron_fast.nemotron_unpad_padded_enabled() is False
    monkeypatch.setenv("HALO_NEMOTRON_UNPAD_PADDED", "1")
    assert nemotron_fast.nemotron_unpad_padded_enabled() is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
