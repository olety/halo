"""CPU tests for the opt-in Nemotron-H FSDP2-safe fast path (``HALO_NEMOTRON_FAST_PATH``):
switch-off identity, idempotent ``patch_layer_forward`` install, signature guard, block plans, CPU/reentrant-GC
fallback, and dynamic FSDP2 subclass patching."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.nemotron_h_moe import (
    compact_adjoint_moe,
    compact_relu2_mlp,
    nemotron_fp8_gemm_mode,
    resolve_nemotron_fp8_mode,
    set_nemotron_fp8_gemm_mode,
)
from halo.kernels.nemotron_mamba_scan import collapsed_shared_mlp_add, linear_add_residual
from halo.kernels.nemotron_tunable_gemm import (
    NEMOTRON_TUNABLE_GEMM_ENV,
    build_host_offs_from_counts,
    nemotron_sort_routing_i32,
)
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


def test_nemotron_fp8_gemm_mode_parsing_and_override(monkeypatch):
    set_nemotron_fp8_gemm_mode(None)
    monkeypatch.delenv("HALO_NEMOTRON_FP8_GEMM", raising=False)
    assert nemotron_fp8_gemm_mode() == "off"
    assert resolve_nemotron_fp8_mode(torch.device("cpu")) == 0

    for raw, expected in (
        ("0", "off"),
        ("false", "off"),
        ("1", "native"),
        ("true", "native"),
        ("native", "native"),
        ("emulate", "emulate"),
    ):
        monkeypatch.setenv("HALO_NEMOTRON_FP8_GEMM", raw)
        assert nemotron_fp8_gemm_mode() == expected

    monkeypatch.setenv("HALO_NEMOTRON_FP8_GEMM", "1")
    assert resolve_nemotron_fp8_mode(torch.device("cpu")) == 0
    monkeypatch.setenv("HALO_NEMOTRON_FP8_GEMM", "emulate")
    assert resolve_nemotron_fp8_mode(torch.device("cpu")) == 2

    try:
        set_nemotron_fp8_gemm_mode("off")
        assert nemotron_fp8_gemm_mode() == "off"
        set_nemotron_fp8_gemm_mode("native")
        assert nemotron_fp8_gemm_mode() == "native"
        with pytest.raises(ValueError, match="Invalid Nemotron FP8 GEMM mode"):
            set_nemotron_fp8_gemm_mode("bogus")  # type: ignore[arg-type]
    finally:
        set_nemotron_fp8_gemm_mode(None)


def test_compact_adjoint_moe_fp8_emulate_and_fallback_cpu(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(_SEED)
    recv_x = torch.randn(8, 32, dtype=torch.bfloat16)
    weights = torch.rand(16, dtype=torch.float32)
    up_proj = (torch.randn(4, 32, 32) * 0.2).to(torch.bfloat16)
    down_proj = (torch.randn(4, 32, 32) * 0.2).to(torch.bfloat16)
    sorted_idx = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    inv_map = torch.tensor([[0, 8], [4, 9], [1, 10], [5, 11], [2, 12], [6, 13], [3, 14], [7, 15]], dtype=torch.long)
    offs = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
    grad_out = torch.randn(8, 32, dtype=torch.bfloat16)

    def _run(mode):
        inps = [t.clone().requires_grad_(True) for t in (recv_x, weights, up_proj, down_proj)]
        out = compact_adjoint_moe(*inps, sorted_idx, inv_map, offs, readonly_h=True, fp8_mode=mode, offs_cpu=offs)
        out.backward(grad_out)
        return out, [t.grad for t in inps]

    out_off, grads_off = _run("off")
    out_nat, grads_nat = _run("native")
    out_emu, grads_emu = _run("emulate")

    assert torch.equal(out_nat, out_off)
    for g_nat, g_off in zip(grads_nat, grads_off, strict=True):
        assert torch.equal(g_nat, g_off)

    assert F.cosine_similarity(out_emu.float().flatten(), out_off.float().flatten(), dim=0) > 0.995
    for g_emu, g_off in zip(grads_emu, grads_off, strict=True):
        assert F.cosine_similarity(g_emu.float().flatten(), g_off.float().flatten(), dim=0) > 0.99


def test_shared_mlp_and_linear_add_residual_fp8_emulate_and_fallback_cpu():
    torch.manual_seed(_SEED)
    x = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    up_w = (torch.randn(64, 32) * 0.2).to(torch.bfloat16)
    down_w = (torch.randn(32, 64) * 0.2).to(torch.bfloat16)
    res = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    routed = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    grad_out = torch.randn(2, 6, 32, dtype=torch.bfloat16)

    def _run_shared(mode):
        inps = [t.clone().requires_grad_(True) for t in (x, up_w, down_w, res, routed)]
        out = collapsed_shared_mlp_add(*inps, fp8_mode=mode)
        out.backward(grad_out)
        return out, [t.grad for t in inps]

    s_off, sg_off = _run_shared("off")
    s_nat, sg_nat = _run_shared("native")
    s_emu, sg_emu = _run_shared("emulate")
    assert torch.equal(s_nat, s_off)
    for a, b in zip(sg_nat, sg_off, strict=True):
        assert torch.equal(a, b)
    assert F.cosine_similarity(s_emu.float().flatten(), s_off.float().flatten(), dim=0) > 0.995
    for a, b in zip(sg_emu, sg_off, strict=True):
        assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0) > 0.99

    def _run_compact_mlp(mode):
        inps = [t.clone().requires_grad_(True) for t in (x, up_w, down_w)]
        out = compact_relu2_mlp(*inps, fp8_mode=mode)
        out.backward(grad_out)
        return out, [t.grad for t in inps]

    m_off, mg_off = _run_compact_mlp("off")
    m_nat, mg_nat = _run_compact_mlp("native")
    m_emu, mg_emu = _run_compact_mlp("emulate")
    assert torch.equal(m_nat, m_off)
    for a, b in zip(mg_nat, mg_off, strict=True):
        assert torch.equal(a, b)
    assert F.cosine_similarity(m_emu.float().flatten(), m_off.float().flatten(), dim=0) > 0.995
    for a, b in zip(mg_emu, mg_off, strict=True):
        assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0) > 0.99

    def _run_lin_res(mode):
        inps = [t.clone().requires_grad_(True) for t in (x, up_w.t().contiguous()[:32, :32], res)]
        out = linear_add_residual(*inps, fp8_mode=mode)
        out.backward(grad_out)
        return out, [t.grad for t in inps]

    l_off, lg_off = _run_lin_res("off")
    l_nat, lg_nat = _run_lin_res("native")
    l_emu, lg_emu = _run_lin_res("emulate")
    assert torch.equal(l_nat, l_off)
    for a, b in zip(lg_nat, lg_off, strict=True):
        assert torch.equal(a, b)
    assert F.cosine_similarity(l_emu.float().flatten(), l_off.float().flatten(), dim=0) > 0.995
    for a, b in zip(lg_emu, lg_off, strict=True):
        assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0) > 0.99


def test_combined_fp8_and_tunable_gemm_composition_cpu(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    monkeypatch.setenv(NEMOTRON_TUNABLE_GEMM_ENV, "1")
    torch.manual_seed(_SEED + 1)

    # 1. Routed MoE: int32 sort + host_offs composed with FP8 native fallback and emulate.
    recv_x = torch.randn(8, 32, dtype=torch.bfloat16)
    up_proj = (torch.randn(4, 32, 32) * 0.2).to(torch.bfloat16)
    down_proj = (torch.randn(4, 32, 32) * 0.2).to(torch.bfloat16)
    experts = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [0, 3], [1, 2], [0, 1], [2, 3]], dtype=torch.long)
    raw_weights = torch.rand(8, 2, dtype=torch.float32)
    counts = tuple(int((experts == e).sum().item()) for e in range(4))
    host_offs = build_host_offs_from_counts(counts)
    grad_out = torch.randn(8, 32, dtype=torch.bfloat16)

    def _run_moe(fp8_mode, use_tg):
        s_tok, s_w, offs, inv = nemotron_sort_routing_i32(experts, raw_weights.clone(), 4, counts)
        if not use_tg:
            s_tok = s_tok.long()
            inv = inv.long()
        inps = [
            recv_x.clone().requires_grad_(True),
            s_w.detach().clone().requires_grad_(True),
            up_proj.clone().requires_grad_(True),
            down_proj.clone().requires_grad_(True),
        ]
        out = compact_adjoint_moe(
            *inps,
            s_tok,
            inv,
            offs,
            readonly_h=True,
            fp8_mode=fp8_mode,
            offs_cpu=host_offs if fp8_mode != "off" else None,
            use_tunable_gemm=use_tg,
            host_offs=host_offs if use_tg else None,
        )
        out.backward(grad_out)
        return out, [t.grad for t in inps]

    out_tg_off, grads_tg_off = _run_moe("off", True)
    out_tg_nat, grads_tg_nat = _run_moe("native", True)
    out_fp8_emu, grads_fp8_emu = _run_moe("emulate", False)
    out_both_emu, grads_both_emu = _run_moe("emulate", True)

    assert torch.equal(out_tg_nat, out_tg_off)
    for a, b in zip(grads_tg_nat, grads_tg_off, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(out_both_emu, out_fp8_emu)
    for a, b in zip(grads_both_emu, grads_fp8_emu, strict=True):
        assert torch.equal(a, b)

    # 2. Empty dispatch (n_sorted == 0) backward tuple length matches 12 forward inputs.
    empty_inps = [
        recv_x.clone().requires_grad_(True),
        torch.empty(0, dtype=torch.float32, requires_grad=True),
        up_proj.clone().requires_grad_(True),
        down_proj.clone().requires_grad_(True),
    ]
    empty_out = compact_adjoint_moe(
        *empty_inps,
        torch.empty(0, dtype=torch.int32),
        torch.full((8, 2), -1, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
        readonly_h=True,
        fp8_mode="emulate",
        offs_cpu=torch.zeros(4, dtype=torch.int32),
        use_tunable_gemm=True,
        host_offs=torch.zeros(4, dtype=torch.int32),
    )
    empty_out.backward(grad_out)
    assert (empty_out == 0).all()
    for t in empty_inps:
        assert t.grad is not None and (t.grad == 0).all()

    # 3. Shared MLP and linear_add_residual with HALO_NEMOTRON_TUNABLE_GEMM=1 + FP8 emulate/native.
    x = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    up_w = (torch.randn(64, 32) * 0.2).to(torch.bfloat16)
    down_w = (torch.randn(32, 64) * 0.2).to(torch.bfloat16)
    res = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    routed = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    g_sh = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    sh_inps = [t.clone().requires_grad_(True) for t in (x, up_w, down_w, res, routed)]
    sh_emu = collapsed_shared_mlp_add(*sh_inps, fp8_mode="emulate")
    sh_emu.backward(g_sh)
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in sh_inps)

    lr_inps = [t.clone().requires_grad_(True) for t in (x, up_w.t().contiguous()[:32, :32], res)]
    lr_emu = linear_add_residual(*lr_inps, fp8_mode="emulate")
    lr_emu.backward(g_sh)
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in lr_inps)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
