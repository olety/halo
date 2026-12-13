"""CPU tests for the opt-in Qwen3 dense fast path (default-off invariance, guards, fallback, and zero-copy packing)."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import Mock, call

import pytest
import safetensors.torch
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import env_pinned
from halo.kernels.exact_chunked_ce import resolve_ce_launch_geometry_for_sm
from halo.kernels.qwen3_block import resolve_swiglu_launch_config_for_sm
from halo.models.attention.dense_causal import capture_dense_pair, dense_causal_forward
from halo.models.families import qwen3
from halo.models.families.qwen3 import (
    _FAST_STATE_ATTR,
    QWEN3_FAST_PATH_ENV,
    _is_plain_linear,
    _kwargs_allow_fast_path,
    _pack_contiguous_rows,
    apply_qwen3_fast_path,
    qwen3_fast_path_enabled,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(config)


def test_default_off_does_not_patch():
    model = _tiny_qwen3()
    orig_forward = model.model.forward
    with env_pinned(QWEN3_FAST_PATH_ENV, "0"):
        assert not qwen3_fast_path_enabled()
        assert not apply_qwen3_fast_path(model, model.config, "sdpa")
    assert model.model.forward == orig_forward
    assert not hasattr(model.model, _FAST_STATE_ATTR)


def test_opt_in_installs_and_is_idempotent():
    model = _tiny_qwen3()
    with env_pinned(QWEN3_FAST_PATH_ENV, "1"):
        assert qwen3_fast_path_enabled()
        assert apply_qwen3_fast_path(model, model.config, "sdpa")
        wrapped = model.model.forward
        assert apply_qwen3_fast_path(model, model.config, "sdpa")
        assert model.model.forward is wrapped
        assert hasattr(model.model, _FAST_STATE_ATTR)


def test_non_qwen3_model_type_is_ignored():
    model = _tiny_qwen3()
    fake_cfg = type("Cfg", (), {"model_type": "qwen3_moe"})()
    with env_pinned(QWEN3_FAST_PATH_ENV, "1"):
        assert not apply_qwen3_fast_path(model, fake_cfg, "sdpa")
    assert not hasattr(model.model, _FAST_STATE_ATTR)


def test_cpu_fallback_matches_stock_exactly():
    torch.manual_seed(0)
    base = _tiny_qwen3().train()
    fast = _tiny_qwen3().train()
    fast.load_state_dict(base.state_dict())

    input_ids = torch.randint(0, 64, (2, 12))
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids)

    with env_pinned(QWEN3_FAST_PATH_ENV, "1"):
        assert apply_qwen3_fast_path(fast, fast.config, "sdpa")
        loss_base = base(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        loss_fast = fast(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        assert torch.equal(loss_base, loss_fast)
        loss_base.backward()
        loss_fast.backward()
        for (n1, p1), (n2, p2) in zip(base.named_parameters(), fast.named_parameters(), strict=True):
            assert n1 == n2
            assert torch.equal(p1.grad, p2.grad)


def test_pack_contiguous_rows_shares_storage_and_safetensors_saves(tmp_path):
    torch.manual_seed(1)
    q = nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16))
    k = nn.Parameter(torch.randn(8, 32, dtype=torch.bfloat16))
    v = nn.Parameter(torch.randn(8, 32, dtype=torch.bfloat16))
    q_ref, k_ref, v_ref = q.detach().clone(), k.detach().clone(), v.detach().clone()

    packed = _pack_contiguous_rows((q, k, v))
    assert packed.shape == (32, 32)
    assert torch.equal(q, q_ref)
    assert torch.equal(k, k_ref)
    assert torch.equal(v, v_ref)
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert q.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
    assert k.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
    assert v.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()

    # In-place optimizer update on a slice propagates to packed storage.
    with torch.no_grad():
        k.add_(1.0)
    assert torch.equal(packed[16:24], k_ref + 1.0)

    out_file = tmp_path / "packed.safetensors"
    safetensors.torch.save_file({"q": q.data, "k": k.data, "v": v.data}, str(out_file))
    reloaded = safetensors.torch.load_file(str(out_file))
    assert torch.equal(reloaded["q"], q.data)
    assert torch.equal(reloaded["k"], k.data)
    assert torch.equal(reloaded["v"], v.data)


def test_kwargs_and_linear_guards():
    assert _kwargs_allow_fast_path({})
    assert _kwargs_allow_fast_path(
        {
            "output_attentions": False,
            "output_hidden_states": None,
            "return_dict": True,
            "num_items_in_batch": torch.tensor(128),
        }
    )
    assert not _kwargs_allow_fast_path({"output_attentions": True})
    assert not _kwargs_allow_fast_path({"output_hidden_states": True})
    assert not _kwargs_allow_fast_path({"return_dict": False})
    assert not _kwargs_allow_fast_path({"cu_seq_lens_q": torch.tensor([0, 4])})
    assert _kwargs_allow_fast_path(
        {
            "cu_seq_lens_q": torch.tensor([0, 4]),
            "cu_seq_lens_k": torch.tensor([0, 4]),
            "max_length_q": 4,
            "max_length_k": 4,
            "halo_all_attended": True,
        }
    )
    assert not _kwargs_allow_fast_path(
        {
            "cu_seq_lens_q": torch.tensor([0, 2, 4]),
            "cu_seq_lens_k": torch.tensor([0, 2, 4]),
            "max_length_q": 4,
            "max_length_k": 4,
        }
    )

    lin_bias = nn.Linear(8, 8, bias=True)
    assert not _is_plain_linear(lin_bias, torch.float32, torch.device("cpu"))


@pytest.mark.parametrize("enabled", [False, True])
def test_fa3_graph_outputs_and_compact_weight_gradients(monkeypatch, enabled):
    # Exercise both graph-body passes with a stand-in FA3 call: its return cannot alias an argument.
    monkeypatch.setattr(qwen3, "rmsnorm_bwd_num_programs", lambda *args: 1)
    monkeypatch.setattr(qwen3, "qk_rope_bwd_num_programs", lambda *args: 1)
    supplied = []

    def fa3(q, k, v, *args, **kwargs):
        supplied.append(args[3])
        return torch.empty_like(q), torch.empty(0)

    with env_pinned(qwen3.QWEN3_FA3_GRAPH_ENV, str(int(enabled))):
        state = qwen3._Qwen3FastState(None, None)
    plan = qwen3._StaticPlan(
        layers=(None, None),
        final_norm_w=torch.empty(8),
        final_norm_eps=1e-6,
        final_norm_param=nn.Parameter(torch.empty(8)),
        all_params=(),
        ptr_checks=(),
        hidden_size=8,
        intermediate_size=16,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=8,
        scale=8**-0.5,
        attn_backend="flash_attention_3",
        attn_handles=(fa3, None),
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        vocab_size=64,
        graph_run=state.graph_run,
    )
    buf = qwen3._allocate_graph_buffers(plan, 1, 32, save_intermediates=False)
    assert (buf.saved_attn_out[0] is None) == enabled
    for _ in range(2):
        out, ctx = dense_causal_forward(
            plan, buf.saved_q_rot[0], buf.saved_k_rot[0], buf.saved_k_rot[0], out_buf=buf.saved_attn_out[0]
        )
        assert out.data_ptr() == ctx[3].data_ptr()
        buf.saved_attn_out[0] = out
    assert all((arg is None) == enabled for arg in supplied)

    # Reverse traversal frees layer 1's gate/up before layer 0 dW. Never overlap live values or gradients.
    for tensor in buf.saved_gate_up:
        tensor.zero_()
    matrices = (buf.dw_qkv, buf.dw_o, buf.dw_gate_up, buf.dw_down)
    for i, pair in enumerate(matrices, 1):
        pair[0].fill_(i)
        pair[1].fill_(-i)
    for i, pair in enumerate(matrices, 1):
        assert pair[0].eq(i).all() and pair[1].eq(-i).all()
    assert not buf.saved_gate_up[0].count_nonzero()
    expected = sum(pair[0].numel() for pair in matrices) if enabled else 0
    assert buf.saved_gate_up[1].count_nonzero() == expected


@pytest.mark.parametrize("graph_owned", [False, True])
def test_dense_capture_output_lifetime(monkeypatch, graph_owned):
    # No device needed to check when the warm outputs die and which context survives.
    stream = Mock()
    pool = object()
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: pool)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda side: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    graph = Mock(side_effect=lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", graph)
    saved = [None]
    retain_flags = []

    def forward(ctx):
        assert (saved[0] is None) == (not retain_flags or graph_owned)
        saved[0] = ctx[0] = torch.tensor(len(retain_flags))

    def backward(ctx, retain):
        assert saved[0] is ctx[0]
        retain_flags.append(retain)

    fwd, bwd, ctx = capture_dense_pair(
        torch.device("cpu"), saved, graph_owned=graph_owned, forward=forward, backward=backward
    )
    assert retain_flags == [False, True]
    assert graph.call_args_list == [call(fwd, pool=pool), call(bwd, pool=pool)]
    assert ctx[0] is saved[0] and ctx[0].item() == 1


def test_frozen_embed_disables_trunk_graph_and_preserves_trunk_autograd(monkeypatch):
    model = _tiny_qwen3().train()
    param = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    state = qwen3._Qwen3FastState(None, "sdpa")
    plan = qwen3._StaticPlan(
        layers=(),
        final_norm_w=param.data,
        final_norm_eps=1e-6,
        final_norm_param=param,
        all_params=(param,),
        ptr_checks=((param, param.data_ptr()),),
        hidden_size=32,
        intermediate_size=64,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=8,
        scale=8**-0.5,
        attn_backend="sdpa",
        attn_handles=None,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        vocab_size=64,
    )
    monkeypatch.setattr(qwen3, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    input_ids = torch.randint(0, 64, (1, 16))
    model.model.embed_tokens.weight.requires_grad_(True)
    live_hidden = model.model.embed_tokens(input_ids)
    assert live_hidden.requires_grad
    assert qwen3._can_use_trunk_graph(state, plan, live_hidden, (1, 16))

    model.model.embed_tokens.weight.requires_grad_(False)
    frozen_hidden = model.model.embed_tokens(input_ids)
    assert not frozen_hidden.requires_grad
    assert not qwen3._can_use_trunk_graph(state, plan, frozen_hidden, (1, 16))

    # Detached inputs_embeds must likewise fall back to eager, where *plan.all_params keep autograd alive.
    detached_embeds = torch.randn(1, 16, 32, dtype=torch.bfloat16, requires_grad=False)
    assert not qwen3._can_use_trunk_graph(state, plan, detached_embeds, (1, 16))

    monkeypatch.setattr(
        qwen3,
        "_trunk_forward_eager",
        lambda _plan, hidden_in, _cos, _sin: (hidden_in.clone(), [], hidden_in, hidden_in),
    )
    out = qwen3._Qwen3TrunkEagerFunction.apply(detached_embeds, plan, None, None, *plan.all_params)
    assert out.requires_grad


@pytest.mark.parametrize("sm", [100, 103])
@pytest.mark.parametrize("seq_len", [17, 33])
def test_unaligned_t_len_sm100_103_geometry_and_graph_buffers(monkeypatch, sm, seq_len):
    monkeypatch.setattr(qwen3, "rmsnorm_bwd_num_programs", lambda *args: 1)
    monkeypatch.setattr(qwen3, "qk_rope_bwd_num_programs", lambda *args: 1)
    assert resolve_ce_launch_geometry_for_sm(sm, 2, 151936) == (16384, 16)
    assert resolve_swiglu_launch_config_for_sm(9728, sm) == (1024, 4)

    plan = qwen3._StaticPlan(
        layers=(None, None),
        final_norm_w=torch.empty(16),
        final_norm_eps=1e-6,
        final_norm_param=nn.Parameter(torch.empty(16)),
        all_params=(),
        ptr_checks=(),
        hidden_size=16,
        intermediate_size=32,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=8,
        scale=8**-0.5,
        attn_backend="sdpa",
        attn_handles=None,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        vocab_size=64,
    )
    buf = qwen3._allocate_graph_buffers(plan, 1, seq_len, save_intermediates=False)
    assert buf.hidden_in_2d.shape == (seq_len, 16)
    assert buf.saved_gate_up[0].shape == (seq_len, 64)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
