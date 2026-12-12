"""CPU unit tests for GptOss fused multi-layer aux-loss switch, Liger/HF seam guards, and MoE metrics handoff."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from transformers import GptOssConfig, GptOssForCausalLM

from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.kernels.gpt_oss_aux_loss import GPTOSS_FUSED_AUX_LOSS_ENV, gptoss_fused_aux_loss_enabled
from halo.models.families import gpt_oss as gpt_oss_fast
from halo.models.moe.balancing import expert_load_token_weights

LIGER_GPT_OSS = "liger_kernel.transformers.model.gpt_oss"


def _fake_liger_module(monkeypatch, calls: list) -> ModuleType:
    module = ModuleType(LIGER_GPT_OSS)

    def stock(gate_logits, num_experts, top_k, attention_mask=None):
        calls.append((gate_logits, num_experts, top_k, attention_mask))
        return torch.tensor(0.5)

    module.load_balancing_loss_func = stock
    monkeypatch.setitem(sys.modules, LIGER_GPT_OSS, module)
    monkeypatch.setattr(gpt_oss_fast, "_stock_liger_aux_loss", None)
    monkeypatch.setattr(gpt_oss_fast, "_pending_liger_moe_counts", None)
    return module


def test_fused_aux_loss_switch_is_off_by_default_and_leaves_upstream_untouched(monkeypatch):
    calls: list = []
    module = _fake_liger_module(monkeypatch, calls)
    stock_liger = module.load_balancing_loss_func
    stock_hf = gpt_oss_modeling.load_balancing_loss_func

    monkeypatch.delenv(GPTOSS_FUSED_AUX_LOSS_ENV, raising=False)
    monkeypatch.delenv(gpt_oss_fast.GPTOSS_FAST_PATH_ENV, raising=False)

    assert gptoss_fused_aux_loss_enabled() is False
    assert gpt_oss_fast.install_gptoss_fused_aux_loss() is False
    assert gpt_oss_fast.apply_gptoss_patches() is False
    assert module.load_balancing_loss_func is stock_liger
    assert gpt_oss_modeling.load_balancing_loss_func is stock_hf


def test_install_replaces_liger_and_hf_aux_loss_once_idempotently(monkeypatch):
    calls: list = []
    module = _fake_liger_module(monkeypatch, calls)
    stock_liger = module.load_balancing_loss_func
    stock_hf = gpt_oss_modeling.load_balancing_loss_func
    monkeypatch.setattr(gpt_oss_modeling, "load_balancing_loss_func", stock_hf)
    monkeypatch.setattr(gpt_oss_fast, "_stock_hf_aux_loss", None)
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "1")

    assert gpt_oss_fast.install_gptoss_fused_aux_loss() is True
    assert module.load_balancing_loss_func is gpt_oss_fast._liger_load_balancing_loss_func
    assert gpt_oss_fast._stock_liger_aux_loss is stock_liger
    assert gpt_oss_modeling.load_balancing_loss_func is gpt_oss_fast._hf_load_balancing_loss_func
    assert gpt_oss_fast._stock_hf_aux_loss is stock_hf

    # Second install must stay idempotent and preserve the original stock callables.
    assert gpt_oss_fast.install_gptoss_fused_aux_loss() is True
    assert gpt_oss_fast._stock_liger_aux_loss is stock_liger
    assert gpt_oss_fast._stock_hf_aux_loss is stock_hf


def test_hook_falls_back_to_stock_when_switch_off_or_cpu_or_bad_mask(monkeypatch):
    calls: list = []
    _fake_liger_module(monkeypatch, calls)
    monkeypatch.setattr(gpt_oss_modeling, "load_balancing_loss_func", gpt_oss_modeling.load_balancing_loss_func)
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "1")
    gpt_oss_fast.install_gptoss_fused_aux_loss()

    logits = (torch.randn(6, 4), torch.randn(6, 4))
    # Switch turned off after install -> stock fallback
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "0")
    assert float(gpt_oss_fast._liger_load_balancing_loss_func(logits, 4, 2, None)) == 0.5
    assert gpt_oss_fast._pending_liger_moe_counts is None

    # Switch on, CPU tensors -> stock fallback (CUDA-only kernel)
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "1")
    assert float(gpt_oss_fast._liger_load_balancing_loss_func(logits, 4, 2, None)) == 0.5
    assert len(calls) == 2

    # Shape / mask guard rejections
    assert gpt_oss_fast._can_fuse_aux_loss((), 4, 2, None) is False
    assert gpt_oss_fast._can_fuse_aux_loss(logits, 4, 2, torch.ones(2, 5)) is False
    assert gpt_oss_fast._can_fuse_aux_loss(logits, 4, 5, None) is False
    assert gpt_oss_fast._can_fuse_aux_loss(logits, 513, 2, None) is False


def test_consume_fast_moe_counts_handoff_identity_and_tree_packing_guard(monkeypatch):
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "1")
    counts = torch.ones(2, 4)
    router_logits = (torch.randn(6, 4), torch.randn(6, 4))

    # Base attribute (from _fast_causal_lm_forward) takes precedence even when switch is off.
    base_with_attr = SimpleNamespace(**{gpt_oss_fast.FAST_MOE_COUNTS_ATTR: counts})
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "0")
    assert gpt_oss_fast.consume_fast_moe_counts(base_with_attr, SimpleNamespace(router_logits=None)) is counts

    # Pending Liger handoff is ignored when switch is off.
    base = SimpleNamespace(**{gpt_oss_fast.FAST_MOE_COUNTS_ATTR: None})
    monkeypatch.setattr(gpt_oss_fast, "_pending_liger_moe_counts", (id(router_logits), counts))
    assert gpt_oss_fast.consume_fast_moe_counts(base, SimpleNamespace(router_logits=router_logits)) is None

    # With switch on: wrong router_logits identity does not consume; matching identity consumes once.
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "1")
    other = (torch.randn(6, 4), torch.randn(6, 4))
    assert gpt_oss_fast.consume_fast_moe_counts(base, SimpleNamespace(router_logits=other)) is None
    assert gpt_oss_fast._pending_liger_moe_counts is not None
    assert gpt_oss_fast.consume_fast_moe_counts(base, {"router_logits": router_logits}) is counts
    assert gpt_oss_fast._pending_liger_moe_counts is None
    assert gpt_oss_fast.consume_fast_moe_counts(base, {"router_logits": router_logits}) is None

    # Under tree packing (non-unit expert load weights), handoff declines so callback uses weighted fallback.
    monkeypatch.setattr(gpt_oss_fast, "_pending_liger_moe_counts", (id(router_logits), counts))
    with expert_load_token_weights(torch.ones(6)):
        assert gpt_oss_fast.consume_fast_moe_counts(base, SimpleNamespace(router_logits=router_logits)) is None


def test_moe_metrics_callback_wires_fast_counts_hook_when_fused_aux_loss_enabled(monkeypatch):
    config = GptOssConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=4,
        output_router_logits=True,
        router_aux_loss_coef=0.01,
        use_cache=False,
    )
    model = GptOssForCausalLM(config)
    monkeypatch.delenv(gpt_oss_fast.GPTOSS_FAST_PATH_ENV, raising=False)

    # Off: per-router hooks (2 routers)
    monkeypatch.delenv(GPTOSS_FUSED_AUX_LOSS_ENV, raising=False)
    cb_off = MoEMetricsCallback(topk=2, enable_router_logits=True)
    cb_off.on_train_begin(SimpleNamespace(), SimpleNamespace(global_step=0), SimpleNamespace(), model=model)
    assert len(cb_off._hook_handles) == 2
    cb_off._remove_hooks()

    # On (even without HALO_GPTOSS_FAST_PATH): single root fast-counts hook
    monkeypatch.setenv(GPTOSS_FUSED_AUX_LOSS_ENV, "1")
    cb_on = MoEMetricsCallback(topk=2, enable_router_logits=True)
    cb_on.on_train_begin(SimpleNamespace(), SimpleNamespace(global_step=0), SimpleNamespace(), model=model)
    assert len(cb_on._hook_handles) == 1
    cb_on._remove_hooks()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
