"""CPU unit tests for GptOss host-dispatch collapse switch, guards, fallback, and batched MoE metrics."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from transformers import GptOssConfig, GptOssForCausalLM

from halo.callbacks.moe_metrics import MoEMetricsCallback, compute_moe_load_metrics
from halo.kernels import gpt_oss_block, gpt_oss_tunable_gemm
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from halo.models.families import gpt_oss as gpt_oss_fast
from halo.models.kernel_warmups import _warmups


def _tiny_gptoss_model(*, output_router_logits: bool = True) -> GptOssForCausalLM:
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
        output_router_logits=output_router_logits,
        router_aux_loss_coef=0.01,
        use_cache=False,
    )
    return GptOssForCausalLM(config)


def test_switch_is_off_by_default_and_leaves_upstream_untouched(monkeypatch):
    monkeypatch.delenv(gpt_oss_fast.GPTOSS_FAST_PATH_ENV, raising=False)
    assert gpt_oss_fast.gptoss_fast_path_enabled() is False
    before = (
        gpt_oss_modeling.GptOssDecoderLayer.forward,
        gpt_oss_modeling.GptOssModel.forward,
        gpt_oss_modeling.GptOssForCausalLM.forward,
    )
    assert gpt_oss_fast.apply_gptoss_patches() is False
    after = (
        gpt_oss_modeling.GptOssDecoderLayer.forward,
        gpt_oss_modeling.GptOssModel.forward,
        gpt_oss_modeling.GptOssForCausalLM.forward,
    )
    assert after == before


def test_window_bounds_match_transformers_convention():
    assert gpt_oss_fast._window_bounds(None, 1024) == (-1, -1)
    assert gpt_oss_fast._window_bounds(128, 128) == (-1, -1)
    assert gpt_oss_fast._window_bounds(128, 129) == (127, 127)
    assert gpt_oss_fast._window_bounds(128, 4096) == (127, 127)


def test_prepare_attention_geometry_guards():
    # Unmasked sequential: eligible dense
    ok, cu_q, cu_k, mq, mk, klen = gpt_oss_fast._prepare_attention_geometry(None, None, 2, 16, {})
    assert (ok, cu_q, cu_k, mq, mk, klen) == (True, None, None, None, None, 16)

    # All-ones 2D mask: eligible dense
    ones = torch.ones((2, 16), dtype=torch.long)
    ok, cu_q, cu_k, mq, mk, klen = gpt_oss_fast._prepare_attention_geometry(ones, None, 2, 16, {})
    assert (ok, cu_q, cu_k, mq, mk, klen) == (True, None, None, None, None, 16)

    # Padded 2D mask (contains zero): falls back to stock
    padded = torch.ones((2, 16), dtype=torch.long)
    padded[1, -3:] = 0
    ok, *_ = gpt_oss_fast._prepare_attention_geometry(padded, None, 2, 16, {})
    assert ok is False

    # Custom position_ids without varlen kwargs: falls back to stock (could be packed documents)
    pos = torch.arange(16).unsqueeze(0)
    ok, *_ = gpt_oss_fast._prepare_attention_geometry(None, pos, 1, 16, {})
    assert ok is False

    # Explicit varlen kwargs: eligible varlen
    cu = torch.tensor([0, 10, 16], dtype=torch.int32)
    ok, cu_q, cu_k, mq, mk, klen = gpt_oss_fast._prepare_attention_geometry(
        None, pos, 1, 16, {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": 10, "max_length_k": 10}
    )
    assert ok is True and mq == 10 and mk == 10 and klen == 10 and torch.equal(cu_q, cu)


def test_sinks_neutralization_gate():
    model = _tiny_gptoss_model()
    attn = model.model.layers[0].self_attn
    attn.sinks.data.fill_(0.5)
    assert gpt_oss_fast._sinks_are_neutralized(attn) is False

    apply_sinks_policy(model, model.config, policy=SinksPolicy.NEUTRALIZED, attn_implementation="flash_attention_2")
    assert gpt_oss_fast._sinks_are_neutralized(attn) is True

    model2 = _tiny_gptoss_model()
    apply_sinks_policy(model2, model2.config, policy=SinksPolicy.NEUTRALIZED, attn_implementation="flash_attention_3")
    assert gpt_oss_fast._sinks_are_neutralized(model2.model.layers[0].self_attn) is True


def test_cpu_fallback_matches_stock_bitwise_when_patched(monkeypatch):
    torch.manual_seed(0)
    model_ref = _tiny_gptoss_model()
    model_test = _tiny_gptoss_model()
    model_test.load_state_dict(model_ref.state_dict())

    input_ids = torch.randint(0, 64, (2, 8))
    labels = input_ids.clone()

    ref_out = model_ref(input_ids=input_ids, labels=labels, output_router_logits=True)
    ref_out.loss.backward()

    # Patch temporarily and restore after test so module globals stay clean for other tests.
    orig_layer_fwd = gpt_oss_modeling.GptOssDecoderLayer.forward
    orig_model_fwd = gpt_oss_modeling.GptOssModel.forward
    orig_causal_fwd = gpt_oss_modeling.GptOssForCausalLM.forward
    orig_stock = dict(gpt_oss_fast._stock_forwards)
    orig_warmups = list(_warmups)
    try:
        monkeypatch.setenv(gpt_oss_fast.GPTOSS_FAST_PATH_ENV, "1")
        assert gpt_oss_fast.apply_gptoss_patches() is True
        assert gpt_oss_fast.apply_gptoss_patches() is False  # idempotent
        assert gpt_oss_fast.warm_gptoss_fast_path in _warmups

        test_out = model_test(input_ids=input_ids, labels=labels, output_router_logits=True)
        test_out.loss.backward()

        assert torch.equal(test_out.loss, ref_out.loss)
        assert torch.equal(test_out.aux_loss, ref_out.aux_loss)
        assert torch.equal(test_out.logits, ref_out.logits)
        for (name, p_ref), (_, p_test) in zip(
            model_ref.named_parameters(), model_test.named_parameters(), strict=True
        ):
            if p_ref.grad is None:
                assert p_test.grad is None, name
            else:
                assert torch.equal(p_test.grad, p_ref.grad), name
    finally:
        gpt_oss_modeling.GptOssDecoderLayer.forward = orig_layer_fwd
        gpt_oss_modeling.GptOssModel.forward = orig_model_fwd
        gpt_oss_modeling.GptOssForCausalLM.forward = orig_causal_fwd
        gpt_oss_fast._stock_forwards.clear()
        gpt_oss_fast._stock_forwards.update(orig_stock)
        _warmups[:] = orig_warmups


def test_moe_metrics_callback_fast_batched_counts_match_stock(monkeypatch):
    monkeypatch.setenv(gpt_oss_fast.GPTOSS_FAST_PATH_ENV, "1")
    model = _tiny_gptoss_model()
    cb = MoEMetricsCallback(topk=2, log_every_n_steps=1)
    cb.on_train_begin(None, None, None, model=model)
    # Wired via single model hook, leaving every router hook-free for fast-path dispatch.
    assert len(cb._hook_handles) == 1
    assert all(not layer.mlp.router._forward_hooks for layer in model.model.layers)

    counts = torch.tensor([[6.0, 2.0, 4.0, 4.0], [3.0, 5.0, 4.0, 4.0]], dtype=torch.float32)
    setattr(model, gpt_oss_fast.FAST_MOE_COUNTS_ATTR, counts)
    cb._fast_counts_hook(model, (), SimpleNamespace())

    state = SimpleNamespace(global_step=1)
    cb.on_step_end(None, state, None)
    logs: dict[str, float] = {}
    cb.on_log(None, state, None, logs=logs)

    expected = compute_moe_load_metrics(counts)
    for k, v in expected.items():
        assert logs[k] == pytest.approx(v)
    record = cb.run_counts_record(global_step=1, token_replicas=1)
    assert record is not None
    assert record["counts"] == [[6, 2, 4, 4], [3, 5, 4, 4]]
    cb.on_train_end(None, state, None)


def test_moe_bw_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv(gpt_oss_block.GPTOSS_MOE_BW_ENV, raising=False)
    assert gpt_oss_block.gptoss_moe_bw_enabled() is False
    monkeypatch.setenv(gpt_oss_block.GPTOSS_MOE_BW_ENV, "1")
    assert gpt_oss_block.gptoss_moe_bw_enabled() is True
    monkeypatch.setenv(gpt_oss_block.GPTOSS_MOE_BW_ENV, "0")
    assert gpt_oss_block.gptoss_moe_bw_enabled() is False


def test_tunable_gemm_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv(gpt_oss_tunable_gemm.GPTOSS_TUNABLE_GEMM_ENV, raising=False)
    assert gpt_oss_tunable_gemm.gptoss_tunable_gemm_enabled() is False
    monkeypatch.setenv(gpt_oss_tunable_gemm.GPTOSS_TUNABLE_GEMM_ENV, "1")
    assert gpt_oss_tunable_gemm.gptoss_tunable_gemm_enabled() is True
    monkeypatch.setenv(gpt_oss_tunable_gemm.GPTOSS_TUNABLE_GEMM_ENV, "0")
    assert gpt_oss_tunable_gemm.gptoss_tunable_gemm_enabled() is False


def test_tunable_gemm_dynamic_buckets_center_powers_of_two():
    # Every power-of-2 sequence length sits away from bucket boundaries so +/-35% routing variance stays in one bucket.
    for power in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        center = gpt_oss_tunable_gemm.bucket_dynamic_dim(power)
        low = gpt_oss_tunable_gemm.bucket_dynamic_dim(int(power * 0.72))
        high = gpt_oss_tunable_gemm.bucket_dynamic_dim(int(power * 1.38))
        assert low == center == high, (power, low, center, high)
    assert gpt_oss_tunable_gemm.bucket_dynamic_dim(1) == gpt_oss_tunable_gemm.DYNAMIC_DIM_BUCKETS[0]
    assert gpt_oss_tunable_gemm.bucket_dynamic_dim(100000) == 65536


def test_tunable_gemm_cuda_source_embedded_and_default_stats_zero():
    assert "tg_run_gemm_2d_into" in gpt_oss_block._CUDA_SRC
    assert "tg_grouped_mm" in gpt_oss_block._CUDA_SRC
    assert "cublasLtMatmul" in gpt_oss_block._CUDA_SRC
    # Zero-alloc stats (no full-tensor fp32 copy during xmax tuning) and RAII event/OOM guards.
    assert "at::linalg_vector_norm" in gpt_oss_tunable_gemm.TUNABLE_GEMM_CUDA_SRC
    assert "t.to(at::kFloat)" not in gpt_oss_tunable_gemm.TUNABLE_GEMM_CUDA_SRC
    assert "TgEventPair" in gpt_oss_tunable_gemm.TUNABLE_GEMM_CUDA_SRC
    stats = gpt_oss_block.gptoss_tunable_gemm_stats()
    assert stats["total_2d"] == 0
    assert stats["total_grouped"] == 0
    assert gpt_oss_block.gptoss_tunable_gemm_report() == []


def test_fast_path_mem_and_fp8_switches_default_off(monkeypatch):
    monkeypatch.delenv(gpt_oss_block.GPTOSS_FAST_PATH_MEM_ENV, raising=False)
    monkeypatch.delenv(gpt_oss_block.GPTOSS_FP8_SAVED_ACTS_ENV, raising=False)
    assert gpt_oss_block.gptoss_fast_path_mem_enabled() is False
    assert gpt_oss_block.gptoss_fp8_saved_acts_enabled() is False

    monkeypatch.setenv(gpt_oss_block.GPTOSS_FAST_PATH_MEM_ENV, "1")
    monkeypatch.setenv(gpt_oss_block.GPTOSS_FP8_SAVED_ACTS_ENV, "1")
    assert gpt_oss_block.gptoss_fast_path_mem_enabled() is True
    assert gpt_oss_block.gptoss_fp8_saved_acts_enabled() is True

    monkeypatch.setenv(gpt_oss_block.GPTOSS_FAST_PATH_MEM_ENV, "0")
    monkeypatch.setenv(gpt_oss_block.GPTOSS_FP8_SAVED_ACTS_ENV, "0")
    assert gpt_oss_block.gptoss_fast_path_mem_enabled() is False
    assert gpt_oss_block.gptoss_fp8_saved_acts_enabled() is False


def test_fast_path_mem_cuda_kernels_embedded():
    for symbol in (
        "rmsnorm_recomp_vec_kernel",
        "moe_gather_permute_fp8_kernel",
        "moe_scatter_permute_fp8_kernel",
        "dequant_1x128_fp8_to_bf16_kernel",
        "bias_gptoss_glu_fwd_fp8_kernel",
        "unpermute_bwd_adjoint_tok_kernel",
        "gptoss_glu_bwd_striped_kernel",
        "moe_grouped_fwd_mem",
        "moe_grouped_bwd_mem",
        "moe_interleaved_fwd_mem",
        "moe_interleaved_bwd_mem",
    ):
        assert symbol in gpt_oss_block._CUDA_SRC, symbol


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("trim,fp8", [(False, False), (True, False), (False, True), (True, True)])
def test_moe_autograd_layout_pairs_the_right_offsets_and_parameter_grads(monkeypatch, grouped, trim, fp8):
    """The grouped ABI takes host offsets last; interleaved returns its own offsets next to the device ones."""
    op = gpt_oss_block.GptOssMoEGroupedFunction if grouped else gpt_oss_block.GptOssMoEInterleavedFunction
    layout = "grouped" if grouped else "interleaved"
    suffix = "_mem" if trim or fp8 else ""
    values = [torch.full((2, 2), float(i), requires_grad=True) for i in range(8 if grouped else 6)]
    tokens, weights, *params = values
    residual = torch.zeros_like(tokens, requires_grad=True)
    experts = torch.tensor([[0, 1], [1, 0]])
    offsets = torch.tensor([2, 4], dtype=torch.int32)
    computed_offsets = offsets.clone()

    def forward(*args):
        assert args[:3] == (tokens, experts, weights)
        assert args[3 : 3 + len(params)] == tuple(params)
        buffers = [torch.zeros_like(tokens) for _ in range(15 if suffix else 12)]
        if not grouped:
            if suffix:
                buffers.insert(4, computed_offsets)
            else:
                buffers[3] = computed_offsets
        return buffers

    def backward(*args):
        host = args[-3 if suffix else -1] if grouped else args[6 if suffix else 5]
        assert host is (offsets if grouped else computed_offsets)
        return [torch.full_like(v, i + 1) for i, v in enumerate(values)]

    ops = SimpleNamespace(
        set_moe_bw_enabled=lambda enabled: None,
        set_tunable_gemm_enabled=lambda enabled: None,
        set_fixed_step_fast_enabled=lambda enabled: None,
    )
    setattr(ops, f"moe_{layout}_fwd{suffix}", forward)
    setattr(ops, f"moe_{layout}_bwd{suffix}", backward)
    monkeypatch.setattr(gpt_oss_block, "load_gptoss_cuda_ops", lambda: ops)
    out = op.apply(
        tokens, weights, *params, residual, experts, 1.0, 7.0, 2, 4, offsets, trim, fp8, False, False, False
    )
    out.sum().backward()
    for i, value in enumerate(values):
        assert torch.equal(value.grad, torch.full_like(value, i + 1))
    assert torch.equal(residual.grad, torch.ones_like(tokens))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
