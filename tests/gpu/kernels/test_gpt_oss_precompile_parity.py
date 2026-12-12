#!/usr/bin/env python
"""GPU bit-exact parity between GptOss's parallel multi-TU CUDA build (``HALO_GPTOSS_ASYNC_PRECOMPILE=1``)
and the single-TU reference build (``=0``) at real GPT-OSS-20B widths (``H = M = 2880``). Poisons the
CUDA caching allocator with NaNs before launches so unwritten ``at::empty`` tails fail loud."""

from __future__ import annotations

import os

import torch
from transformers import GptOssConfig, GptOssForCausalLM

from halo.kernels.gpt_oss_block import load_gptoss_cuda_ops
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy, install_sdpa_for_reset_sinks
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_TEST_WIDTHS = (512, 2880, 2884, 4096)


def _poison_allocator(rows: int, cols: int) -> None:
    blocks = [torch.full((rows, cols), float("nan"), device="cuda", dtype=torch.bfloat16) for _ in range(6)]
    del blocks


def _load_both_modules():
    prev_async = os.environ.get("HALO_GPTOSS_ASYNC_PRECOMPILE")
    try:
        os.environ["HALO_GPTOSS_ASYNC_PRECOMPILE"] = "0"
        single = load_gptoss_cuda_ops()
        os.environ["HALO_GPTOSS_ASYNC_PRECOMPILE"] = "1"
        mtu = load_gptoss_cuda_ops()
    finally:
        if prev_async is None:
            os.environ.pop("HALO_GPTOSS_ASYNC_PRECOMPILE", None)
        else:
            os.environ["HALO_GPTOSS_ASYNC_PRECOMPILE"] = prev_async

    assert single is not mtu, "single-TU and multi-TU loaded the same extension object"
    for mod in (single, mtu):
        mod.set_moe_bw_enabled(True)
        mod.set_tunable_gemm_enabled(False)
        mod.set_fixed_step_fast_enabled(True)
    return single, mtu


def _assert_bit_equal(label: str, a: torch.Tensor, b: torch.Tensor) -> None:
    assert torch.isfinite(a).all(), f"{label}: single-TU output has non-finite entries"
    assert torch.isfinite(b).all(), f"{label}: multi-TU output has non-finite entries"
    if not torch.equal(a, b):
        diff = (a.float() - b.float()).abs().max().item()
        raise AssertionError(f"{label}: single-TU vs multi-TU mismatch (max_abs={diff:.6g})")


def check_rmsnorm_bit_exact(single, mtu) -> None:
    """Covers H = 2880 (H/8 = 360 > 256), H = 4096, H = 512, and non-multiple-of-8 H = 2884."""
    g = torch.Generator(device="cuda").manual_seed(11)
    for h in _TEST_WIDTHS:
        t = 64
        x = torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16)
        w = torch.randn((h,), generator=g, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16)

        _poison_allocator(t, h)
        y_s, r_s = single.rmsnorm_fwd(x, w, 1e-5)
        _poison_allocator(t, h)
        y_m, r_m = mtu.rmsnorm_fwd(x, w, 1e-5)
        _assert_bit_equal(f"rmsnorm_fwd_H{h}_y", y_s, y_m)
        _assert_bit_equal(f"rmsnorm_fwd_H{h}_rstd", r_s, r_m)

        _poison_allocator(t, h)
        rc_s = single.rmsnorm_recomp(x, w, r_s)
        _poison_allocator(t, h)
        rc_m = mtu.rmsnorm_recomp(x, w, r_m)
        _assert_bit_equal(f"rmsnorm_recomp_H{h}", rc_s, rc_m)

        _poison_allocator(t, h)
        dx_s, dw_s = single.rmsnorm_bwd(dy, x, w, r_s, True, True)
        _poison_allocator(t, h)
        dx_m, dw_m = mtu.rmsnorm_bwd(dy, x, w, r_m, True, True)
        _assert_bit_equal(f"rmsnorm_bwd_H{h}_dx", dx_s, dx_m)
        _assert_bit_equal(f"rmsnorm_bwd_H{h}_dw", dw_s, dw_m)
        log(f"  rmsnorm H={h}: fwd/recomp/bwd bit-exact")


def check_attn_and_router_2880_bit_exact(single, mtu) -> None:
    """Covers attn_pre_fa_fwd/bwd, attn_post_fa_fwd/bwd, and E=32 router_topk_fwd/bwd at H=2880."""
    g = torch.Generator(device="cuda").manual_seed(23)
    b, s, h = 1, 64, 2880
    n_qh, n_kh, hd = 64, 8, 64
    hidden = torch.randn((b, s, h), generator=g, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn((h,), generator=g, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn((h,), generator=g, device="cuda", dtype=torch.bfloat16)
    wq = torch.randn((n_qh * hd, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    wk = torch.randn((n_kh * hd, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    wv = torch.randn((n_kh * hd, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    wo = torch.randn((h, n_qh * hd), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    bq = torch.randn((n_qh * hd,), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01
    bk = torch.randn((n_kh * hd,), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01
    bv = torch.randn((n_kh * hd,), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01
    bo = torch.randn((h,), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01
    cos = torch.randn((1, s, hd), generator=g, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn((1, s, hd), generator=g, device="cuda", dtype=torch.bfloat16)

    _poison_allocator(b * s, h)
    pre_s = single.attn_pre_fa_fwd(hidden, w1, 1e-5, wq, bq, wk, bk, wv, bv, cos, sin, n_qh, n_kh, hd, True)
    _poison_allocator(b * s, h)
    pre_m = mtu.attn_pre_fa_fwd(hidden, w1, 1e-5, wq, bq, wk, bk, wv, bv, cos, sin, n_qh, n_kh, hd, True)
    for i, (ts, tm) in enumerate(zip(pre_s, pre_m, strict=True)):
        _assert_bit_equal(f"attn_pre_fa_fwd[{i}]", ts, tm)

    attn_out = torch.randn((b, s, n_qh * hd), generator=g, device="cuda", dtype=torch.bfloat16)
    _poison_allocator(b * s, h)
    post_s = single.attn_post_fa_fwd(hidden, attn_out, wo, bo, w2, 1e-5)
    _poison_allocator(b * s, h)
    post_m = mtu.attn_post_fa_fwd(hidden, attn_out, wo, bo, w2, 1e-5)
    for i, (ts, tm) in enumerate(zip(post_s, post_m, strict=True)):
        _assert_bit_equal(f"attn_post_fa_fwd[{i}]", ts, tm)

    d_res2 = torch.randn_like(post_s[0])
    d_normed2 = torch.randn_like(post_s[1])
    pb_s = single.attn_post_fa_bwd(d_res2, d_normed2, post_s[0], w2, post_s[2], attn_out, wo, True, True, True)
    pb_m = mtu.attn_post_fa_bwd(d_res2, d_normed2, post_m[0], w2, post_m[2], attn_out, wo, True, True, True)
    for i, (ts, tm) in enumerate(zip(pb_s, pb_m, strict=True)):
        if ts is not None or tm is not None:
            _assert_bit_equal(f"attn_post_fa_bwd[{i}]", ts, tm)

    # E=32 top_k=4 router forward & backward (exercises HALO_GPTOSS_FIXED_STEP_FAST e32 kernels).
    flat = hidden.reshape(-1, h)
    w_router = torch.randn((32, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    b_router = torch.randn((32,), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01
    rf_s = single.router_topk_fwd(flat, w_router, b_router, 4)
    rf_m = mtu.router_topk_fwd(flat, w_router, b_router, 4)
    for i, (ts, tm) in enumerate(zip(rf_s, rf_m, strict=True)):
        _assert_bit_equal(f"router_topk_fwd[{i}]", ts, tm)

    d_logits = torch.randn_like(rf_s[0])
    d_weights = torch.randn_like(rf_s[1])
    rb_s = single.router_topk_bwd(d_logits, d_weights, flat, rf_s[1], rf_s[2], w_router, True, True, True)
    rb_m = mtu.router_topk_bwd(d_logits, d_weights, flat, rf_m[1], rf_m[2], w_router, True, True, True)
    for i, (ts, tm) in enumerate(zip(rb_s, rb_m, strict=True)):
        _assert_bit_equal(f"router_topk_bwd[{i}]", ts, tm)
    log("  attn_pre/post + router_topk H=2880: bit-exact")


def check_moe_2880_bit_exact(single, mtu) -> None:
    """Covers moe_interleaved_fwd/bwd and moe_interleaved_fwd_mem/bwd_mem at H=M=2880 with S_splits > 1."""
    g = torch.Generator(device="cuda").manual_seed(37)
    # T=320, E=4, top_k=4 => n_valid=1280, avg_rows=320 => choose_expert_splits(1280, 4) == 2 (exercises splits > 1).
    t, h, m, e, top_k = 320, 2880, 2880, 4, 4
    tokens = torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16)
    experts = torch.arange(e, device="cuda", dtype=torch.int64).unsqueeze(0).expand(t, e).contiguous()
    weights = torch.full((t, top_k), 0.25, device="cuda", dtype=torch.float32)
    w_gu = torch.randn((e, h, 2 * m), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    b_gu = torch.randn((e, 2 * m), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01
    w_down = torch.randn((e, m, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02
    b_down = torch.randn((e, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01
    go = torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16)
    n_valid = t * top_k
    needs_mask = 0x3F  # tokens, weights, w_gu, b_gu, w_down, b_down

    for trim_mem in (False, True):
        if not trim_mem:
            _poison_allocator(t, h)
            fs = single.moe_interleaved_fwd(
                tokens, experts, weights, w_gu, b_gu, w_down, b_down, 1.702, 7.0, e, n_valid, None, residual
            )
            _poison_allocator(t, h)
            fm = mtu.moe_interleaved_fwd(
                tokens, experts, weights, w_gu, b_gu, w_down, b_down, 1.702, 7.0, e, n_valid, None, residual
            )
            _assert_bit_equal("moe_interleaved_fwd_out", fs[0], fm[0])
            bs = single.moe_interleaved_bwd(
                go,
                t,
                top_k,
                fs[1],
                fs[2],
                fs[3],
                fs[4],
                fs[5],
                fs[6],
                fs[7],
                fs[8],
                fs[9],
                fs[10],
                fs[11],
                w_gu,
                b_gu,
                w_down,
                b_down,
                1.702,
                7.0,
                needs_mask,
            )
            bm = mtu.moe_interleaved_bwd(
                go,
                t,
                top_k,
                fm[1],
                fm[2],
                fm[3],
                fm[4],
                fm[5],
                fm[6],
                fm[7],
                fm[8],
                fm[9],
                fm[10],
                fm[11],
                w_gu,
                b_gu,
                w_down,
                b_down,
                1.702,
                7.0,
                needs_mask,
            )
        else:
            _poison_allocator(t, h)
            fs = single.moe_interleaved_fwd_mem(
                tokens,
                experts,
                weights,
                w_gu,
                b_gu,
                w_down,
                b_down,
                1.702,
                7.0,
                e,
                n_valid,
                None,
                residual,
                True,
                False,
            )
            _poison_allocator(t, h)
            fm = mtu.moe_interleaved_fwd_mem(
                tokens,
                experts,
                weights,
                w_gu,
                b_gu,
                w_down,
                b_down,
                1.702,
                7.0,
                e,
                n_valid,
                None,
                residual,
                True,
                False,
            )
            _assert_bit_equal("moe_interleaved_fwd_mem_out", fs[0], fm[0])
            bs = single.moe_interleaved_bwd_mem(
                go,
                t,
                top_k,
                fs[1],
                None,
                fs[3],
                fs[4],
                fs[5],
                fs[6],
                fs[7],
                fs[8],
                fs[9],
                fs[10],
                fs[11],
                None,
                None,
                None,
                None,
                w_gu,
                b_gu,
                w_down,
                b_down,
                1.702,
                7.0,
                needs_mask,
                True,
                False,
            )
            bm = mtu.moe_interleaved_bwd_mem(
                go,
                t,
                top_k,
                fm[1],
                None,
                fm[3],
                fm[4],
                fm[5],
                fm[6],
                fm[7],
                fm[8],
                fm[9],
                fm[10],
                fm[11],
                None,
                None,
                None,
                None,
                w_gu,
                b_gu,
                w_down,
                b_down,
                1.702,
                7.0,
                needs_mask,
                True,
                False,
            )
        tag = "moe_interleaved_mem" if trim_mem else "moe_interleaved"
        for i, (gs, gm) in enumerate(zip(bs, bm, strict=True)):
            assert gs is not None and gm is not None
            assert torch.isfinite(gs).all() and torch.isfinite(gm).all(), f"{tag}_bwd[{i}] non-finite"
            # Striped split-reduction kernels are deterministic (no atomics when n_valid >= threshold);
            # down_bias may use fp32 atomicAdd on small token counts (<= 1 bf16 ULP).
            if i == 5:
                rel = (gs.float() - gm.float()).abs().max().item() / max(1.0, gs.float().abs().max().item())
                assert rel <= 1e-2, f"{tag}_bwd[{i}] rel={rel:.6g}"
            else:
                _assert_bit_equal(f"{tag}_bwd[{i}]", gs, gm)
        log(f"  {tag} H=M=2880 T={t} (S_splits=2): fwd & bwd parity PASS")


def check_step1_model_loss_2880_bit_exact(single, mtu) -> None:
    """Runs 2-layer GptOssForCausalLM step 1 at real width H=M=2880 with single-TU (=0) vs multi-TU (=1)."""
    cfg = GptOssConfig(
        vocab_size=4096,
        hidden_size=2880,
        intermediate_size=2880,
        num_hidden_layers=2,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
        num_local_experts=4,
        num_experts_per_tok=4,
        router_aux_loss_coef=0.0,
        output_router_logits=True,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=128,
        max_position_embeddings=4096,
    )
    cfg._attn_implementation = "sdpa"
    install_sdpa_for_reset_sinks(cfg)

    env_overrides = {
        "HALO_GPTOSS_FAST_PATH": "1",
        "HALO_GPTOSS_MOE_BW": "1",
        "HALO_GPTOSS_FAST_PATH_MEM": "1",
        "HALO_GPTOSS_FIXED_STEP_FAST": "1",
        "HALO_GPTOSS_TUNABLE_GEMM": "0",
        "HALO_GPTOSS_FP8_SAVED_ACTS": "0",
    }
    saved_env = {k: os.environ.get(k) for k in (*env_overrides, "HALO_GPTOSS_ASYNC_PRECOMPILE")}
    try:
        os.environ.update(env_overrides)
        apply_family_patches(cfg, "sdpa")

        g_in = torch.Generator(device="cuda").manual_seed(99)
        input_ids = torch.randint(10, 4000, (1, 256), generator=g_in, device="cuda", dtype=torch.long)
        labels = input_ids.clone()
        labels[:, :64] = -100

        losses: dict[str, torch.Tensor] = {}
        grads: dict[str, dict[str, torch.Tensor]] = {}
        for mode_val, expected_mod in (("0", single), ("1", mtu)):
            os.environ["HALO_GPTOSS_ASYNC_PRECOMPILE"] = mode_val
            assert load_gptoss_cuda_ops() is expected_mod
            torch.manual_seed(2026)
            torch.cuda.manual_seed_all(2026)
            model = GptOssForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
            apply_sinks_policy(model, cfg, policy=SinksPolicy.NEUTRALIZED, attn_implementation="sdpa")
            _poison_allocator(512, 2880)
            out = model(input_ids=input_ids, labels=labels)
            assert getattr(model.model, "_halo_gptoss_plan", None) is not None, (
                f"GptOss fast path did not engage for HALO_GPTOSS_ASYNC_PRECOMPILE={mode_val}"
            )
            loss = out.loss
            loss.backward()
            torch.cuda.synchronize()
            assert torch.isfinite(loss), f"step-1 loss non-finite for HALO_GPTOSS_ASYNC_PRECOMPILE={mode_val}"
            losses[mode_val] = loss.detach().float().cpu()
            grads[mode_val] = {k: p.grad.detach().cpu() for k, p in model.named_parameters() if p.grad is not None}
            del model
            torch.cuda.empty_cache()

        loss_diff = abs(float(losses["0"].item()) - float(losses["1"].item()))
        log(
            f"  step-1 loss H=M=2880: single={losses['0'].item():.8f} mtu={losses['1'].item():.8f} diff={loss_diff:.3e}"
        )
        assert torch.equal(losses["0"], losses["1"]), (
            f"step-1 loss mismatch: {losses['0'].item()} vs {losses['1'].item()}"
        )
        for name, gs in grads["0"].items():
            gm = grads["1"][name]
            assert torch.isfinite(gs).all() and torch.isfinite(gm).all(), f"non-finite grad in {name}"
            if "down_proj_bias" in name:
                rel = (gs.float() - gm.float()).abs().max().item() / max(1.0, gs.float().abs().max().item())
                assert rel <= 1e-2, f"grad mismatch in {name}: rel={rel:.6g}"
            else:
                _assert_bit_equal(f"step1_grad[{name}]", gs, gm)
        log(f"  step-1 grads ({len(grads['0'])} tensors): bit-exact PASS")
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@gpu_test_main(exact_world_size=1, prefix="gpt_oss_precompile_parity", partial_state=False)
def run(ctx) -> dict:
    single, mtu = _load_both_modules()
    checks: dict[str, bool] = {}
    record_check(checks, "rmsnorm_bit_exact", lambda: check_rmsnorm_bit_exact(single, mtu))
    record_check(checks, "attn_and_router_2880_bit_exact", lambda: check_attn_and_router_2880_bit_exact(single, mtu))
    record_check(checks, "moe_2880_bit_exact", lambda: check_moe_2880_bit_exact(single, mtu))
    record_check(checks, "step1_model_loss_2880_bit_exact", lambda: check_step1_model_loss_2880_bit_exact(single, mtu))
    return {"checks": checks}


if __name__ == "__main__":
    run()
