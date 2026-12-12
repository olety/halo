#!/usr/bin/env python
"""Parity & interleaved A/B benchmark for ``HALO_NEMOTRON_TUNABLE_GEMM`` (I-284) on Nemotron-H Lightning head.

Compares ``HALO_NEMOTRON_TUNABLE_GEMM=0`` vs ``1`` with ``HALO_NEMOTRON_FAST_PATH=1``,
``HALO_NEMOTRON_COMPACT_MOE=1``, and ``HALO_NEMOTRON_FAST_ATTENTION=1`` active on both sides under
``apply_fsdp2_per_layer`` (``SHARD_GRAD_OP``), Liger FLCE, reentrant GC, and ``AdamWBF16``.
Runs on 1x RTX 4090 (8L MEMEMAEM home verification) or 1x/8x H200 (SM90 grouped+2D screen)."""

from __future__ import annotations

import argparse
import gc
import math
import os
import socket
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.distributed.device_mesh import init_device_mesh  # noqa: E402
from transformers import NemotronHConfig, NemotronHForCausalLM  # noqa: E402

from halo.distributed.expert_parallel.config import EPConfig  # noqa: E402
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer  # noqa: E402
from halo.distributed.expert_parallel.parallelize import apply_ep_layers  # noqa: E402
from halo.distributed.fsdp import (  # noqa: E402
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
    mixed_precision_policy,
    reshard_fsdp2_modules,
)
from halo.env import env_pinned  # noqa: E402
from halo.kernels import nemotron_tunable_gemm as tg  # noqa: E402
from halo.kernels.moe_permute import gather_reduce_rows  # noqa: E402
from halo.kernels.moe_route_sort import sort_routing_by_expert  # noqa: E402
from halo.kernels.nemotron_h_moe import (  # noqa: E402
    _relu2_adjoint_backward,
    compact_adjoint_moe,
    relu2_square_readonly,
)
from halo.model_loading.finalization import finalize_loaded_model  # noqa: E402
from halo.model_loading.liger.dispatch import apply_liger_kernel, fused_loss_applied  # noqa: E402
from halo.model_loading.model_preparation import apply_family_patches  # noqa: E402
from halo.models.attention.nemotron_fast_attention import _alloc_fa3_dense_grads  # noqa: E402
from halo.models.families.nemotron_fast import (  # noqa: E402
    get_nemotron_fast_path_stats,
    reset_nemotron_fast_path_stats,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing  # noqa: E402
from halo.optimizers.adamw_bf16 import AdamWBF16  # noqa: E402
from halo.optimizers.param_groups import decay_groups  # noqa: E402
from halo.runtime.dtensor import to_local  # noqa: E402

BLOCK_TYPES_8L: tuple[str, ...] = ("mamba", "moe", "mamba", "moe", "mamba", "attention", "moe", "mamba")
BLOCK_TYPES_52L: tuple[str, ...] = (
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_lightning_config(*, num_layers: int, vocab_size: int, num_experts: int, attn_impl: str) -> NemotronHConfig:
    if num_layers == 8:
        block_types = list(BLOCK_TYPES_8L)
    elif 1 <= num_layers <= len(BLOCK_TYPES_52L):
        block_types = list(BLOCK_TYPES_52L[:num_layers])
    else:
        raise ValueError(f"Unsupported num_layers={num_layers}")
    cfg = NemotronHConfig(
        vocab_size=vocab_size,
        hidden_size=2688,
        intermediate_size=1856,
        moe_intermediate_size=1856,
        moe_shared_expert_intermediate_size=3712,
        moe_latent_size=None,
        n_routed_experts=num_experts,
        n_shared_experts=1,
        num_experts_per_tok=6,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        num_hidden_layers=len(block_types),
        layers_block_type=block_types,
        mamba_num_heads=64,
        mamba_head_dim=64,
        ssm_state_size=128,
        n_groups=8,
        chunk_size=128,
        conv_kernel=4,
        mamba_hidden_act="silu",
        mamba_proj_bias=False,
        use_conv_bias=True,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        attention_bias=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        mlp_bias=False,
        mlp_hidden_act="relu2",
        use_bias=False,
        layer_norm_epsilon=1e-5,
        rms_norm_eps=1e-5,
        max_position_embeddings=65536,
        tie_word_embeddings=False,
        use_cache=False,
        dtype=torch.bfloat16,
    )
    cfg._attn_implementation = attn_impl
    return cfg


def init_lightning_weights(model: nn.Module, seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("norm_f.weight"):
                param.fill_(1.0)
            elif name.endswith("A_log"):
                param.copy_(torch.linspace(0.0, math.log(16.0), param.numel(), device=param.device).view_as(param))
            elif name.endswith(".D"):
                param.fill_(1.0)
            elif name.endswith("dt_bias"):
                param.fill_(-2.0)
            elif name.endswith("bias"):
                param.zero_()
            elif param.ndim >= 2:
                nn.init.normal_(param, mean=0.0, std=0.02)
            else:
                param.zero_()
            if param.is_floating_point() and param.dtype != torch.bfloat16:
                param.data = param.data.to(torch.bfloat16)
        for module in model.modules():
            bias = getattr(module, "e_score_correction_bias", None)
            if isinstance(bias, nn.Parameter):
                bias.data = torch.zeros_like(bias.data, dtype=torch.float32)
            elif isinstance(bias, torch.Tensor):
                module.register_buffer("e_score_correction_bias", torch.zeros_like(bias, dtype=torch.float32))


def clip_grad_norm_fast(params: list[nn.Parameter], max_norm: float = 1.0) -> None:
    grads = [to_local(p.grad) for p in params if p.grad is not None]
    if not grads:
        return
    norms = torch._foreach_norm(grads, 2.0)
    sq_norm = torch.stack([n.float().square() for n in norms]).sum()
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM)
    total_norm = sq_norm.sqrt()
    clip_coef = max_norm / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    torch._foreach_mul_(grads, clip_coef_clamped)


def run_kernel_unit_parity(device: torch.device) -> None:
    print("=== KERNEL UNIT PARITY (CUDA) ===", flush=True)
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)

    # 1. Int32 route sort (uniform, skewed, non-local -1, empty experts)
    for tag, with_empty in (("full_ep1", False), ("ep8_skew_empty", True)):
        n_rows, top_k, n_local = 1024, 6, 16
        experts = torch.randint(0, n_local, (n_rows, top_k), device=device, dtype=torch.long)
        if with_empty:
            experts[experts == 0] = -1
            experts[experts == 7] = -1
            experts[experts == 15] = -1
            experts[5, :] = -1
            counts = tuple(int((experts == e).sum().item()) for e in range(n_local))
        else:
            counts = None
        w_ref = torch.rand(n_rows, top_k, device=device, dtype=torch.float32, requires_grad=True)
        w_got = w_ref.detach().clone().requires_grad_(True)
        st_r, sw_r, _, offs_r, inv_r = sort_routing_by_expert(experts, w_ref, n_local, counts)
        st_g, sw_g, offs_g, inv_g = tg.nemotron_sort_routing_i32(experts, w_got, n_local, counts)
        assert st_g.dtype == torch.int32 and inv_g.dtype == torch.int32
        assert torch.equal(st_g.long(), st_r), f"sorted_token_idx mismatch ({tag})"
        assert torch.equal(offs_g, offs_r), f"offs mismatch ({tag})"
        assert torch.equal(inv_g.long(), inv_r), f"inv_map mismatch ({tag})"
        assert torch.equal(sw_g, sw_r), f"sorted_weights mismatch ({tag})"
        g_sw = torch.randn_like(sw_r)
        sw_r.backward(g_sw)
        sw_g.backward(g_sw)
        assert torch.equal(w_got.grad, w_ref.grad), f"grad_weights mismatch ({tag})"
        print(f"  route_sort_i32 ({tag}): BIT-EXACT (0.00e+00)", flush=True)

    # 2. Gather, gather-reduce, ReLU^2 fwd & adjoint bwd bit-exactness
    recv_x = torch.randn(1024, 2688, device=device, dtype=torch.bfloat16)
    g_ref = recv_x.index_select(0, st_r)
    g_got = tg.gather_bf16_i32(recv_x, st_g)
    assert torch.equal(g_got, g_ref), "gather_bf16_i32 mismatch"

    src_e = torch.randn(st_r.shape[0], 2688, device=device, dtype=torch.bfloat16)
    w_bf16 = sw_r.detach().to(torch.bfloat16)
    gr_ref_w = gather_reduce_rows(src_e, inv_r, w_bf16)
    gr_got_w = tg.gather_reduce_bf16_i32(src_e, inv_g, w_bf16)
    max_gr_w = (gr_got_w.float() - gr_ref_w.float()).abs().max().item()
    assert max_gr_w == 0.0, f"gather_reduce weighted diff {max_gr_w}"

    gr_ref_u = gather_reduce_rows(src_e, inv_r, None)
    gr_got_u = tg.gather_reduce_bf16_i32(src_e, inv_g, None)
    max_gr_u = (gr_got_u.float() - gr_ref_u.float()).abs().max().item()
    assert max_gr_u == 0.0, f"gather_reduce unweighted diff {max_gr_u}"

    h = torch.randn(4096, 1856, device=device, dtype=torch.bfloat16)
    u = torch.randn_like(h)
    w_row = torch.rand(4096, device=device, dtype=torch.float32)
    _, a_ref = relu2_square_readonly(h)
    _, a_got = tg.cuda_relu2_fwd_bf16(h, readonly_h=True)
    assert torch.equal(a_got, a_ref), "relu2_fwd mismatch"
    dh_r, wa_r, dw_r = _relu2_adjoint_backward(
        h, u.clone(), w_row, need_dh=True, need_wa=True, need_dw=True, apply_relu=True
    )
    dh_g, wa_g, dw_g = tg.cuda_relu2_adjoint_bwd_bf16(
        h, u.clone(), w_row, need_dh=True, need_wa=True, need_dw=True, apply_relu=True
    )
    assert torch.equal(dh_g, dh_r) and torch.equal(wa_g, wa_r)
    dw_diff = (dw_g - dw_r).abs().max().item()
    assert dw_diff < 1e-3, f"relu2_adjoint dw diff {dw_diff}"
    print(f"  gather/gather_reduce/relu2: BIT-EXACT (dw max_abs={dw_diff:.2e})", flush=True)

    # 3. Fused QKV parity (with packed FA3 grad recovery + unpack path)
    x_qkv = torch.randn(1, 1024, 2688, device=device, dtype=torch.bfloat16, requires_grad=True)
    wq = torch.randn(4096, 2688, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.02
    wk = torch.randn(256, 2688, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.02
    wv = torch.randn(256, 2688, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.02
    gq = torch.randn(1, 1024, 32, 128, device=device, dtype=torch.bfloat16)
    gk = torch.randn(1, 1024, 2, 128, device=device, dtype=torch.bfloat16)
    gv = torch.randn(1, 1024, 2, 128, device=device, dtype=torch.bfloat16)
    q_r = F.linear(x_qkv, wq).view(1, 1024, 32, 128)
    k_r = F.linear(x_qkv, wk).view(1, 1024, 2, 128)
    v_r = F.linear(x_qkv, wv).view(1, 1024, 2, 128)
    refs_qkv = torch.autograd.grad((q_r, k_r, v_r), (x_qkv, wq, wk, wv), (gq, gk, gv))
    q_g, k_g, v_g = tg.fused_qkv_linear(x_qkv, wq, wk, wv, num_heads=32, num_kv_heads=2, head_dim=128)
    dq_p, dk_p, dv_p = _alloc_fa3_dense_grads(q_g, k_g, v_g)
    dq_p.copy_(gq)
    dk_p.copy_(gk)
    dv_p.copy_(gv)
    gots_qkv = torch.autograd.grad((q_g, k_g, v_g), (x_qkv, wq, wk, wv), (dq_p, dk_p, dv_p))
    q_cos = F.cosine_similarity(q_g.flatten().float(), q_r.flatten().float(), dim=0).item()
    gx_cos = F.cosine_similarity(gots_qkv[0].flatten().float(), refs_qkv[0].flatten().float(), dim=0).item()
    assert q_cos > 0.9999 and gx_cos > 0.9999
    print(f"  fused_qkv (packed FA3 grad): PASS (q_cos={q_cos:.6f}, dx_cos={gx_cos:.6f})", flush=True)

    # 4. Grouped MoE parity (both host_offs=None SM90/fallback AND host_offs=EP8-counts Loop2D + empty experts!)
    w_up = (torch.randn(16, 2688, 1856, device=device, dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    w_dn = (torch.randn(16, 1856, 2688, device=device, dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    rx = recv_x.detach().clone().requires_grad_(True)
    sw_f = sw_r.detach().clone().requires_grad_(True)
    go = torch.randn(1024, 2688, device=device, dtype=torch.bfloat16)
    out_ref = compact_adjoint_moe(rx, sw_f, w_up, w_dn, st_r, inv_r, offs_r, readonly_h=True, use_tunable_gemm=False)
    grads_ref = torch.autograd.grad(out_ref, (rx, sw_f, w_up, w_dn), go)

    host_offs = tg.build_host_offs_from_counts(counts)
    for mode_tag, h_offs in (("device_offs_only", None), ("ep8_host_offs_with_empty_experts", host_offs)):
        rx2 = recv_x.detach().clone().requires_grad_(True)
        sw2 = sw_g.detach().clone().requires_grad_(True)
        wu2 = w_up.detach().clone().requires_grad_(True)
        wd2 = w_dn.detach().clone().requires_grad_(True)
        out_g = compact_adjoint_moe(
            rx2, sw2, wu2, wd2, st_g, inv_g, offs_g, readonly_h=True, use_tunable_gemm=True, host_offs=h_offs
        )
        grads_g = torch.autograd.grad(out_g, (rx2, sw2, wu2, wd2), go)
        o_cos = F.cosine_similarity(out_g.flatten().float(), out_ref.flatten().float(), dim=0).item()
        min_gcos = min(
            F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()
            for a, b in zip(grads_g, grads_ref, strict=True)
        )
        assert o_cos > 0.9999 and min_gcos > 0.9999, f"{mode_tag}: o_cos={o_cos}, min_gcos={min_gcos}"
        # Verify empty expert 0/7/15 gradients are exact zero!
        for empty_e in (0, 7, 15):
            assert grads_g[2][empty_e].abs().max().item() == 0.0
            assert grads_g[3][empty_e].abs().max().item() == 0.0
        print(
            f"  compact_adjoint_moe ({mode_tag}): PASS (out_cos={o_cos:.6f}, min_gcos={min_gcos:.6f}, empty=0)",
            flush=True,
        )


def _build_fsdp_model(
    *,
    device: torch.device,
    num_layers: int,
    vocab_size: int,
    num_experts: int,
    attn_impl: str,
    seed: int,
    ep_size: int = 1,
):
    cfg = build_lightning_config(
        num_layers=num_layers, vocab_size=vocab_size, num_experts=num_experts, attn_impl=attn_impl
    )
    apply_family_patches(cfg, attn_impl)
    apply_liger_kernel(cfg, needs_ep_layers=True)

    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            model = NemotronHForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev)
    init_lightning_weights(model, seed=seed)

    ep_cfg = EPConfig(
        ep_size=ep_size,
        stage_world_size=ep_size,
        nvlink_domain_size=ep_size,
        use_grouped_gemm=True,
        fp32_grad_reduce=True,
        experts_fsdp_managed=False,
    )
    apply_ep_layers(model, ep_cfg)
    ep_layers = [m for m in model.modules() if isinstance(m, EPNemotronHMoELayer)]
    for layer in ep_layers:
        layer._use_grouped_mm = True
    finalize_loaded_model(model)

    ep_params = [p for layer in ep_layers for p in layer.parameters()]
    dp_mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    mp = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, dp_mesh, mp, reshard_after_forward=False, ignored_params=IdentityParamSet(ep_params))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    reshard_fsdp2_modules(model)
    assert fused_loss_applied(model.config)

    fsdp_groups = fsdp2_param_groups(model)
    all_params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamWBF16(decay_groups(model.named_parameters(), None, weight_decay=0.0), lr=1e-5, weight_decay=0.0)
    model.train()
    return model, opt, fsdp_groups, all_params


def run_training_parity(
    device: torch.device,
    *,
    num_layers: int,
    vocab_size: int,
    num_experts: int,
    attn_impl: str,
    seq_len: int,
    steps: int,
    ep_size: int,
) -> None:
    print(
        f"\n=== FSDP2 {steps}-STEP TRAINING PARITY (seq_len={seq_len}, L={num_layers}, E={num_experts}) ===",
        flush=True,
    )
    losses: dict[int, list[float]] = {}
    step1_grads: dict[int, dict[str, torch.Tensor]] = {}

    for switch_val in (0, 1):
        with env_pinned(tg.NEMOTRON_TUNABLE_GEMM_ENV, str(switch_val)):
            tg.reset_nemotron_tunable_gemm_caches()
            reset_nemotron_fast_path_stats()
            model, opt, fsdp_groups, all_params = _build_fsdp_model(
                device=device,
                num_layers=num_layers,
                vocab_size=vocab_size,
                num_experts=num_experts,
                attn_impl=attn_impl,
                seed=42,
                ep_size=ep_size,
            )
            run_losses: list[float] = []
            gen = torch.Generator(device=device).manual_seed(999)
            for step in range(steps):
                ids = torch.randint(4, vocab_size, (1, seq_len), generator=gen, device=device)
                pos = torch.arange(seq_len, device=device).unsqueeze(0)
                opt.zero_grad(set_to_none=True)
                out = model(input_ids=ids, position_ids=pos, labels=ids, use_cache=False)
                loss_val = float(out.loss.detach().item())
                run_losses.append(loss_val)
                out.loss.backward()
                complete_fsdp2_post_backward(fsdp_groups)
                if step == 0:
                    step1_grads[switch_val] = {
                        name: to_local(p.grad).detach().float().cpu()
                        for name, p in model.named_parameters()
                        if p.grad is not None
                    }
                clip_grad_norm_fast(all_params, 1.0)
                opt.step()
            torch.cuda.synchronize()
            stats = tg.get_nemotron_tunable_gemm_stats()
            if switch_val == 0:
                assert stats["total_2d"] == 0 and stats["total_grp"] == 0, f"Switch OFF touched autotuner: {stats}"
            print(
                f"  switch={switch_val}: losses={[round(x, 6) for x in run_losses]} "
                f"fast_stats={get_nemotron_fast_path_stats()} tg_stats={stats}",
                flush=True,
            )
            losses[switch_val] = run_losses
            del model, opt, fsdp_groups, all_params
            gc.collect()
            torch.cuda.empty_cache()

    step1_rel = abs(losses[1][0] - losses[0][0]) / max(abs(losses[0][0]), 1e-9) * 100.0
    mean_base = statistics.mean(losses[0])
    mean_head = statistics.mean(losses[1])
    mean_rel = abs(mean_head - mean_base) / max(abs(mean_base), 1e-9) * 100.0

    min_grad_cos = 1.0
    worst_grad_name = ""
    for name, g0 in step1_grads[0].items():
        g1 = step1_grads[1][name]
        if g0.norm().item() < 1e-7 and g1.norm().item() < 1e-7:
            continue
        cos = F.cosine_similarity(g0.flatten(), g1.flatten(), dim=0).item()
        if cos < min_grad_cos:
            min_grad_cos = cos
            worst_grad_name = name

    print(
        f"  PARITY SUMMARY: step1_rel={step1_rel:.4f}% (limit <=1.0%), "
        f"{steps}step_mean_rel={mean_rel:.4f}% (limit <=0.5%), "
        f"min_grad_cos={min_grad_cos:.6f} ({worst_grad_name})",
        flush=True,
    )
    assert step1_rel < 1.0, f"step1_rel={step1_rel:.4f}% exceeds 1%"
    assert mean_rel < 0.5, f"mean_rel={mean_rel:.4f}% exceeds 0.5%"
    assert min_grad_cos > 0.995, f"min_grad_cos={min_grad_cos:.6f} too low ({worst_grad_name})"


def _time_one_arm(
    model: nn.Module,
    opt: AdamWBF16,
    fsdp_groups,
    all_params: list[nn.Parameter],
    ids: torch.Tensor,
    pos: torch.Tensor,
    *,
    warmup_steps: int,
    timed_steps: int,
    switch_val: int,
    reset_cache: bool,
) -> tuple[float, float, float, float]:
    with env_pinned(tg.NEMOTRON_TUNABLE_GEMM_ENV, str(switch_val)):
        if reset_cache:
            tg.reset_nemotron_tunable_gemm_caches()
        device = ids.device

        torch.cuda.synchronize()
        e2e_t0 = time.perf_counter()
        for _ in range(warmup_steps):
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=ids, position_ids=pos, labels=ids, use_cache=False)
            out.loss.backward()
            complete_fsdp2_post_backward(fsdp_groups)
            clip_grad_norm_fast(all_params, 1.0)
            opt.step()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats(device)
        step_times: list[float] = []
        for _ in range(timed_steps):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=ids, position_ids=pos, labels=ids, use_cache=False)
            out.loss.backward()
            complete_fsdp2_post_backward(fsdp_groups)
            clip_grad_norm_fast(all_params, 1.0)
            opt.step()
            e_ev.record()
            torch.cuda.synchronize()
            step_times.append(s_ev.elapsed_time(e_ev) / 1000.0)
        e2e_s = time.perf_counter() - e2e_t0
        peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
        peak_res = torch.cuda.max_memory_reserved(device) / 1024**3
        return statistics.median(step_times), e2e_s, peak_alloc, peak_res


def run_interleaved_bench(
    device: torch.device,
    *,
    num_layers: int,
    vocab_size: int,
    num_experts: int,
    attn_impl: str,
    seq_lens: list[int],
    repeats: int,
    warmup_steps: int,
    timed_steps: int,
    ep_size: int,
) -> None:
    print(
        f"\n=== INTERLEAVED x{repeats} BENCHMARK (ABBAAB, L={num_layers}, E={num_experts}, "
        f"warmup={warmup_steps}, timed={timed_steps}) ===",
        flush=True,
    )
    with env_pinned(tg.NEMOTRON_TUNABLE_GEMM_ENV, "1"):
        tg.warm_nemotron_tunable_gemm()

    model, opt, fsdp_groups, all_params = _build_fsdp_model(
        device=device,
        num_layers=num_layers,
        vocab_size=vocab_size,
        num_experts=num_experts,
        attn_impl=attn_impl,
        seed=42,
        ep_size=ep_size,
    )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    reshard_fsdp2_modules(model)
    init_state = {k: to_local(v).detach().cpu().clone() for k, v in model.state_dict().items()}

    def reset_model() -> None:
        reshard_fsdp2_modules(model)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                lv = to_local(v)
                lv.copy_(init_state[k].to(lv.device))
        opt.state.clear()
        opt.zero_grad(set_to_none=True)

    ratios: list[float] = []
    for seq_len in seq_lens:
        gen = torch.Generator(device=device).manual_seed(42 + seq_len)
        ids = torch.randint(4, vocab_size, (1, seq_len), generator=gen, device=device)
        pos = torch.arange(seq_len, device=device).unsqueeze(0)

        base_runs: list[float] = []
        head_runs: list[float] = []
        base_e2e: list[float] = []
        head_e2e: list[float] = []
        base_mem = 0.0
        head_mem = 0.0

        # Interleaved AB / BA / AB schedule (each repeat includes tuning inside warmup when reset_cache=True).
        for rep in range(repeats):
            order = (0, 1) if (rep % 2 == 0) else (1, 0)
            for sw in order:
                reset_model()
                step_s, e2e_s, peak_a, _ = _time_one_arm(
                    model,
                    opt,
                    fsdp_groups,
                    all_params,
                    ids,
                    pos,
                    warmup_steps=warmup_steps,
                    timed_steps=timed_steps,
                    switch_val=sw,
                    reset_cache=(rep == 0 and sw == 1),
                )
                if sw == 0:
                    base_runs.append(step_s)
                    base_e2e.append(e2e_s)
                    base_mem = max(base_mem, peak_a)
                else:
                    head_runs.append(step_s)
                    head_e2e.append(e2e_s)
                    head_mem = max(head_mem, peak_a)

        b_med = statistics.median(base_runs)
        h_med = statistics.median(head_runs)
        b_e2e_med = statistics.median(base_e2e)
        h_e2e_med = statistics.median(head_e2e)
        ratio = b_med / h_med
        ratios.append(ratio)
        b_spr = (max(base_runs) - min(base_runs)) / b_med * 100.0
        h_spr = (max(head_runs) - min(head_runs)) / h_med * 100.0
        if local_rank == 0:
            print(
                f"POINT {seq_len}x1: base={b_med:.5f}s ({seq_len / b_med:.1f} tok/s, spread={b_spr:.2f}%) "
                f"head={h_med:.5f}s ({seq_len / h_med:.1f} tok/s, spread={h_spr:.2f}%) "
                f"speedup={ratio:.4f}x | e2e={b_e2e_med:.3f}s->{h_e2e_med:.3f}s "
                f"(cold_head_e2e={head_e2e[0]:.3f}s, {b_e2e_med / head_e2e[0]:.4f}x) "
                f"| peak_alloc={base_mem:.2f}->{head_mem:.2f} GiB ({head_mem - base_mem:+.2f})",
                flush=True,
            )
            print(f"  base_runs={','.join(f'{x:.5f}' for x in base_runs)}", flush=True)
            print(f"  head_runs={','.join(f'{x:.5f}' for x in head_runs)}", flush=True)

    gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    if local_rank == 0:
        print(f"\nGEOMEAN over {len(ratios)} points: {gm:.4f}x", flush=True)
        print(f"AUTOTUNER STATS: {tg.get_nemotron_tunable_gemm_stats()}", flush=True)
        print("AUTOTUNER REPORT:", flush=True)
        for line in tg.get_nemotron_tunable_gemm_report():
            print(f"  {line}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="I-284 Nemotron tunable GEMM parity & benchmark")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--num-experts", type=int, default=16)
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--seq-lens", type=str, default="1024,8192,16384")
    p.add_argument("--parity-seq-len", type=int, default=1024)
    p.add_argument("--parity-steps", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--timed-steps", type=int, default=20)
    p.add_argument("--skip-unit", action="store_true")
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
    if args.dry_run:
        cfg = build_lightning_config(
            num_layers=args.layers, vocab_size=args.vocab_size, num_experts=args.num_experts, attn_impl=args.attn_impl
        )
        print(
            f"DRY RUN OK: layers={cfg.num_hidden_layers} H={cfg.hidden_size} E={cfg.n_routed_experts} "
            f"seq_lens={seq_lens} repeats={args.repeats}"
        )
        return 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    with ExitStack() as stack:
        for env_name in ("HALO_NEMOTRON_FAST_PATH", "HALO_NEMOTRON_COMPACT_MOE", "HALO_NEMOTRON_FAST_ATTENTION"):
            stack.enter_context(env_pinned(env_name, "1"))
        if world_size > 1:
            dist.init_process_group(backend="nccl")
        else:
            port = _find_free_port()
            dist.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        try:
            if not args.skip_unit and local_rank == 0:
                run_kernel_unit_parity(device)
            if world_size > 1:
                dist.barrier()
            if not args.skip_parity:
                run_training_parity(
                    device,
                    num_layers=args.layers,
                    vocab_size=args.vocab_size,
                    num_experts=args.num_experts,
                    attn_impl=args.attn_impl,
                    seq_len=args.parity_seq_len,
                    steps=args.parity_steps,
                    ep_size=world_size,
                )
            run_interleaved_bench(
                device,
                num_layers=args.layers,
                vocab_size=args.vocab_size,
                num_experts=args.num_experts,
                attn_impl=args.attn_impl,
                seq_lens=seq_lens,
                repeats=args.repeats,
                warmup_steps=args.warmup_steps,
                timed_steps=args.timed_steps,
                ep_size=world_size,
            )
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
