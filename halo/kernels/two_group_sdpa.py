"""Fused Triton QKV RMSNorm + RoPE + two-group rectangular scatter, two-group output gather, and L2-tiled
blockwise causal/sliding attention on BNSD tensors for unpadded Gemma 4 SMPO training."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - Halo's image ships Triton
    triton = None
    tl = None

# Partial-reduction row count for dw_qn / dw_kn atomic accumulation (fits in L2 cache, avoids single-row contention).
_DW_PARTIAL_ROWS = 64
# L2-tiled blockwise attention score budget (~32 MiB fp32 scores, matching sdpa_flex_sliding.BLOCK_CAUSAL_SCORES).
_BLOCK_ATTN_SCORES = 2**23
_BLOCK_ATTN_MIN_ROWS = 64

_warmed_two_group_sigs: set[tuple[int, int, torch.dtype, bool, bool]] = set()


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _can_use_triton(tensor: torch.Tensor, head_dim: int) -> bool:
    return (
        triton is not None
        and tensor.is_cuda
        and head_dim >= 16
        and head_dim <= 1024
        and _is_power_of_two(head_dim)
        and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def _num_warps_for_half_d(half_d: int) -> int:
    if half_d >= 256:
        return 8
    if half_d >= 128:
        return 4
    return 2


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "n_slots_0",
            "s0",
            "s1",
            "h_q",
            "h_kv",
            "q_stride_t",
            "k_stride_t",
            "v_stride_t",
            "cos_stride_t",
            "sin_stride_t",
        ]
    )
    def _qkv_norm_rope_scatter_fwd_kernel(
        Q_RAW_ptr,
        K_RAW_ptr,
        V_RAW_ptr,
        W_QN_ptr,
        W_KN_ptr,
        COS_ptr,
        SIN_ptr,
        SLOT2FLAT_0_ptr,
        SLOT2FLAT_1_ptr,
        Q0_ptr,
        K0_ptr,
        V0_ptr,
        Q1_ptr,
        K1_ptr,
        V1_ptr,
        RSTD_Q_ptr,
        RSTD_K_ptr,
        RSTD_V_ptr,
        n_slots_0,
        s0,
        s1,
        h_q,
        h_kv,
        q_stride_t,
        k_stride_t,
        v_stride_t,
        cos_stride_t,
        sin_stride_t,
        eps_q,
        eps_k,
        eps_v,
        HALF_D: tl.constexpr,
        K_EQ_V: tl.constexpr,
        IS_BSND: tl.constexpr,
    ):
        D: tl.constexpr = HALF_D * 2
        slot = tl.program_id(0).to(tl.int64)
        head_slot = tl.program_id(1).to(tl.int64)
        in_g0 = slot < n_slots_0
        if in_g0:
            t = tl.load(SLOT2FLAT_0_ptr + slot).to(tl.int64)
            b = slot // s0
            pos = slot - b * s0
            sg = s0
        else:
            s1_idx = slot - n_slots_0
            t = tl.load(SLOT2FLAT_1_ptr + s1_idx).to(tl.int64)
            b = s1_idx // s1
            pos = s1_idx - b * s1
            sg = s1

        offs1 = tl.arange(0, HALF_D)
        offs2 = HALF_D + offs1
        out_dtype = Q0_ptr.dtype.element_ty

        if head_slot < h_q:
            h = head_slot
            out_base = ((b * sg + pos) * h_q + h) * D if IS_BSND else ((b * h_q + h) * sg + pos) * D
            if t < 0:
                zeros = tl.zeros((HALF_D,), dtype=out_dtype)
                if in_g0:
                    tl.store(Q0_ptr + out_base + offs1, zeros)
                    tl.store(Q0_ptr + out_base + offs2, zeros)
                else:
                    tl.store(Q1_ptr + out_base + offs1, zeros)
                    tl.store(Q1_ptr + out_base + offs2, zeros)
            else:
                in_base = t * q_stride_t + h * D
                x1 = tl.load(Q_RAW_ptr + in_base + offs1).to(tl.float32)
                x2 = tl.load(Q_RAW_ptr + in_base + offs2).to(tl.float32)
                mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=0) * (1.0 / D) + eps_q
                rstd = tl.math.rsqrt(mean_sq)
                tl.store(RSTD_Q_ptr + t * h_q + h, rstd)
                w1 = tl.load(W_QN_ptr + offs1).to(tl.float32)
                w2 = tl.load(W_QN_ptr + offs2).to(tl.float32)
                y1 = (x1 * rstd * w1).to(out_dtype).to(tl.float32)
                y2 = (x2 * rstd * w2).to(out_dtype).to(tl.float32)
                c1 = tl.load(COS_ptr + t * cos_stride_t + offs1).to(tl.float32)
                c2 = tl.load(COS_ptr + t * cos_stride_t + offs2).to(tl.float32)
                sn1 = tl.load(SIN_ptr + t * sin_stride_t + offs1).to(tl.float32)
                sn2 = tl.load(SIN_ptr + t * sin_stride_t + offs2).to(tl.float32)
                r1 = (y1 * c1 - y2 * sn1).to(out_dtype)
                r2 = (y2 * c2 + y1 * sn2).to(out_dtype)
                if in_g0:
                    tl.store(Q0_ptr + out_base + offs1, r1)
                    tl.store(Q0_ptr + out_base + offs2, r2)
                else:
                    tl.store(Q1_ptr + out_base + offs1, r1)
                    tl.store(Q1_ptr + out_base + offs2, r2)
        elif head_slot < h_q + h_kv:
            h = head_slot - h_q
            out_base = ((b * sg + pos) * h_kv + h) * D if IS_BSND else ((b * h_kv + h) * sg + pos) * D
            if t < 0:
                zeros = tl.zeros((HALF_D,), dtype=out_dtype)
                if in_g0:
                    tl.store(K0_ptr + out_base + offs1, zeros)
                    tl.store(K0_ptr + out_base + offs2, zeros)
                    if K_EQ_V:
                        tl.store(V0_ptr + out_base + offs1, zeros)
                        tl.store(V0_ptr + out_base + offs2, zeros)
                else:
                    tl.store(K1_ptr + out_base + offs1, zeros)
                    tl.store(K1_ptr + out_base + offs2, zeros)
                    if K_EQ_V:
                        tl.store(V1_ptr + out_base + offs1, zeros)
                        tl.store(V1_ptr + out_base + offs2, zeros)
            else:
                in_base = t * k_stride_t + h * D
                x1 = tl.load(K_RAW_ptr + in_base + offs1).to(tl.float32)
                x2 = tl.load(K_RAW_ptr + in_base + offs2).to(tl.float32)
                mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=0) * (1.0 / D) + eps_k
                rstd = tl.math.rsqrt(mean_sq)
                tl.store(RSTD_K_ptr + t * h_kv + h, rstd)
                if K_EQ_V:
                    v1 = (x1 * rstd).to(out_dtype)
                    v2 = (x2 * rstd).to(out_dtype)
                    if in_g0:
                        tl.store(V0_ptr + out_base + offs1, v1)
                        tl.store(V0_ptr + out_base + offs2, v2)
                    else:
                        tl.store(V1_ptr + out_base + offs1, v1)
                        tl.store(V1_ptr + out_base + offs2, v2)
                w1 = tl.load(W_KN_ptr + offs1).to(tl.float32)
                w2 = tl.load(W_KN_ptr + offs2).to(tl.float32)
                y1 = (x1 * rstd * w1).to(out_dtype).to(tl.float32)
                y2 = (x2 * rstd * w2).to(out_dtype).to(tl.float32)
                c1 = tl.load(COS_ptr + t * cos_stride_t + offs1).to(tl.float32)
                c2 = tl.load(COS_ptr + t * cos_stride_t + offs2).to(tl.float32)
                sn1 = tl.load(SIN_ptr + t * sin_stride_t + offs1).to(tl.float32)
                sn2 = tl.load(SIN_ptr + t * sin_stride_t + offs2).to(tl.float32)
                r1 = (y1 * c1 - y2 * sn1).to(out_dtype)
                r2 = (y2 * c2 + y1 * sn2).to(out_dtype)
                if in_g0:
                    tl.store(K0_ptr + out_base + offs1, r1)
                    tl.store(K0_ptr + out_base + offs2, r2)
                else:
                    tl.store(K1_ptr + out_base + offs1, r1)
                    tl.store(K1_ptr + out_base + offs2, r2)
        else:
            h = head_slot - h_q - h_kv
            out_base = ((b * sg + pos) * h_kv + h) * D if IS_BSND else ((b * h_kv + h) * sg + pos) * D
            if t < 0:
                zeros = tl.zeros((HALF_D,), dtype=out_dtype)
                if in_g0:
                    tl.store(V0_ptr + out_base + offs1, zeros)
                    tl.store(V0_ptr + out_base + offs2, zeros)
                else:
                    tl.store(V1_ptr + out_base + offs1, zeros)
                    tl.store(V1_ptr + out_base + offs2, zeros)
            else:
                in_base = t * v_stride_t + h * D
                x1 = tl.load(V_RAW_ptr + in_base + offs1).to(tl.float32)
                x2 = tl.load(V_RAW_ptr + in_base + offs2).to(tl.float32)
                mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=0) * (1.0 / D) + eps_v
                rstd = tl.math.rsqrt(mean_sq)
                tl.store(RSTD_V_ptr + t * h_kv + h, rstd)
                v1 = (x1 * rstd).to(out_dtype)
                v2 = (x2 * rstd).to(out_dtype)
                if in_g0:
                    tl.store(V0_ptr + out_base + offs1, v1)
                    tl.store(V0_ptr + out_base + offs2, v2)
                else:
                    tl.store(V1_ptr + out_base + offs1, v1)
                    tl.store(V1_ptr + out_base + offs2, v2)

    @triton.jit(
        do_not_specialize=[
            "n_slots_0",
            "s0",
            "s1",
            "h_q",
            "h_kv",
            "q_stride_t",
            "k_stride_t",
            "v_stride_t",
            "cos_stride_t",
            "sin_stride_t",
        ]
    )
    def _qkv_norm_rope_scatter_bwd_kernel(
        DQ0_ptr,
        DK0_ptr,
        DV0_ptr,
        DQ1_ptr,
        DK1_ptr,
        DV1_ptr,
        Q_RAW_ptr,
        K_RAW_ptr,
        V_RAW_ptr,
        W_QN_ptr,
        W_KN_ptr,
        COS_ptr,
        SIN_ptr,
        RSTD_Q_ptr,
        RSTD_K_ptr,
        RSTD_V_ptr,
        FLAT2SLOT_ptr,
        DQ_RAW_ptr,
        DK_RAW_ptr,
        DV_RAW_ptr,
        DW_QN_PART_ptr,
        DW_KN_PART_ptr,
        n_slots_0,
        s0,
        s1,
        h_q,
        h_kv,
        q_stride_t,
        k_stride_t,
        v_stride_t,
        cos_stride_t,
        sin_stride_t,
        HALF_D: tl.constexpr,
        K_EQ_V: tl.constexpr,
        IS_BSND: tl.constexpr,
        N_PARTIALS: tl.constexpr,
    ):
        D: tl.constexpr = HALF_D * 2
        t = tl.program_id(0).to(tl.int64)
        head_slot = tl.program_id(1).to(tl.int64)
        slot = tl.load(FLAT2SLOT_ptr + t).to(tl.int64)
        in_g0 = slot < n_slots_0
        if in_g0:
            b = slot // s0
            pos = slot - b * s0
            sg = s0
        else:
            s1_idx = slot - n_slots_0
            b = s1_idx // s1
            pos = s1_idx - b * s1
            sg = s1

        offs1 = tl.arange(0, HALF_D)
        offs2 = HALF_D + offs1
        out_dtype = DQ_RAW_ptr.dtype.element_ty

        if head_slot < h_q:
            h = head_slot
            g_base = ((b * sg + pos) * h_q + h) * D if IS_BSND else ((b * h_q + h) * sg + pos) * D
            if in_g0:
                gq1 = tl.load(DQ0_ptr + g_base + offs1).to(tl.float32)
                gq2 = tl.load(DQ0_ptr + g_base + offs2).to(tl.float32)
            else:
                gq1 = tl.load(DQ1_ptr + g_base + offs1).to(tl.float32)
                gq2 = tl.load(DQ1_ptr + g_base + offs2).to(tl.float32)
            c1 = tl.load(COS_ptr + t * cos_stride_t + offs1).to(tl.float32)
            c2 = tl.load(COS_ptr + t * cos_stride_t + offs2).to(tl.float32)
            sn1 = tl.load(SIN_ptr + t * sin_stride_t + offs1).to(tl.float32)
            sn2 = tl.load(SIN_ptr + t * sin_stride_t + offs2).to(tl.float32)
            dy1 = gq1 * c1 + gq2 * sn2
            dy2 = gq2 * c2 - gq1 * sn1

            in_base = t * q_stride_t + h * D
            x1 = tl.load(Q_RAW_ptr + in_base + offs1).to(tl.float32)
            x2 = tl.load(Q_RAW_ptr + in_base + offs2).to(tl.float32)
            rstd = tl.load(RSTD_Q_ptr + t * h_q + h).to(tl.float32)
            w1 = tl.load(W_QN_ptr + offs1).to(tl.float32)
            w2 = tl.load(W_QN_ptr + offs2).to(tl.float32)
            xh1 = x1 * rstd
            xh2 = x2 * rstd
            gw1 = dy1 * w1
            gw2 = dy2 * w2
            dot = tl.sum(gw1 * xh1 + gw2 * xh2, axis=0) * (1.0 / D)
            dx1 = (rstd * (gw1 - xh1 * dot)).to(out_dtype)
            dx2 = (rstd * (gw2 - xh2 * dot)).to(out_dtype)
            raw_out = (t * h_q + h) * D
            tl.store(DQ_RAW_ptr + raw_out + offs1, dx1)
            tl.store(DQ_RAW_ptr + raw_out + offs2, dx2)

            part_row = (t * h_q + h) % N_PARTIALS
            tl.atomic_add(DW_QN_PART_ptr + part_row * D + offs1, dy1 * xh1)
            tl.atomic_add(DW_QN_PART_ptr + part_row * D + offs2, dy2 * xh2)
        elif head_slot < h_q + h_kv:
            h = head_slot - h_q
            g_base = ((b * sg + pos) * h_kv + h) * D if IS_BSND else ((b * h_kv + h) * sg + pos) * D
            if in_g0:
                gk1 = tl.load(DK0_ptr + g_base + offs1).to(tl.float32)
                gk2 = tl.load(DK0_ptr + g_base + offs2).to(tl.float32)
            else:
                gk1 = tl.load(DK1_ptr + g_base + offs1).to(tl.float32)
                gk2 = tl.load(DK1_ptr + g_base + offs2).to(tl.float32)
            c1 = tl.load(COS_ptr + t * cos_stride_t + offs1).to(tl.float32)
            c2 = tl.load(COS_ptr + t * cos_stride_t + offs2).to(tl.float32)
            sn1 = tl.load(SIN_ptr + t * sin_stride_t + offs1).to(tl.float32)
            sn2 = tl.load(SIN_ptr + t * sin_stride_t + offs2).to(tl.float32)
            dy1 = gk1 * c1 + gk2 * sn2
            dy2 = gk2 * c2 - gk1 * sn1

            in_base = t * k_stride_t + h * D
            x1 = tl.load(K_RAW_ptr + in_base + offs1).to(tl.float32)
            x2 = tl.load(K_RAW_ptr + in_base + offs2).to(tl.float32)
            rstd = tl.load(RSTD_K_ptr + t * h_kv + h).to(tl.float32)
            w1 = tl.load(W_KN_ptr + offs1).to(tl.float32)
            w2 = tl.load(W_KN_ptr + offs2).to(tl.float32)
            xh1 = x1 * rstd
            xh2 = x2 * rstd
            gw1 = dy1 * w1
            gw2 = dy2 * w2
            dot = tl.sum(gw1 * xh1 + gw2 * xh2, axis=0) * (1.0 / D)
            dx1_f = rstd * (gw1 - xh1 * dot)
            dx2_f = rstd * (gw2 - xh2 * dot)

            if K_EQ_V:
                if in_g0:
                    gv1 = tl.load(DV0_ptr + g_base + offs1).to(tl.float32)
                    gv2 = tl.load(DV0_ptr + g_base + offs2).to(tl.float32)
                else:
                    gv1 = tl.load(DV1_ptr + g_base + offs1).to(tl.float32)
                    gv2 = tl.load(DV1_ptr + g_base + offs2).to(tl.float32)
                dot_v = tl.sum(gv1 * xh1 + gv2 * xh2, axis=0) * (1.0 / D)
                dx1_f = dx1_f + rstd * (gv1 - xh1 * dot_v)
                dx2_f = dx2_f + rstd * (gv2 - xh2 * dot_v)

            raw_out = (t * h_kv + h) * D
            tl.store(DK_RAW_ptr + raw_out + offs1, dx1_f.to(out_dtype))
            tl.store(DK_RAW_ptr + raw_out + offs2, dx2_f.to(out_dtype))

            part_row = (t * h_kv + h) % N_PARTIALS
            tl.atomic_add(DW_KN_PART_ptr + part_row * D + offs1, dy1 * xh1)
            tl.atomic_add(DW_KN_PART_ptr + part_row * D + offs2, dy2 * xh2)
        else:
            h = head_slot - h_q - h_kv
            g_base = ((b * sg + pos) * h_kv + h) * D if IS_BSND else ((b * h_kv + h) * sg + pos) * D
            if in_g0:
                gv1 = tl.load(DV0_ptr + g_base + offs1).to(tl.float32)
                gv2 = tl.load(DV0_ptr + g_base + offs2).to(tl.float32)
            else:
                gv1 = tl.load(DV1_ptr + g_base + offs1).to(tl.float32)
                gv2 = tl.load(DV1_ptr + g_base + offs2).to(tl.float32)
            in_base = t * v_stride_t + h * D
            x1 = tl.load(V_RAW_ptr + in_base + offs1).to(tl.float32)
            x2 = tl.load(V_RAW_ptr + in_base + offs2).to(tl.float32)
            rstd = tl.load(RSTD_V_ptr + t * h_kv + h).to(tl.float32)
            xh1 = x1 * rstd
            xh2 = x2 * rstd
            dot_v = tl.sum(gv1 * xh1 + gv2 * xh2, axis=0) * (1.0 / D)
            dx1 = (rstd * (gv1 - xh1 * dot_v)).to(out_dtype)
            dx2 = (rstd * (gv2 - xh2 * dot_v)).to(out_dtype)
            raw_out = (t * h_kv + h) * D
            tl.store(DV_RAW_ptr + raw_out + offs1, dx1)
            tl.store(DV_RAW_ptr + raw_out + offs2, dx2)

    @triton.jit(do_not_specialize=["n_slots_0", "s0", "s1", "h_q"])
    def _gather_two_group_fwd_kernel(
        O0_ptr,
        O1_ptr,
        FLAT2SLOT_ptr,
        OUT_FLAT_ptr,
        n_slots_0,
        s0,
        s1,
        h_q,
        HEAD_D: tl.constexpr,
        IS_BSND: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        slot = tl.load(FLAT2SLOT_ptr + t).to(tl.int64)
        in_g0 = slot < n_slots_0
        if in_g0:
            b = slot // s0
            pos = slot - b * s0
            sg = s0
        else:
            s1_idx = slot - n_slots_0
            b = s1_idx // s1
            pos = s1_idx - b * s1
            sg = s1

        offs = tl.arange(0, HEAD_D)
        src_base = ((b * sg + pos) * h_q + h) * HEAD_D if IS_BSND else ((b * h_q + h) * sg + pos) * HEAD_D
        if in_g0:  # noqa: SIM108 - Triton scf.if guards pointer loads per group
            vals = tl.load(O0_ptr + src_base + offs)
        else:
            vals = tl.load(O1_ptr + src_base + offs)
        dst_base = (t * h_q + h) * HEAD_D
        tl.store(OUT_FLAT_ptr + dst_base + offs, vals)

    @triton.jit(do_not_specialize=["n_slots_0", "s0", "s1", "h_q"])
    def _scatter_two_group_bwd_kernel(
        DO_FLAT_ptr,
        SLOT2FLAT_0_ptr,
        SLOT2FLAT_1_ptr,
        DO0_ptr,
        DO1_ptr,
        n_slots_0,
        s0,
        s1,
        h_q,
        HEAD_D: tl.constexpr,
        IS_BSND: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        in_g0 = slot < n_slots_0
        if in_g0:
            t = tl.load(SLOT2FLAT_0_ptr + slot).to(tl.int64)
            b = slot // s0
            pos = slot - b * s0
            sg = s0
        else:
            s1_idx = slot - n_slots_0
            t = tl.load(SLOT2FLAT_1_ptr + s1_idx).to(tl.int64)
            b = s1_idx // s1
            pos = s1_idx - b * s1
            sg = s1

        offs = tl.arange(0, HEAD_D)
        dst_base = ((b * sg + pos) * h_q + h) * HEAD_D if IS_BSND else ((b * h_q + h) * sg + pos) * HEAD_D
        if t < 0:
            vals = tl.zeros((HEAD_D,), dtype=DO0_ptr.dtype.element_ty)
        else:
            vals = tl.load(DO_FLAT_ptr + (t * h_q + h) * HEAD_D + offs)
        if in_g0:
            tl.store(DO0_ptr + dst_base + offs, vals)
        else:
            tl.store(DO1_ptr + dst_base + offs, vals)


class _QKVNormRopeScatterTwoGroup(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor | None,
        w_qn: torch.Tensor,
        w_kn: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_to_flat_0: torch.Tensor,
        slot_to_flat_1: torch.Tensor,
        flat_to_slot: torch.Tensor,
        eps_q: float,
        eps_k: float,
        eps_v: float,
        b0: int,
        s0: int,
        b1: int,
        s1: int,
        is_bsnd: bool,
    ):
        t_real, h_q, d = q_raw.shape
        h_kv = k_raw.shape[1]
        k_eq_v = v_raw is None
        half_d = d // 2
        n_slots_0 = b0 * s0
        n_slots_1 = b1 * s1
        n_slots_tot = n_slots_0 + n_slots_1
        device = q_raw.device
        dtype = q_raw.dtype

        q_raw_c = q_raw.contiguous()
        k_raw_c = k_raw.contiguous()
        v_raw_c = k_raw_c if k_eq_v else v_raw.contiguous()
        w_qn_c = w_qn.contiguous()
        w_kn_c = w_kn.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()

        q0_shape = (b0, s0, h_q, d) if is_bsnd else (b0, h_q, s0, d)
        kv0_shape = (b0, s0, h_kv, d) if is_bsnd else (b0, h_kv, s0, d)
        q0 = torch.empty(q0_shape, device=device, dtype=dtype)
        k0 = torch.empty(kv0_shape, device=device, dtype=dtype)
        v0 = torch.empty(kv0_shape, device=device, dtype=dtype)
        if b1 > 0:
            q1_shape = (b1, s1, h_q, d) if is_bsnd else (b1, h_q, s1, d)
            kv1_shape = (b1, s1, h_kv, d) if is_bsnd else (b1, h_kv, s1, d)
            q1 = torch.empty(q1_shape, device=device, dtype=dtype)
            k1 = torch.empty(kv1_shape, device=device, dtype=dtype)
            v1 = torch.empty(kv1_shape, device=device, dtype=dtype)
        else:
            q1 = torch.empty((0,), device=device, dtype=dtype)
            k1 = torch.empty((0,), device=device, dtype=dtype)
            v1 = torch.empty((0,), device=device, dtype=dtype)

        rstd_q = torch.empty((t_real, h_q), device=device, dtype=torch.float32)
        rstd_k = torch.empty((t_real, h_kv), device=device, dtype=torch.float32)
        rstd_v = torch.empty((0,) if k_eq_v else (t_real, h_kv), device=device, dtype=torch.float32)

        n_head_slots = h_q + h_kv + (0 if k_eq_v else h_kv)
        _qkv_norm_rope_scatter_fwd_kernel[(n_slots_tot, n_head_slots)](
            q_raw_c,
            k_raw_c,
            v_raw_c,
            w_qn_c,
            w_kn_c,
            cos_c,
            sin_c,
            slot_to_flat_0,
            slot_to_flat_1 if b1 > 0 else slot_to_flat_0,
            q0,
            k0,
            v0,
            q1 if b1 > 0 else q0,
            k1 if b1 > 0 else k0,
            v1 if b1 > 0 else v0,
            rstd_q,
            rstd_k,
            rstd_v if not k_eq_v else rstd_k,
            n_slots_0,
            s0,
            max(s1, 1),
            h_q,
            h_kv,
            q_raw_c.stride(0),
            k_raw_c.stride(0),
            v_raw_c.stride(0),
            cos_c.stride(0),
            sin_c.stride(0),
            float(eps_q),
            float(eps_k),
            float(eps_v),
            HALF_D=half_d,
            K_EQ_V=k_eq_v,
            IS_BSND=is_bsnd,
            num_warps=_num_warps_for_half_d(half_d),
        )
        ctx.save_for_backward(
            q_raw_c,
            k_raw_c,
            None if k_eq_v else v_raw_c,
            w_qn_c,
            w_kn_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k,
            None if k_eq_v else rstd_v,
            flat_to_slot,
        )
        ctx.meta = (b0, s0, b1, max(s1, 1), h_q, h_kv, d, k_eq_v, is_bsnd, b1 > 0)
        return q0, k0, v0, q1, k1, v1

    @staticmethod
    def backward(ctx, dq0, dk0, dv0, dq1, dk1, dv1):
        (
            q_raw_c,
            k_raw_c,
            v_raw_c,
            w_qn_c,
            w_kn_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k,
            rstd_v,
            flat_to_slot,
        ) = ctx.saved_tensors
        b0, s0, b1, s1_safe, h_q, h_kv, d, k_eq_v, is_bsnd, has_g1 = ctx.meta
        n_slots_0 = b0 * s0
        t_real = q_raw_c.shape[0]
        half_d = d // 2
        device = q_raw_c.device
        dtype = q_raw_c.dtype

        q0_shape = (b0, s0, h_q, d) if is_bsnd else (b0, h_q, s0, d)
        kv0_shape = (b0, s0, h_kv, d) if is_bsnd else (b0, h_kv, s0, d)
        dq0_c = torch.zeros(q0_shape, device=device, dtype=dtype) if dq0 is None else dq0.contiguous()
        dk0_c = torch.zeros(kv0_shape, device=device, dtype=dtype) if dk0 is None else dk0.contiguous()
        dv0_c = torch.zeros(kv0_shape, device=device, dtype=dtype) if dv0 is None else dv0.contiguous()
        if has_g1:
            q1_shape = (b1, s1_safe, h_q, d) if is_bsnd else (b1, h_q, s1_safe, d)
            kv1_shape = (b1, s1_safe, h_kv, d) if is_bsnd else (b1, h_kv, s1_safe, d)
            dq1_c = torch.zeros(q1_shape, device=device, dtype=dtype) if dq1 is None else dq1.contiguous()
            dk1_c = torch.zeros(kv1_shape, device=device, dtype=dtype) if dk1 is None else dk1.contiguous()
            dv1_c = torch.zeros(kv1_shape, device=device, dtype=dtype) if dv1 is None else dv1.contiguous()
        else:
            dq1_c, dk1_c, dv1_c = dq0_c, dk0_c, dv0_c

        dq_raw = torch.empty((t_real, h_q, d), device=device, dtype=dtype)
        dk_raw = torch.empty((t_real, h_kv, d), device=device, dtype=dtype)
        dv_raw = None if k_eq_v else torch.empty((t_real, h_kv, d), device=device, dtype=dtype)
        dw_qn_part = torch.zeros((_DW_PARTIAL_ROWS, d), device=device, dtype=torch.float32)
        dw_kn_part = torch.zeros((_DW_PARTIAL_ROWS, d), device=device, dtype=torch.float32)

        n_head_slots = h_q + h_kv + (0 if k_eq_v else h_kv)
        _qkv_norm_rope_scatter_bwd_kernel[(t_real, n_head_slots)](
            dq0_c,
            dk0_c,
            dv0_c,
            dq1_c,
            dk1_c,
            dv1_c,
            q_raw_c,
            k_raw_c,
            k_raw_c if k_eq_v else v_raw_c,
            w_qn_c,
            w_kn_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k,
            rstd_k if k_eq_v else rstd_v,
            flat_to_slot,
            dq_raw,
            dk_raw,
            dk_raw if k_eq_v else dv_raw,
            dw_qn_part,
            dw_kn_part,
            n_slots_0,
            s0,
            s1_safe,
            h_q,
            h_kv,
            q_raw_c.stride(0),
            k_raw_c.stride(0),
            k_raw_c.stride(0) if k_eq_v else v_raw_c.stride(0),
            cos_c.stride(0),
            sin_c.stride(0),
            HALF_D=half_d,
            K_EQ_V=k_eq_v,
            IS_BSND=is_bsnd,
            N_PARTIALS=_DW_PARTIAL_ROWS,
            num_warps=_num_warps_for_half_d(half_d),
        )
        dw_qn = dw_qn_part.sum(dim=0).to(w_qn_c.dtype) if ctx.needs_input_grad[3] else None
        dw_kn = dw_kn_part.sum(dim=0).to(w_kn_c.dtype) if ctx.needs_input_grad[4] else None
        return (
            dq_raw if ctx.needs_input_grad[0] else None,
            dk_raw if ctx.needs_input_grad[1] else None,
            dv_raw if (not k_eq_v and ctx.needs_input_grad[2]) else None,
            dw_qn,
            dw_kn,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _GatherTwoGroupOutput(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        o0: torch.Tensor,
        o1: torch.Tensor,
        slot_to_flat_0: torch.Tensor,
        slot_to_flat_1: torch.Tensor,
        flat_to_slot: torch.Tensor,
        b0: int,
        s0: int,
        b1: int,
        s1: int,
        t_real: int,
        is_bsnd: bool,
    ) -> torch.Tensor:
        h_q = o0.shape[2] if is_bsnd else o0.shape[1]
        d = o0.shape[3]
        o0_c = o0.contiguous()
        o1_c = o1.contiguous() if b1 > 0 else o0_c
        out_flat = torch.empty((t_real, h_q * d), device=o0.device, dtype=o0.dtype)
        _gather_two_group_fwd_kernel[(t_real, h_q)](
            o0_c,
            o1_c,
            flat_to_slot,
            out_flat,
            b0 * s0,
            s0,
            max(s1, 1),
            h_q,
            HEAD_D=d,
            IS_BSND=is_bsnd,
            num_warps=_num_warps_for_half_d(d // 2),
        )
        ctx.save_for_backward(slot_to_flat_0, slot_to_flat_1)
        ctx.meta = (b0, s0, b1, s1, h_q, d, is_bsnd)
        return out_flat

    @staticmethod
    def backward(ctx, do_flat: torch.Tensor):
        slot_to_flat_0, slot_to_flat_1 = ctx.saved_tensors
        b0, s0, b1, s1, h_q, d, is_bsnd = ctx.meta
        n_slots_0 = b0 * s0
        n_slots_tot = n_slots_0 + b1 * s1
        do_flat_c = do_flat.contiguous()
        o0_shape = (b0, s0, h_q, d) if is_bsnd else (b0, h_q, s0, d)
        do0 = torch.empty(o0_shape, device=do_flat.device, dtype=do_flat.dtype)
        if b1 > 0:
            o1_shape = (b1, s1, h_q, d) if is_bsnd else (b1, h_q, s1, d)
            do1 = torch.empty(o1_shape, device=do_flat.device, dtype=do_flat.dtype)
        else:
            do1 = torch.empty((0,), device=do_flat.device, dtype=do_flat.dtype)
        _scatter_two_group_bwd_kernel[(n_slots_tot, h_q)](
            do_flat_c,
            slot_to_flat_0,
            slot_to_flat_1 if b1 > 0 else slot_to_flat_0,
            do0,
            do1 if b1 > 0 else do0,
            n_slots_0,
            s0,
            max(s1, 1),
            h_q,
            HEAD_D=d,
            IS_BSND=is_bsnd,
            num_warps=_num_warps_for_half_d(d // 2),
        )
        return do0, do1 if b1 > 0 else None, None, None, None, None, None, None, None, None, None


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _scatter_flat_to_group_eager(
    x: torch.Tensor,
    b: int,
    s: int,
    slot_to_flat: torch.Tensor,
    *,
    is_bsnd: bool,
) -> torch.Tensor:
    """Place flat ``[T_real, H, D]`` rows into a zero-padded group tensor in ``BSND`` or ``BNSD`` layout."""
    h, d = x.shape[1], x.shape[2]
    n_slots = b * s
    buf = x.new_zeros((n_slots, h, d))
    valid_slots = slot_to_flat >= 0
    if bool(valid_slots.any()):
        src_idx = slot_to_flat[valid_slots].long()
        dst_idx = valid_slots.nonzero(as_tuple=True)[0]
        buf = buf.index_copy(0, dst_idx, x.index_select(0, src_idx))
    buf = buf.view(b, s, h, d)
    return buf if is_bsnd else buf.transpose(1, 2).contiguous()


def qkv_norm_rope_scatter_two_group(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor | None,
    w_qn: torch.Tensor,
    w_kn: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    eps_q: float,
    eps_k: float,
    eps_v: float,
    b0: int,
    s0: int,
    b1: int,
    s1: int,
    slot_to_flat_0: torch.Tensor,
    slot_to_flat_1: torch.Tensor,
    flat_to_slot: torch.Tensor,
    is_bsnd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused Q/K/V RMSNorm + RoPE + zero-padded scatter into one or two rectangular attention groups."""
    d = q_raw.shape[-1]
    if _can_use_triton(q_raw, d):
        q0, k0, v0, q1, k1, v1 = _QKVNormRopeScatterTwoGroup.apply(
            q_raw,
            k_raw,
            v_raw,
            w_qn,
            w_kn,
            cos,
            sin,
            slot_to_flat_0,
            slot_to_flat_1,
            flat_to_slot,
            eps_q,
            eps_k,
            eps_v,
            b0,
            s0,
            b1,
            s1,
            is_bsnd,
        )
        if b1 == 0:
            return q0, k0, v0, None, None, None
        return q0, k0, v0, q1, k1, v1

    # Exact PyTorch fallback (CPU or non-power-of-2 head_dim).
    q_normed = (F.rms_norm(q_raw.float(), (d,), w_qn.float(), eps_q)).to(q_raw.dtype)
    k_normed = (F.rms_norm(k_raw.float(), (d,), w_kn.float(), eps_k)).to(k_raw.dtype)
    v_src = k_raw if v_raw is None else v_raw
    v_normed = F.rms_norm(v_src.float(), (d,), None, eps_v).to(v_src.dtype)
    cos_u = cos.unsqueeze(1).to(q_raw.dtype)
    sin_u = sin.unsqueeze(1).to(q_raw.dtype)
    q_rot = (q_normed * cos_u) + (_rotate_half(q_normed) * sin_u)
    k_rot = (k_normed * cos_u) + (_rotate_half(k_normed) * sin_u)

    q0 = _scatter_flat_to_group_eager(q_rot, b0, s0, slot_to_flat_0, is_bsnd=is_bsnd)
    k0 = _scatter_flat_to_group_eager(k_rot, b0, s0, slot_to_flat_0, is_bsnd=is_bsnd)
    v0 = _scatter_flat_to_group_eager(v_normed, b0, s0, slot_to_flat_0, is_bsnd=is_bsnd)
    if b1 == 0:
        return q0, k0, v0, None, None, None
    q1 = _scatter_flat_to_group_eager(q_rot, b1, s1, slot_to_flat_1, is_bsnd=is_bsnd)
    k1 = _scatter_flat_to_group_eager(k_rot, b1, s1, slot_to_flat_1, is_bsnd=is_bsnd)
    v1 = _scatter_flat_to_group_eager(v_normed, b1, s1, slot_to_flat_1, is_bsnd=is_bsnd)
    return q0, k0, v0, q1, k1, v1


def gather_two_group_output(
    o0: torch.Tensor,
    o1: torch.Tensor | None,
    *,
    b0: int,
    s0: int,
    b1: int,
    s1: int,
    slot_to_flat_0: torch.Tensor,
    slot_to_flat_1: torch.Tensor,
    flat_to_slot: torch.Tensor,
    t_real: int,
    is_bsnd: bool,
) -> torch.Tensor:
    """Gather real-token attention outputs from one or two rectangular groups into flat ``[T_real, H_q * D]``.
    In backward, pad slots receive exact ``0.0`` upstream gradients."""
    d = o0.shape[-1]
    if _can_use_triton(o0, d):
        o1_arg = o1 if (b1 > 0 and o1 is not None) else o0.new_empty((0,))
        return _GatherTwoGroupOutput.apply(
            o0, o1_arg, slot_to_flat_0, slot_to_flat_1, flat_to_slot, b0, s0, b1, s1, t_real, is_bsnd
        )

    # Exact PyTorch fallback (CPU or non-power-of-2 head_dim).
    h_q = o0.shape[2] if is_bsnd else o0.shape[1]
    o0_flat = (o0 if is_bsnd else o0.transpose(1, 2)).reshape(b0 * s0, h_q * d)
    if b1 > 0 and o1 is not None:
        o1_flat = (o1 if is_bsnd else o1.transpose(1, 2)).reshape(b1 * s1, h_q * d)
        combined = torch.cat([o0_flat, o1_flat], dim=0)
    else:
        combined = o0_flat
    return combined.index_select(0, flat_to_slot.long())


def _block_window_scores(
    rows: torch.Tensor,
    keys: torch.Tensor,
    start: int,
    k_lo: int,
    scale: float,
    window: int,
) -> torch.Tensor:
    """fp32 attention scores for query rows ``start .. start + n - 1`` against keys ``k_lo .. start + n - 1``."""
    count, group, n, dim = rows.shape
    k_len = keys.shape[1]
    scores = bmm_fp32(rows.reshape(count, group * n, dim), keys.transpose(1, 2))
    if scale != 1.0:
        scores.mul_(scale)
    s_view = scores.view(count, group, n, k_len)
    # Causal upper triangle on trailing [n, n] diagonal block.
    future = torch.ones((n, n), dtype=torch.bool, device=rows.device).triu(1)
    s_view[..., start - k_lo :].masked_fill_(future, float("-inf"))
    # Sliding-window lower triangle on leading block when keys before (q - window + 1) are present.
    if window > 0 and (start + n - 1) - k_lo >= window:
        q_pos = torch.arange(start, start + n, device=rows.device)[:, None]
        k_pos = torch.arange(k_lo, k_lo + k_len, device=rows.device)[None, :]
        s_view.masked_fill_((q_pos - k_pos) >= window, float("-inf"))
    return scores


class _BlockWindowAttentionBNSD(torch.autograd.Function):
    """L2-tiled causal or causal-sliding attention directly on BNSD tensors (no KV repeat, no dense [S, S] mask,
    no trailing transpose copy). Matches ``_BlockCausalAttention`` numerics and extends it with sliding windows."""

    @staticmethod
    def forward(
        ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float, window: int
    ) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        eff_w = window if (window > 0 and seq > window) else 0
        eff_k = min(seq, eff_w + 128) if eff_w > 0 else seq
        block = min(seq, max(_BLOCK_ATTN_MIN_ROWS, _BLOCK_ATTN_SCORES // max(batch * heads * eff_k, 1)))
        grouped = query.view(batch * kv_heads, group, seq, dim)
        key_v = key.view(batch * kv_heads, seq, dim)
        val_v = value.view(batch * kv_heads, seq, dim)
        out = torch.empty_like(grouped)
        log_z = torch.empty((batch * kv_heads, group, seq), dtype=torch.float32, device=query.device)
        for start in range(0, seq, block):
            stop = min(start + block, seq)
            k_lo = max(0, start - (eff_w - 1)) if eff_w > 0 else 0
            scores = _block_window_scores(grouped[:, :, start:stop], key_v[:, k_lo:stop], start, k_lo, scale, eff_w)
            block_log_z = torch.logsumexp(scores, dim=-1)
            probs = scores.sub_(block_log_z.unsqueeze(-1)).exp_().to(value.dtype)
            out[:, :, start:stop] = torch.bmm(probs, val_v[:, k_lo:stop]).view(-1, group, stop - start, dim)
            log_z[:, :, start:stop] = block_log_z.view(-1, group, stop - start)
        ctx.save_for_backward(query, key, value, log_z)
        ctx.scale = scale
        ctx.block = block
        ctx.eff_w = eff_w
        return out.view(batch, heads, seq, dim)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, log_z = ctx.saved_tensors
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        count = batch * kv_heads
        group = heads // kv_heads
        eff_w = ctx.eff_w
        grouped = query.view(count, group, seq, dim)
        key_v = key.view(count, seq, dim)
        val_v = value.view(count, seq, dim)
        grad_g = grad.contiguous().view(count, group, seq, dim)
        grad_query = torch.empty_like(grouped)
        grad_key = torch.zeros((count, seq, dim), dtype=torch.float32, device=key.device)
        grad_value = torch.zeros((count, seq, dim), dtype=torch.float32, device=value.device)
        for start in range(0, seq, ctx.block):
            stop = min(start + ctx.block, seq)
            k_lo = max(0, start - (eff_w - 1)) if eff_w > 0 else 0
            rows = grouped[:, :, start:stop]
            grad_rows = grad_g[:, :, start:stop].reshape(count, -1, dim)
            scores = _block_window_scores(rows, key_v[:, k_lo:stop], start, k_lo, ctx.scale, eff_w)
            probs = scores.sub_(log_z[:, :, start:stop].reshape(count, -1, 1)).exp_()
            bmm_fp32(probs.to(value.dtype).transpose(1, 2), grad_rows, out=grad_value[:, k_lo:stop])
            grad_probs = bmm_fp32(grad_rows, val_v[:, k_lo:stop].transpose(1, 2))
            # Center the softmax derivative with exact fp32 delta = sum(P * dP), not BF16-rounded out.
            grad_scores = torch._softmax_backward_data(grad_probs, probs, -1, probs.dtype)
            if ctx.scale != 1.0:
                grad_scores.mul_(ctx.scale)
            grad_scores = grad_scores.to(query.dtype)
            grad_query[:, :, start:stop] = torch.bmm(grad_scores, key_v[:, k_lo:stop]).view(
                count, group, stop - start, dim
            )
            bmm_fp32(grad_scores.transpose(1, 2), rows.reshape(count, -1, dim), out=grad_key[:, k_lo:stop])
        grad_key = grad_key.to(key.dtype).view(batch, -1, seq, dim)
        grad_value = grad_value.to(value.dtype).view(batch, -1, seq, dim)
        return grad_query.view(batch, heads, seq, dim), grad_key, grad_value, None, None


def block_window_attention_bnsd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    window: int = 0,
) -> torch.Tensor:
    """L2-tiled causal or sliding-window attention directly on ``BNSD`` tensors, returning ``BNSD``."""
    query, key, value = to_autocast_dtype(query, key, value)
    with torch.autocast(query.device.type, enabled=False):
        return _BlockWindowAttentionBNSD.apply(query.contiguous(), key.contiguous(), value.contiguous(), scale, window)


def warm_two_group_sdpa_kernels(
    device: torch.device,
    dtype: torch.dtype,
    layouts: set[tuple[int, bool, bool]],
) -> None:
    """Precompile the two-group Triton scatter/gather kernels once before step 1 for each ``(head_dim, k_eq_v, is_bsnd)``
    layout the model uses so no rank compiles a kernel mid-run."""
    if triton is None or device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    for head_dim, k_eq_v, is_bsnd in sorted(layouts):
        if not (16 <= head_dim <= 1024 and _is_power_of_two(head_dim)):
            continue
        sig = (dev_idx, head_dim, dtype, k_eq_v, is_bsnd)
        if sig in _warmed_two_group_sigs:
            continue
        t_real = 4
        h_q, h_kv = 2, 1
        q_raw = torch.zeros((t_real, h_q, head_dim), device=device, dtype=dtype, requires_grad=True)
        k_raw = torch.zeros((t_real, h_kv, head_dim), device=device, dtype=dtype, requires_grad=True)
        v_raw = (
            None if k_eq_v else torch.zeros((t_real, h_kv, head_dim), device=device, dtype=dtype, requires_grad=True)
        )
        w_qn = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
        w_kn = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((t_real, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((t_real, head_dim), device=device, dtype=dtype)
        slot_to_flat_0 = torch.tensor([0, 1, -1, 2], device=device, dtype=torch.int32)
        slot_to_flat_1 = torch.tensor([3, -1], device=device, dtype=torch.int32)
        flat_to_slot = torch.tensor([0, 1, 3, 4], device=device, dtype=torch.int32)
        with torch.enable_grad():
            q0, k0, v0, q1, k1, v1 = qkv_norm_rope_scatter_two_group(
                q_raw,
                k_raw,
                v_raw,
                w_qn,
                w_kn,
                cos,
                sin,
                eps_q=1e-6,
                eps_k=1e-6,
                eps_v=1e-6,
                b0=2,
                s0=2,
                b1=1,
                s1=2,
                slot_to_flat_0=slot_to_flat_0,
                slot_to_flat_1=slot_to_flat_1,
                flat_to_slot=flat_to_slot,
                is_bsnd=is_bsnd,
            )
            assert q1 is not None and k1 is not None and v1 is not None
            out_flat = gather_two_group_output(
                q0,
                q1,
                b0=2,
                s0=2,
                b1=1,
                s1=2,
                slot_to_flat_0=slot_to_flat_0,
                slot_to_flat_1=slot_to_flat_1,
                flat_to_slot=flat_to_slot,
                t_real=t_real,
                is_bsnd=is_bsnd,
            )
            loss = out_flat.sum() + k0.sum() + v0.sum() + k1.sum() + v1.sum()
            loss.backward()
        _warmed_two_group_sigs.add(sig)
