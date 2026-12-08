"""Fused Triton forward/backward kernels for Bipolar Soft-Reset Two-Timescale Pulse LIF."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


class _SurrogateSpike(torch.autograd.Function):
    """Heaviside step forward with fast-sigmoid surrogate gradient backward."""

    slope: float = 8.0

    @staticmethod
    def forward(ctx, u: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(u)
        return (u >= 0.0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (u,) = ctx.saved_tensors
        surr = 1.0 / (1.0 + _SurrogateSpike.slope * u.abs()).pow(2)
        return grad_output * surr


def bipolar_pulse_lif_reference(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay_fast: torch.Tensor,
    decay_slow: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    beta_slow: torch.Tensor,
    v_init: torch.Tensor,
    m_init: torch.Tensor,
    p_hist_init: torch.Tensor,
    bf16_dot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for Bipolar Soft-Reset Two-Timescale Numerical-Pulse LIF.

    Args:
        u: (B, T, G, N)
        W_rec: (G, N, N)
        decay_fast: (G, N)
        decay_slow: (G, N)
        thresh: (G, N)
        alpha: (G, 4, N)
        beta_slow: (G, N)
        v_init: (B, G, N)
        m_init: (B, G, N)
        p_hist_init: (B, 4, G, N) ordered [p_{-1}, p_{-2}, p_{-3}, p_{-4}]
    Returns:
        P: (B, T, G, N)
        v_final: (B, G, N)
        m_final: (B, G, N)
        p_hist_final: (B, 4, G, N)
    """
    seq_len = u.shape[1]
    w_rec_op = W_rec.float().bfloat16().float() if bf16_dot else W_rec.float()
    df = decay_fast.float().unsqueeze(0)
    ds = decay_slow.float().unsqueeze(0)
    th = thresh.float().unsqueeze(0)
    bs = beta_slow.float().unsqueeze(0)
    a0 = alpha[:, 0, :].float().unsqueeze(0)
    a1 = alpha[:, 1, :].float().unsqueeze(0)
    a2 = alpha[:, 2, :].float().unsqueeze(0)
    a3 = alpha[:, 3, :].float().unsqueeze(0)

    v = v_init.float()
    m = m_init.float()
    p0 = p_hist_init[:, 0].float()
    p1 = p_hist_init[:, 1].float()
    p2 = p_hist_init[:, 2].float()
    p3 = p_hist_init[:, 3].float()

    p_list: list[torch.Tensor] = []
    for t in range(seq_len):
        p_del = a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3
        p_del_op = p_del.bfloat16().float() if bf16_dot else p_del
        rec = torch.einsum("bgn,gmn->bgm", p_del_op, w_rec_op)
        x_in = u[:, t].float() + rec
        m = m * ds + (1.0 - ds) * x_in
        v_pre = v * df + x_in + bs * m
        s_pos = _SurrogateSpike.apply(v_pre - th)
        s_neg = _SurrogateSpike.apply(-v_pre - th)
        s_any = s_pos + s_neg
        p_t = s_any * v_pre
        v = v_pre - (s_pos.detach() - s_neg.detach()) * th
        p_list.append(p_t)
        p3, p2, p1, p0 = p2, p1, p0, p_t

    p_out = torch.stack(p_list, dim=1)
    p_hist_final = torch.stack([p0, p1, p2, p3], dim=1)
    return p_out, v, m, p_hist_final


@triton.jit
def _bipolar_pulse_fwd_kernel(
    U_ptr,
    W_rec_T_ptr,
    DecayFast_ptr,
    DecaySlow_ptr,
    Thresh_ptr,
    Alpha_ptr,
    BetaSlow_ptr,
    Vinit_ptr,
    Minit_ptr,
    PhistInit_ptr,
    P_ptr,
    Vpre_ptr,
    Mhist_ptr,
    Xin_ptr,
    Vfinal_ptr,
    Mfinal_ptr,
    PhistFinal_ptr,
    B: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    stride_ub: tl.constexpr,
    stride_ut: tl.constexpr,
    stride_ug: tl.constexpr,
    stride_wg: tl.constexpr,
    stride_wrow: tl.constexpr,
    stride_dg: tl.constexpr,
    stride_ag: tl.constexpr,
    stride_ad: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vg: tl.constexpr,
    stride_phb: tl.constexpr,
    stride_phk: tl.constexpr,
    stride_phg: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_n = tl.arange(0, BLOCK_N)
    b_mask = offs_b < B

    g_d_base = pid_g * stride_dg + offs_n
    d_fast = tl.load(DecayFast_ptr + g_d_base).to(tl.float32)[None, :]
    d_slow = tl.load(DecaySlow_ptr + g_d_base).to(tl.float32)[None, :]
    thresh = tl.load(Thresh_ptr + g_d_base).to(tl.float32)[None, :]
    beta_slow = tl.load(BetaSlow_ptr + g_d_base).to(tl.float32)[None, :]

    g_a_base = pid_g * stride_ag + offs_n
    a0 = tl.load(Alpha_ptr + g_a_base + 0 * stride_ad).to(tl.float32)[None, :]
    a1 = tl.load(Alpha_ptr + g_a_base + 1 * stride_ad).to(tl.float32)[None, :]
    a2 = tl.load(Alpha_ptr + g_a_base + 2 * stride_ad).to(tl.float32)[None, :]
    a3 = tl.load(Alpha_ptr + g_a_base + 3 * stride_ad).to(tl.float32)[None, :]

    w_ptrs = (
        W_rec_T_ptr
        + pid_g * stride_wg
        + offs_n[:, None] * stride_wrow
        + offs_n[None, :]
    )
    w_rec_t = tl.load(w_ptrs).to(tl.bfloat16)

    vm_offs = offs_b[:, None] * stride_vb + pid_g * stride_vg + offs_n[None, :]
    v = tl.load(Vinit_ptr + vm_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
    m = tl.load(Minit_ptr + vm_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)

    ph_base = offs_b[:, None] * stride_phb + pid_g * stride_phg + offs_n[None, :]
    p0 = tl.load(PhistInit_ptr + ph_base + 0 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)
    p1 = tl.load(PhistInit_ptr + ph_base + 1 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)
    p2 = tl.load(PhistInit_ptr + ph_base + 2 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)
    p3 = tl.load(PhistInit_ptr + ph_base + 3 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)

    base_bt_offs = offs_b[:, None] * stride_ub + pid_g * stride_ug + offs_n[None, :]

    for t in range(T):
        t_offs = base_bt_offs + t * stride_ut
        u_t = tl.load(U_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)

        p_del = a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3
        rec = tl.dot(p_del.to(tl.bfloat16), w_rec_t, out_dtype=tl.float32)
        x_in = u_t + rec

        m = m * d_slow + (1.0 - d_slow) * x_in
        v_pre = v * d_fast + x_in + beta_slow * m

        s_pos = tl.where(v_pre >= thresh, 1.0, 0.0)
        s_neg = tl.where(v_pre <= -thresh, 1.0, 0.0)
        s_any = s_pos + s_neg
        p_t = s_any * v_pre
        v = v_pre - (s_pos - s_neg) * thresh

        tl.store(P_ptr + t_offs, p_t, mask=b_mask[:, None])
        tl.store(Vpre_ptr + t_offs, v_pre, mask=b_mask[:, None])
        tl.store(Mhist_ptr + t_offs, m, mask=b_mask[:, None])
        tl.store(Xin_ptr + t_offs, x_in, mask=b_mask[:, None])

        p3 = p2
        p2 = p1
        p1 = p0
        p0 = p_t

    tl.store(Vfinal_ptr + vm_offs, v, mask=b_mask[:, None])
    tl.store(Mfinal_ptr + vm_offs, m, mask=b_mask[:, None])
    tl.store(PhistFinal_ptr + ph_base + 0 * stride_phk, p0, mask=b_mask[:, None])
    tl.store(PhistFinal_ptr + ph_base + 1 * stride_phk, p1, mask=b_mask[:, None])
    tl.store(PhistFinal_ptr + ph_base + 2 * stride_phk, p2, mask=b_mask[:, None])
    tl.store(PhistFinal_ptr + ph_base + 3 * stride_phk, p3, mask=b_mask[:, None])


@triton.jit
def _bipolar_pulse_bwd_kernel(
    GradP_ptr,
    GradVfinal_ptr,
    GradMfinal_ptr,
    P_ptr,
    Vpre_ptr,
    Mhist_ptr,
    Xin_ptr,
    Vinit_ptr,
    Minit_ptr,
    PhistInit_ptr,
    W_rec_ptr,
    DecayFast_ptr,
    DecaySlow_ptr,
    Thresh_ptr,
    Alpha_ptr,
    BetaSlow_ptr,
    GradU_ptr,
    GradVinit_ptr,
    GradMinit_ptr,
    GradPhistInit_ptr,
    PartialGDf_ptr,
    PartialGDs_ptr,
    PartialGTh_ptr,
    PartialGBeta_ptr,
    PartialGAlpha_ptr,
    B: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    stride_ub: tl.constexpr,
    stride_ut: tl.constexpr,
    stride_ug: tl.constexpr,
    stride_wg: tl.constexpr,
    stride_wrow: tl.constexpr,
    stride_dg: tl.constexpr,
    stride_ag: tl.constexpr,
    stride_ad: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vg: tl.constexpr,
    stride_phb: tl.constexpr,
    stride_phk: tl.constexpr,
    stride_phg: tl.constexpr,
    stride_pb_blk: tl.constexpr,
    stride_pg: tl.constexpr,
    stride_pab: tl.constexpr,
    stride_pag: tl.constexpr,
    stride_pad: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_n = tl.arange(0, BLOCK_N)
    b_mask = offs_b < B

    g_d_base = pid_g * stride_dg + offs_n
    d_fast = tl.load(DecayFast_ptr + g_d_base).to(tl.float32)[None, :]
    d_slow = tl.load(DecaySlow_ptr + g_d_base).to(tl.float32)[None, :]
    thresh = tl.load(Thresh_ptr + g_d_base).to(tl.float32)[None, :]
    beta_slow = tl.load(BetaSlow_ptr + g_d_base).to(tl.float32)[None, :]

    g_a_base = pid_g * stride_ag + offs_n
    a0 = tl.load(Alpha_ptr + g_a_base + 0 * stride_ad).to(tl.float32)[None, :]
    a1 = tl.load(Alpha_ptr + g_a_base + 1 * stride_ad).to(tl.float32)[None, :]
    a2 = tl.load(Alpha_ptr + g_a_base + 2 * stride_ad).to(tl.float32)[None, :]
    a3 = tl.load(Alpha_ptr + g_a_base + 3 * stride_ad).to(tl.float32)[None, :]

    w_ptrs = (
        W_rec_ptr
        + pid_g * stride_wg
        + offs_n[:, None] * stride_wrow
        + offs_n[None, :]
    )
    w_rec = tl.load(w_ptrs).to(tl.bfloat16)

    vm_offs = offs_b[:, None] * stride_vb + pid_g * stride_vg + offs_n[None, :]
    gv_post_next = tl.load(GradVfinal_ptr + vm_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
    gm_next = tl.load(GradMfinal_ptr + vm_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)

    gv_pre_next = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gm_t_next = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr0 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr1 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr2 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr3 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)

    acc_gdf = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_gds = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_gth = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_gbeta = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_ga0 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_ga1 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_ga2 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_ga3 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)

    base_bt_offs = offs_b[:, None] * stride_ub + pid_g * stride_ug + offs_n[None, :]

    for step in range(T):
        t = T - 1 - step
        t_offs = base_bt_offs + t * stride_ut

        gp_ext = tl.load(GradP_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        p_t = tl.load(P_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        v_pre = tl.load(Vpre_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        m_t = tl.load(Mhist_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        x_in_t = tl.load(Xin_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)

        gp_t = gp_ext + a0 * gr0 + a1 * gr1 + a2 * gr2 + a3 * gr3

        u_pos = v_pre - thresh
        u_neg = -v_pre - thresh
        s_pos = tl.where(u_pos >= 0.0, 1.0, 0.0)
        s_neg = tl.where(u_neg >= 0.0, 1.0, 0.0)
        s_any = s_pos + s_neg

        den_pos = 1.0 + 8.0 * tl.abs(u_pos)
        den_neg = 1.0 + 8.0 * tl.abs(u_neg)
        surr_pos = 1.0 / (den_pos * den_pos)
        surr_neg = 1.0 / (den_neg * den_neg)

        gv_pre = gp_t * (s_any + (surr_pos - surr_neg) * v_pre) + gv_post_next
        gv_pre = tl.where(b_mask[:, None], gv_pre, 0.0)

        gm_t = gm_next + gv_pre * beta_slow
        gx_in = gv_pre + gm_t * (1.0 - d_slow)
        gx_in = tl.where(b_mask[:, None], gx_in, 0.0)
        tl.store(GradU_ptr + t_offs, gx_in, mask=b_mask[:, None])

        v_post_t = v_pre - (s_pos - s_neg) * thresh
        acc_gth += gp_t * (-(surr_pos + surr_neg) * v_pre) + gv_post_next * (-(s_pos - s_neg))
        acc_gbeta += gv_pre * m_t
        acc_gdf += gv_pre_next * v_post_t
        acc_gds += gm_t_next * m_t - gm_t * x_in_t

        acc_ga0 += gr0 * p_t
        acc_ga1 += gr1 * p_t
        acc_ga2 += gr2 * p_t
        acc_ga3 += gr3 * p_t

        gv_pre_next = gv_pre
        gv_post_next = gv_pre * d_fast
        gm_t_next = gm_t
        gm_next = gm_t * d_slow

        g_rec_curr = tl.dot(gx_in.to(tl.bfloat16), w_rec, out_dtype=tl.float32)
        gr3 = gr2
        gr2 = gr1
        gr1 = gr0
        gr0 = g_rec_curr

    # Initial state gradients and history contributions
    v_init = tl.load(Vinit_ptr + vm_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
    m_init = tl.load(Minit_ptr + vm_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
    acc_gdf += gv_pre_next * v_init
    acc_gds += gm_t_next * m_init

    tl.store(GradVinit_ptr + vm_offs, gv_post_next, mask=b_mask[:, None])
    tl.store(GradMinit_ptr + vm_offs, gm_next, mask=b_mask[:, None])

    ph_base = offs_b[:, None] * stride_phb + pid_g * stride_phg + offs_n[None, :]
    ph0 = tl.load(PhistInit_ptr + ph_base + 0 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)
    ph1 = tl.load(PhistInit_ptr + ph_base + 1 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)
    ph2 = tl.load(PhistInit_ptr + ph_base + 2 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)
    ph3 = tl.load(PhistInit_ptr + ph_base + 3 * stride_phk, mask=b_mask[:, None], other=0.0).to(tl.float32)

    tl.store(GradPhistInit_ptr + ph_base + 0 * stride_phk, a0 * gr0 + a1 * gr1 + a2 * gr2 + a3 * gr3, mask=b_mask[:, None])
    tl.store(GradPhistInit_ptr + ph_base + 1 * stride_phk, a1 * gr0 + a2 * gr1 + a3 * gr2, mask=b_mask[:, None])
    tl.store(GradPhistInit_ptr + ph_base + 2 * stride_phk, a2 * gr0 + a3 * gr1, mask=b_mask[:, None])
    tl.store(GradPhistInit_ptr + ph_base + 3 * stride_phk, a3 * gr0, mask=b_mask[:, None])

    acc_ga0 += gr0 * ph0
    acc_ga1 += gr0 * ph1 + gr1 * ph0
    acc_ga2 += gr0 * ph2 + gr1 * ph1 + gr2 * ph0
    acc_ga3 += gr0 * ph3 + gr1 * ph2 + gr2 * ph1 + gr3 * ph0

    mask_f = tl.where(b_mask[:, None], 1.0, 0.0)
    out_offs = pid_b * stride_pb_blk + pid_g * stride_pg + offs_n
    tl.store(PartialGDf_ptr + out_offs, tl.sum(acc_gdf * mask_f, axis=0))
    tl.store(PartialGDs_ptr + out_offs, tl.sum(acc_gds * mask_f, axis=0))
    tl.store(PartialGTh_ptr + out_offs, tl.sum(acc_gth * mask_f, axis=0))
    tl.store(PartialGBeta_ptr + out_offs, tl.sum(acc_gbeta * mask_f, axis=0))

    a_out_base = pid_b * stride_pab + pid_g * stride_pag + offs_n
    tl.store(PartialGAlpha_ptr + a_out_base + 0 * stride_pad, tl.sum(acc_ga0 * mask_f, axis=0))
    tl.store(PartialGAlpha_ptr + a_out_base + 1 * stride_pad, tl.sum(acc_ga1 * mask_f, axis=0))
    tl.store(PartialGAlpha_ptr + a_out_base + 2 * stride_pad, tl.sum(acc_ga2 * mask_f, axis=0))
    tl.store(PartialGAlpha_ptr + a_out_base + 3 * stride_pad, tl.sum(acc_ga3 * mask_f, axis=0))


class _BipolarPulseAutograd(torch.autograd.Function):
    """Autograd wrapper dispatching Bipolar Soft-Reset LIF forward/backward to Triton."""

    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        W_rec: torch.Tensor,
        decay_fast: torch.Tensor,
        decay_slow: torch.Tensor,
        thresh: torch.Tensor,
        alpha: torch.Tensor,
        beta_slow: torch.Tensor,
        v_init: torch.Tensor,
        m_init: torch.Tensor,
        p_hist_init: torch.Tensor,
    ):
        u_c = u.float().contiguous()
        w_c = W_rec.float().contiguous()
        w_t_bf16 = w_c.transpose(-1, -2).to(torch.bfloat16).contiguous()
        w_bf16 = w_c.to(torch.bfloat16).contiguous()
        df_c = decay_fast.float().contiguous()
        ds_c = decay_slow.float().contiguous()
        th_c = thresh.float().contiguous()
        al_c = alpha.float().contiguous()
        bs_c = beta_slow.float().contiguous()
        vi_c = v_init.float().contiguous()
        mi_c = m_init.float().contiguous()
        phi_c = p_hist_init.float().contiguous()

        bsz, seq_len, n_groups, n_neurons = u_c.shape
        assert n_neurons == 128

        p_out = torch.empty_like(u_c)
        v_pre_out = torch.empty_like(u_c)
        m_hist_out = torch.empty_like(u_c)
        x_in_out = torch.empty_like(u_c)
        v_final = torch.empty_like(vi_c)
        m_final = torch.empty_like(mi_c)
        p_hist_final = torch.empty_like(phi_c)

        block_b = 16
        grid = (triton.cdiv(bsz, block_b), n_groups)

        _bipolar_pulse_fwd_kernel[grid](
            u_c,
            w_t_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
            vi_c,
            mi_c,
            phi_c,
            p_out,
            v_pre_out,
            m_hist_out,
            x_in_out,
            v_final,
            m_final,
            p_hist_final,
            B=bsz,
            T=seq_len,
            G=n_groups,
            stride_ub=u_c.stride(0),
            stride_ut=u_c.stride(1),
            stride_ug=u_c.stride(2),
            stride_wg=w_t_bf16.stride(0),
            stride_wrow=w_t_bf16.stride(1),
            stride_dg=df_c.stride(0),
            stride_ag=al_c.stride(0),
            stride_ad=al_c.stride(1),
            stride_vb=vi_c.stride(0),
            stride_vg=vi_c.stride(1),
            stride_phb=phi_c.stride(0),
            stride_phk=phi_c.stride(1),
            stride_phg=phi_c.stride(2),
            BLOCK_B=block_b,
            BLOCK_N=128,
            num_warps=4,
        )

        ctx.save_for_backward(
            p_out,
            v_pre_out,
            m_hist_out,
            x_in_out,
            vi_c,
            mi_c,
            phi_c,
            w_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
        )
        return p_out, v_final, m_final, p_hist_final

    @staticmethod
    def backward(ctx, grad_p, grad_v_final, grad_m_final, grad_p_hist_final):
        (
            p_out,
            v_pre_out,
            m_hist_out,
            x_in_out,
            vi_c,
            mi_c,
            phi_c,
            w_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
        ) = ctx.saved_tensors

        bsz, seq_len, n_groups, n_neurons = p_out.shape
        gp_eff = grad_p.float().clone() if grad_p is not None else torch.zeros_like(p_out)
        gvf = grad_v_final.float().contiguous() if grad_v_final is not None else torch.zeros_like(vi_c)
        gmf = grad_m_final.float().contiguous() if grad_m_final is not None else torch.zeros_like(mi_c)

        passthrough_phi = torch.zeros_like(phi_c)
        if grad_p_hist_final is not None:
            gphf = grad_p_hist_final.float()
            for k in range(4):
                t_src = seq_len - 1 - k
                if t_src >= 0:
                    gp_eff[:, t_src] += gphf[:, k]
                else:
                    passthrough_phi[:, k - seq_len] += gphf[:, k]

        gp_eff = gp_eff.contiguous()
        block_b = 16
        num_b_blocks = triton.cdiv(bsz, block_b)
        grid = (num_b_blocks, n_groups)

        grad_u = torch.empty_like(p_out)
        grad_v_init = torch.empty_like(vi_c)
        grad_m_init = torch.empty_like(mi_c)
        grad_p_hist_init = torch.empty_like(phi_c)

        partial_gdf = torch.empty((num_b_blocks, n_groups, n_neurons), device=p_out.device, dtype=torch.float32)
        partial_gds = torch.empty_like(partial_gdf)
        partial_gth = torch.empty_like(partial_gdf)
        partial_gbeta = torch.empty_like(partial_gdf)
        partial_galpha = torch.empty((num_b_blocks, n_groups, 4, n_neurons), device=p_out.device, dtype=torch.float32)

        _bipolar_pulse_bwd_kernel[grid](
            gp_eff,
            gvf,
            gmf,
            p_out,
            v_pre_out,
            m_hist_out,
            x_in_out,
            vi_c,
            mi_c,
            phi_c,
            w_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
            grad_u,
            grad_v_init,
            grad_m_init,
            grad_p_hist_init,
            partial_gdf,
            partial_gds,
            partial_gth,
            partial_gbeta,
            partial_galpha,
            B=bsz,
            T=seq_len,
            G=n_groups,
            stride_ub=p_out.stride(0),
            stride_ut=p_out.stride(1),
            stride_ug=p_out.stride(2),
            stride_wg=w_bf16.stride(0),
            stride_wrow=w_bf16.stride(1),
            stride_dg=df_c.stride(0),
            stride_ag=al_c.stride(0),
            stride_ad=al_c.stride(1),
            stride_vb=vi_c.stride(0),
            stride_vg=vi_c.stride(1),
            stride_phb=phi_c.stride(0),
            stride_phk=phi_c.stride(1),
            stride_phg=phi_c.stride(2),
            stride_pb_blk=partial_gdf.stride(0),
            stride_pg=partial_gdf.stride(1),
            stride_pab=partial_galpha.stride(0),
            stride_pag=partial_galpha.stride(1),
            stride_pad=partial_galpha.stride(2),
            BLOCK_B=block_b,
            BLOCK_N=128,
            num_warps=4,
        )

        grad_p_hist_init = grad_p_hist_init + passthrough_phi
        grad_df = partial_gdf.sum(dim=0)
        grad_ds = partial_gds.sum(dim=0)
        grad_th = partial_gth.sum(dim=0)
        grad_beta = partial_gbeta.sum(dim=0)
        grad_alpha = partial_galpha.sum(dim=0)

        # Reconstruct p_del from [p_{-4}, p_{-3}, p_{-2}, p_{-1}, P[0..T-1]]
        p_seq_hist = torch.cat([phi_c.flip(1), p_out], dim=1)  # (B, 4 + T, G, N)
        p_del = torch.zeros_like(p_out)
        for d in range(4):
            start = 4 - (d + 1)
            p_del += p_seq_hist[:, start : start + seq_len] * al_c[:, d].view(1, 1, n_groups, n_neurons)

        grad_u_g = grad_u.permute(2, 3, 0, 1).reshape(n_groups, n_neurons, bsz * seq_len)
        p_del_g = p_del.permute(2, 0, 1, 3).reshape(n_groups, bsz * seq_len, n_neurons)
        grad_w_rec = torch.bmm(grad_u_g, p_del_g)

        return (
            grad_u,
            grad_w_rec,
            grad_df,
            grad_ds,
            grad_th,
            grad_alpha,
            grad_beta,
            grad_v_init,
            grad_m_init,
            grad_p_hist_init,
        )


def bipolar_pulse_lif(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay_fast: torch.Tensor,
    decay_slow: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    beta_slow: torch.Tensor,
    v_init: torch.Tensor | None = None,
    m_init: torch.Tensor | None = None,
    p_hist_init: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Bipolar Soft-Reset Two-Timescale Pulse LIF with optional carried state."""
    bsz, _seq_len, n_groups, n_neurons = u.shape
    device = u.device
    if v_init is None:
        v_init = torch.zeros(bsz, n_groups, n_neurons, device=device, dtype=torch.float32)
    if m_init is None:
        m_init = torch.zeros(bsz, n_groups, n_neurons, device=device, dtype=torch.float32)
    if p_hist_init is None:
        p_hist_init = torch.zeros(bsz, 4, n_groups, n_neurons, device=device, dtype=torch.float32)

    if u.is_cuda and use_triton and n_neurons == 128 and alpha.shape[1] == 4:
        return _BipolarPulseAutograd.apply(
            u,
            W_rec,
            decay_fast,
            decay_slow,
            thresh,
            alpha,
            beta_slow,
            v_init,
            m_init,
            p_hist_init,
        )
    return bipolar_pulse_lif_reference(
        u,
        W_rec,
        decay_fast,
        decay_slow,
        thresh,
        alpha,
        beta_slow,
        v_init,
        m_init,
        p_hist_init,
        bf16_dot=False,
    )
