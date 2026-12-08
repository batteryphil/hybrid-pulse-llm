"""Fused Triton forward/backward kernels for Hard-Reset Bounded Bipolar + Slow Memory LIF."""

from __future__ import annotations

import torch
import torch.nn.functional as F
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


@triton.jit
def _triton_tanh(z):
    abs_z = tl.abs(z)
    e = tl.exp(-2.0 * abs_z)
    sign = tl.where(z >= 0.0, 1.0, -1.0)
    return sign * (1.0 - e) / (1.0 + e)


def stable_bipolar_lif_reference(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay_fast: torch.Tensor,
    decay_slow: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    beta_slow: torch.Tensor,
    bf16_dot: bool = False,
    init_state: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None = None,
    return_state: bool = False,
):
    """Pure PyTorch reference for Hard-Reset Bounded Bipolar Two-Timescale LIF."""
    bsz, seq_len, n_groups, n_neurons = u.shape
    device = u.device

    w_rec_op = W_rec.float().bfloat16().float() if bf16_dot else W_rec.float()
    df = decay_fast.float().unsqueeze(0)
    ds = decay_slow.float().unsqueeze(0)
    th = thresh.float().unsqueeze(0)
    bs = beta_slow.float().unsqueeze(0)
    a0 = alpha[:, 0, :].float().unsqueeze(0)
    a1 = alpha[:, 1, :].float().unsqueeze(0)
    a2 = alpha[:, 2, :].float().unsqueeze(0)
    a3 = alpha[:, 3, :].float().unsqueeze(0)

    if init_state is not None:
        v, m, p0, p1, p2, p3 = (t.to(device=device, dtype=torch.float32).clone() for t in init_state)
    else:
        v = torch.zeros(bsz, n_groups, n_neurons, device=device, dtype=torch.float32)
        m = torch.zeros_like(v)
        p0 = torch.zeros_like(v)
        p1 = torch.zeros_like(v)
        p2 = torch.zeros_like(v)
        p3 = torch.zeros_like(v)

    p_list: list[torch.Tensor] = []
    for t in range(seq_len):
        p_del = a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3
        p_del_op = p_del.bfloat16().float() if bf16_dot else p_del
        rec = torch.einsum("bgn,gmn->bgm", p_del_op, w_rec_op)
        x_in = u[:, t].float() + rec
        x_bnd = 4.0 * torch.tanh(x_in * 0.25)
        m = m * ds + (1.0 - ds) * x_bnd
        v_pre = v * df + x_in + bs * m
        if torch.is_grad_enabled():
            s_pos = _SurrogateSpike.apply(v_pre - th)
            s_neg = _SurrogateSpike.apply(-v_pre - th)
            s_any = s_pos + s_neg
            v = v_pre * (1.0 - s_any.detach())
        else:
            s_pos = (v_pre >= th).to(v_pre.dtype)
            s_neg = ((-v_pre) >= th).to(v_pre.dtype)
            s_any = s_pos + s_neg
            v = v_pre * (1.0 - s_any)
        q = 4.0 * torch.tanh(v_pre * 0.25)
        p_t = s_any * q
        p_list.append(p_t)
        p3, p2, p1, p0 = p2, p1, p0, p_t

    p_out = torch.stack(p_list, dim=1)
    if return_state:
        next_state = (
            v.detach().clone(),
            m.detach().clone(),
            p0.detach().clone(),
            p1.detach().clone(),
            p2.detach().clone(),
            p3.detach().clone(),
        )
        return p_out, next_state
    return p_out


@triton.jit
def _stable_bipolar_fwd_kernel(
    U_ptr,
    W_rec_T_ptr,
    DecayFast_ptr,
    DecaySlow_ptr,
    Thresh_ptr,
    Alpha_ptr,
    BetaSlow_ptr,
    P_ptr,
    Vpre_ptr,
    Mhist_ptr,
    Xbnd_ptr,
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

    v = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    m = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    p0 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    p1 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    p2 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    p3 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)

    base_bt_offs = offs_b[:, None] * stride_ub + pid_g * stride_ug + offs_n[None, :]

    for t in range(T):
        t_offs = base_bt_offs + t * stride_ut
        u_t = tl.load(U_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)

        p_del = a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3
        rec = tl.dot(p_del.to(tl.bfloat16), w_rec_t, out_dtype=tl.float32)
        x_in = u_t + rec
        x_bnd = 4.0 * _triton_tanh(x_in * 0.25)

        m = m * d_slow + (1.0 - d_slow) * x_bnd
        v_pre = v * d_fast + x_in + beta_slow * m

        s_pos = tl.where(v_pre >= thresh, 1.0, 0.0)
        s_neg = tl.where(v_pre <= -thresh, 1.0, 0.0)
        s_any = s_pos + s_neg

        q = 4.0 * _triton_tanh(v_pre * 0.25)
        p_t = s_any * q
        v = v_pre * (1.0 - s_any)

        tl.store(P_ptr + t_offs, p_t, mask=b_mask[:, None])
        tl.store(Vpre_ptr + t_offs, v_pre, mask=b_mask[:, None])
        tl.store(Mhist_ptr + t_offs, m, mask=b_mask[:, None])
        tl.store(Xbnd_ptr + t_offs, x_bnd, mask=b_mask[:, None])

        p3 = p2
        p2 = p1
        p1 = p0
        p0 = p_t


@triton.jit
def _stable_bipolar_fwd_stateful_kernel(
    U_ptr,
    W_rec_T_ptr,
    DecayFast_ptr,
    DecaySlow_ptr,
    Thresh_ptr,
    Alpha_ptr,
    BetaSlow_ptr,
    InState_ptr,
    P_ptr,
    OutState_ptr,
    B,
    T,
    G: tl.constexpr,
    HAS_INIT_STATE: tl.constexpr,
    stride_ub: tl.constexpr,
    stride_ut: tl.constexpr,
    stride_ug: tl.constexpr,
    stride_wg: tl.constexpr,
    stride_wrow: tl.constexpr,
    stride_dg: tl.constexpr,
    stride_ag: tl.constexpr,
    stride_ad: tl.constexpr,
    stride_s0: tl.constexpr,
    stride_sb: tl.constexpr,
    stride_sg: tl.constexpr,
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

    s_offs = offs_b[:, None] * stride_sb + pid_g * stride_sg + offs_n[None, :]
    if HAS_INIT_STATE:
        v = tl.load(InState_ptr + 0 * stride_s0 + s_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        m = tl.load(InState_ptr + 1 * stride_s0 + s_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        p0 = tl.load(InState_ptr + 2 * stride_s0 + s_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        p1 = tl.load(InState_ptr + 3 * stride_s0 + s_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        p2 = tl.load(InState_ptr + 4 * stride_s0 + s_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
        p3 = tl.load(InState_ptr + 5 * stride_s0 + s_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)
    else:
        v = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
        m = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
        p0 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
        p1 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
        p2 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
        p3 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)

    base_bt_offs = offs_b[:, None] * stride_ub + pid_g * stride_ug + offs_n[None, :]

    for t in range(T):
        t_offs = base_bt_offs + t * stride_ut
        u_t = tl.load(U_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)

        p_del = a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3
        rec = tl.dot(p_del.to(tl.bfloat16), w_rec_t, out_dtype=tl.float32)
        x_in = u_t + rec
        x_bnd = 4.0 * _triton_tanh(x_in * 0.25)

        m = m * d_slow + (1.0 - d_slow) * x_bnd
        v_pre = v * d_fast + x_in + beta_slow * m

        s_pos = tl.where(v_pre >= thresh, 1.0, 0.0)
        s_neg = tl.where(v_pre <= -thresh, 1.0, 0.0)
        s_any = s_pos + s_neg

        q = 4.0 * _triton_tanh(v_pre * 0.25)
        p_t = s_any * q
        v = v_pre * (1.0 - s_any)

        tl.store(P_ptr + t_offs, p_t, mask=b_mask[:, None])

        p3 = p2
        p2 = p1
        p1 = p0
        p0 = p_t

    tl.store(OutState_ptr + 0 * stride_s0 + s_offs, v, mask=b_mask[:, None])
    tl.store(OutState_ptr + 1 * stride_s0 + s_offs, m, mask=b_mask[:, None])
    tl.store(OutState_ptr + 2 * stride_s0 + s_offs, p0, mask=b_mask[:, None])
    tl.store(OutState_ptr + 3 * stride_s0 + s_offs, p1, mask=b_mask[:, None])
    tl.store(OutState_ptr + 4 * stride_s0 + s_offs, p2, mask=b_mask[:, None])
    tl.store(OutState_ptr + 5 * stride_s0 + s_offs, p3, mask=b_mask[:, None])


@triton.jit
def _stable_bipolar_bwd_kernel(
    GradP_ptr,
    P_ptr,
    Vpre_ptr,
    Mhist_ptr,
    Xbnd_ptr,
    W_rec_ptr,
    DecayFast_ptr,
    DecaySlow_ptr,
    Thresh_ptr,
    Alpha_ptr,
    BetaSlow_ptr,
    GradU_ptr,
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

    gv_post_next = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gv_pre_next = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gm_next = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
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
        x_bnd = tl.load(Xbnd_ptr + t_offs, mask=b_mask[:, None], other=0.0).to(tl.float32)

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

        q = 4.0 * _triton_tanh(v_pre * 0.25)
        dq_dv = 1.0 - (q * 0.25) * (q * 0.25)

        gv_pre = gp_t * (s_any * dq_dv + (surr_pos - surr_neg) * q) + gv_post_next * (1.0 - s_any)
        gv_pre = tl.where(b_mask[:, None], gv_pre, 0.0)

        gm_t = gm_next + gv_pre * beta_slow
        dxbnd_dxin = 1.0 - (x_bnd * 0.25) * (x_bnd * 0.25)
        gx_in = gv_pre + gm_t * (1.0 - d_slow) * dxbnd_dxin
        gx_in = tl.where(b_mask[:, None], gx_in, 0.0)
        tl.store(GradU_ptr + t_offs, gx_in, mask=b_mask[:, None])

        v_post_t = v_pre * (1.0 - s_any)
        acc_gth += gp_t * (-(surr_pos + surr_neg) * q)
        acc_gbeta += gv_pre * m_t
        acc_gdf += gv_pre_next * v_post_t
        acc_gds += gm_t_next * m_t - gm_t * x_bnd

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


def _pad_lif_inputs(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay_fast: torch.Tensor,
    decay_slow: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    beta_slow: torch.Tensor,
) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_neurons = u.shape[-1]
    if n_neurons == 128:
        block_n = 128
    elif 1 <= n_neurons <= 32:
        block_n = 32
    else:
        raise AssertionError(f"Unsupported n_neurons={n_neurons} for Triton kernel")

    pad_n = block_n - n_neurons
    if pad_n > 0:
        u_c = F.pad(u.float(), (0, pad_n)).contiguous()
        w_c = F.pad(W_rec.float(), (0, pad_n, 0, pad_n)).contiguous()
        df_c = F.pad(decay_fast.float(), (0, pad_n)).contiguous()
        ds_c = F.pad(decay_slow.float(), (0, pad_n)).contiguous()
        th_c = F.pad(thresh.float(), (0, pad_n), value=10.0).contiguous()
        al_c = F.pad(alpha.float(), (0, pad_n)).contiguous()
        bs_c = F.pad(beta_slow.float(), (0, pad_n)).contiguous()
    else:
        u_c = u.float().contiguous()
        w_c = W_rec.float().contiguous()
        df_c = decay_fast.float().contiguous()
        ds_c = decay_slow.float().contiguous()
        th_c = thresh.float().contiguous()
        al_c = alpha.float().contiguous()
        bs_c = beta_slow.float().contiguous()
    return n_neurons, block_n, u_c, w_c, df_c, ds_c, th_c, al_c, bs_c


class _StableBipolarAutograd(torch.autograd.Function):
    """Autograd wrapper dispatching Hard-Reset Bounded Bipolar LIF to Triton."""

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
    ) -> torch.Tensor:
        bsz, seq_len, n_groups, _ = u.shape
        n_neurons, block_n, u_c, w_c, df_c, ds_c, th_c, al_c, bs_c = _pad_lif_inputs(
            u, W_rec, decay_fast, decay_slow, thresh, alpha, beta_slow
        )

        w_t_bf16 = w_c.transpose(-1, -2).to(torch.bfloat16).contiguous()
        w_bf16 = w_c.to(torch.bfloat16).contiguous()

        p_out = torch.empty_like(u_c)
        v_pre_out = torch.empty_like(u_c)
        m_hist_out = torch.empty_like(u_c)
        x_bnd_out = torch.empty_like(u_c)

        block_b = 16
        grid = (triton.cdiv(bsz, block_b), n_groups)

        _stable_bipolar_fwd_kernel[grid](
            u_c,
            w_t_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
            p_out,
            v_pre_out,
            m_hist_out,
            x_bnd_out,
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
            BLOCK_B=block_b,
            BLOCK_N=block_n,
            num_warps=4,
        )

        ctx.n_neurons = n_neurons
        ctx.block_n = block_n
        ctx.save_for_backward(
            p_out,
            v_pre_out,
            m_hist_out,
            x_bnd_out,
            w_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
        )
        return p_out[:, :, :, :n_neurons]

    @staticmethod
    def backward(ctx, grad_p: torch.Tensor):
        (
            p_out,
            v_pre_out,
            m_hist_out,
            x_bnd_out,
            w_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
        ) = ctx.saved_tensors
        n_neurons = ctx.n_neurons
        block_n = ctx.block_n
        pad_n = block_n - n_neurons
        grad_p_c = (
            F.pad(grad_p.float(), (0, pad_n)).contiguous()
            if pad_n > 0
            else grad_p.float().contiguous()
        )

        bsz, seq_len, n_groups, _ = p_out.shape
        block_b = 16
        num_b_blocks = triton.cdiv(bsz, block_b)
        grid = (num_b_blocks, n_groups)

        grad_u = torch.empty_like(p_out)
        partial_gdf = torch.empty((num_b_blocks, n_groups, block_n), device=p_out.device, dtype=torch.float32)
        partial_gds = torch.empty_like(partial_gdf)
        partial_gth = torch.empty_like(partial_gdf)
        partial_gbeta = torch.empty_like(partial_gdf)
        partial_galpha = torch.empty((num_b_blocks, n_groups, 4, block_n), device=p_out.device, dtype=torch.float32)

        _stable_bipolar_bwd_kernel[grid](
            grad_p_c,
            p_out,
            v_pre_out,
            m_hist_out,
            x_bnd_out,
            w_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
            grad_u,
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
            stride_pb_blk=partial_gdf.stride(0),
            stride_pg=partial_gdf.stride(1),
            stride_pab=partial_galpha.stride(0),
            stride_pag=partial_galpha.stride(1),
            stride_pad=partial_galpha.stride(2),
            BLOCK_B=block_b,
            BLOCK_N=block_n,
            num_warps=4,
        )

        grad_df = partial_gdf.sum(dim=0)[:, :n_neurons]
        grad_ds = partial_gds.sum(dim=0)[:, :n_neurons]
        grad_th = partial_gth.sum(dim=0)[:, :n_neurons]
        grad_beta = partial_gbeta.sum(dim=0)[:, :n_neurons]
        grad_alpha = partial_galpha.sum(dim=0)[:, :, :n_neurons]

        p_del = torch.zeros_like(p_out)
        for d in range(4):
            lag = d + 1
            if seq_len > lag:
                p_del[:, lag:, :, :] += p_out[:, : seq_len - lag, :, :] * al_c[:, d].view(
                    1, 1, n_groups, block_n
                )

        grad_u_g = grad_u.permute(2, 3, 0, 1).reshape(n_groups, block_n, bsz * seq_len)
        p_del_g = p_del.permute(2, 0, 1, 3).reshape(n_groups, bsz * seq_len, block_n)
        grad_w_rec = torch.bmm(grad_u_g, p_del_g)[:, :n_neurons, :n_neurons]

        return grad_u[:, :, :, :n_neurons], grad_w_rec, grad_df, grad_ds, grad_th, grad_alpha, grad_beta


def stable_bipolar_lif(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay_fast: torch.Tensor,
    decay_slow: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    beta_slow: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    """Run Hard-Reset Bounded Bipolar Two-Timescale LIF via Triton or PyTorch fallback."""
    n_neurons = u.shape[-1]
    if u.is_cuda and use_triton and (n_neurons == 128 or 1 <= n_neurons <= 32) and alpha.shape[1] == 4:
        return _StableBipolarAutograd.apply(
            u, W_rec, decay_fast, decay_slow, thresh, alpha, beta_slow
        )
    return stable_bipolar_lif_reference(
        u, W_rec, decay_fast, decay_slow, thresh, alpha, beta_slow, bf16_dot=False
    )


@torch.no_grad()
def stable_bipolar_lif_infer_stateful(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay_fast: torch.Tensor,
    decay_slow: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    beta_slow: torch.Tensor,
    init_state: tuple[torch.Tensor, ...] | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run stateful Hard-Reset Bounded Bipolar LIF inference via fused Triton (runtime T) or PyTorch."""
    bsz, seq_len, n_groups, n_neurons = u.shape
    if u.is_cuda and use_triton and (n_neurons == 128 or 1 <= n_neurons <= 32) and alpha.shape[1] == 4:
        _, block_n, u_c, w_c, df_c, ds_c, th_c, al_c, bs_c = _pad_lif_inputs(
            u, W_rec, decay_fast, decay_slow, thresh, alpha, beta_slow
        )
        pad_n = block_n - n_neurons
        w_t_bf16 = w_c.transpose(-1, -2).to(torch.bfloat16).contiguous()
        p_out = torch.empty_like(u_c)
        out_state = torch.empty((6, bsz, n_groups, block_n), device=u.device, dtype=torch.float32)

        if init_state is not None:
            stacked = torch.stack([t.to(device=u.device, dtype=torch.float32) for t in init_state], dim=0)
            in_state = F.pad(stacked, (0, pad_n)).contiguous() if pad_n > 0 else stacked.contiguous()
            has_init = True
        else:
            in_state = out_state  # unused dummy pointer when HAS_INIT_STATE=False
            has_init = False

        block_b = 16
        grid = (triton.cdiv(bsz, block_b), n_groups)
        _stable_bipolar_fwd_stateful_kernel[grid](
            u_c,
            w_t_bf16,
            df_c,
            ds_c,
            th_c,
            al_c,
            bs_c,
            in_state,
            p_out,
            out_state,
            B=bsz,
            T=seq_len,
            G=n_groups,
            HAS_INIT_STATE=has_init,
            stride_ub=u_c.stride(0),
            stride_ut=u_c.stride(1),
            stride_ug=u_c.stride(2),
            stride_wg=w_t_bf16.stride(0),
            stride_wrow=w_t_bf16.stride(1),
            stride_dg=df_c.stride(0),
            stride_ag=al_c.stride(0),
            stride_ad=al_c.stride(1),
            stride_s0=out_state.stride(0),
            stride_sb=out_state.stride(1),
            stride_sg=out_state.stride(2),
            BLOCK_B=block_b,
            BLOCK_N=block_n,
            num_warps=4,
        )
        next_state = tuple(out_state[i, :, :, :n_neurons].detach().clone() for i in range(6))
        return p_out[:, :, :, :n_neurons], next_state

    return stable_bipolar_lif_reference(
        u,
        W_rec,
        decay_fast,
        decay_slow,
        thresh,
        alpha,
        beta_slow,
        bf16_dot=False,
        init_state=init_state,  # type: ignore[arg-type]
        return_state=True,
    )
