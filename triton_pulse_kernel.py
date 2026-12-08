"""Fused Triton forward/backward kernels and PyTorch reference for Numerical-Pulse LIF."""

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


def pulse_lif_reference(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    bf16_dot: bool = False,
) -> torch.Tensor:
    """Pure PyTorch reference for multi-delay full-discharge Numerical-Pulse LIF.

    Args:
        u: (B, T, G, N) float32 input drive
        W_rec: (G, N, N) float32 E/I-signed & masked recurrent weights
        decay: (G, N) float32 membrane decay in (0, 1)
        thresh: (G, N) float32 firing thresholds
        alpha: (G, 4, N) float32 lag-1..4 delay mixing weights
        bf16_dot: cast operands of recurrent matmul to bfloat16 to match Triton WMMA
    Returns:
        P: (B, T, G, N) float32 graded numerical pulses
    """
    bsz, seq_len, n_groups, n_neurons = u.shape
    device = u.device

    w_rec_f = W_rec.float()
    if bf16_dot:
        w_rec_op = w_rec_f.bfloat16().float()
    else:
        w_rec_op = w_rec_f

    decay_f = decay.float().unsqueeze(0)  # (1, G, N)
    thresh_f = thresh.float().unsqueeze(0)  # (1, G, N)
    a0 = alpha[:, 0, :].float().unsqueeze(0)
    a1 = alpha[:, 1, :].float().unsqueeze(0)
    a2 = alpha[:, 2, :].float().unsqueeze(0)
    a3 = alpha[:, 3, :].float().unsqueeze(0)

    v_post = torch.zeros(bsz, n_groups, n_neurons, device=device, dtype=torch.float32)
    p0 = torch.zeros_like(v_post)
    p1 = torch.zeros_like(v_post)
    p2 = torch.zeros_like(v_post)
    p3 = torch.zeros_like(v_post)

    p_list: list[torch.Tensor] = []
    for t in range(seq_len):
        p_del = a0 * p0 + a1 * p1 + a2 * p2 + a3 * p3
        p_del_op = p_del.bfloat16().float() if bf16_dot else p_del
        rec = torch.einsum("bgn,gmn->bgm", p_del_op, w_rec_op)
        v_pre = v_post * decay_f + u[:, t].float() + rec
        s = _SurrogateSpike.apply(v_pre - thresh_f)
        p_t = s * v_pre
        v_post = v_pre * (1.0 - s.detach())
        p_list.append(p_t)
        p3, p2, p1, p0 = p2, p1, p0, p_t

    return torch.stack(p_list, dim=1)


@triton.jit
def _pulse_lif_fwd_kernel(
    U_ptr,
    W_rec_T_ptr,
    Decay_ptr,
    Thresh_ptr,
    Alpha_ptr,
    P_ptr,
    Vpre_ptr,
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

    # Load per-group parameters ONCE before the time loop
    g_d_base = pid_g * stride_dg + offs_n
    decay = tl.load(Decay_ptr + g_d_base).to(tl.float32)[None, :]
    thresh = tl.load(Thresh_ptr + g_d_base).to(tl.float32)[None, :]

    g_a_base = pid_g * stride_ag + offs_n
    a0 = tl.load(Alpha_ptr + g_a_base + 0 * stride_ad).to(tl.float32)[None, :]
    a1 = tl.load(Alpha_ptr + g_a_base + 1 * stride_ad).to(tl.float32)[None, :]
    a2 = tl.load(Alpha_ptr + g_a_base + 2 * stride_ad).to(tl.float32)[None, :]
    a3 = tl.load(Alpha_ptr + g_a_base + 3 * stride_ad).to(tl.float32)[None, :]

    # W_rec_T has shape (G, N, N) bf16, representing W_rec^T for p_del @ W_rec^T
    w_ptrs = (
        W_rec_T_ptr
        + pid_g * stride_wg
        + offs_n[:, None] * stride_wrow
        + offs_n[None, :]
    )
    w_rec_t = tl.load(w_ptrs).to(tl.bfloat16)

    v_post = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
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

        v_pre = v_post * decay + u_t + rec
        s = tl.where(v_pre >= thresh, 1.0, 0.0)
        p_t = s * v_pre
        v_post = v_pre * (1.0 - s)

        tl.store(P_ptr + t_offs, p_t, mask=b_mask[:, None])
        tl.store(Vpre_ptr + t_offs, v_pre, mask=b_mask[:, None])

        p3 = p2
        p2 = p1
        p1 = p0
        p0 = p_t


@triton.jit
def _pulse_lif_bwd_kernel(
    GradP_ptr,
    P_ptr,
    Vpre_ptr,
    W_rec_ptr,
    Decay_ptr,
    Thresh_ptr,
    Alpha_ptr,
    GradU_ptr,
    PartialGDecay_ptr,
    PartialGThresh_ptr,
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
    decay = tl.load(Decay_ptr + g_d_base).to(tl.float32)[None, :]
    thresh = tl.load(Thresh_ptr + g_d_base).to(tl.float32)[None, :]

    g_a_base = pid_g * stride_ag + offs_n
    a0 = tl.load(Alpha_ptr + g_a_base + 0 * stride_ad).to(tl.float32)[None, :]
    a1 = tl.load(Alpha_ptr + g_a_base + 1 * stride_ad).to(tl.float32)[None, :]
    a2 = tl.load(Alpha_ptr + g_a_base + 2 * stride_ad).to(tl.float32)[None, :]
    a3 = tl.load(Alpha_ptr + g_a_base + 3 * stride_ad).to(tl.float32)[None, :]

    # W_rec un-transposed (G, N, N) bf16: grad_p_del = gv_pre @ W_rec
    w_ptrs = (
        W_rec_ptr
        + pid_g * stride_wg
        + offs_n[:, None] * stride_wrow
        + offs_n[None, :]
    )
    w_rec = tl.load(w_ptrs).to(tl.bfloat16)

    gv_post_next = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gv_pre_next = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr0 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr1 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr2 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    gr3 = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)

    acc_gdecay = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
    acc_gthresh = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)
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

        gp_t = gp_ext + a0 * gr0 + a1 * gr1 + a2 * gr2 + a3 * gr3

        u_over = v_pre - thresh
        s = tl.where(u_over >= 0.0, 1.0, 0.0)
        denom = 1.0 + 8.0 * tl.abs(u_over)
        surr = 1.0 / (denom * denom)

        gv_pre = gp_t * (s + surr * v_pre) + gv_post_next * (1.0 - s)
        gv_pre = tl.where(b_mask[:, None], gv_pre, 0.0)
        tl.store(GradU_ptr + t_offs, gv_pre, mask=b_mask[:, None])

        v_post_t = v_pre * (1.0 - s)
        acc_gdecay += gv_pre_next * v_post_t
        acc_gthresh += gp_t * (-surr * v_pre)
        acc_ga0 += gr0 * p_t
        acc_ga1 += gr1 * p_t
        acc_ga2 += gr2 * p_t
        acc_ga3 += gr3 * p_t

        gv_pre_next = gv_pre
        gv_post_next = gv_pre * decay

        g_rec_curr = tl.dot(gv_pre.to(tl.bfloat16), w_rec, out_dtype=tl.float32)
        gr3 = gr2
        gr2 = gr1
        gr1 = gr0
        gr0 = g_rec_curr

    # Reduce across BLOCK_B with b_mask applied
    mask_f = tl.where(b_mask[:, None], 1.0, 0.0)
    red_gdecay = tl.sum(acc_gdecay * mask_f, axis=0)
    red_gthresh = tl.sum(acc_gthresh * mask_f, axis=0)
    red_ga0 = tl.sum(acc_ga0 * mask_f, axis=0)
    red_ga1 = tl.sum(acc_ga1 * mask_f, axis=0)
    red_ga2 = tl.sum(acc_ga2 * mask_f, axis=0)
    red_ga3 = tl.sum(acc_ga3 * mask_f, axis=0)

    out_offs = pid_b * stride_pb_blk + pid_g * stride_pg + offs_n
    tl.store(PartialGDecay_ptr + out_offs, red_gdecay)
    tl.store(PartialGThresh_ptr + out_offs, red_gthresh)

    a_out_base = pid_b * stride_pab + pid_g * stride_pag + offs_n
    tl.store(PartialGAlpha_ptr + a_out_base + 0 * stride_pad, red_ga0)
    tl.store(PartialGAlpha_ptr + a_out_base + 1 * stride_pad, red_ga1)
    tl.store(PartialGAlpha_ptr + a_out_base + 2 * stride_pad, red_ga2)
    tl.store(PartialGAlpha_ptr + a_out_base + 3 * stride_pad, red_ga3)


class _FusedPulseLIFAutograd(torch.autograd.Function):
    """Autograd wrapper dispatching forward & backward to fused Triton kernels."""

    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        W_rec: torch.Tensor,
        decay: torch.Tensor,
        thresh: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        u_c = u.float().contiguous()
        w_c = W_rec.float().contiguous()
        w_t_bf16 = w_c.transpose(-1, -2).to(torch.bfloat16).contiguous()
        w_bf16 = w_c.to(torch.bfloat16).contiguous()
        decay_c = decay.float().contiguous()
        thresh_c = thresh.float().contiguous()
        alpha_c = alpha.float().contiguous()

        bsz, seq_len, n_groups, n_neurons = u_c.shape
        assert n_neurons == 128, f"Triton kernel expects N=128 per group, got {n_neurons}"
        assert alpha_c.shape == (n_groups, 4, n_neurons)

        p_out = torch.empty_like(u_c)
        v_pre_out = torch.empty_like(u_c)

        block_b = 16
        grid = (triton.cdiv(bsz, block_b), n_groups)

        _pulse_lif_fwd_kernel[grid](
            u_c,
            w_t_bf16,
            decay_c,
            thresh_c,
            alpha_c,
            p_out,
            v_pre_out,
            B=bsz,
            T=seq_len,
            G=n_groups,
            stride_ub=u_c.stride(0),
            stride_ut=u_c.stride(1),
            stride_ug=u_c.stride(2),
            stride_wg=w_t_bf16.stride(0),
            stride_wrow=w_t_bf16.stride(1),
            stride_dg=decay_c.stride(0),
            stride_ag=alpha_c.stride(0),
            stride_ad=alpha_c.stride(1),
            BLOCK_B=block_b,
            BLOCK_N=128,
            num_warps=4,
        )

        ctx.save_for_backward(p_out, v_pre_out, w_bf16, decay_c, thresh_c, alpha_c)
        return p_out

    @staticmethod
    def backward(ctx, grad_p: torch.Tensor):
        p_out, v_pre_out, w_bf16, decay_c, thresh_c, alpha_c = ctx.saved_tensors
        grad_p_c = grad_p.float().contiguous()

        bsz, seq_len, n_groups, n_neurons = p_out.shape
        block_b = 16
        num_b_blocks = triton.cdiv(bsz, block_b)
        grid = (num_b_blocks, n_groups)

        grad_u = torch.empty_like(p_out)
        partial_gdecay = torch.empty(
            (num_b_blocks, n_groups, n_neurons), device=p_out.device, dtype=torch.float32
        )
        partial_gthresh = torch.empty_like(partial_gdecay)
        partial_galpha = torch.empty(
            (num_b_blocks, n_groups, 4, n_neurons), device=p_out.device, dtype=torch.float32
        )

        _pulse_lif_bwd_kernel[grid](
            grad_p_c,
            p_out,
            v_pre_out,
            w_bf16,
            decay_c,
            thresh_c,
            alpha_c,
            grad_u,
            partial_gdecay,
            partial_gthresh,
            partial_galpha,
            B=bsz,
            T=seq_len,
            G=n_groups,
            stride_ub=p_out.stride(0),
            stride_ut=p_out.stride(1),
            stride_ug=p_out.stride(2),
            stride_wg=w_bf16.stride(0),
            stride_wrow=w_bf16.stride(1),
            stride_dg=decay_c.stride(0),
            stride_ag=alpha_c.stride(0),
            stride_ad=alpha_c.stride(1),
            stride_pb_blk=partial_gdecay.stride(0),
            stride_pg=partial_gdecay.stride(1),
            stride_pab=partial_galpha.stride(0),
            stride_pag=partial_galpha.stride(1),
            stride_pad=partial_galpha.stride(2),
            BLOCK_B=block_b,
            BLOCK_N=128,
            num_warps=4,
        )

        grad_decay = partial_gdecay.sum(dim=0)
        grad_thresh = partial_gthresh.sum(dim=0)
        grad_alpha = partial_galpha.sum(dim=0)

        # Reconstruct delayed pulse tensor p_del (B, T, G, N) and compute grad_W_rec via batched GEMM
        p_del = torch.zeros_like(p_out)
        for d in range(4):
            lag = d + 1
            if seq_len > lag:
                p_del[:, lag:, :, :] += p_out[:, : seq_len - lag, :, :] * alpha_c[:, d, :].view(
                    1, 1, n_groups, n_neurons
                )

        # grad_W_rec[g, i, j] = sum_{b,t} grad_u[b, t, g, i] * p_del[b, t, g, j]
        grad_u_g = grad_u.permute(2, 3, 0, 1).reshape(n_groups, n_neurons, bsz * seq_len)
        p_del_g = p_del.permute(2, 0, 1, 3).reshape(n_groups, bsz * seq_len, n_neurons)
        grad_w_rec = torch.bmm(grad_u_g, p_del_g)

        return grad_u, grad_w_rec, grad_decay, grad_thresh, grad_alpha


def fused_pulse_lif(
    u: torch.Tensor,
    W_rec: torch.Tensor,
    decay: torch.Tensor,
    thresh: torch.Tensor,
    alpha: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    """Run Numerical-Pulse LIF using fused Triton kernels on CUDA (N=128) or PyTorch fallback."""
    if u.is_cuda and use_triton and u.shape[-1] == 128 and alpha.shape[1] == 4:
        return _FusedPulseLIFAutograd.apply(u, W_rec, decay, thresh, alpha)
    return pulse_lif_reference(u, W_rec, decay, thresh, alpha, bf16_dot=False)
