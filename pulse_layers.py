"""Differentiable Numerical-Pulse LIF + Multi-Delay + E/I layers for hybrid LLMs."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class NumericalPulseLayer(nn.Module):
    """Causal discrete-tick numerical-pulse LIF layer with multi-delays and Dale's law E/I."""

    def __init__(
        self,
        d_model: int,
        n_neurons: int = 128,
        n_delays: int = 4,
        excitatory_ratio: float = 0.8,
        connectivity: str = "sparse",
        sparsity_p: float = 0.15,
        t_ref: int = 2,
        inhib_gain: float = 2.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if connectivity not in ("sparse", "all_to_all"):
            raise ValueError(f"Unsupported connectivity={connectivity!r}")

        self.d_model = d_model
        self.n_neurons = n_neurons
        self.n_delays = n_delays
        self.n_exc = int(round(n_neurons * excitatory_ratio))
        self.n_inh = n_neurons - self.n_exc
        self.connectivity = connectivity
        self.sparsity_p = sparsity_p
        self.t_ref = t_ref
        self.inhib_gain = inhib_gain

        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, n_neurons, bias=True)
        self.in_delay_logits = nn.Parameter(torch.zeros(n_neurons, n_delays))

        init_w = 0.06 if connectivity == "sparse" else 0.012
        inv_sp = math.log(math.expm1(init_w))
        self.w_rec_raw = nn.Parameter(
            torch.full((n_neurons, n_delays * n_neurons), inv_sp)
        )

        # Build deterministic recurrent connectivity mask (zero diagonal per delay block)
        mask_blocks: list[torch.Tensor] = []
        sign_blocks: list[torch.Tensor] = []
        base_signs = torch.ones(n_neurons, dtype=torch.float32)
        if self.n_inh > 0:
            base_signs[self.n_exc :] = -float(inhib_gain)

        for d in range(n_delays):
            if connectivity == "all_to_all":
                block = torch.ones(n_neurons, n_neurons, dtype=torch.float32)
            else:
                gen = torch.Generator().manual_seed(seed + d)
                block = (
                    torch.rand(n_neurons, n_neurons, generator=gen) < sparsity_p
                ).to(torch.float32)
            block.fill_diagonal_(0.0)
            mask_blocks.append(block)
            sign_blocks.append(base_signs)

        self.register_buffer("rec_mask", torch.cat(mask_blocks, dim=1))
        self.register_buffer("ei_sign", torch.cat(sign_blocks, dim=0).unsqueeze(0))

        off_diag = torch.ones(n_neurons, n_neurons, dtype=torch.float32)
        off_diag.fill_diagonal_(0.0)
        self.register_buffer("off_diag_mask", off_diag)

        # Membrane leak (~0.80 => tau_m ~ 4.5 ticks) and learnable firing threshold
        self.tau_logit = nn.Parameter(
            torch.full((n_neurons,), math.log(0.80 / 0.20))
        )
        self.v_thresh = nn.Parameter(torch.ones(n_neurons))

        # Zero-initialized output projection so grafted LLM starts at exact identity
        self.w_out = nn.Linear(n_neurons, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(0.1))

        # Test-time fast STDP weights (never mutated during backprop training)
        self.register_buffer(
            "w_fast", torch.zeros(n_neurons, n_neurons, dtype=torch.float32), persistent=False
        )
        self.last_stats: dict[str, float] | None = None

    def effective_rec_weights(self) -> torch.Tensor:
        """Return Dale's-law E/I signed and topology-masked recurrent weights."""
        return F.softplus(self.w_rec_raw) * self.rec_mask * self.ei_sign

    def reset_fast_weights(self) -> None:
        """Clear fast STDP weight buffer."""
        self.w_fast.zero_()

    def forward(
        self,
        x: torch.Tensor,
        enable_fast_stdp: bool = False,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Run causal discrete-tick numerical-pulse dynamics across sequence dimension T."""
        bsz, seq_len, _ = x.shape
        x_f = x.float()
        u = self.w_in(self.norm(x_f))  # (B, T, N)

        # Causal input delay mixing over taps d = 0 .. n_delays - 1
        tap_weights = F.softmax(self.in_delay_logits, dim=-1)  # (N, D)
        if self.n_delays > 1:
            u_pad = F.pad(u, (0, 0, self.n_delays - 1, 0))
            u_mixed = torch.zeros_like(u)
            for d in range(self.n_delays):
                start = self.n_delays - 1 - d
                u_mixed = u_mixed + u_pad[:, start : start + seq_len, :] * tap_weights[:, d]
        else:
            u_mixed = u * tap_weights[:, 0]

        w_rec_eff = self.effective_rec_weights()
        decay = torch.sigmoid(self.tau_logit)
        thresh = torch.clamp(self.v_thresh, min=0.25)

        v = torch.zeros(bsz, self.n_neurons, device=x.device, dtype=torch.float32)
        ref_count = torch.zeros(bsz, self.n_neurons, device=x.device, dtype=torch.int64)
        pulse_hist = torch.zeros(
            bsz, self.n_delays, self.n_neurons, device=x.device, dtype=torch.float32
        )
        t_ref_tensor = torch.tensor(self.t_ref, device=x.device, dtype=torch.int64)

        use_fast_stdp = bool(enable_fast_stdp and (not self.training))
        if use_fast_stdp and seq_len > 1:
            self.w_fast.zero_()
        x_pre = torch.zeros(self.n_neurons, device=x.device, dtype=torch.float32)
        x_post = torch.zeros(self.n_neurons, device=x.device, dtype=torch.float32)

        pulses_out: list[torch.Tensor] = []
        spikes_total = 0.0
        spikes_e_total = 0.0
        spikes_i_total = 0.0

        for t in range(seq_len):
            rec_drive = F.linear(pulse_hist.reshape(bsz, -1), w_rec_eff)
            if use_fast_stdp:
                rec_drive = rec_drive + F.linear(pulse_hist[:, 0, :], self.w_fast)

            active = (ref_count == 0).to(torch.float32)
            v = (v * decay + u_mixed[:, t, :] + rec_drive) * active

            u_over = v - thresh
            s = _SurrogateSpike.apply(u_over)
            pulse = s * (1.0 + 0.25 * torch.clamp(u_over, 0.0, 1.0))

            s_det = s.detach()
            v = v * (1.0 - s_det)
            ref_count = torch.where(
                s_det > 0.5, t_ref_tensor, torch.clamp(ref_count - 1, min=0)
            )
            if self.n_delays > 1:
                pulse_hist = torch.cat(
                    [pulse.unsqueeze(1), pulse_hist[:, :-1, :]], dim=1
                )
            else:
                pulse_hist = pulse.unsqueeze(1)
            pulses_out.append(pulse)

            if return_stats:
                spikes_total += float(s_det.sum().item())
                spikes_e_total += float(s_det[:, : self.n_exc].sum().item())
                if self.n_inh > 0:
                    spikes_i_total += float(s_det[:, self.n_exc :].sum().item())

            if use_fast_stdp:
                p_mean = pulse.detach().mean(dim=0)
                s_mean = s_det.mean(dim=0)
                x_pre = 0.85 * x_pre + p_mean
                x_post = 0.88 * x_post + s_mean
                dw = 0.01 * (torch.outer(s_mean, x_pre) - torch.outer(x_post, p_mean))
                with torch.no_grad():
                    self.w_fast.mul_(0.98).add_(dw * self.off_diag_mask).clamp_(-0.15, 0.15)

        p_stack = torch.stack(pulses_out, dim=1)
        delta = self.gate * self.w_out(p_stack)
        out = x + delta.to(x.dtype)

        if return_stats:
            denom_all = max(bsz * seq_len * self.n_neurons, 1)
            denom_e = max(bsz * seq_len * self.n_exc, 1)
            denom_i = max(bsz * seq_len * max(self.n_inh, 1), 1)
            fire_rate = spikes_total / denom_all
            e_rate = spikes_e_total / denom_e
            i_rate = (spikes_i_total / denom_i) if self.n_inh > 0 else 0.0
            rel_delta = float(
                (delta.detach().norm() / (x_f.norm() + 1e-8)).item()
            )
            stats = {
                "fire_rate": fire_rate,
                "e_fire_rate": e_rate,
                "i_fire_rate": i_rate,
                "sparsity": 1.0 - fire_rate,
                "rel_delta_norm": rel_delta,
            }
            self.last_stats = stats
            return out, stats

        self.last_stats = None
        return out


class DenseAdapterControl(nn.Module):
    """Parameter-matched zero-init residual GELU MLP adapter control."""

    def __init__(self, d_model: int, d_hidden: int = 185, gate_init: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_hidden, bias=True)
        self.fc2 = nn.Linear(d_hidden, d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(self.norm(x.float())))
        delta = self.gate * self.fc2(h)
        return x + delta.to(x.dtype)


class FusedNumericalPulseLayer(nn.Module):
    """Triton-fused causal Numerical-Pulse LIF layer with multi-delays and Dale's law E/I."""

    def __init__(
        self,
        d_model: int,
        n_neurons: int = 128,
        n_delays: int = 4,
        excitatory_ratio: float = 0.8,
        connectivity: str = "sparse",
        sparsity_p: float = 0.15,
        inhib_gain: float = 2.0,
        gate_init: float = 1.0,
        seed: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if connectivity not in ("sparse", "all_to_all"):
            raise ValueError(f"Unsupported connectivity={connectivity!r}")
        if n_neurons % 128 != 0:
            raise ValueError(f"n_neurons must be a multiple of 128, got {n_neurons}")
        if n_delays != 4:
            raise ValueError(f"FusedNumericalPulseLayer expects n_delays=4, got {n_delays}")

        self.d_model = d_model
        self.n_neurons = n_neurons
        self.group_size = 128
        self.n_groups = n_neurons // 128
        self.n_delays = n_delays
        self.n_exc_per_group = int(round(self.group_size * excitatory_ratio))
        self.n_inh_per_group = self.group_size - self.n_exc_per_group
        self.connectivity = connectivity
        self.sparsity_p = sparsity_p
        self.inhib_gain = inhib_gain
        self.use_triton = use_triton

        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, n_neurons, bias=True)
        nn.init.constant_(self.w_in.bias, 0.15)
        self.in_delay_logits = nn.Parameter(torch.zeros(n_neurons, n_delays))
        self.rec_delay_logits = nn.Parameter(
            torch.zeros(self.n_groups, 4, self.group_size)
        )

        init_w = 0.06 if connectivity == "sparse" else 0.012
        inv_sp = math.log(math.expm1(init_w))
        self.w_rec_raw = nn.Parameter(
            torch.full((self.n_groups, self.group_size, self.group_size), inv_sp)
        )

        mask_groups: list[torch.Tensor] = []
        for g in range(self.n_groups):
            if connectivity == "all_to_all":
                block = torch.ones(self.group_size, self.group_size, dtype=torch.float32)
            else:
                gen = torch.Generator().manual_seed(seed + g * 17)
                block = (
                    torch.rand(self.group_size, self.group_size, generator=gen) < sparsity_p
                ).to(torch.float32)
            block.fill_diagonal_(0.0)
            mask_groups.append(block)
        self.register_buffer("rec_mask", torch.stack(mask_groups, dim=0))

        base_signs = torch.ones(self.group_size, dtype=torch.float32)
        if self.n_inh_per_group > 0:
            base_signs[self.n_exc_per_group :] = -float(inhib_gain)
        ei_sign = base_signs.view(1, 1, self.group_size).expand(
            self.n_groups, 1, self.group_size
        ).clone()
        self.register_buffer("ei_sign", ei_sign)

        self.tau_logit = nn.Parameter(
            torch.full((self.n_groups, self.group_size), math.log(0.85 / 0.15))
        )
        self.v_thresh = nn.Parameter(
            torch.full((self.n_groups, self.group_size), 0.85)
        )

        self.w_out = nn.Linear(n_neurons, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.last_stats: dict[str, float] | None = None

    def effective_rec_weights(self) -> torch.Tensor:
        """Return (G, 128, 128) Dale's-law E/I signed and topology-masked recurrent weights."""
        return F.softplus(self.w_rec_raw) * self.rec_mask * self.ei_sign

    def reset_fast_weights(self) -> None:
        """No-op compatibility hook for HybridPulseLLM."""
        return None

    def forward(
        self,
        x: torch.Tensor,
        enable_fast_stdp: bool = False,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Run causal fused Numerical-Pulse LIF dynamics over sequence T."""
        del enable_fast_stdp
        from triton_pulse_kernel import fused_pulse_lif

        bsz, seq_len, _ = x.shape
        x_f = x.float()
        u = self.w_in(self.norm(x_f))  # (B, T, G*128)

        tap_weights = F.softmax(self.in_delay_logits, dim=-1)
        u_pad = F.pad(u, (0, 0, self.n_delays - 1, 0))
        u_mixed = torch.zeros_like(u)
        for d in range(self.n_delays):
            start = self.n_delays - 1 - d
            u_mixed = u_mixed + u_pad[:, start : start + seq_len, :] * tap_weights[:, d]

        u_g = u_mixed.view(bsz, seq_len, self.n_groups, self.group_size)
        w_rec_eff = self.effective_rec_weights()
        decay = torch.sigmoid(self.tau_logit)
        thresh = torch.clamp(self.v_thresh, min=0.25)
        alpha = F.softmax(self.rec_delay_logits, dim=1)

        p = fused_pulse_lif(
            u_g, w_rec_eff, decay, thresh, alpha, use_triton=self.use_triton
        )
        p_flat = p.reshape(bsz, seq_len, self.n_neurons)
        delta = self.gate * self.w_out(p_flat)
        out = x + delta.to(x.dtype)

        if return_stats:
            active = (p.detach() > 0.0).float()
            fire_rate = float(active.mean().item())
            e_rate = float(active[:, :, :, : self.n_exc_per_group].mean().item())
            i_rate = (
                float(active[:, :, :, self.n_exc_per_group :].mean().item())
                if self.n_inh_per_group > 0
                else 0.0
            )
            rel_delta = float((delta.detach().norm() / (x_f.norm() + 1e-8)).item())
            stats = {
                "fire_rate": fire_rate,
                "e_fire_rate": e_rate,
                "i_fire_rate": i_rate,
                "sparsity": 1.0 - fire_rate,
                "rel_delta_norm": rel_delta,
            }
            self.last_stats = stats
            return out, stats

        self.last_stats = None
        return out


class BipolarPulseLayer(nn.Module):
    """Triton-fused Bipolar Soft-Reset Two-Timescale Pulse LIF with persistent streaming state."""

    def __init__(
        self,
        d_model: int,
        n_neurons: int = 128,
        n_delays: int = 4,
        excitatory_ratio: float = 0.8,
        connectivity: str = "sparse",
        sparsity_p: float = 0.15,
        inhib_gain: float = 2.0,
        gate_init: float = 1.0,
        seed: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if connectivity not in ("sparse", "all_to_all"):
            raise ValueError(f"Unsupported connectivity={connectivity!r}")
        if n_neurons % 128 != 0:
            raise ValueError(f"n_neurons must be a multiple of 128, got {n_neurons}")
        if n_delays != 4:
            raise ValueError(f"BipolarPulseLayer expects n_delays=4, got {n_delays}")

        self.d_model = d_model
        self.n_neurons = n_neurons
        self.group_size = 128
        self.n_groups = n_neurons // 128
        self.n_delays = n_delays
        self.n_exc_per_group = int(round(self.group_size * excitatory_ratio))
        self.n_inh_per_group = self.group_size - self.n_exc_per_group
        self.connectivity = connectivity
        self.sparsity_p = sparsity_p
        self.inhib_gain = inhib_gain
        self.use_triton = use_triton

        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, n_neurons, bias=True)
        nn.init.zeros_(self.w_in.bias)
        self.in_delay_logits = nn.Parameter(torch.zeros(n_neurons, n_delays))
        self.rec_delay_logits = nn.Parameter(
            torch.zeros(self.n_groups, 4, self.group_size)
        )

        init_w = 0.06 if connectivity == "sparse" else 0.012
        inv_sp = math.log(math.expm1(init_w))
        self.w_rec_raw = nn.Parameter(
            torch.full((self.n_groups, self.group_size, self.group_size), inv_sp)
        )

        mask_groups: list[torch.Tensor] = []
        for g in range(self.n_groups):
            if connectivity == "all_to_all":
                block = torch.ones(self.group_size, self.group_size, dtype=torch.float32)
            else:
                gen = torch.Generator().manual_seed(seed + g * 17)
                block = (
                    torch.rand(self.group_size, self.group_size, generator=gen) < sparsity_p
                ).to(torch.float32)
            block.fill_diagonal_(0.0)
            mask_groups.append(block)
        self.register_buffer("rec_mask", torch.stack(mask_groups, dim=0))

        base_signs = torch.ones(self.group_size, dtype=torch.float32)
        if self.n_inh_per_group > 0:
            base_signs[self.n_exc_per_group :] = -float(inhib_gain)
        ei_sign = base_signs.view(1, 1, self.group_size).expand(
            self.n_groups, 1, self.group_size
        ).clone()
        self.register_buffer("ei_sign", ei_sign)

        self.tau_fast_logit = nn.Parameter(
            torch.full((self.n_groups, self.group_size), math.log(0.75 / 0.25))
        )
        self.tau_slow_logit = nn.Parameter(
            torch.full((self.n_groups, self.group_size), math.log(0.96 / 0.04))
        )
        self.v_thresh = nn.Parameter(
            torch.full((self.n_groups, self.group_size), 0.65)
        )
        self.slow_mix_logit = nn.Parameter(
            torch.zeros(self.n_groups, self.group_size)
        )

        self.w_out = nn.Linear(n_neurons, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

        self._stream_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.last_stats: dict[str, float] | None = None

    def effective_rec_weights(self) -> torch.Tensor:
        """Return (G, 128, 128) Dale's-law E/I signed and topology-masked recurrent weights."""
        return F.softplus(self.w_rec_raw) * self.rec_mask * self.ei_sign

    def reset_fast_weights(self) -> None:
        """No-op compatibility hook for HybridPulseLLM."""
        return None

    def reset_stream_state(self) -> None:
        """Clear carried cross-chunk streaming state."""
        self._stream_state = None

    def detach_stream_state(self) -> None:
        """Detach carried cross-chunk streaming state from autograd graph."""
        if self._stream_state is not None:
            v, m, ph, uh = self._stream_state
            self._stream_state = (v.detach(), m.detach(), ph.detach(), uh.detach())

    def forward(
        self,
        x: torch.Tensor,
        enable_fast_stdp: bool = False,
        return_stats: bool = False,
        persistent_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Run Bipolar Soft-Reset Two-Timescale Pulse LIF with optional carried state."""
        del enable_fast_stdp
        from triton_bipolar_pulse_kernel import bipolar_pulse_lif

        bsz, seq_len, _ = x.shape
        x_f = x.float()
        u = self.w_in(self.norm(x_f))  # (B, T, G*128)

        v_init = m_init = p_hist_init = None
        if persistent_state and self._stream_state is not None and self._stream_state[0].shape[0] == bsz:
            v_init, m_init, p_hist_init, u_hist = self._stream_state
            u_cat = torch.cat([u_hist, u], dim=1)
        else:
            u_cat = F.pad(u, (0, 0, self.n_delays - 1, 0))

        tap_weights = F.softmax(self.in_delay_logits, dim=-1)
        u_mixed = torch.zeros_like(u)
        for d in range(self.n_delays):
            start = (self.n_delays - 1) - d
            u_mixed = u_mixed + u_cat[:, start : start + seq_len, :] * tap_weights[:, d]

        u_g = u_mixed.view(bsz, seq_len, self.n_groups, self.group_size)
        w_rec_eff = self.effective_rec_weights()
        decay_fast = torch.sigmoid(self.tau_fast_logit)
        decay_slow = torch.sigmoid(self.tau_slow_logit)
        thresh = torch.clamp(self.v_thresh, min=0.20)
        alpha = F.softmax(self.rec_delay_logits, dim=1)
        beta_slow = 0.5 * torch.sigmoid(self.slow_mix_logit)

        p, v_final, m_final, p_hist_final = bipolar_pulse_lif(
            u_g,
            w_rec_eff,
            decay_fast,
            decay_slow,
            thresh,
            alpha,
            beta_slow,
            v_init=v_init,
            m_init=m_init,
            p_hist_init=p_hist_init,
            use_triton=self.use_triton,
        )

        if persistent_state:
            u_hist_next = u_cat[:, -(self.n_delays - 1) :, :]
            if self.training:
                self._stream_state = (v_final, m_final, p_hist_final, u_hist_next)
            else:
                self._stream_state = (
                    v_final.detach(),
                    m_final.detach(),
                    p_hist_final.detach(),
                    u_hist_next.detach(),
                )

        p_flat = p.reshape(bsz, seq_len, self.n_neurons)
        delta = self.gate * self.w_out(p_flat)
        out = x + delta.to(x.dtype)

        if return_stats:
            p_det = p.detach()
            pos = (p_det > 0.0).float()
            neg = (p_det < 0.0).float()
            active = pos + neg
            fire_rate = float(active.mean().item())
            pos_rate = float(pos.mean().item())
            neg_rate = float(neg.mean().item())
            e_rate = float(active[:, :, :, : self.n_exc_per_group].mean().item())
            i_rate = (
                float(active[:, :, :, self.n_exc_per_group :].mean().item())
                if self.n_inh_per_group > 0
                else 0.0
            )
            rel_delta = float((delta.detach().norm() / (x_f.norm() + 1e-8)).item())
            stats = {
                "fire_rate": fire_rate,
                "pos_fire_rate": pos_rate,
                "neg_fire_rate": neg_rate,
                "e_fire_rate": e_rate,
                "i_fire_rate": i_rate,
                "sparsity": 1.0 - fire_rate,
                "rel_delta_norm": rel_delta,
            }
            self.last_stats = stats
            return out, stats

        self.last_stats = None
        return out


class StableBipolarPulseLayer(nn.Module):
    """Hard-Reset Bounded Bipolar Two-Timescale Pulse LIF with sparse/all-to-all E/I."""

    def __init__(
        self,
        d_model: int,
        n_neurons: int = 128,
        n_delays: int = 4,
        excitatory_ratio: float = 0.8,
        connectivity: str = "sparse",
        sparsity_p: float = 0.15,
        inhib_gain: float = 2.0,
        gate_init: float = 1.0,
        seed: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if connectivity not in ("sparse", "all_to_all"):
            raise ValueError(f"Unsupported connectivity={connectivity!r}")
        if n_neurons % 128 != 0:
            raise ValueError(f"n_neurons must be a multiple of 128, got {n_neurons}")
        if n_delays != 4:
            raise ValueError(f"StableBipolarPulseLayer expects n_delays=4, got {n_delays}")

        self.d_model = d_model
        self.n_neurons = n_neurons
        self.group_size = 128
        self.n_groups = n_neurons // 128
        self.n_delays = n_delays
        self.n_exc_per_group = int(round(self.group_size * excitatory_ratio))
        self.n_inh_per_group = self.group_size - self.n_exc_per_group
        self.connectivity = connectivity
        self.sparsity_p = sparsity_p
        self.inhib_gain = inhib_gain
        self.use_triton = use_triton

        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, n_neurons, bias=True)
        nn.init.zeros_(self.w_in.bias)
        self.in_delay_logits = nn.Parameter(torch.zeros(n_neurons, n_delays))
        self.rec_delay_logits = nn.Parameter(
            torch.zeros(self.n_groups, 4, self.group_size)
        )

        init_w = 0.05 if connectivity == "sparse" else 0.012
        inv_sp = math.log(math.expm1(init_w))
        self.w_rec_raw = nn.Parameter(
            torch.full((self.n_groups, self.group_size, self.group_size), inv_sp)
        )

        mask_groups: list[torch.Tensor] = []
        for g in range(self.n_groups):
            if connectivity == "all_to_all":
                block = torch.ones(self.group_size, self.group_size, dtype=torch.float32)
            else:
                gen = torch.Generator().manual_seed(seed + g * 17)
                block = (
                    torch.rand(self.group_size, self.group_size, generator=gen) < sparsity_p
                ).to(torch.float32)
            block.fill_diagonal_(0.0)
            mask_groups.append(block)
        self.register_buffer("rec_mask", torch.stack(mask_groups, dim=0))

        base_signs = torch.ones(self.group_size, dtype=torch.float32)
        if self.n_inh_per_group > 0:
            base_signs[self.n_exc_per_group :] = -float(inhib_gain)
        ei_sign = base_signs.view(1, 1, self.group_size).expand(
            self.n_groups, 1, self.group_size
        ).clone()
        self.register_buffer("ei_sign", ei_sign)

        self.tau_fast_logit = nn.Parameter(
            torch.full((self.n_groups, self.group_size), math.log(0.75 / 0.25))
        )
        self.tau_slow_logit = nn.Parameter(
            torch.full((self.n_groups, self.group_size), math.log(0.96 / 0.04))
        )
        self.v_thresh = nn.Parameter(
            torch.full((self.n_groups, self.group_size), 0.65)
        )
        self.slow_mix_logit = nn.Parameter(
            torch.zeros(self.n_groups, self.group_size)
        )

        self.w_out = nn.Linear(n_neurons, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.last_stats: dict[str, float] | None = None

    def effective_rec_weights(self) -> torch.Tensor:
        """Return bounded (G, 128, 128) Dale's-law E/I signed recurrent weights."""
        return torch.clamp(F.softplus(self.w_rec_raw), max=0.35) * self.rec_mask * self.ei_sign

    def reset_fast_weights(self) -> None:
        """No-op compatibility hook."""
        return None

    def forward(
        self,
        x: torch.Tensor,
        enable_fast_stdp: bool = False,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Run Hard-Reset Bounded Bipolar Two-Timescale LIF across sequence T."""
        del enable_fast_stdp
        from triton_stable_bipolar_kernel import stable_bipolar_lif

        bsz, seq_len, _ = x.shape
        x_f = x.float()
        u = self.w_in(self.norm(x_f))

        tap_weights = F.softmax(self.in_delay_logits, dim=-1)
        u_pad = F.pad(u, (0, 0, self.n_delays - 1, 0))
        u_mixed = torch.zeros_like(u)
        for d in range(self.n_delays):
            start = self.n_delays - 1 - d
            u_mixed = u_mixed + u_pad[:, start : start + seq_len, :] * tap_weights[:, d]

        u_g = u_mixed.view(bsz, seq_len, self.n_groups, self.group_size)
        w_rec_eff = self.effective_rec_weights()
        decay_fast = torch.sigmoid(self.tau_fast_logit)
        decay_slow = torch.sigmoid(self.tau_slow_logit)
        thresh = torch.clamp(self.v_thresh, min=0.20)
        alpha = F.softmax(self.rec_delay_logits, dim=1)
        beta_slow = 0.5 * torch.sigmoid(self.slow_mix_logit)

        p = stable_bipolar_lif(
            u_g,
            w_rec_eff,
            decay_fast,
            decay_slow,
            thresh,
            alpha,
            beta_slow,
            use_triton=self.use_triton,
        )

        p_flat = p.reshape(bsz, seq_len, self.n_neurons)
        delta = self.gate * self.w_out(p_flat)
        out = x + delta.to(x.dtype)

        if return_stats:
            p_det = p.detach()
            pos = (p_det > 0.0).float()
            neg = (p_det < 0.0).float()
            active = pos + neg
            fire_rate = float(active.mean().item())
            pos_rate = float(pos.mean().item())
            neg_rate = float(neg.mean().item())
            e_rate = float(active[:, :, :, : self.n_exc_per_group].mean().item())
            i_rate = (
                float(active[:, :, :, self.n_exc_per_group :].mean().item())
                if self.n_inh_per_group > 0
                else 0.0
            )
            rel_delta = float((delta.detach().norm() / (x_f.norm() + 1e-8)).item())
            stats = {
                "fire_rate": fire_rate,
                "pos_fire_rate": pos_rate,
                "neg_fire_rate": neg_rate,
                "e_fire_rate": e_rate,
                "i_fire_rate": i_rate,
                "sparsity": 1.0 - fire_rate,
                "rel_delta_norm": rel_delta,
            }
            self.last_stats = stats
            return out, stats

        self.last_stats = None
        return out
