"""100% Pure Biological Numerical-Pulse Language Model (zero Attention, zero MLPs).

Replaces every transformer self-attention and SwiGLU/MLP block with pure Triton-fused
`StableBipolarLIF` two-timescale Leaky Integrate-and-Fire numerical-pulse neurons under:
- 80/20 Dale's Law Excitatory/Inhibitory synaptic signs
- Causal 4-tap axonal delays (feedforward, cross-layer bottom-up, and recurrent)
- Optional all-to-all bottom-up cross-layer biological connectome linking earlier layers'
  pulse streams directly into deeper layers (`L0..L_{k-1} -> L_k`)
- An exact iso-body-parameter `LlamaForCausalLM` (RoPE Attention + SwiGLU) control builder
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from triton_stable_bipolar_kernel import stable_bipolar_lif


def _causal_group_delay_mix(
    x: torch.Tensor,
    logits: torch.Tensor,
    n_delays: int,
) -> torch.Tensor:
    """Apply causal `n_delays`-tap per-neuron axonal delay mixing on `(B, T, G, N)`."""
    seq_len = x.shape[1]
    w = F.softmax(logits.float(), dim=-1)  # (G, N, D)
    padded = F.pad(x.float(), (0, 0, 0, 0, n_delays - 1, 0))
    out = torch.zeros_like(x, dtype=torch.float32)
    for d in range(n_delays):
        start = (n_delays - 1) - d
        out = out + padded[:, start : start + seq_len, :, :] * w[:, :, d].unsqueeze(0).unsqueeze(0)
    return out


class _BiologicalLIFPool(nn.Module):
    """Multi-group Triton-fused Stable Bipolar LIF cortical pool with Dale's Law & delays."""

    def __init__(
        self,
        d_model: int,
        n_groups: int,
        group_size: int = 128,
        n_prev_neurons: int = 0,
        prev_ei_signs: torch.Tensor | None = None,
        n_delays: int = 4,
        exc_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        resid_std: float = 0.02,
        seed: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_groups = int(n_groups)
        self.group_size = int(group_size)
        self.total_neurons = self.n_groups * self.group_size
        self.n_prev_neurons = int(n_prev_neurons)
        self.n_delays = int(n_delays)
        self.use_triton = bool(use_triton)

        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, self.total_neurons, bias=True)
        nn.init.normal_(self.w_in.weight, mean=0.0, std=0.65 / math.sqrt(max(1, d_model)))
        nn.init.zeros_(self.w_in.bias)

        self.in_delay_logits = nn.Parameter(torch.zeros(self.n_groups, self.group_size, n_delays))
        self.rec_delay_logits = nn.Parameter(torch.zeros(self.n_groups, 4, self.group_size))

        inv_rec = math.log(math.expm1(0.03))
        self.w_rec_raw = nn.Parameter(
            torch.full((self.n_groups, self.group_size, self.group_size), inv_rec, dtype=torch.float32)
        )

        # 80/20 Dale's Law per group, non-diagonal recurrent mask
        n_exc = max(1, int(round(self.group_size * exc_ratio)))
        if self.group_size >= 2:
            n_exc = min(self.group_size - 1, n_exc)
        self.n_exc_per_group = n_exc
        self.n_inh_per_group = self.group_size - n_exc

        rec_mask = torch.ones(self.n_groups, self.group_size, self.group_size, dtype=torch.float32)
        for g in range(self.n_groups):
            rec_mask[g].fill_diagonal_(0.0)
        self.register_buffer("rec_mask", rec_mask)

        ei_vec = torch.ones(self.group_size, dtype=torch.float32)
        if self.n_inh_per_group > 0:
            ei_vec[n_exc:] = -float(inhib_gain)
        self.register_buffer("ei_sign_group", ei_vec.view(1, 1, self.group_size))
        self.register_buffer("ei_sign_flat", ei_vec.repeat(self.n_groups))

        fan_rec = math.sqrt(max(1, self.group_size - 1))
        self.register_buffer("rec_scale", torch.tensor(1.0 / fan_rec, dtype=torch.float32))

        if self.n_prev_neurons > 0:
            if prev_ei_signs is None or prev_ei_signs.numel() != self.n_prev_neurons:
                raise ValueError("prev_ei_signs must match n_prev_neurons")
            inv_cross = math.log(math.expm1(0.02))
            self.w_cross_raw = nn.Parameter(
                torch.full((self.total_neurons, self.n_prev_neurons), inv_cross, dtype=torch.float32)
            )
            self.cross_delay_logits = nn.Parameter(
                torch.zeros(self.n_groups, self.group_size, n_delays)
            )
            self.register_buffer("cross_ei_sign", prev_ei_signs.float().view(1, self.n_prev_neurons))
            self.register_buffer(
                "cross_scale",
                torch.tensor(1.0 / math.sqrt(float(self.n_prev_neurons)), dtype=torch.float32),
            )
        else:
            self.w_cross_raw = None
            self.cross_delay_logits = None

        self.tau_fast_logit = nn.Parameter(torch.full((self.n_groups, self.group_size), math.log(0.75 / 0.25)))
        self.tau_slow_logit = nn.Parameter(torch.full((self.n_groups, self.group_size), math.log(0.95 / 0.05)))
        self.v_thresh = nn.Parameter(torch.full((self.n_groups, self.group_size), 0.45))
        self.slow_mix_logit = nn.Parameter(torch.zeros(self.n_groups, self.group_size))

        self.w_out = nn.Linear(self.total_neurons, d_model, bias=False)
        nn.init.normal_(self.w_out.weight, mean=0.0, std=float(resid_std))
        self.gate = nn.Parameter(torch.tensor(1.0))

        self._seed = seed

    def effective_cross_weights(self) -> torch.Tensor | None:
        if self.w_cross_raw is None:
            return None
        return (
            torch.clamp(F.softplus(self.w_cross_raw), max=0.45)
            * self.cross_ei_sign  # type: ignore[operator]
            * self.cross_scale  # type: ignore[operator]
        )

    def forward(
        self,
        h: torch.Tensor,
        prev_pulses: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float] | None]:
        bsz, seq_len, _ = h.shape
        h_f = h.float()
        u_proj = self.w_in(self.norm(h_f)).view(bsz, seq_len, self.n_groups, self.group_size)
        u_mixed = _causal_group_delay_mix(u_proj, self.in_delay_logits, self.n_delays)

        bu_drive_rms = 0.0
        w_cross_eff = self.effective_cross_weights()
        if w_cross_eff is not None and prev_pulses is not None and self.cross_delay_logits is not None:
            bu_raw = F.linear(prev_pulses.float(), w_cross_eff).view(
                bsz, seq_len, self.n_groups, self.group_size
            )
            bu_mixed = _causal_group_delay_mix(bu_raw, self.cross_delay_logits, self.n_delays)
            bu_drive_rms = float(bu_mixed.detach().pow(2).mean().sqrt().item())
            u_mixed = u_mixed + bu_mixed

        w_rec_eff = (
            torch.clamp(F.softplus(self.w_rec_raw), max=0.45)
            * self.rec_mask
            * self.ei_sign_group
            * self.rec_scale
        )
        decay_fast = torch.sigmoid(self.tau_fast_logit)
        decay_slow = torch.sigmoid(self.tau_slow_logit)
        thresh = torch.clamp(self.v_thresh, min=0.20)
        alpha = F.softmax(self.rec_delay_logits, dim=1)
        beta_slow = 0.5 * torch.sigmoid(self.slow_mix_logit)

        triton_active = bool(self.use_triton and h.is_cuda)
        p_raw = stable_bipolar_lif(
            u_mixed,
            w_rec_eff,
            decay_fast,
            decay_slow,
            thresh,
            alpha,
            beta_slow,
            use_triton=triton_active,
        )  # (B, T, G, N)
        p_flat = p_raw.reshape(bsz, seq_len, self.total_neurons)
        delta = self.gate * self.w_out(p_flat)
        out = h + delta.to(h.dtype)

        stats: dict[str, float] | None = None
        if return_stats:
            p_det = p_raw.detach()
            active = (p_det.abs() > 0.0).float()
            fire_rate = float(active.mean().item())
            e_rate = float(active[:, :, :, : self.n_exc_per_group].mean().item())
            i_rate = (
                float(active[:, :, :, self.n_exc_per_group :].mean().item())
                if self.n_inh_per_group > 0
                else 0.0
            )
            stats = {
                "fire_rate": fire_rate,
                "sparsity": 1.0 - fire_rate,
                "e_fire_rate": e_rate,
                "i_fire_rate": i_rate,
                "bu_drive_rms": bu_drive_rms,
                "rel_delta_norm": float((delta.detach().norm() / (h_f.norm() + 1e-8)).item()),
            }

        return out, p_flat, stats


class PurePulseBlock(nn.Module):
    """Single pure biological cortical layer: Temporal/Connectome LIF + Interneuron LIF."""

    def __init__(
        self,
        d_model: int,
        n_temporal_groups: int = 2,
        n_inter_groups: int = 4,
        group_size: int = 128,
        n_prev_neurons: int = 0,
        prev_ei_signs: torch.Tensor | None = None,
        n_delays: int = 4,
        exc_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        num_layers: int = 8,
        seed: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        resid_std = 0.02 / math.sqrt(2.0 * max(1, num_layers))
        self.temporal_pool = _BiologicalLIFPool(
            d_model=d_model,
            n_groups=n_temporal_groups,
            group_size=group_size,
            n_prev_neurons=n_prev_neurons,
            prev_ei_signs=prev_ei_signs,
            n_delays=n_delays,
            exc_ratio=exc_ratio,
            inhib_gain=inhib_gain,
            resid_std=resid_std,
            seed=seed,
            use_triton=use_triton,
        )
        self.inter_pool = _BiologicalLIFPool(
            d_model=d_model,
            n_groups=n_inter_groups,
            group_size=group_size,
            n_prev_neurons=0,
            prev_ei_signs=None,
            n_delays=n_delays,
            exc_ratio=exc_ratio,
            inhib_gain=inhib_gain,
            resid_std=resid_std,
            seed=seed + 101,
            use_triton=use_triton,
        )

    def forward(
        self,
        h: torch.Tensor,
        prev_pulses: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float] | None]:
        h, p_temp, st1 = self.temporal_pool(h, prev_pulses=prev_pulses, return_stats=return_stats)
        h, _, st2 = self.inter_pool(h, prev_pulses=None, return_stats=return_stats)
        stats: dict[str, float] | None = None
        if return_stats and st1 is not None and st2 is not None:
            stats = {
                "fire_rate": 0.5 * (st1["fire_rate"] + st2["fire_rate"]),
                "sparsity": 0.5 * (st1["sparsity"] + st2["sparsity"]),
                "e_fire_rate": 0.5 * (st1["e_fire_rate"] + st2["e_fire_rate"]),
                "i_fire_rate": 0.5 * (st1["i_fire_rate"] + st2["i_fire_rate"]),
                "bu_drive_rms": st1["bu_drive_rms"],
            }
        return h, p_temp, stats


class PurePulseLM(nn.Module):
    """100% Pure Biological Numerical-Pulse Language Model (zero Attention, zero MLPs)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 8,
        n_temporal_groups: int = 2,
        n_inter_groups: int = 4,
        group_size: int = 128,
        use_connectome: bool = True,
        n_delays: int = 4,
        exc_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        seed: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.n_temporal_groups = int(n_temporal_groups)
        self.n_inter_groups = int(n_inter_groups)
        self.group_size = int(group_size)
        self.use_connectome = bool(use_connectome)

        self.embed_tokens = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

        temp_dim = self.n_temporal_groups * self.group_size
        n_exc = max(1, int(round(self.group_size * exc_ratio)))
        if self.group_size >= 2:
            n_exc = min(self.group_size - 1, n_exc)
        ei_group = torch.ones(self.group_size, dtype=torch.float32)
        if self.group_size - n_exc > 0:
            ei_group[n_exc:] = -float(inhib_gain)
        ei_block = ei_group.repeat(self.n_temporal_groups)

        blocks: list[PurePulseBlock] = []
        cum_signs: list[torch.Tensor] = []
        cum_neurons = 0
        for l_idx in range(self.num_layers):
            prev_n = cum_neurons if (self.use_connectome and l_idx > 0) else 0
            prev_s = torch.cat(cum_signs, dim=0) if (self.use_connectome and l_idx > 0) else None
            blocks.append(
                PurePulseBlock(
                    d_model=self.d_model,
                    n_temporal_groups=self.n_temporal_groups,
                    n_inter_groups=self.n_inter_groups,
                    group_size=self.group_size,
                    n_prev_neurons=prev_n,
                    prev_ei_signs=prev_s,
                    n_delays=n_delays,
                    exc_ratio=exc_ratio,
                    inhib_gain=inhib_gain,
                    num_layers=self.num_layers,
                    seed=seed + 1000 * l_idx,
                    use_triton=use_triton,
                )
            )
            cum_signs.append(ei_block)
            cum_neurons += temp_dim

        self.layers = nn.ModuleList(blocks)
        self.norm = nn.RMSNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        self._last_stats: list[dict[str, float]] = []

    def body_parameter_count(self) -> int:
        """Count non-embedding parameters (layers + final RMSNorm)."""
        emb_id = id(self.embed_tokens.weight)
        return sum(p.numel() for p in self.parameters() if id(p) != emb_id)

    def total_parameter_count(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def forward(
        self,
        input_ids: torch.Tensor,
        return_stats: bool = False,
        return_rasters: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del kwargs
        h = self.embed_tokens(input_ids)
        emitted_temporal: list[torch.Tensor] = []
        layer_stats: list[dict[str, float]] = []
        rasters: list[torch.Tensor] = []

        for l_idx, block in enumerate(self.layers):
            prev_cat = (
                torch.cat(emitted_temporal, dim=-1)
                if (self.use_connectome and l_idx > 0)
                else None
            )
            h, p_temp, st = block(h, prev_pulses=prev_cat, return_stats=return_stats)
            emitted_temporal.append(p_temp)
            if return_rasters:
                rasters.append(p_temp.detach()[0].abs().mean(dim=-1))  # (T,)
            if st is not None:
                layer_stats.append(st)

        self._last_stats = layer_stats
        logits = self.lm_head(self.norm(h).to(self.lm_head.weight.dtype))
        out = SimpleNamespace(logits=logits)
        if return_rasters:
            out.layer_rasters = torch.stack(rasters, dim=0)  # (num_layers, T)
        return out

    @torch.no_grad()
    def generate_text(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_ctx: int = 256,
    ) -> str:
        """Clean causal text generation using exact trained LIF + delay history."""
        self.eval()
        dev = self.embed_tokens.weight.device
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not p_ids:
            p_ids = [tokenizer.eos_token_id or 0]
        cur = torch.tensor([p_ids], dtype=torch.long, device=dev)

        for _ in range(max_new_tokens):
            ctx = cur[:, -max_ctx:]
            logits = self.forward(ctx).logits[:, -1, :].float()
            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                scaled = logits / float(temperature)
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_probs, dim=-1)
                    remove = cdf - sorted_probs > float(top_p)
                    sorted_probs[remove] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
                    next_id = sorted_idx.gather(-1, sampled_rel)
                else:
                    next_id = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, next_id], dim=1)
            if tokenizer.eos_token_id is not None and int(next_id.item()) == int(tokenizer.eos_token_id):
                break

        gen_ids = cur[0, len(p_ids) :].tolist()
        return tokenizer.decode(gen_ids, skip_special_tokens=True)

    @torch.no_grad()
    def analyze_connectome_blocks(self) -> dict[str, Any]:
        """Return `num_layers x num_layers` bottom-up coupling matrix across PurePulseBlocks."""
        L = self.num_layers
        mat = torch.zeros(L, L, dtype=torch.float32)
        if self.use_connectome:
            temp_dim = self.n_temporal_groups * self.group_size
            for dst_l, block in enumerate(self.layers):
                w_eff = block.temporal_pool.effective_cross_weights()  # type: ignore[union-attr]
                if w_eff is None:
                    continue
                w_cpu = w_eff.detach().cpu()
                for src_l in range(dst_l):
                    blk = w_cpu[:, src_l * temp_dim : (src_l + 1) * temp_dim]
                    mat[dst_l, src_l] = float(blk.abs().mean().item())
        return {"layer_abs_matrix": mat.tolist()}

    def state_dict_payload(self) -> dict[str, Any]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}


def build_iso_tiny_transformer(
    vocab_size: int,
    target_body_params: int,
    d_model: int = 256,
    num_layers: int = 8,
    num_heads: int = 8,
    num_kv_heads: int = 4,
    max_position_embeddings: int = 1024,
) -> LlamaForCausalLM:
    """Construct a weight-tied LlamaForCausalLM whose body params match `target_body_params`."""
    best_cfg: LlamaConfig | None = None
    best_diff = float("inf")
    # Search intermediate_size multiples of 16 cleanly
    for mult in range(2, 128):
        inter = mult * 16
        cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=d_model,
            intermediate_size=inter,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
        )
        attn_params = (
            d_model * d_model
            + d_model * (d_model * num_kv_heads // num_heads) * 2
            + d_model * d_model
        )
        mlp_params = 3 * d_model * inter
        norm_params = 2 * d_model
        est_body = num_layers * (attn_params + mlp_params + norm_params) + d_model
        diff = abs(est_body - target_body_params)
        if diff < best_diff:
            best_diff = diff
            best_cfg = cfg
    assert best_cfg is not None
    model = LlamaForCausalLM(best_cfg)
    model.tie_weights()
    return model


def transformer_body_parameter_count(model: LlamaForCausalLM) -> int:
    emb_id = id(model.model.embed_tokens.weight)
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) == emb_id or id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
    return total


@torch.no_grad()
def generate_transformer_text(
    model: LlamaForCausalLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_ctx: int = 256,
) -> str:
    """Identical causal sampler for fair side-by-side text generation with `PurePulseLM`."""
    model.eval()
    dev = model.model.embed_tokens.weight.device
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not p_ids:
        p_ids = [tokenizer.eos_token_id or 0]
    cur = torch.tensor([p_ids], dtype=torch.long, device=dev)

    for _ in range(max_new_tokens):
        ctx = cur[:, -max_ctx:]
        logits = model(ctx).logits[:, -1, :].float()
        if temperature <= 0.0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / float(temperature), dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            remove = cdf - sorted_probs > float(top_p)
            sorted_probs[remove] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
            next_id = sorted_idx.gather(-1, sampled_rel)
        cur = torch.cat([cur, next_id], dim=1)
        if tokenizer.eos_token_id is not None and int(next_id.item()) == int(tokenizer.eos_token_id):
            break

    gen_ids = cur[0, len(p_ids) :].tolist()
    return tokenizer.decode(gen_ids, skip_special_tokens=True)
