from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from triton_stable_bipolar_kernel import stable_bipolar_lif


def _causal_delay_mix(tensor: torch.Tensor, logits: torch.Tensor, n_delays: int) -> torch.Tensor:
    seq_len = tensor.shape[1]
    w = F.softmax(logits.float(), dim=-1)
    padded = F.pad(tensor.float(), (0, 0, n_delays - 1, 0))
    out = torch.zeros_like(tensor, dtype=torch.float32)
    for d in range(n_delays):
        start = (n_delays - 1) - d
        out = out + padded[:, start : start + seq_len, :] * w[:, d]
    return out


class RandomSwiGLUReplacement(nn.Module):
    def __init__(self, d_model: int, k_rand: int, gate_init: float = 1.0, seed: int = 42) -> None:
        super().__init__()
        self.d_model = d_model
        self.k_rand = k_rand
        gen = torch.Generator().manual_seed(seed)
        self.gate_proj = nn.Linear(d_model, k_rand, bias=False)
        self.up_proj = nn.Linear(d_model, k_rand, bias=False)
        self.down_proj = nn.Linear(k_rand, d_model, bias=False)
        nn.init.kaiming_uniform_(self.gate_proj.weight, a=math.sqrt(5), generator=gen)
        nn.init.kaiming_uniform_(self.up_proj.weight, a=math.sqrt(5), generator=gen)
        nn.init.zeros_(self.down_proj.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(self, x_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        z = F.silu(self.gate_proj(x_norm)) * self.up_proj(x_norm)
        delta = (self.gate.to(z.dtype) * self.down_proj(z)).to(x_norm.dtype)
        rel_delta = float((delta.detach().float().norm() / (x_norm.detach().float().norm() + 1e-8)).item())
        return delta, z, rel_delta


class IsolatedBioPulseReplacement(nn.Module):
    def __init__(self, d_model: int, k_bio: int, excitatory_ratio: float = 0.8,
                 inhib_gain: float = 1.2, n_delays: int = 4, gate_init: float = 1.0,
                 use_triton: bool = True, seed: int = 42) -> None:
        super().__init__()
        assert 1 <= k_bio <= 128
        self.d_model = d_model
        self.k_bio = k_bio
        self.n_delays = n_delays
        self.use_triton = use_triton
        n_exc = max(1, int(round(excitatory_ratio * k_bio)))
        n_inh = k_bio - n_exc
        ei_sign = torch.ones(k_bio, dtype=torch.float32)
        ei_sign[n_exc:] = -inhib_gain
        rec_mask = torch.ones(k_bio, k_bio, dtype=torch.float32) - torch.eye(k_bio, dtype=torch.float32)
        self.register_buffer("ei_sign", ei_sign)
        self.register_buffer("rec_mask", rec_mask)
        fan_in_scale = 1.0 / math.sqrt(max(k_bio - 1, 1))
        self.fan_in_scale = fan_in_scale
        gen = torch.Generator().manual_seed(seed)
        self.w_in = nn.Linear(d_model, k_bio, bias=True)
        nn.init.zeros_(self.w_in.bias)
        nn.init.kaiming_uniform_(self.w_in.weight, a=math.sqrt(5), generator=gen)
        self.in_delay_logits = nn.Parameter(torch.zeros(k_bio, n_delays))
        self.rec_delay_logits = nn.Parameter(torch.zeros(1, n_delays, k_bio))
        self.tau_fast_logit = nn.Parameter(torch.full((1, k_bio), math.log(0.75 / 0.25)))
        self.tau_slow_logit = nn.Parameter(torch.full((1, k_bio), math.log(0.96 / 0.04)))
        self.v_thresh = nn.Parameter(torch.full((1, k_bio), 0.65))
        self.slow_mix_logit = nn.Parameter(torch.zeros(1, k_bio))
        self.w_rec_raw = nn.Parameter(torch.full((k_bio, k_bio), math.log(math.expm1(0.015))))
        self.w_out = nn.Linear(k_bio, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(self, x_norm: torch.Tensor, return_stats: bool = False) -> tuple[torch.Tensor, torch.Tensor, dict[str, float] | None]:
        x_f = x_norm.float()
        u_in = _causal_delay_mix(self.w_in(x_f), self.in_delay_logits, self.n_delays)
        w_rec_eff = torch.clamp(F.softplus(self.w_rec_raw), max=0.50) * self.rec_mask * self.ei_sign.view(1, -1) * self.fan_in_scale
        p = stable_bipolar_lif(
            u_in.unsqueeze(2),
            w_rec_eff.unsqueeze(0),
            torch.sigmoid(self.tau_fast_logit),
            torch.sigmoid(self.tau_slow_logit),
            torch.clamp(self.v_thresh, min=0.20),
            F.softmax(self.rec_delay_logits, dim=1),
            0.5 * torch.sigmoid(self.slow_mix_logit),
            use_triton=bool(self.use_triton and x_norm.is_cuda),
        ).squeeze(2)
        delta = (self.gate * self.w_out(p)).to(x_norm.dtype)
        stats = None
        if return_stats:
            p_det = p.detach()
            pos = (p_det > 0.0).float()
            neg = (p_det < 0.0).float()
            active = pos + neg
            n_exc = max(1, int(round(0.8 * self.k_bio)))
            if self.k_bio >= 2:
                n_exc = min(self.k_bio - 1, n_exc)
            fire_rate = float(active.mean().item())
            e_fire_rate = float(active[:, :, :n_exc].mean().item()) if n_exc > 0 else 0.0
            i_fire_rate = float(active[:, :, n_exc:].mean().item()) if (self.k_bio - n_exc) > 0 else 0.0
            bio_rel_delta_norm = float((delta.detach().float().norm() / (x_f.detach().norm() + 1e-8)).item())
            stats = {
                "fire_rate": fire_rate,
                "sparsity": 1.0 - fire_rate,
                "e_fire_rate": e_fire_rate,
                "i_fire_rate": i_fire_rate,
                "pos_fire_rate": float(pos.mean().item()),
                "neg_fire_rate": float(neg.mean().item()),
                "bio_rel_delta_norm": bio_rel_delta_norm,
            }
        return delta.to(x_norm.dtype), p, stats


class PrunedReplacedMLPWrapper(nn.Module):
    def __init__(self, pruned_mlp: nn.Module, bio_branch: IsolatedBioPulseReplacement | None = None,
                 rand_branch: RandomSwiGLUReplacement | None = None, layer_idx: int = 0) -> None:
        super().__init__()
        self.pruned_mlp = pruned_mlp
        self.bio_branch = bio_branch
        self.rand_branch = rand_branch
        self.layer_idx = layer_idx
        self.collect_stats = False
        self.last_stats: dict[str, float] | None = None
        self.last_bio_pulses: torch.Tensor | None = None
        self.last_rand_acts: torch.Tensor | None = None
        for p in self.pruned_mlp.parameters():
            p.requires_grad = False

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        out = self.pruned_mlp(x_norm)
        stats: dict[str, float] = {}
        if self.bio_branch is not None:
            d_bio, p, bio_stats = self.bio_branch(x_norm, return_stats=self.collect_stats)
            out = out + d_bio
            self.last_bio_pulses = p
            if self.collect_stats and bio_stats is not None:
                stats.update(bio_stats)
        if self.rand_branch is not None:
            d_rand, z, rand_rel = self.rand_branch(x_norm)
            out = out + d_rand
            self.last_rand_acts = z
            if self.collect_stats:
                stats["rand_rel_delta_norm"] = rand_rel
                stats["base_rel_norm"] = 1.0
        if self.collect_stats:
            self.last_stats = stats
        return out


class SurgicalReplacedLLM(nn.Module):
    def __init__(self, pruned_base_model: nn.Module, k_bio: int = 0, k_rand: int = 0,
                 gate_init: float = 1.0, use_triton: bool = True, seed: int = 42) -> None:
        super().__init__()
        self.base_model = pruned_base_model
        for p in self.base_model.parameters():
            p.requires_grad = False
        self.d_model = int(pruned_base_model.config.hidden_size)
        self.num_layers = int(pruned_base_model.config.num_hidden_layers)
        self.k_bio = k_bio
        self.k_rand = k_rand
        self.gate_init = gate_init
        self.use_triton = use_triton
        self.seed = seed
        self._mlp_wrappers: list[PrunedReplacedMLPWrapper] = []
        for idx, layer in enumerate(self.base_model.model.layers):
            layer_idx = idx
            mlp = layer.mlp
            bio_branch = None
            rand_branch = None
            if k_bio > 0:
                bio_branch = IsolatedBioPulseReplacement(
                    self.d_model, k_bio, gate_init=gate_init, use_triton=use_triton, seed=seed + idx
                )
            if k_rand > 0:
                rand_branch = RandomSwiGLUReplacement(
                    self.d_model, k_rand, gate_init=gate_init, seed=seed + idx
                )
                # match dtype of original mlp gate_proj weight
                try:
                    target_dtype = mlp.gate_proj.weight.dtype
                except AttributeError:
                    target_dtype = torch.float32
                rand_branch = rand_branch.to(target_dtype)
            wrapper = PrunedReplacedMLPWrapper(mlp, bio_branch=bio_branch, rand_branch=rand_branch, layer_idx=layer_idx)
            layer.mlp = wrapper
            self._mlp_wrappers.append(wrapper)

    def set_collect_stats(self, enabled: bool) -> None:
        for w in self._mlp_wrappers:
            w.collect_stats = bool(enabled)

    def get_last_stats(self) -> list[dict[str, float]]:
        return [w.last_stats for w in self._mlp_wrappers if w.last_stats is not None]

    def trainable_parameter_count(self) -> int:
        total = 0
        for w in self._mlp_wrappers:
            for branch in (w.bio_branch, w.rand_branch):
                if branch is not None:
                    for p in branch.parameters():
                        if p.requires_grad:
                            total += p.numel()
        return total

    def adapter_state_dict(self) -> dict[int, dict[str, dict[str, Any]]]:
        state: dict[int, dict[str, dict[str, Any]]] = {}
        for idx, w in enumerate(self._mlp_wrappers):
            entry: dict[str, dict[str, Any]] = {}
            if w.bio_branch is not None:
                entry["bio"] = {k: v.detach().cpu() for k, v in w.bio_branch.state_dict().items()}
            if w.rand_branch is not None:
                entry["rand"] = {k: v.detach().cpu() for k, v in w.rand_branch.state_dict().items()}
            state[idx] = entry
        return state

    def load_adapter_state_dict(self, state: dict[int, dict[str, dict[str, Any]]], device: Any = None) -> None:
        for idx, entry in state.items():
            w = self._mlp_wrappers[idx]
            if w.bio_branch is not None and "bio" in entry:
                w.bio_branch.load_state_dict(entry["bio"], strict=True)
                if device is not None:
                    w.bio_branch.to(device)
            if w.rand_branch is not None and "rand" in entry:
                w.rand_branch.load_state_dict(entry["rand"], strict=True)
                if device is not None:
                    w.rand_branch.to(device)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> Any:
        return self.base_model(input_ids, attention_mask=attention_mask, **kwargs)

    def forward_passes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int = 1,
        detach_between_loops: bool = True,
        carry_pulse_state: bool = False,
        readout_passes: tuple[int, ...] | None = None,
    ) -> dict[int, torch.Tensor]:
        del n_loops, detach_between_loops, carry_pulse_state, readout_passes
        logits = self.forward(input_ids, attention_mask=attention_mask).logits
        return {1: logits}
