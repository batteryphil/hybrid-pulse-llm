"""Randomly scattered Numerical-Pulse nodes and cross-layer E/I pulse mesh across all LLM layers."""

from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pulse_layers import DenseAdapterControl
from triton_stable_bipolar_kernel import (
    stable_bipolar_lif,
    stable_bipolar_lif_infer_stateful,
    stable_bipolar_lif_reference,
)


SCATTERED_MODES = (
    "scattered_dense_mlp",
    "scattered_random_nodes",
    "scattered_cross_layer_mesh",
)


def sample_random_layer_counts(
    num_layers: int,
    total_nodes: int,
    min_per_layer: int = 6,
    max_per_layer: int = 24,
    seed: int = 42,
) -> list[int]:
    """Deterministically allocate `total_nodes` randomly across `num_layers` layers."""
    min_l = min(min_per_layer, max(2, total_nodes // num_layers))
    max_l = max(max_per_layer, (total_nodes + num_layers - 1) // num_layers)
    counts = [min_l] * num_layers
    rem = total_nodes - sum(counts)
    rng = random.Random(seed)
    while rem > 0:
        candidates = [i for i, c in enumerate(counts) if c < max_l]
        if not candidates:
            break
        idx = rng.choice(candidates)
        counts[idx] += 1
        rem -= 1
    return counts


class ScatteredPulseNodeGroup(nn.Module):
    """Small per-layer group of Stable Bounded Bipolar E/I pulse nodes (padded to Triton BLOCK_N=32)."""

    def __init__(
        self,
        d_model: int,
        k_nodes: int,
        n_prev_nodes: int = 0,
        prev_ei_signs: torch.Tensor | None = None,
        n_delays: int = 4,
        excitatory_ratio: float = 0.8,
        sparsity_p: float = 0.15,
        inhib_gain: float = 2.0,
        gate_init: float = 1.0,
        seed: int = 42,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if not (1 <= k_nodes <= 32):
            raise ValueError(f"k_nodes must be in [1, 32], got {k_nodes}")
        if n_delays != 4:
            raise ValueError(f"Expected n_delays=4, got {n_delays}")

        self.d_model = d_model
        self.k_nodes = k_nodes
        self.n_prev_nodes = n_prev_nodes
        self.n_delays = n_delays
        self.n_exc = max(1, int(round(k_nodes * excitatory_ratio)))
        self.n_inh = k_nodes - self.n_exc
        self.inhib_gain = inhib_gain
        self.use_triton = use_triton

        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, k_nodes, bias=True)
        nn.init.zeros_(self.w_in.bias)
        self.in_delay_logits = nn.Parameter(torch.zeros(k_nodes, n_delays))
        self.rec_delay_logits = nn.Parameter(torch.zeros(1, 4, k_nodes))

        inv_sp = math.log(math.expm1(0.05))
        self.w_rec_raw = nn.Parameter(torch.full((1, k_nodes, k_nodes), inv_sp))

        gen = torch.Generator().manual_seed(seed)
        rec_mask = (torch.rand(k_nodes, k_nodes, generator=gen) < sparsity_p).to(torch.float32)
        rec_mask.fill_diagonal_(0.0)
        # Ensure non-empty sparse wiring even on tiny node groups
        for r in range(k_nodes):
            if rec_mask[r].sum() == 0 and k_nodes > 1:
                c = (r + 1) % k_nodes
                rec_mask[r, c] = 1.0
        self.register_buffer("rec_mask", rec_mask.unsqueeze(0))

        node_signs = torch.ones(k_nodes, dtype=torch.float32)
        if self.n_inh > 0:
            node_signs[self.n_exc :] = -float(inhib_gain)
        self.register_buffer("node_signs", node_signs)
        self.register_buffer("ei_sign", node_signs.view(1, 1, k_nodes))

        # Cross-layer E/I fiber inputs from earlier layers' pulse nodes
        if n_prev_nodes > 0:
            if prev_ei_signs is None or prev_ei_signs.numel() != n_prev_nodes:
                raise ValueError("prev_ei_signs must match n_prev_nodes")
            self.cross_delay_logits = nn.Parameter(torch.zeros(k_nodes, n_delays))
            inv_cross = math.log(math.expm1(0.03))
            self.w_cross_raw = nn.Parameter(torch.full((k_nodes, n_prev_nodes), inv_cross))
            c_gen = torch.Generator().manual_seed(seed + 1009)
            cross_mask = (torch.rand(k_nodes, n_prev_nodes, generator=c_gen) < sparsity_p).to(torch.float32)
            for r in range(k_nodes):
                if cross_mask[r].sum() == 0:
                    c_idx = int(torch.randint(0, n_prev_nodes, (1,), generator=c_gen).item())
                    cross_mask[r, c_idx] = 1.0
            self.register_buffer("cross_mask", cross_mask)
            self.register_buffer("cross_ei_sign", prev_ei_signs.float().view(1, n_prev_nodes))
        else:
            self.cross_delay_logits = None
            self.w_cross_raw = None

        self.tau_fast_logit = nn.Parameter(torch.full((1, k_nodes), math.log(0.75 / 0.25)))
        self.tau_slow_logit = nn.Parameter(torch.full((1, k_nodes), math.log(0.96 / 0.04)))
        self.v_thresh = nn.Parameter(torch.full((1, k_nodes), 0.65))
        self.slow_mix_logit = nn.Parameter(torch.zeros(1, k_nodes))

        self.w_out = nn.Linear(k_nodes, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.last_stats: dict[str, float] | None = None
        self.carry_state: bool = False
        self.record_membrane_stats: bool = False
        self._lif_state: tuple[torch.Tensor, ...] | None = None

    def reset_state(self) -> None:
        """Clear any carried LIF membrane, slow trace, and pulse history state."""
        self._lif_state = None

    def get_state(self) -> tuple[torch.Tensor, ...] | None:
        """Return a detached clone of the carried LIF state tuple, if present."""
        if self._lif_state is None:
            return None
        return tuple(t.detach().clone() for t in self._lif_state)

    def set_state(self, state: tuple[torch.Tensor, ...] | None) -> None:
        """Restore a carried LIF state tuple (or None to clear)."""
        if state is None:
            self._lif_state = None
        else:
            self._lif_state = tuple(t.detach().clone() for t in state)

    def _causal_delay_mix(self, tensor: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        seq_len = tensor.shape[1]
        w = F.softmax(logits, dim=-1)
        padded = F.pad(tensor, (0, 0, self.n_delays - 1, 0))
        out = torch.zeros_like(tensor)
        for d in range(self.n_delays):
            start = (self.n_delays - 1) - d
            out = out + padded[:, start : start + seq_len, :] * w[:, d]
        return out

    def forward(
        self,
        x: torch.Tensor,
        prev_pulses: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        x_f = x.float()
        u = self.w_in(self.norm(x_f))
        u_mixed = self._causal_delay_mix(u, self.in_delay_logits)

        if self.n_prev_nodes > 0 and prev_pulses is not None and self.w_cross_raw is not None:
            w_cross_eff = (
                torch.clamp(F.softplus(self.w_cross_raw), max=0.25)
                * self.cross_mask
                * self.cross_ei_sign
            )
            cross_raw = F.linear(prev_pulses.float(), w_cross_eff)
            u_mixed = u_mixed + self._causal_delay_mix(cross_raw, self.cross_delay_logits)  # type: ignore[arg-type]

        u_g = u_mixed.unsqueeze(2)  # (B, T, 1, k_nodes)
        w_rec_eff = torch.clamp(F.softplus(self.w_rec_raw), max=0.35) * self.rec_mask * self.ei_sign
        decay_fast = torch.sigmoid(self.tau_fast_logit)
        decay_slow = torch.sigmoid(self.tau_slow_logit)
        thresh = torch.clamp(self.v_thresh, min=0.20)
        alpha = F.softmax(self.rec_delay_logits, dim=1)
        beta_slow = 0.5 * torch.sigmoid(self.slow_mix_logit)

        next_state: tuple[torch.Tensor, ...] | None = None
        if self.carry_state or self.record_membrane_stats:
            init_st = self._lif_state if self.carry_state else None
            if not torch.is_grad_enabled():
                p_raw, next_state = stable_bipolar_lif_infer_stateful(
                    u_g,
                    w_rec_eff,
                    decay_fast,
                    decay_slow,
                    thresh,
                    alpha,
                    beta_slow,
                    init_state=init_st,
                    use_triton=self.use_triton,
                )
            else:
                p_raw, next_state = stable_bipolar_lif_reference(
                    u_g,
                    w_rec_eff,
                    decay_fast,
                    decay_slow,
                    thresh,
                    alpha,
                    beta_slow,
                    init_state=init_st,  # type: ignore[arg-type]
                    return_state=True,
                )
            p = p_raw.squeeze(2)
            if self.carry_state:
                self._lif_state = next_state
        else:
            p = stable_bipolar_lif(
                u_g,
                w_rec_eff,
                decay_fast,
                decay_slow,
                thresh,
                alpha,
                beta_slow,
                use_triton=self.use_triton,
            ).squeeze(2)

        delta = self.gate * self.w_out(p)
        out = x + delta.to(x.dtype)

        if return_stats:
            p_det = p.detach()
            pos = (p_det > 0.0).float()
            neg = (p_det < 0.0).float()
            active = pos + neg
            fire_rate = float(active.mean().item())
            pos_rate = float(pos.mean().item())
            neg_rate = float(neg.mean().item())
            e_rate = float(active[:, :, : self.n_exc].mean().item())
            i_rate = float(active[:, :, self.n_exc :].mean().item()) if self.n_inh > 0 else 0.0
            rel_delta = float((delta.detach().norm() / (x_f.norm() + 1e-8)).item())
            stats_dict: dict[str, float] = {
                "fire_rate": fire_rate,
                "pos_fire_rate": pos_rate,
                "neg_fire_rate": neg_rate,
                "e_fire_rate": e_rate,
                "i_fire_rate": i_rate,
                "sparsity": 1.0 - fire_rate,
                "rel_delta_norm": rel_delta,
            }
            if next_state is not None:
                v_state, m_state = next_state[0], next_state[1]
                stats_dict.update(
                    {
                        "v_abs_mean": float(v_state.abs().mean().item()),
                        "v_abs_max": float(v_state.abs().max().item()),
                        "m_abs_mean": float(m_state.abs().mean().item()),
                        "m_mean": float(m_state.mean().item()),
                    }
                )
            self.last_stats = stats_dict
        else:
            self.last_stats = None

        return out, p


class ScatteredHybridLLM(nn.Module):
    """Grafts randomly scattered Dense/Pulse nodes or a cross-layer E/I pulse mesh across all LLM layers."""

    def __init__(
        self,
        base_model: nn.Module,
        mode: str,
        seed: int = 42,
        total_nodes: int | None = None,
        gate_init: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in SCATTERED_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {SCATTERED_MODES}")

        self.base_model = base_model
        self.mode = mode
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        cfg = self.base_model.config
        self.d_model = int(cfg.hidden_size)
        self.num_layers = int(cfg.num_hidden_layers)

        if total_nodes is None:
            if self.num_layers == 30:
                total_nodes = {
                    "scattered_dense_mlp": 417,
                    "scattered_random_nodes": 408,
                    "scattered_cross_layer_mesh": 357,
                }[mode]
            else:
                total_nodes = 8 * self.num_layers

        self.layer_node_counts = sample_random_layer_counts(
            num_layers=self.num_layers,
            total_nodes=total_nodes,
            min_per_layer=6 if self.num_layers >= 12 else 4,
            max_per_layer=24 if self.num_layers >= 12 else 12,
            seed=seed,
        )

        self.modules_per_layer = nn.ModuleList()
        self.collect_stats = False
        self.record_emitted_pulses = False
        self._handles: list[Any] = []
        self._emitted_pulses: list[torch.Tensor] = []
        self._last_stats: list[dict[str, float]] = []

        self._build_and_attach(seed=seed, gate_init=gate_init)

    def _build_and_attach(self, seed: int, gate_init: float) -> None:
        layers = self.base_model.model.layers
        prev_signs_list: list[torch.Tensor] = []
        cum_prev = 0

        for layer_idx, k_nodes in enumerate(self.layer_node_counts):
            if self.mode == "scattered_dense_mlp":
                mod: nn.Module = DenseAdapterControl(
                    self.d_model, d_hidden=k_nodes, gate_init=gate_init
                )
            elif self.mode == "scattered_random_nodes":
                mod = ScatteredPulseNodeGroup(
                    d_model=self.d_model,
                    k_nodes=k_nodes,
                    n_prev_nodes=0,
                    gate_init=gate_init,
                    seed=seed + layer_idx * 31,
                )
            else:
                prev_ei = torch.cat(prev_signs_list, dim=0) if prev_signs_list else None
                mod = ScatteredPulseNodeGroup(
                    d_model=self.d_model,
                    k_nodes=k_nodes,
                    n_prev_nodes=cum_prev,
                    prev_ei_signs=prev_ei,
                    gate_init=gate_init,
                    seed=seed + layer_idx * 31,
                )
                prev_signs_list.append(mod.node_signs.detach().clone())  # type: ignore[arg-type]
                cum_prev += k_nodes

            self.modules_per_layer.append(mod)
            self._handles.append(
                layers[layer_idx].register_forward_hook(self._make_layer_hook(layer_idx))
            )

    def _make_layer_hook(self, layer_idx: int):
        def hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if layer_idx == 0:
                self._emitted_pulses = []
                self._last_stats = []

            is_tuple = not torch.is_tensor(out)
            h = out[0] if is_tuple else out
            layer_mod = self.modules_per_layer[layer_idx]

            if self.mode == "scattered_dense_mlp":
                h_new = layer_mod(h)
            else:
                prev_cat = (
                    torch.cat(self._emitted_pulses, dim=-1)
                    if (self.mode == "scattered_cross_layer_mesh" and self._emitted_pulses)
                    else None
                )
                h_new, p_out = layer_mod(
                    h, prev_pulses=prev_cat, return_stats=self.collect_stats
                )
                if self.mode == "scattered_cross_layer_mesh" or self.record_emitted_pulses:
                    self._emitted_pulses.append(p_out)
                if self.collect_stats and layer_mod.last_stats is not None:
                    self._last_stats.append(layer_mod.last_stats)

            return ((h_new,) + tuple(out[1:])) if is_tuple else h_new

        return hook

    def set_collect_stats(self, enabled: bool) -> None:
        self.collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def set_carry_state(self, enabled: bool) -> None:
        """Enable or disable carrying LIF state across forward calls on pulse groups."""
        flag = bool(enabled)
        for mod in self.modules_per_layer:
            if isinstance(mod, ScatteredPulseNodeGroup):
                mod.carry_state = flag
                if not flag:
                    mod.reset_state()

    def set_record_membrane_stats(self, enabled: bool) -> None:
        """Enable or disable recording membrane/slow-trace stats even when carry_state is False."""
        flag = bool(enabled)
        for mod in self.modules_per_layer:
            if isinstance(mod, ScatteredPulseNodeGroup):
                mod.record_membrane_stats = flag

    def reset_states(self) -> None:
        """Reset all carried LIF states across all layers."""
        for mod in self.modules_per_layer:
            if isinstance(mod, ScatteredPulseNodeGroup):
                mod.reset_state()

    def snapshot_states(self) -> list[tuple[torch.Tensor, ...] | None]:
        """Snapshot carried LIF states across all layers."""
        snap: list[tuple[torch.Tensor, ...] | None] = []
        for mod in self.modules_per_layer:
            if isinstance(mod, ScatteredPulseNodeGroup):
                snap.append(mod.get_state())
            else:
                snap.append(None)
        return snap

    def restore_states(self, snap: list[tuple[torch.Tensor, ...] | None]) -> None:
        """Restore previously snapshotted LIF states across all layers."""
        for mod, st in zip(self.modules_per_layer, snap):
            if isinstance(mod, ScatteredPulseNodeGroup):
                mod.set_state(st)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self._emitted_pulses = []
        self._last_stats = []
        try:
            return self.base_model(*args, **kwargs)
        finally:
            self._emitted_pulses = []

    @torch.no_grad()
    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model.generate(*args, **kwargs)
