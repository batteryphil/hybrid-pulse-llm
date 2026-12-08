"""Learned Feedback Bridge (L29 -> Bridge -> L0 anchored to x_0) for iterative multi-pass thinking."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from scattered_pulse import ScatteredHybridLLM, ScatteredPulseNodeGroup


class DenseFeedbackBridge(nn.Module):
    """Zero-init dense SiLU residual feedback bridge mapping Layer-29 hidden states to L0 input deltas."""

    def __init__(self, d_model: int, d_hidden: int = 32) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, d_hidden, bias=True)
        nn.init.zeros_(self.w_in.bias)
        self.w_out = nn.Linear(d_hidden, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.last_stats: dict[str, float] | None = None

    def set_carry_state(self, _enabled: bool) -> None:
        return

    def reset_state(self) -> None:
        return

    def forward(
        self,
        h_prev: torch.Tensor,
        prev_pulses: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> torch.Tensor:
        x_f = h_prev.float()
        delta = self.w_out(F.silu(self.w_in(self.norm(x_f))))
        if return_stats:
            rel_delta = float((delta.detach().norm() / (x_f.norm() + 1e-8)).item())
            self.last_stats = {"bridge_rel_delta_norm": rel_delta}
        else:
            self.last_stats = None
        return delta.to(h_prev.dtype)


class PulseFeedbackBridge(nn.Module):
    """Zero-init Numerical-Pulse E/I feedback bridge mapping Layer-29 hidden states to L0 input deltas."""

    def __init__(
        self,
        d_model: int,
        k_nodes: int = 32,
        n_prev_nodes: int = 0,
        prev_ei_signs: torch.Tensor | None = None,
        seed: int = 777,
    ) -> None:
        super().__init__()
        self.group = ScatteredPulseNodeGroup(
            d_model=d_model,
            k_nodes=k_nodes,
            n_prev_nodes=n_prev_nodes,
            prev_ei_signs=prev_ei_signs,
            gate_init=1.0,
            seed=seed,
        )
        self.last_stats: dict[str, float] | None = None

    def set_carry_state(self, enabled: bool) -> None:
        self.group.carry_state = bool(enabled)
        if not enabled:
            self.group.reset_state()

    def reset_state(self) -> None:
        self.group.reset_state()

    def forward(
        self,
        h_prev: torch.Tensor,
        prev_pulses: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> torch.Tensor:
        out, _ = self.group(h_prev, prev_pulses=prev_pulses, return_stats=return_stats)
        self.last_stats = self.group.last_stats
        return (out - h_prev).to(h_prev.dtype)


class LoopedHybridLLM(nn.Module):
    """Wraps a ScatteredHybridLLM with a learned K-pass L29->Bridge->L0 feedback loop anchored to x_0."""

    def __init__(
        self,
        scattered: ScatteredHybridLLM,
        bridge_type: str,
        k_bridge: int = 32,
        max_train_loops: int = 3,
        seed: int = 777,
    ) -> None:
        super().__init__()
        if bridge_type not in ("dense", "pulse"):
            raise ValueError(f"Unknown bridge_type={bridge_type!r}; expected 'dense' or 'pulse'")
        if max_train_loops < 2:
            raise ValueError(f"max_train_loops must be >= 2, got {max_train_loops}")

        self.scattered = scattered
        self.bridge_type = bridge_type
        self.k_bridge = k_bridge
        self.max_train_loops = max_train_loops

        d_model = scattered.d_model
        if bridge_type == "dense":
            self.bridge: nn.Module = DenseFeedbackBridge(d_model=d_model, d_hidden=k_bridge)
        else:
            self.bridge = PulseFeedbackBridge(d_model=d_model, k_nodes=k_bridge, seed=seed)

        self.loop_gates = nn.Parameter(torch.full((max_train_loops - 1,), 0.5))
        self.eval_loops: int = max_train_loops
        self.eval_carry_state: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    def forward_hidden_once(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one full 30-layer pass starting from `inputs_embeds` and return `(h_out, logits)`."""
        self.scattered._emitted_pulses = []
        self.scattered._last_stats = []
        try:
            out_m = self.scattered.base_model.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
            h_out = out_m.last_hidden_state
            logits = self.scattered.base_model.lm_head(h_out)
            return h_out, logits
        finally:
            self.scattered._emitted_pulses = []

    def forward_loops(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int = 3,
        detach_between_loops: bool = True,
        carry_pulse_state: bool = False,
        return_hiddens: bool = False,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Execute `n_loops` anchored feedback passes: x_in^(k) = x_0 + tanh(g_k) * Bridge(h^(k-1))."""
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")

        self.scattered.set_carry_state(bool(carry_pulse_state))
        self.bridge.set_carry_state(bool(carry_pulse_state))  # type: ignore[operator]
        if carry_pulse_state:
            self.scattered.reset_states()
            self.bridge.reset_state()  # type: ignore[operator]

        self.scattered.set_collect_stats(self._collect_stats)
        x_0 = self.scattered.base_model.model.embed_tokens(input_ids)

        logits_list: list[torch.Tensor] = []
        hiddens_list: list[torch.Tensor] = []
        h_prev: torch.Tensor | None = None
        last_bridge_stats: dict[str, float] | None = None

        for k in range(n_loops):
            if k == 0:
                x_in = x_0
            else:
                gate_idx = min(k - 1, self.loop_gates.numel() - 1)
                gate = torch.tanh(self.loop_gates[gate_idx])
                h_src = h_prev.detach() if detach_between_loops else h_prev  # type: ignore[union-attr]
                delta_in = self.bridge(h_src, return_stats=self._collect_stats)
                if self._collect_stats and self.bridge.last_stats is not None:  # type: ignore[attr-defined]
                    last_bridge_stats = dict(self.bridge.last_stats)  # type: ignore[arg-type]
                x_in = x_0 + gate.to(x_0.dtype) * delta_in.to(x_0.dtype)

            h_out, logits = self.forward_hidden_once(x_in, attention_mask=attention_mask)
            logits_list.append(logits)
            if return_hiddens:
                hiddens_list.append(h_out)
            h_prev = h_out

        if self._collect_stats:
            stats = list(self.scattered.get_last_stats())
            if last_bridge_stats is not None:
                stats.append(last_bridge_stats)
            self._last_stats = stats
        else:
            self._last_stats = []

        if return_hiddens:
            return logits_list, hiddens_list
        return logits_list

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        carry_pulse_state: bool | None = None,
    ) -> SimpleNamespace:
        loops = self.eval_loops if n_loops is None else int(n_loops)
        carry = self.eval_carry_state if carry_pulse_state is None else bool(carry_pulse_state)
        logits_list = self.forward_loops(
            input_ids,
            attention_mask=attention_mask,
            n_loops=loops,
            detach_between_loops=True,
            carry_pulse_state=carry,
            return_hiddens=False,
        )
        return SimpleNamespace(logits=logits_list[-1])  # type: ignore[index]

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        self.scattered.set_collect_stats(bool(enabled))
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def remove_hooks(self) -> None:
        self.scattered.remove_hooks()

    def adapter_state_dict(self) -> dict[str, Any]:
        """Serialize only trainable adapter modules + bridge + loop gates (~2.1 MB)."""
        return {
            "scattered_modules": {
                k: v.detach().cpu() for k, v in self.scattered.modules_per_layer.state_dict().items()
            },
            "bridge": {k: v.detach().cpu() for k, v in self.bridge.state_dict().items()},
            "loop_gates": self.loop_gates.detach().cpu(),
        }

    def load_adapter_state_dict(self, sd: dict[str, Any], device: torch.device | None = None) -> None:
        """Load saved adapter modules + bridge + loop gates cleanly."""
        self.scattered.modules_per_layer.load_state_dict(sd["scattered_modules"], strict=True)
        self.bridge.load_state_dict(sd["bridge"], strict=True)
        gates = sd["loop_gates"]
        if device is not None:
            gates = gates.to(device)
        with torch.no_grad():
            self.loop_gates.copy_(gates.to(self.loop_gates.dtype))
