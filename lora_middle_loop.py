"""LoRA middle-core looping (L11..18) so frozen transformer layers co-adapt to multi-pass feedback."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from middle_loop_pulse import MiddleLoopHybridLLM


LORA_TARGETS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


class LoRALinear(nn.Module):
    """Pure-PyTorch zero-init LoRA wrapper around a frozen nn.Linear with exact weight merge/unmerge."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.merged = False
        self.enabled: bool = True

        dev = self.base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged or not self.enabled:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        """Fold LoRA delta into frozen base.weight for zero-overhead inference."""
        if self.merged:
            return
        delta_w = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Subtract previously merged LoRA delta back out of base.weight."""
        if not self.merged:
            return
        delta_w = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        self.base.weight.data.sub_(delta_w.to(self.base.weight.dtype))
        self.merged = False


class FrozenScatteredBase(nn.Module):
    """No-op stand-in for ScatteredHybridLLM when evaluating a Pure-LoRA control with zero 30L adapters."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self.mode = "none"
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        cfg = self.base_model.config
        self.d_model = int(cfg.hidden_size)
        self.num_layers = int(cfg.num_hidden_layers)
        self.modules_per_layer = nn.ModuleList()
        self.collect_stats = False
        self.record_emitted_pulses = False
        self._emitted_pulses: list[torch.Tensor] = []
        self._last_stats: list[dict[str, float]] = []

    def set_carry_state(self, _enabled: bool) -> None:
        return

    def set_record_membrane_stats(self, _enabled: bool) -> None:
        return

    def reset_states(self) -> None:
        return

    def set_collect_stats(self, enabled: bool) -> None:
        self.collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def remove_hooks(self) -> None:
        return


def _resolve_parent_and_attr(root_mod: nn.Module, dotted_path: str) -> tuple[nn.Module, str]:
    parts = dotted_path.split(".")
    parent = root_mod
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    return parent, parts[-1]


def inject_middle_core_lora(
    base_model: nn.Module,
    loop_start: int,
    loop_end: int,
    rank: int = 16,
    alpha: float = 32.0,
) -> list[tuple[str, LoRALinear]]:
    """Replace linear projections inside layers[loop_start:loop_end] ONLY with LoRALinear."""
    layers = base_model.model.layers
    lora_modules: list[tuple[str, LoRALinear]] = []
    for layer_idx in range(loop_start, loop_end):
        layer = layers[layer_idx]
        for target in LORA_TARGETS:
            parent, attr = _resolve_parent_and_attr(layer, target)
            orig = getattr(parent, attr)
            if not isinstance(orig, nn.Linear):
                raise TypeError(f"Expected nn.Linear at layer {layer_idx}.{target}, got {type(orig)}")
            wrapped = LoRALinear(orig, rank=rank, alpha=alpha)
            setattr(parent, attr, wrapped)
            lora_modules.append((f"layers.{layer_idx}.{target}", wrapped))
    return lora_modules


def merge_middle_core_lora(lora_modules: list[tuple[str, LoRALinear]]) -> None:
    for _, mod in lora_modules:
        mod.merge()


def unmerge_middle_core_lora(lora_modules: list[tuple[str, LoRALinear]]) -> None:
    for _, mod in lora_modules:
        mod.unmerge()


class LoRAMiddleLoopWrapper(nn.Module):
    """Combines a MiddleLoopHybridLLM with middle-core LoRA adapters, differential LRs, and merge support."""

    def __init__(
        self,
        middle_model: MiddleLoopHybridLLM,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_active_from_pass: int = 1,
    ) -> None:
        super().__init__()
        self.middle = middle_model
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_active_from_pass = int(lora_active_from_pass)
        self.lora_modules = inject_middle_core_lora(
            middle_model.scattered.base_model,
            loop_start=middle_model.loop_start,
            loop_end=middle_model.loop_end,
            rank=self.lora_rank,
            alpha=self.lora_alpha,
        )
        if self.lora_active_from_pass > 1:
            self.middle._pass_start_callback = self._on_pass_start
            self._on_pass_start(1)

    def _on_pass_start(self, pass_num: int) -> None:
        active = pass_num >= self.lora_active_from_pass
        for _, mod in self.lora_modules:
            mod.enabled = active

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.middle(*args, **kwargs)

    @property
    def eval_loops(self) -> int:
        return self.middle.eval_loops

    @eval_loops.setter
    def eval_loops(self, value: int) -> None:
        self.middle.eval_loops = int(value)

    @property
    def eval_carry_state(self) -> bool:
        return self.middle.eval_carry_state

    @eval_carry_state.setter
    def eval_carry_state(self, value: bool) -> None:
        self.middle.eval_carry_state = bool(value)

    @property
    def loop_start(self) -> int:
        return self.middle.loop_start

    @property
    def loop_end(self) -> int:
        return self.middle.loop_end

    @property
    def scattered(self) -> ScatteredHybridLLM | FrozenScatteredBase:
        return self.middle.scattered

    def forward_middle_loops(self, *args: Any, **kwargs: Any) -> Any:
        return self.middle.forward_middle_loops(*args, **kwargs)

    def set_collect_stats(self, enabled: bool) -> None:
        self.middle.set_collect_stats(enabled)

    def get_last_stats(self) -> list[dict[str, float]]:
        return self.middle.get_last_stats()

    def remove_hooks(self) -> None:
        self.middle.remove_hooks()

    def merge_lora(self) -> None:
        if self.lora_active_from_pass > 1:
            raise ValueError(
                f"Cannot merge pass-gated LoRA (lora_active_from_pass={self.lora_active_from_pass}) "
                "because Pass 1 requires LoRA disabled."
            )
        merge_middle_core_lora(self.lora_modules)

    def unmerge_lora(self) -> None:
        unmerge_middle_core_lora(self.lora_modules)

    def lora_parameter_count(self) -> int:
        return sum(
            mod.lora_A.numel() + mod.lora_B.numel() for _, mod in self.lora_modules
        )

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.middle.parameters() if p.requires_grad)

    def optimizer_param_groups(
        self,
        lora_lr: float = 3e-4,
        bridge_lr: float = 1.5e-3,
        adapter_lr: float = 8e-4,
    ) -> list[dict[str, Any]]:
        """Partition 100% of trainable params into LoRA, CoreBridge, and scattered adapters cleanly."""
        lora_params: list[nn.Parameter] = []
        lora_ids: set[int] = set()
        for _, mod in self.lora_modules:
            for p in (mod.lora_A, mod.lora_B):
                if p.requires_grad:
                    lora_params.append(p)
                    lora_ids.add(id(p))

        bridge_params: list[nn.Parameter] = [
            p for p in self.middle.bridge.parameters() if p.requires_grad and id(p) not in lora_ids
        ]
        if self.middle.loop_gates.requires_grad:
            bridge_params.append(self.middle.loop_gates)
        if self.middle.pass_embeds is not None and self.middle.pass_embeds.requires_grad:
            bridge_params.append(self.middle.pass_embeds)

        adapter_params: list[nn.Parameter] = [
            p
            for p in self.middle.scattered.modules_per_layer.parameters()
            if p.requires_grad and id(p) not in lora_ids
        ]

        groups: list[dict[str, Any]] = []
        if lora_params:
            groups.append({"params": lora_params, "lr": lora_lr})
        if bridge_params:
            groups.append({"params": bridge_params, "lr": bridge_lr})
        if adapter_params:
            groups.append({"params": adapter_params, "lr": adapter_lr})
        return groups

    def state_dict_payload(self) -> dict[str, Any]:
        """Serialize LoRA weights + scattered adapters + CoreBridge (without frozen base weights)."""
        was_merged = any(mod.merged for _, mod in self.lora_modules)
        if was_merged:
            self.unmerge_lora()
        try:
            lora_sd = {
                name: {
                    "lora_A": mod.lora_A.detach().cpu(),
                    "lora_B": mod.lora_B.detach().cpu(),
                }
                for name, mod in self.lora_modules
            }
            return {
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "lora_active_from_pass": self.lora_active_from_pass,
                "lora_state": lora_sd,
                "middle_adapter_state": self.middle.adapter_state_dict(),
            }
        finally:
            if was_merged:
                self.merge_lora()

    def load_state_dict_payload(
        self, payload: dict[str, Any], device: torch.device | None = None
    ) -> None:
        """Restore serialized LoRA + middle-loop adapter state cleanly."""
        self.unmerge_lora()
        self.middle.load_adapter_state_dict(payload["middle_adapter_state"], device=device)
        lora_sd = payload["lora_state"]
        with torch.no_grad():
            for name, mod in self.lora_modules:
                entry = lora_sd[name]
                a = entry["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype)
                b = entry["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype)
                mod.lora_A.copy_(a)
                mod.lora_B.copy_(b)
