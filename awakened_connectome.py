"""Awakened Biological Connectome variants: LoRA-only, Dense Post-Layer adapters,
and an awakened all-to-all connectome with axonal bus + middle-core LoRA refinement.

Reuses `ConnectomeLayerNodes` from `global_connectome_pulse` and
`inject_middle_core_lora` / `LoRALinear` from `lora_middle_loop`.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask

from global_connectome_pulse import ConnectomeLayerNodes
from looped_pulse import DenseFeedbackBridge
from lora_middle_loop import LORA_TARGETS, LoRALinear, _resolve_parent_and_attr, inject_middle_core_lora


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _run_tf_layer(
    layer: nn.Module,
    h: torch.Tensor,
    causal_mask: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    position_ids: torch.Tensor,
    use_ckpt: bool = False,
) -> torch.Tensor:
    def _fn(x: torch.Tensor) -> torch.Tensor:
        return layer(
            x,
            attention_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache=None,
            use_cache=False,
        )

    if use_ckpt:
        return checkpoint(_fn, h, use_reentrant=False)  # type: ignore[return-value]
    return _fn(h)


def _prepare_llama_inputs(
    base_model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
):
    llama_model = base_model.model  # type: ignore[attr-defined]
    inputs_embeds = llama_model.embed_tokens(input_ids)
    position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
    causal_mask = create_causal_mask(
        config=llama_model.config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache=None,
        position_ids=position_ids,
    )
    position_embeddings = llama_model.rotary_emb(inputs_embeds, position_ids=position_ids)
    return inputs_embeds, causal_mask, position_embeddings, position_ids


# ---------------------------------------------------------------------------
# 1. IsoLoRALM
# ---------------------------------------------------------------------------

class IsoLoRALM(nn.Module):
    """Frozen LLM with LoRA injected across ALL layers (no connectome/adapters)."""

    def __init__(
        self,
        base_model: nn.Module,
        rank: int = 10,
        alpha: float = 20.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        cfg = base_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.d_model = int(cfg.hidden_size)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.lora_modules = inject_middle_core_lora(
            self.base_model,
            loop_start=0,
            loop_end=self.num_layers,
            rank=self.rank,
            alpha=self.alpha,
        )

        self.eval_loops: int = 1
        self.eval_carry_state: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    @property
    def scattered(self) -> nn.Module:
        return self.base_model

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def remove_hooks(self) -> None:
        return None

    def reset_states(self) -> None:
        return None

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def forward_passes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        detach_between_loops: bool = False,
        carry_pulse_state: bool = False,
        readout_passes: tuple[int, ...] | None = None,
        disable_top_down: bool = False,
        return_rasters: bool = False,
    ) -> dict[int, torch.Tensor]:
        req_passes = readout_passes if readout_passes is not None else (1,)
        out = {}
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if use_ckpt:
            inputs_embeds, causal_mask, position_embeddings, position_ids = _prepare_llama_inputs(
                self.base_model, input_ids, attention_mask
            )
            h = inputs_embeds
            layers = self.base_model.model.layers
            for l in range(self.num_layers):
                h = _run_tf_layer(layers[l], h, causal_mask, position_embeddings, position_ids, use_ckpt=True)
            llama_model = self.base_model.model
            h = llama_model.norm(h)
            logits = self.base_model.lm_head(h)
        else:
            logits = self.base_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        for p in req_passes:
            out[p] = logits
        return (out, {}) if return_rasters else out

    def forward_middle_loops(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward_passes(*args, **kwargs)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> SimpleNamespace:
        logits = self.base_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        return SimpleNamespace(logits=logits)

    def adapter_state_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "lora_state": [
                {"name": name, "lora_A": mod.lora_A.detach().cpu(), "lora_B": mod.lora_B.detach().cpu()}
                for name, mod in self.lora_modules
            ],
        }

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        self.rank = int(state["rank"])
        self.alpha = float(state["alpha"])
        with torch.no_grad():
            for entry, (name, mod) in zip(state["lora_state"], self.lora_modules):
                assert entry["name"] == name
                tgt = torch.device(device) if device is not None else mod.lora_A.device
                mod.lora_A.copy_(entry["lora_A"].to(device=tgt, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(entry["lora_B"].to(device=tgt, dtype=mod.lora_B.dtype))


# ---------------------------------------------------------------------------
# 2. DensePostLayerAdapter + IsoDenseAdapterLM
# ---------------------------------------------------------------------------

class DensePostLayerAdapter(nn.Module):
    """Per-layer dense post-layer residual adapter (RMSNorm -> Linear -> GELU -> Linear -> gate)."""

    def __init__(self, d_model: int, k_dense: int = 84, gate_init: float = 1.0) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, k_dense, bias=True)
        nn.init.kaiming_normal_(self.w_in.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w_in.bias)
        self.w_out = nn.Linear(k_dense, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        delta = self.gate * self.w_out(F.gelu(self.w_in(self.norm(h.float()))))
        return h + delta.to(h.dtype)


class IsoDenseAdapterLM(nn.Module):
    """Frozen LLM with per-layer DensePostLayerAdapters (no LoRA)."""

    def __init__(
        self,
        base_model: nn.Module,
        k_dense: int = 84,
        gate_init: float = 1.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        cfg = base_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.d_model = int(cfg.hidden_size)
        self.k_dense = int(k_dense)
        self.gate_init = float(gate_init)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.adapters = nn.ModuleList(
            [DensePostLayerAdapter(self.d_model, self.k_dense, self.gate_init) for _ in range(self.num_layers)]
        )

        self.eval_loops: int = 1
        self.eval_carry_state: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    @property
    def scattered(self) -> nn.Module:
        return self.base_model

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def remove_hooks(self) -> None:
        return None

    def reset_states(self) -> None:
        return None

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def forward_passes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        detach_between_loops: bool = False,
        carry_pulse_state: bool = False,
        readout_passes: tuple[int, ...] | None = None,
        disable_top_down: bool = False,
        return_rasters: bool = False,
    ) -> dict[int, torch.Tensor]:
        req_passes = readout_passes if readout_passes is not None else (1,)
        inputs_embeds, causal_mask, position_embeddings, position_ids = _prepare_llama_inputs(
            self.base_model, input_ids, attention_mask
        )
        h = inputs_embeds
        layers = self.base_model.model.layers
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_tf_layer(layers[l], h, causal_mask, position_embeddings, position_ids, use_ckpt=use_ckpt)
            h_next = self.adapters[l](h)
            if self._collect_stats:
                delta = h_next.detach().float() - h.detach().float()
                rel = float((delta.norm() / (h.detach().float().norm() + 1e-8)).item())
                stats.append({"rel_delta_norm": rel, "sparsity": 0.0, "fire_rate": 1.0, "bu_drive_rms": 0.0, "td_drive_rms": 0.0})
            h = h_next
        if self._collect_stats:
            self._last_stats = stats
        llama_model = self.base_model.model
        h = llama_model.norm(h)
        logits = self.base_model.lm_head(h)
        out = {p: logits for p in req_passes}
        return (out, {}) if return_rasters else out

    def forward_middle_loops(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward_passes(*args, **kwargs)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> SimpleNamespace:
        logits = self.forward_passes(input_ids, attention_mask=attention_mask)[1]
        return SimpleNamespace(logits=logits)

    def adapter_state_dict(self) -> dict[str, Any]:
        return {
            "k_dense": self.k_dense,
            "gate_init": self.gate_init,
            "adapter_state": [
                {
                    "norm_weight": ad.norm.weight.detach().cpu(),
                    "w_in_weight": ad.w_in.weight.detach().cpu(),
                    "w_in_bias": ad.w_in.bias.detach().cpu(),
                    "w_out_weight": ad.w_out.weight.detach().cpu(),
                    "gate": ad.gate.detach().cpu(),
                }
                for ad in self.adapters
            ],
        }

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        self.k_dense = int(state["k_dense"])
        self.gate_init = float(state["gate_init"])
        with torch.no_grad():
            for entry, ad in zip(state["adapter_state"], self.adapters):
                tgt = torch.device(device) if device is not None else ad.norm.weight.device
                ad.norm.weight.copy_(entry["norm_weight"].to(device=tgt, dtype=ad.norm.weight.dtype))
                ad.w_in.weight.copy_(entry["w_in_weight"].to(device=tgt, dtype=ad.w_in.weight.dtype))
                ad.w_in.bias.copy_(entry["w_in_bias"].to(device=tgt, dtype=ad.w_in.bias.dtype))
                ad.w_out.weight.copy_(entry["w_out_weight"].to(device=tgt, dtype=ad.w_out.weight.dtype))
                ad.gate.copy_(entry["gate"].to(device=tgt, dtype=ad.gate.dtype))



# ---------------------------------------------------------------------------
# Shared E/I Sparse Recurrence Helper
# ---------------------------------------------------------------------------

def _init_ei_sparse_masks(
    num_groups: int,
    k_nodes: int,
    sparsity_p: float,
    excitatory_ratio: float,
    inhib_gain: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    n_exc = max(1, min(k_nodes - 1, int(round(excitatory_ratio * k_nodes)))) if k_nodes > 1 else k_nodes
    n_inh = k_nodes - n_exc

    ei_row = torch.empty(k_nodes, dtype=torch.float32)
    ei_row[:n_exc] = 1.0
    if n_inh > 0:
        ei_row[n_exc:] = -float(inhib_gain)
    ei_sign = ei_row.unsqueeze(0).expand(num_groups, k_nodes).contiguous()

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mask = torch.zeros(num_groups, k_nodes, k_nodes, dtype=torch.float32)
    for g in range(num_groups):
        probs = torch.full((k_nodes, k_nodes), float(sparsity_p), dtype=torch.float32)
        m = torch.bernoulli(probs, generator=gen)
        m.fill_diagonal_(0.0)
        for r in range(k_nodes):
            if float(m[r].sum().item()) == 0.0 and k_nodes > 1:
                c = int(torch.randint(0, k_nodes - 1, (1,), generator=gen).item())
                if c >= r:
                    c += 1
                m[r, c] = 1.0
        mask[g] = m

    fan_in = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    fan_scale = 1.0 / torch.sqrt(fan_in)
    return ei_sign, mask, fan_scale, n_exc, n_inh


# ---------------------------------------------------------------------------
# 3. AwakenedConnectomePulseLLM
# ---------------------------------------------------------------------------

class AwakenedConnectomePulseLLM(nn.Module):
    """Frozen LLM with unchoked Bipolar LIF nodes and an optional Cross-Layer E/I Axonal Highway."""

    def __init__(
        self,
        base_model: nn.Module,
        nodes_per_layer: int = 64,
        r_bus: int = 128,
        use_axonal_bus: bool = True,
        rec_sparsity_p: float = 0.25,
        excitatory_ratio: float = 0.80,
        inhib_gain: float = 1.2,
        n_delays: int = 4,
        gate_init: float = 1.0,
        max_train_passes: int = 3,
        seed: int = 42,
        use_triton: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        cfg = base_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.d_model = int(cfg.hidden_size)
        self.nodes_per_layer = int(nodes_per_layer)
        self.r_bus = int(r_bus)
        self.use_axonal_bus = bool(use_axonal_bus)
        self.rec_sparsity_p = float(rec_sparsity_p)
        self.excitatory_ratio = float(excitatory_ratio)
        self.inhib_gain = float(inhib_gain)
        self.n_delays = int(n_delays)
        self.gate_init = float(gate_init)
        self.max_train_passes = int(max_train_passes)
        self.use_triton = bool(use_triton)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        ei_sign, rec_mask, rec_fan_scale, n_exc, n_inh = _init_ei_sparse_masks(
            num_groups=self.num_layers,
            k_nodes=self.nodes_per_layer,
            sparsity_p=self.rec_sparsity_p,
            excitatory_ratio=self.excitatory_ratio,
            inhib_gain=self.inhib_gain,
            seed=seed,
        )
        self.n_exc_per_layer = int(n_exc)
        self.n_inh_per_layer = int(n_inh)
        self.register_buffer("ei_sign", ei_sign)
        self.register_buffer("rec_mask", rec_mask)
        self.register_buffer("rec_fan_scale", rec_fan_scale)

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        self.w_rec_raw = nn.Parameter(
            torch.randn((self.num_layers, self.nodes_per_layer, self.nodes_per_layer), generator=gen, dtype=torch.float32)
            * 0.2
        )

        self.layer_nodes = nn.ModuleList(
            [
                ConnectomeLayerNodes(
                    d_model=self.d_model,
                    k_nodes=self.nodes_per_layer,
                    n_delays=self.n_delays,
                    gate_init=self.gate_init,
                )
                for _ in range(self.num_layers)
            ]
        )

        if self.use_axonal_bus:
            self.bus_write = nn.ModuleList(
                [nn.Linear(self.nodes_per_layer, self.r_bus, bias=False) for _ in range(self.num_layers)]
            )
            self.bus_read = nn.ModuleList(
                [nn.Linear(self.r_bus, self.nodes_per_layer, bias=False) for _ in range(self.num_layers)]
            )
            for mod in self.bus_write:
                nn.init.orthogonal_(mod.weight, gain=1.0)
            for mod in self.bus_read:
                nn.init.orthogonal_(mod.weight, gain=1.0)

            n_fb = max(1, self.max_train_passes - 1)
            self.bu_gates = nn.Parameter(torch.full((self.num_layers,), 0.25, dtype=torch.float32))
            self.td_gates = nn.Parameter(torch.full((n_fb, self.num_layers), 0.15, dtype=torch.float32))
            self.pass_embeds = nn.Parameter(torch.zeros((n_fb, 1, 1, self.d_model), dtype=torch.float32))
        else:
            self.bus_write = nn.ModuleList()
            self.bus_read = nn.ModuleList()
            self.register_parameter("bu_gates", None)
            self.register_parameter("td_gates", None)
            self.register_parameter("pass_embeds", None)

        self.eval_loops: int = 1
        self.eval_carry_state: bool = False
        self.eval_disable_bus: bool = False
        self.eval_disable_rec: bool = False
        self.eval_disable_top_down: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    @property
    def scattered(self) -> "AwakenedConnectomePulseLLM":
        return self

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def remove_hooks(self) -> None:
        return None

    def reset_states(self) -> None:
        for mod in self.layer_nodes:
            mod.reset_state()  # type: ignore[operator]

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def effective_w_rec(self, layer_idx: int) -> torch.Tensor:
        if self.eval_disable_rec:
            return torch.zeros(
                (self.nodes_per_layer, self.nodes_per_layer),
                device=self.w_rec_raw.device,
                dtype=torch.float32,
            )
        return (
            0.35
            * torch.sigmoid(self.w_rec_raw[layer_idx])
            * self.rec_mask[layer_idx]
            * self.ei_sign[layer_idx].view(1, -1)
            * self.rec_fan_scale[layer_idx]
        )

    def forward_passes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        detach_between_loops: bool = False,
        carry_pulse_state: bool = False,
        readout_passes: tuple[int, ...] | None = None,
        disable_top_down: bool = False,
        return_rasters: bool = False,
    ) -> Any:
        n_passes = self.eval_loops if n_loops is None else int(n_loops)
        if n_passes < 1:
            raise ValueError("n_loops must be >= 1")
        req_passes = (n_passes,) if readout_passes is None else tuple(readout_passes)
        for p_idx in req_passes:
            if not (1 <= p_idx <= n_passes):
                raise ValueError(f"readout pass {p_idx} out of range [1, {n_passes}]")
        req_set = set(req_passes)

        if carry_pulse_state:
            self.reset_states()

        inputs_embeds, causal_mask, position_embeddings, position_ids = _prepare_llama_inputs(
            self.base_model, input_ids, attention_mask
        )
        llama_model = self.base_model.model  # type: ignore[attr-defined]
        lm_head = self.base_model.lm_head  # type: ignore[attr-defined]
        layers = llama_model.layers
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        device = input_ids.device

        bus_active = bool(self.use_axonal_bus and not self.eval_disable_bus)
        td_active_global = bool(bus_active and not (disable_top_down or self.eval_disable_top_down))
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        logits_by_pass: dict[int, torch.Tensor] = {}
        rasters_by_pass: dict[int, torch.Tensor] = {}
        final_stats: list[dict[str, float]] = []
        prev_signed: list[torch.Tensor] | None = None

        for pass_idx in range(n_passes):
            p_num = pass_idx + 1
            fb_idx = min(max(0, pass_idx - 1), self.td_gates.shape[0] - 1) if self.use_axonal_bus else 0
            if pass_idx == 0 or not self.use_axonal_bus or self.pass_embeds is None:
                h = inputs_embeds
            else:
                h = inputs_embeds + self.pass_embeds[fb_idx].to(inputs_embeds.dtype)

            td_bus_per_layer: list[torch.Tensor | None] = [None] * self.num_layers
            if pass_idx > 0 and td_active_global and prev_signed is not None:
                td_acc = torch.zeros(bsz, seq_len, self.r_bus, device=device, dtype=torch.float32)
                for j in range(self.num_layers - 1, -1, -1):
                    if j < self.num_layers - 1:
                        td_bus_per_layer[j] = td_acc
                    td_acc = 0.90 * td_acc + self.bus_write[j](prev_signed[j])

            bus_bu = (
                torch.zeros(bsz, seq_len, self.r_bus, device=device, dtype=torch.float32)
                if bus_active
                else None
            )

            cur_pulses: list[torch.Tensor] = []
            cur_signed: list[torch.Tensor] = []
            pass_stats: list[dict[str, float]] = []
            collect_this = bool(self._collect_stats and (p_num == req_passes[-1]))

            for layer_idx in range(self.num_layers):
                h_tf = _run_tf_layer(
                    layers[layer_idx],
                    h,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    use_ckpt=use_ckpt and h.requires_grad,
                )

                bu_in = None
                w_bu = None
                if bus_active and bus_bu is not None and layer_idx > 0:
                    bu_in = F.rms_norm(bus_bu, (self.r_bus,))
                    w_bu = self.bus_read[layer_idx].weight * torch.tanh(self.bu_gates[layer_idx])  # type: ignore[index]

                td_in = None
                w_td = None
                td_scale = None
                if pass_idx > 0 and td_active_global and td_bus_per_layer[layer_idx] is not None:
                    td_in = F.rms_norm(td_bus_per_layer[layer_idx], (self.r_bus,))  # type: ignore[arg-type]
                    w_td = self.bus_read[layer_idx].weight  # type: ignore[index]
                    td_scale = torch.tanh(self.td_gates[fb_idx, layer_idx])  # type: ignore[index]

                node_mod: ConnectomeLayerNodes = self.layer_nodes[layer_idx]  # type: ignore[assignment]
                h, p_l, st = node_mod.forward_node(
                    h_tf,
                    w_rec_eff=self.effective_w_rec(layer_idx),
                    ei_sign_local=self.ei_sign[layer_idx],
                    n_exc=self.n_exc_per_layer,
                    n_inh=self.n_inh_per_layer,
                    bu_pulses=bu_in,
                    w_bu_eff=w_bu,
                    td_pulses=td_in,
                    w_td_eff=w_td,
                    td_scale=td_scale,
                    carry_state=bool(carry_pulse_state),
                    use_triton=self.use_triton,
                    return_stats=collect_this,
                )
                cur_pulses.append(p_l)
                if bus_active and bus_bu is not None:
                    s_l = p_l.float() * self.ei_sign[layer_idx].view(1, 1, -1)
                    cur_signed.append(s_l)
                    bus_bu = 0.90 * bus_bu + self.bus_write[layer_idx](s_l)

                if st is not None:
                    pass_stats.append(st)

            if return_rasters and (p_num in req_set or p_num in (1, 2, 3, 10, 100)):
                rasters_by_pass[p_num] = torch.cat(cur_pulses, dim=-1).detach()
            if cur_signed:
                prev_signed = [s.detach() if detach_between_loops else s for s in cur_signed]

            if p_num in req_set:
                h_norm = llama_model.norm(h)
                logits_by_pass[p_num] = lm_head(h_norm)
                if p_num == req_passes[-1]:
                    final_stats = pass_stats

        self._last_stats = final_stats
        if carry_pulse_state:
            self.reset_states()

        if return_rasters:
            return logits_by_pass, rasters_by_pass
        return logits_by_pass

    def forward_middle_loops(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward_passes(*args, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        disable_top_down: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del kwargs
        p_num = int(self.eval_loops)
        logits_map = self.forward_passes(
            input_ids=input_ids,
            attention_mask=attention_mask,
            n_loops=p_num,
            detach_between_loops=True,
            carry_pulse_state=bool(self.eval_carry_state),
            readout_passes=(p_num,),
            disable_top_down=disable_top_down,
        )
        return SimpleNamespace(logits=logits_map[p_num])

    def adapter_state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "nodes_per_layer": self.nodes_per_layer,
            "r_bus": self.r_bus,
            "use_axonal_bus": self.use_axonal_bus,
            "w_rec_raw": self.w_rec_raw.detach().cpu(),
            "layer_nodes": {k: v.cpu() for k, v in self.layer_nodes.state_dict().items()},
        }
        if self.use_axonal_bus:
            payload["bus_write"] = {k: v.cpu() for k, v in self.bus_write.state_dict().items()}
            payload["bus_read"] = {k: v.cpu() for k, v in self.bus_read.state_dict().items()}
            payload["bu_gates"] = self.bu_gates.detach().cpu()  # type: ignore[union-attr]
            payload["td_gates"] = self.td_gates.detach().cpu()  # type: ignore[union-attr]
            payload["pass_embeds"] = self.pass_embeds.detach().cpu()  # type: ignore[union-attr]
        return payload

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        tgt = torch.device(device) if device is not None else self.w_rec_raw.device
        with torch.no_grad():
            self.w_rec_raw.copy_(state["w_rec_raw"].to(device=tgt, dtype=self.w_rec_raw.dtype))
            self.layer_nodes.load_state_dict({k: v.to(device=tgt) for k, v in state["layer_nodes"].items()}, strict=True)
            if self.use_axonal_bus and "bus_write" in state:
                self.bus_write.load_state_dict({k: v.to(device=tgt) for k, v in state["bus_write"].items()}, strict=True)
                self.bus_read.load_state_dict({k: v.to(device=tgt) for k, v in state["bus_read"].items()}, strict=True)
                self.bu_gates.copy_(state["bu_gates"].to(device=tgt, dtype=self.bu_gates.dtype))  # type: ignore[union-attr]
                self.td_gates.copy_(state["td_gates"].to(device=tgt, dtype=self.td_gates.dtype))  # type: ignore[union-attr]
                self.pass_embeds.copy_(state["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 4. AwakenedMidLoopLoRALLM (Phase B Stage 2: Locked-P1 <= 1/3 Middle Core)
# ---------------------------------------------------------------------------

class AwakenedMidLoopLoRALLM(nn.Module):
    """Frozen AwakenedConnectome + Locked-P1 <=1/3 middle-core loop with unchoked bridge."""

    def __init__(
        self,
        connectome: AwakenedConnectomePulseLLM,
        loop_start: int | None = None,
        loop_end: int | None = None,
        k_bridge: int = 32,
        max_train_loops: int = 3,
        lora_rank: int = 12,
        lora_alpha: float = 24.0,
        lora_active_from_pass: int = 2,
        freeze_connectome: bool = True,
        seed: int = 777,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if max_train_loops < 2:
            raise ValueError(f"max_train_loops must be >= 2, got {max_train_loops}")

        self.connectome = connectome
        self.k_bridge = int(k_bridge)
        self.max_train_loops = int(max_train_loops)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_active_from_pass = int(lora_active_from_pass)
        self.freeze_connectome = bool(freeze_connectome)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        num_layers = connectome.num_layers
        if loop_start is None and loop_end is None:
            if num_layers == 30:
                loop_start, loop_end = 11, 19
            else:
                n_mid = max(1, num_layers // 3)
                loop_start = (num_layers - n_mid) // 2
                loop_end = loop_start + n_mid
        elif loop_start is None or loop_end is None:
            raise ValueError("Specify both loop_start and loop_end, or neither.")

        if not (1 <= loop_start < loop_end < num_layers):
            raise ValueError(f"Invalid core bounds [{loop_start}, {loop_end}) for {num_layers} layers.")

        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        n_mid = self.loop_end - self.loop_start
        self.looped_layer_fraction = float(n_mid / num_layers)

        layers = connectome.base_model.model.layers  # type: ignore[attr-defined]
        total_base_params = sum(p.numel() for p in connectome.base_model.parameters())
        looped_base_params = sum(
            p.numel() for idx in range(self.loop_start, self.loop_end) for p in layers[idx].parameters()
        )
        self.looped_weight_fraction = float(looped_base_params / max(total_base_params, 1))
        limit = (1.0 / 3.0) + 1e-6
        if self.looped_layer_fraction > limit or self.looped_weight_fraction > limit:
            raise ValueError(
                f"Looped core [{self.loop_start}:{self.loop_end}) exceeds 1/3 guardrail: "
                f"layers={self.looped_layer_fraction:.4f}, weights={self.looped_weight_fraction:.4f}"
            )

        if self.freeze_connectome:
            for p in self.connectome.parameters():
                p.requires_grad_(False)
        else:
            for p in self.connectome.base_model.parameters():
                p.requires_grad_(False)

        self.lora_modules: list[tuple[str, LoRALinear]] = inject_middle_core_lora(
            connectome.base_model,
            loop_start=self.loop_start,
            loop_end=self.loop_end,
            rank=self.lora_rank,
            alpha=self.lora_alpha,
        )
        self._set_lora_enabled(pass_num=1)

        d_model = connectome.d_model
        self.bridge_node = ConnectomeLayerNodes(
            d_model=d_model,
            k_nodes=self.k_bridge,
            n_delays=connectome.n_delays,
            gate_init=1.0,
        )
        b_ei, b_mask, b_fan, b_exc, b_inh = _init_ei_sparse_masks(
            num_groups=1,
            k_nodes=self.k_bridge,
            sparsity_p=connectome.rec_sparsity_p,
            excitatory_ratio=connectome.excitatory_ratio,
            inhib_gain=connectome.inhib_gain,
            seed=seed,
        )
        self.bridge_n_exc = int(b_exc)
        self.bridge_n_inh = int(b_inh)
        self.register_buffer("bridge_ei_sign", b_ei[0])
        self.register_buffer("bridge_rec_mask", b_mask[0])
        self.register_buffer("bridge_rec_fan_scale", b_fan[0])
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 31)
        self.bridge_w_rec_raw = nn.Parameter(
            torch.randn((self.k_bridge, self.k_bridge), generator=gen, dtype=torch.float32) * 0.2
        )

        if connectome.use_axonal_bus:
            self.bridge_bus_read: nn.Linear | None = nn.Linear(connectome.r_bus, self.k_bridge, bias=False)
            nn.init.orthogonal_(self.bridge_bus_read.weight, gain=1.0)
        else:
            self.bridge_bus_read = None

        n_fb = max(1, self.max_train_loops - 1)
        self.loop_gates = nn.Parameter(torch.full((n_fb,), 0.5, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros((n_fb, d_model), dtype=torch.float32))
        self.core_td_gates = nn.Parameter(torch.zeros((n_fb,), dtype=torch.float32))

        self.eval_loops: int = self.max_train_loops
        self.eval_carry_state: bool = False
        self.eval_disable_core_td: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    @property
    def scattered(self) -> AwakenedConnectomePulseLLM:
        return self.connectome

    @property
    def num_layers(self) -> int:
        return self.connectome.num_layers

    @property
    def d_model(self) -> int:
        return self.connectome.d_model

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def lora_parameter_count(self) -> int:
        return sum(p.numel() for _, m in self.lora_modules for p in (m.lora_A, m.lora_B) if p.requires_grad)

    def remove_hooks(self) -> None:
        return None

    def reset_states(self) -> None:
        self.connectome.reset_states()
        self.bridge_node.reset_state()

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def _set_lora_enabled(self, pass_num: int) -> None:
        active = pass_num >= self.lora_active_from_pass
        for _, mod in self.lora_modules:
            mod.enabled = active

    def _effective_bridge_w_rec(self) -> torch.Tensor:
        return (
            0.35
            * torch.sigmoid(self.bridge_w_rec_raw)
            * self.bridge_rec_mask
            * self.bridge_ei_sign.view(1, -1)
            * self.bridge_rec_fan_scale
        )

    def _run_tf_core_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        causal_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        pass_num: int,
        allow_checkpoint: bool = True,
    ) -> torch.Tensor:
        def _fn(x: torch.Tensor) -> torch.Tensor:
            prev = [m.enabled for _, m in self.lora_modules]
            self._set_lora_enabled(pass_num=pass_num)
            try:
                return layer(
                    x,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                )
            finally:
                for (_, m), old in zip(self.lora_modules, prev):
                    m.enabled = old

        use_ckpt = allow_checkpoint and self.gradient_checkpointing and self.training and torch.is_grad_enabled() and h.requires_grad
        if use_ckpt:
            return checkpoint(_fn, h, use_reentrant=False)  # type: ignore[return-value]
        return _fn(h)

    def forward_passes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        detach_between_loops: bool = False,
        carry_pulse_state: bool = False,
        readout_passes: tuple[int, ...] | None = None,
        disable_core_top_down: bool = False,
        return_core_hiddens: bool = False,
    ) -> Any:
        n_passes = self.eval_loops if n_loops is None else int(n_loops)
        if n_passes < 1:
            raise ValueError("n_loops must be >= 1")
        req_passes = (n_passes,) if readout_passes is None else tuple(readout_passes)
        req_set = set(req_passes)

        if carry_pulse_state:
            self.reset_states()

        inputs_embeds, causal_mask, position_embeddings, position_ids = _prepare_llama_inputs(
            self.connectome.base_model, input_ids, attention_mask
        )
        llama_model = self.connectome.base_model.model  # type: ignore[attr-defined]
        lm_head = self.connectome.base_model.lm_head  # type: ignore[attr-defined]
        layers = llama_model.layers
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        device = input_ids.device

        conn = self.connectome
        bus_active = bool(conn.use_axonal_bus and not conn.eval_disable_bus)
        conn_trainable = any(p.requires_grad for p in conn.parameters())
        locked_p1_no_grad = bool((self.lora_active_from_pass >= 2) and (not conn_trainable))

        logits_by_pass: dict[int, torch.Tensor] = {}
        core_hiddens: list[torch.Tensor] = []
        final_stats: list[dict[str, float]] = []

        try:
            self._set_lora_enabled(pass_num=1)

            def _run_layer_block(
                layer_idx: int,
                h_in: torch.Tensor,
                bus_bu: torch.Tensor | None,
                td_bus: torch.Tensor | None,
                td_scale: torch.Tensor | None,
                pass_num: int,
                is_core: bool,
                collect_st: bool,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, float] | None]:
                if is_core:
                    h_tf = self._run_tf_core_layer(
                        layers[layer_idx],
                        h_in,
                        causal_mask=causal_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        pass_num=pass_num,
                        allow_checkpoint=(pass_num > 1 or not locked_p1_no_grad),
                    )
                else:
                    h_tf = _run_tf_layer(
                        layers[layer_idx],
                        h_in,
                        causal_mask=causal_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        use_ckpt=False,
                    )
                bu_in = None
                w_bu = None
                if bus_active and bus_bu is not None and layer_idx > 0:
                    bu_in = F.rms_norm(bus_bu, (conn.r_bus,))
                    w_bu = conn.bus_read[layer_idx].weight * torch.tanh(conn.bu_gates[layer_idx])  # type: ignore[index]

                td_in = None
                w_td = None
                if bus_active and td_bus is not None:
                    td_in = F.rms_norm(td_bus, (conn.r_bus,))
                    w_td = conn.bus_read[layer_idx].weight  # type: ignore[index]

                node_mod: ConnectomeLayerNodes = conn.layer_nodes[layer_idx]  # type: ignore[assignment]
                h_out, p_l, st = node_mod.forward_node(
                    h_tf,
                    w_rec_eff=conn.effective_w_rec(layer_idx),
                    ei_sign_local=conn.ei_sign[layer_idx],
                    n_exc=conn.n_exc_per_layer,
                    n_inh=conn.n_inh_per_layer,
                    bu_pulses=bu_in,
                    w_bu_eff=w_bu,
                    td_pulses=td_in,
                    w_td_eff=w_td,
                    td_scale=td_scale,
                    carry_state=bool(carry_pulse_state),
                    use_triton=conn.use_triton,
                    return_stats=collect_st,
                )
                s_l = p_l.float() * conn.ei_sign[layer_idx].view(1, 1, -1)
                next_bus = (0.90 * bus_bu + conn.bus_write[layer_idx](s_l)) if (bus_active and bus_bu is not None) else None
                return h_out, s_l, next_bus, st

            # 1. Prelude (0 .. loop_start - 1)
            bus_pre = torch.zeros(bsz, seq_len, conn.r_bus, device=device, dtype=torch.float32) if bus_active else None
            h_pre = inputs_embeds
            prelude_stats: list[dict[str, float]] = []
            with torch.set_grad_enabled(torch.is_grad_enabled() and conn_trainable):
                for l in range(self.loop_start):
                    h_pre, _, bus_pre, st = _run_layer_block(
                        l, h_pre, bus_pre, None, None, pass_num=1, is_core=False, collect_st=self._collect_stats
                    )
                    if st is not None:
                        prelude_stats.append(st)

            h_pre_rms = h_pre.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)

            # 2. Looped Middle Core (loop_start .. loop_end - 1)
            h_core: torch.Tensor | None = None
            bus_core_out: torch.Tensor | None = None
            prev_core_signed: list[torch.Tensor] | None = None
            saved_cores: dict[int, tuple[torch.Tensor, torch.Tensor | None, list[dict[str, float]]]] = {}
            core_td_off = bool(disable_core_top_down or self.eval_disable_core_td)

            for pass_idx in range(n_passes):
                p_num = pass_idx + 1
                self._set_lora_enabled(pass_num=p_num)

                if pass_idx == 0:
                    h_in = h_pre
                    td_scale = None
                    last_bridge_stats = None
                else:
                    fb_idx = min(pass_idx - 1, self.loop_gates.numel() - 1)
                    gate = torch.tanh(self.loop_gates[fb_idx])
                    td_scale = None if core_td_off else torch.tanh(self.core_td_gates[fb_idx])
                    h_delta = h_core - h_pre  # type: ignore[operator]
                    h_src = h_delta.detach() if detach_between_loops else h_delta
                    h_src = h_src + self.pass_embeds[fb_idx].view(1, 1, -1).to(h_src.dtype)

                    br_bu = None
                    br_w_bu = None
                    if bus_active and bus_core_out is not None and self.bridge_bus_read is not None:
                        b_src = bus_core_out.detach() if detach_between_loops else bus_core_out
                        br_bu = F.rms_norm(b_src, (conn.r_bus,))
                        br_w_bu = self.bridge_bus_read.weight

                    h_br, _, br_st = self.bridge_node.forward_node(
                        h_src,
                        w_rec_eff=self._effective_bridge_w_rec(),
                        ei_sign_local=self.bridge_ei_sign,
                        n_exc=self.bridge_n_exc,
                        n_inh=self.bridge_n_inh,
                        bu_pulses=br_bu,
                        w_bu_eff=br_w_bu,
                        carry_state=bool(carry_pulse_state),
                        use_triton=conn.use_triton,
                        return_stats=self._collect_stats,
                    )
                    last_bridge_stats = br_st
                    delta_core = h_br - h_src
                    scale = (0.25 * gate).to(h_pre.dtype) * h_pre_rms.to(h_pre.dtype)
                    h_in = h_pre + scale * delta_core.to(h_pre.dtype)

                n_mid = self.loop_end - self.loop_start
                td_core_per_layer: list[torch.Tensor | None] = [None] * n_mid
                if pass_idx > 0 and bus_active and (not core_td_off) and prev_core_signed is not None:
                    td_acc = torch.zeros(bsz, seq_len, conn.r_bus, device=device, dtype=torch.float32)
                    for m_i in range(n_mid - 1, -1, -1):
                        if m_i < n_mid - 1:
                            td_core_per_layer[m_i] = td_acc
                        g_l = self.loop_start + m_i
                        td_acc = 0.90 * td_acc + conn.bus_write[g_l](prev_core_signed[m_i])

                def _run_core() -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None, list[dict[str, float]]]:
                    hc = h_in
                    bc = bus_pre
                    signed_list: list[torch.Tensor] = []
                    st_list: list[dict[str, float]] = []
                    for m_i, g_l in enumerate(range(self.loop_start, self.loop_end)):
                        hc, s_l, bc, st = _run_layer_block(
                            g_l,
                            hc,
                            bc,
                            td_core_per_layer[m_i],
                            td_scale,
                            pass_num=p_num,
                            is_core=True,
                            collect_st=self._collect_stats,
                        )
                        signed_list.append(s_l)
                        if st is not None:
                            st_list.append(st)
                    return hc, signed_list, bc, st_list

                if pass_idx == 0 and locked_p1_no_grad:
                    with torch.no_grad():
                        h_core, cur_core_signed, bus_core_out, core_st = _run_core()
                else:
                    h_core, cur_core_signed, bus_core_out, core_st = _run_core()

                if return_core_hiddens:
                    core_hiddens.append(h_core.detach())
                prev_core_signed = [s.detach() if detach_between_loops else s for s in cur_core_signed]
                if p_num in req_set:
                    saved_cores[p_num] = (h_core, bus_core_out, list(core_st))

            # 3. Coda (loop_end .. num_layers - 1)
            self._set_lora_enabled(pass_num=1)
            for p_num in req_passes:
                if carry_pulse_state:
                    for c_idx in range(self.loop_end, conn.num_layers):
                        conn.layer_nodes[c_idx].reset_state()  # type: ignore[operator]
                hc, bc, core_st = saved_cores[p_num]

                def _run_coda() -> tuple[torch.Tensor, list[dict[str, float]]]:
                    h_out = hc
                    b_out = bc
                    coda_st: list[dict[str, float]] = []
                    for g_l in range(self.loop_end, conn.num_layers):
                        h_out, _, b_out, st = _run_layer_block(
                            g_l,
                            h_out,
                            b_out,
                            None,
                            None,
                            pass_num=1,
                            is_core=False,
                            collect_st=(self._collect_stats and p_num == req_passes[-1]),
                        )
                        if st is not None:
                            coda_st.append(st)
                    return lm_head(llama_model.norm(h_out)), coda_st

                if p_num == 1 and locked_p1_no_grad:
                    with torch.no_grad():
                        logits_out, coda_st = _run_coda()
                else:
                    logits_out, coda_st = _run_coda()

                logits_by_pass[p_num] = logits_out
                if p_num == req_passes[-1]:
                    combined = list(prelude_stats) + list(core_st) + list(coda_st)
                    if last_bridge_stats is not None:
                        combined.append(last_bridge_stats)
                    final_stats = combined
        finally:
            self._set_lora_enabled(pass_num=1)
            if carry_pulse_state:
                self.reset_states()

        self._last_stats = final_stats
        if return_core_hiddens:
            return logits_by_pass, core_hiddens
        return logits_by_pass

    def forward_middle_loops(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward_passes(*args, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        disable_core_top_down: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del kwargs
        p_num = int(self.eval_loops)
        logits_map = self.forward_passes(
            input_ids=input_ids,
            attention_mask=attention_mask,
            n_loops=p_num,
            detach_between_loops=True,
            carry_pulse_state=bool(self.eval_carry_state),
            readout_passes=(p_num,),
            disable_core_top_down=disable_core_top_down,
        )
        return SimpleNamespace(logits=logits_map[p_num])

    def adapter_state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_active_from_pass": self.lora_active_from_pass,
            "freeze_connectome": self.freeze_connectome,
            "lora_state": [
                {"name": name, "lora_A": mod.lora_A.detach().cpu(), "lora_B": mod.lora_B.detach().cpu()}
                for name, mod in self.lora_modules
            ],
            "bridge_node": {k: v.cpu() for k, v in self.bridge_node.state_dict().items()},
            "bridge_w_rec_raw": self.bridge_w_rec_raw.detach().cpu(),
            "loop_gates": self.loop_gates.detach().cpu(),
            "pass_embeds": self.pass_embeds.detach().cpu(),
            "core_td_gates": self.core_td_gates.detach().cpu(),
        }
        if not self.freeze_connectome:
            payload["connectome_state"] = self.connectome.adapter_state_dict()
        if self.bridge_bus_read is not None:
            payload["bridge_bus_read"] = {k: v.cpu() for k, v in self.bridge_bus_read.state_dict().items()}
        return payload

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        tgt = torch.device(device) if device is not None else self.loop_gates.device
        with torch.no_grad():
            if not self.freeze_connectome and "connectome_state" in state:
                self.connectome.load_adapter_state_dict(state["connectome_state"], device=tgt)
            for entry, (name, mod) in zip(state["lora_state"], self.lora_modules):
                assert entry["name"] == name
                mod.lora_A.copy_(entry["lora_A"].to(device=tgt, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(entry["lora_B"].to(device=tgt, dtype=mod.lora_B.dtype))
            self.bridge_node.load_state_dict({k: v.to(device=tgt) for k, v in state["bridge_node"].items()}, strict=True)
            self.bridge_w_rec_raw.copy_(state["bridge_w_rec_raw"].to(device=tgt, dtype=self.bridge_w_rec_raw.dtype))
            if self.bridge_bus_read is not None and "bridge_bus_read" in state:
                self.bridge_bus_read.load_state_dict({k: v.to(device=tgt) for k, v in state["bridge_bus_read"].items()}, strict=True)
            self.loop_gates.copy_(state["loop_gates"].to(device=tgt, dtype=self.loop_gates.dtype))
            self.pass_embeds.copy_(state["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))
            self.core_td_gates.copy_(state["core_td_gates"].to(device=tgt, dtype=self.core_td_gates.dtype))


# ---------------------------------------------------------------------------
# 5. StackedPassGatedLoRALinear + LoRAMidLoopControlLM (Non-Bio Phase B Control)
# ---------------------------------------------------------------------------

class StackedPassGatedLoRALinear(nn.Module):
    """Wraps a frozen Stage-1 LoRALinear with a pass-gated Stage-2 LoRA (0.00e+00 Pass-1 lock)."""

    def __init__(self, stage1: LoRALinear, rank: int = 12, alpha: float = 24.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.stage1 = stage1
        for p in self.stage1.parameters():
            p.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.enabled: bool = False

        dev = self.stage1.base.weight.device
        in_f = self.stage1.base.in_features
        out_f = self.stage1.base.out_features
        self.lora_A = nn.Parameter(torch.empty(self.rank, in_f, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.rank, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stage1(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


class LoRAMidLoopControlLM(nn.Module):
    """2-Stage Locked-P1 <=1/3 Middle-Core Loop Non-Bio Control (Dense GELU/SiLU bridge + LoRA)."""

    def __init__(
        self,
        stage1_lora: IsoLoRALM,
        loop_start: int | None = None,
        loop_end: int | None = None,
        k_bridge: int = 32,
        max_train_loops: int = 3,
        lora_rank: int = 12,
        lora_alpha: float = 24.0,
        lora_active_from_pass: int = 2,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if max_train_loops < 2:
            raise ValueError(f"max_train_loops must be >= 2, got {max_train_loops}")

        self.stage1_lora = stage1_lora
        for p in self.stage1_lora.parameters():
            p.requires_grad_(False)

        self.k_bridge = int(k_bridge)
        self.max_train_loops = int(max_train_loops)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_active_from_pass = int(lora_active_from_pass)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        num_layers = stage1_lora.num_layers
        if loop_start is None and loop_end is None:
            if num_layers == 30:
                loop_start, loop_end = 11, 19
            else:
                n_mid = max(1, num_layers // 3)
                loop_start = (num_layers - n_mid) // 2
                loop_end = loop_start + n_mid
        elif loop_start is None or loop_end is None:
            raise ValueError("Specify both loop_start and loop_end, or neither.")

        if not (1 <= loop_start < loop_end < num_layers):
            raise ValueError(f"Invalid core bounds [{loop_start}, {loop_end}) for {num_layers} layers.")

        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.looped_layer_fraction = float((self.loop_end - self.loop_start) / num_layers)

        layers = stage1_lora.base_model.model.layers  # type: ignore[attr-defined]
        total_base_params = sum(p.numel() for p in stage1_lora.base_model.parameters())
        looped_base_params = sum(
            p.numel() for idx in range(self.loop_start, self.loop_end) for p in layers[idx].parameters()
        )
        self.looped_weight_fraction = float(looped_base_params / max(total_base_params, 1))
        limit = (1.0 / 3.0) + 1e-6
        if self.looped_layer_fraction > limit or self.looped_weight_fraction > limit:
            raise ValueError(
                f"Looped core [{self.loop_start}:{self.loop_end}) exceeds 1/3 guardrail: "
                f"layers={self.looped_layer_fraction:.4f}, weights={self.looped_weight_fraction:.4f}"
            )

        self.lora_modules: list[tuple[str, StackedPassGatedLoRALinear]] = []
        for layer_idx in range(self.loop_start, self.loop_end):
            layer = layers[layer_idx]
            for target in LORA_TARGETS:
                parent, attr = _resolve_parent_and_attr(layer, target)
                orig = getattr(parent, attr)
                if not isinstance(orig, LoRALinear):
                    raise TypeError(f"Expected Stage-1 LoRALinear at layer {layer_idx}.{target}, got {type(orig)}")
                wrapped = StackedPassGatedLoRALinear(orig, rank=self.lora_rank, alpha=self.lora_alpha)
                setattr(parent, attr, wrapped)
                self.lora_modules.append((f"layers.{layer_idx}.{target}", wrapped))
        self._set_lora_enabled(pass_num=1)

        d_model = stage1_lora.d_model
        self.bridge = DenseFeedbackBridge(d_model=d_model, d_hidden=self.k_bridge)
        n_fb = max(1, self.max_train_loops - 1)
        self.loop_gates = nn.Parameter(torch.full((n_fb,), 0.5, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros((n_fb, d_model), dtype=torch.float32))

        self.eval_loops: int = self.max_train_loops
        self.eval_carry_state: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    @property
    def scattered(self) -> nn.Module:
        return self.stage1_lora.base_model

    @property
    def num_layers(self) -> int:
        return self.stage1_lora.num_layers

    @property
    def d_model(self) -> int:
        return self.stage1_lora.d_model

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def lora_parameter_count(self) -> int:
        return sum(p.numel() for _, m in self.lora_modules for p in (m.lora_A, m.lora_B) if p.requires_grad)

    def remove_hooks(self) -> None:
        return None

    def reset_states(self) -> None:
        return None

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def _set_lora_enabled(self, pass_num: int) -> None:
        active = pass_num >= self.lora_active_from_pass
        for _, mod in self.lora_modules:
            mod.enabled = active

    def _run_tf_core_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        causal_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        pass_num: int,
        allow_checkpoint: bool = True,
    ) -> torch.Tensor:
        def _fn(x: torch.Tensor) -> torch.Tensor:
            prev = [m.enabled for _, m in self.lora_modules]
            self._set_lora_enabled(pass_num=pass_num)
            try:
                return layer(
                    x,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                )
            finally:
                for (_, m), old in zip(self.lora_modules, prev):
                    m.enabled = old

        use_ckpt = allow_checkpoint and self.gradient_checkpointing and self.training and torch.is_grad_enabled() and h.requires_grad
        if use_ckpt:
            return checkpoint(_fn, h, use_reentrant=False)  # type: ignore[return-value]
        return _fn(h)

    def forward_passes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        detach_between_loops: bool = False,
        carry_pulse_state: bool = False,
        readout_passes: tuple[int, ...] | None = None,
        return_core_hiddens: bool = False,
        **kwargs: Any,
    ) -> Any:
        del carry_pulse_state, kwargs
        n_passes = self.eval_loops if n_loops is None else int(n_loops)
        if n_passes < 1:
            raise ValueError("n_loops must be >= 1")
        req_passes = (n_passes,) if readout_passes is None else tuple(readout_passes)
        req_set = set(req_passes)

        base_model = self.stage1_lora.base_model
        inputs_embeds, causal_mask, position_embeddings, position_ids = _prepare_llama_inputs(
            base_model, input_ids, attention_mask
        )
        llama_model = base_model.model  # type: ignore[attr-defined]
        lm_head = base_model.lm_head  # type: ignore[attr-defined]
        layers = llama_model.layers

        locked_p1_no_grad = bool(self.lora_active_from_pass >= 2)
        logits_by_pass: dict[int, torch.Tensor] = {}
        core_hiddens: list[torch.Tensor] = []
        last_bridge_stats: dict[str, float] | None = None

        try:
            self._set_lora_enabled(pass_num=1)

            # 1. Prelude (0 .. loop_start - 1)
            h_pre = inputs_embeds
            with torch.no_grad():
                for l in range(self.loop_start):
                    h_pre = _run_tf_layer(
                        layers[l], h_pre, causal_mask, position_embeddings, position_ids, use_ckpt=False
                    )
            h_pre_rms = h_pre.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)

            # 2. Looped Middle Core (loop_start .. loop_end - 1)
            h_core: torch.Tensor | None = None
            saved_cores: dict[int, torch.Tensor] = {}
            for pass_idx in range(n_passes):
                p_num = pass_idx + 1
                self._set_lora_enabled(pass_num=p_num)

                if pass_idx == 0:
                    h_in = h_pre
                else:
                    fb_idx = min(pass_idx - 1, self.loop_gates.numel() - 1)
                    gate = torch.tanh(self.loop_gates[fb_idx])
                    h_delta = h_core - h_pre  # type: ignore[operator]
                    h_src = h_delta.detach() if detach_between_loops else h_delta
                    h_src = h_src + self.pass_embeds[fb_idx].view(1, 1, -1).to(h_src.dtype)
                    delta_core = self.bridge(h_src, return_stats=self._collect_stats)
                    if self._collect_stats and self.bridge.last_stats is not None:
                        last_bridge_stats = dict(self.bridge.last_stats)
                    scale = (0.25 * gate).to(h_pre.dtype) * h_pre_rms.to(h_pre.dtype)
                    h_in = h_pre + scale * delta_core.to(h_pre.dtype)

                if pass_idx == 0 and locked_p1_no_grad:
                    with torch.no_grad():
                        hc = h_in
                        for g_l in range(self.loop_start, self.loop_end):
                            hc = self._run_tf_core_layer(
                                layers[g_l], hc, causal_mask, position_embeddings, position_ids, pass_num=p_num, allow_checkpoint=False
                            )
                else:
                    hc = h_in
                    for g_l in range(self.loop_start, self.loop_end):
                        hc = self._run_tf_core_layer(
                            layers[g_l], hc, causal_mask, position_embeddings, position_ids, pass_num=p_num, allow_checkpoint=True
                        )
                h_core = hc
                if return_core_hiddens:
                    core_hiddens.append(h_core.detach())
                if p_num in req_set:
                    saved_cores[p_num] = h_core

            # 3. Coda (loop_end .. num_layers - 1)
            self._set_lora_enabled(pass_num=1)
            for p_num in req_passes:
                def _run_coda(hc_in: torch.Tensor) -> torch.Tensor:
                    h_out = hc_in
                    for g_l in range(self.loop_end, self.num_layers):
                        h_out = _run_tf_layer(layers[g_l], h_out, causal_mask, position_embeddings, position_ids, use_ckpt=False)
                    return lm_head(llama_model.norm(h_out))

                if p_num == 1 and locked_p1_no_grad:
                    with torch.no_grad():
                        logits_by_pass[p_num] = _run_coda(saved_cores[p_num])
                else:
                    logits_by_pass[p_num] = _run_coda(saved_cores[p_num])
        finally:
            self._set_lora_enabled(pass_num=1)

        self._last_stats = [last_bridge_stats] if (self._collect_stats and last_bridge_stats is not None) else []
        if return_core_hiddens:
            return logits_by_pass, core_hiddens
        return logits_by_pass

    def forward_middle_loops(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward_passes(*args, **kwargs)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> SimpleNamespace:
        del kwargs
        p_num = int(self.eval_loops)
        logits_map = self.forward_passes(
            input_ids=input_ids,
            attention_mask=attention_mask,
            n_loops=p_num,
            detach_between_loops=True,
            readout_passes=(p_num,),
        )
        return SimpleNamespace(logits=logits_map[p_num])

    def adapter_state_dict(self) -> dict[str, Any]:
        return {
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_active_from_pass": self.lora_active_from_pass,
            "lora_state": [
                {"name": name, "lora_A": mod.lora_A.detach().cpu(), "lora_B": mod.lora_B.detach().cpu()}
                for name, mod in self.lora_modules
            ],
            "bridge": {k: v.cpu() for k, v in self.bridge.state_dict().items()},
            "loop_gates": self.loop_gates.detach().cpu(),
            "pass_embeds": self.pass_embeds.detach().cpu(),
        }

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        tgt = torch.device(device) if device is not None else self.loop_gates.device
        with torch.no_grad():
            for entry, (name, mod) in zip(state["lora_state"], self.lora_modules):
                assert entry["name"] == name
                mod.lora_A.copy_(entry["lora_A"].to(device=tgt, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(entry["lora_B"].to(device=tgt, dtype=mod.lora_B.dtype))
            self.bridge.load_state_dict({k: v.to(device=tgt) for k, v in state["bridge"].items()}, strict=True)
            self.loop_gates.copy_(state["loop_gates"].to(device=tgt, dtype=self.loop_gates.dtype))
            self.pass_embeds.copy_(state["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))
