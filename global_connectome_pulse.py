"""Global 30-layer all-to-all bidirectional biological LIF connectome for frozen LLMs.

Links every biological pulse node across all transformer layers to every other node
in all layers (`w_global_raw` of shape `[N, N]`), supporting:
- Bottom-up fibers (`src_layer < dst_layer`) within the same pass
- Lateral recurrent LIF synapses (`src_layer == dst_layer`) via Triton bipolar kernels
- Top-down feedback fibers (`src_layer > dst_layer`) from previous pass's higher layers
all under Dale's Law (`80%` Excitatory `+1`, `20%` Inhibitory `-inhib_gain`) and causal
4-tap axonal delays.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask

from run_feedback_experiment import compute_effective_rank
from triton_stable_bipolar_kernel import (
    stable_bipolar_lif,
    stable_bipolar_lif_infer_stateful,
    stable_bipolar_lif_reference,
)


def _causal_delay_mix(tensor: torch.Tensor, logits: torch.Tensor, n_delays: int) -> torch.Tensor:
    seq_len = tensor.shape[1]
    w = F.softmax(logits.float(), dim=-1)
    padded = F.pad(tensor.float(), (0, 0, n_delays - 1, 0))
    out = torch.zeros_like(tensor, dtype=torch.float32)
    for d in range(n_delays):
        start = (n_delays - 1) - d
        out = out + padded[:, start : start + seq_len, :] * w[:, d]
    return out


class ConnectomeLayerNodes(nn.Module):
    """Lightweight per-layer biological projection, LIF dynamics, and axonal delay parameters."""

    def __init__(
        self,
        d_model: int,
        k_nodes: int,
        n_delays: int = 4,
        gate_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.k_nodes = int(k_nodes)
        self.n_delays = int(n_delays)

        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, k_nodes, bias=True)
        nn.init.zeros_(self.w_in.bias)

        self.in_delay_logits = nn.Parameter(torch.zeros(k_nodes, n_delays))
        self.bu_delay_logits = nn.Parameter(torch.zeros(k_nodes, n_delays))
        self.td_delay_logits = nn.Parameter(torch.zeros(k_nodes, n_delays))
        self.rec_delay_logits = nn.Parameter(torch.zeros(1, 4, k_nodes))

        self.tau_fast_logit = nn.Parameter(torch.full((1, k_nodes), math.log(0.75 / 0.25)))
        self.tau_slow_logit = nn.Parameter(torch.full((1, k_nodes), math.log(0.96 / 0.04)))
        self.v_thresh = nn.Parameter(torch.full((1, k_nodes), 0.65))
        self.slow_mix_logit = nn.Parameter(torch.zeros(1, k_nodes))

        self.w_out = nn.Linear(k_nodes, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

        self._lif_state: tuple[torch.Tensor, ...] | None = None

    def reset_state(self) -> None:
        self._lif_state = None

    def forward_node(
        self,
        h: torch.Tensor,
        w_rec_eff: torch.Tensor,
        ei_sign_local: torch.Tensor,
        n_exc: int,
        n_inh: int,
        bu_pulses: torch.Tensor | None = None,
        w_bu_eff: torch.Tensor | None = None,
        td_pulses: torch.Tensor | None = None,
        w_td_eff: torch.Tensor | None = None,
        td_scale: torch.Tensor | None = None,
        carry_state: bool = False,
        use_triton: bool = True,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float] | None]:
        h_f = h.float()
        u_in = _causal_delay_mix(self.w_in(self.norm(h_f)), self.in_delay_logits, self.n_delays)

        bu_drive_rms = 0.0
        if bu_pulses is not None and w_bu_eff is not None and w_bu_eff.shape[1] > 0:
            bu_raw = F.linear(bu_pulses.float(), w_bu_eff)
            bu_mixed = _causal_delay_mix(bu_raw, self.bu_delay_logits, self.n_delays)
            bu_drive_rms = float(bu_mixed.detach().pow(2).mean().sqrt().item())
            u_in = u_in + bu_mixed

        td_drive_rms = 0.0
        if td_pulses is not None and w_td_eff is not None and w_td_eff.shape[1] > 0:
            td_raw = F.linear(td_pulses.float(), w_td_eff)
            td_mixed = _causal_delay_mix(td_raw, self.td_delay_logits, self.n_delays)
            if td_scale is not None:
                td_mixed = td_mixed * td_scale.float()
            td_drive_rms = float(td_mixed.detach().pow(2).mean().sqrt().item())
            u_in = u_in + td_mixed

        u_g = u_in.unsqueeze(2)  # (B, T, 1, k_nodes)
        w_rec_g = w_rec_eff.unsqueeze(0)  # (1, k_nodes, k_nodes)
        decay_fast = torch.sigmoid(self.tau_fast_logit)
        decay_slow = torch.sigmoid(self.tau_slow_logit)
        thresh = torch.clamp(self.v_thresh, min=0.20)
        alpha = F.softmax(self.rec_delay_logits, dim=1)
        beta_slow = 0.5 * torch.sigmoid(self.slow_mix_logit)

        next_state: tuple[torch.Tensor, ...] | None = None
        triton_active = bool(use_triton and h.is_cuda)
        if carry_state:
            init_st = self._lif_state
            if not torch.is_grad_enabled():
                p_raw, next_state = stable_bipolar_lif_infer_stateful(
                    u_g,
                    w_rec_g,
                    decay_fast,
                    decay_slow,
                    thresh,
                    alpha,
                    beta_slow,
                    init_state=init_st,
                    use_triton=triton_active,
                )
            else:
                p_raw, next_state = stable_bipolar_lif_reference(
                    u_g,
                    w_rec_g,
                    decay_fast,
                    decay_slow,
                    thresh,
                    alpha,
                    beta_slow,
                    init_state=init_st,  # type: ignore[arg-type]
                    return_state=True,
                )
            p = p_raw.squeeze(2)
            self._lif_state = next_state
        else:
            p = stable_bipolar_lif(
                u_g,
                w_rec_g,
                decay_fast,
                decay_slow,
                thresh,
                alpha,
                beta_slow,
                use_triton=triton_active,
            ).squeeze(2)

        delta = self.gate * self.w_out(p)
        out = h + delta.to(h.dtype)

        stats: dict[str, float] | None = None
        if return_stats:
            p_det = p.detach()
            pos = (p_det > 0.0).float()
            neg = (p_det < 0.0).float()
            active = pos + neg
            fire_rate = float(active.mean().item())
            e_rate = float(active[:, :, :n_exc].mean().item()) if n_exc > 0 else 0.0
            i_rate = float(active[:, :, n_exc:].mean().item()) if n_inh > 0 else 0.0
            rel_delta = float((delta.detach().norm() / (h_f.norm() + 1e-8)).item())
            stats = {
                "fire_rate": fire_rate,
                "pos_fire_rate": float(pos.mean().item()),
                "neg_fire_rate": float(neg.mean().item()),
                "e_fire_rate": e_rate,
                "i_fire_rate": i_rate,
                "sparsity": 1.0 - fire_rate,
                "rel_delta_norm": rel_delta,
                "bu_drive_rms": bu_drive_rms,
                "td_drive_rms": td_drive_rms,
                "ei_sign_norm": float(ei_sign_local.abs().mean().item()),
            }

        return out, p, stats


class GlobalConnectomePulseLLM(nn.Module):
    """Frozen LLM with an all-to-all (or sparse) 30-layer bidirectional biological connectome."""

    def __init__(
        self,
        base_model: nn.Module,
        nodes_per_layer: int = 10,
        sparsity_p: float = 1.0,
        excitatory_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        n_delays: int = 4,
        max_train_passes: int = 3,
        seed: int = 42,
        gate_init: float = 1.0,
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
        self.total_nodes = self.num_layers * self.nodes_per_layer
        self.sparsity_p = float(sparsity_p)
        self.excitatory_ratio = float(excitatory_ratio)
        self.inhib_gain = float(inhib_gain)
        self.n_delays = int(n_delays)
        self.max_train_passes = max(2, int(max_train_passes))
        self.seed = int(seed)
        self.use_triton = bool(use_triton)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.loop_start = 0
        self.loop_end = self.num_layers

        n_exc = max(1, int(round(self.nodes_per_layer * self.excitatory_ratio)))
        if self.nodes_per_layer >= 2:
            n_exc = min(self.nodes_per_layer - 1, n_exc)
        self.n_exc_per_layer = n_exc
        self.n_inh_per_layer = self.nodes_per_layer - n_exc

        ei_per_layer = torch.ones(self.nodes_per_layer, dtype=torch.float32)
        if self.n_inh_per_layer > 0:
            ei_per_layer[n_exc:] = -float(self.inhib_gain)
        ei_global = ei_per_layer.repeat(self.num_layers)
        self.register_buffer("ei_sign", ei_global)

        gen = torch.Generator().manual_seed(self.seed)
        if self.sparsity_p >= 1.0:
            mask = torch.ones(self.total_nodes, self.total_nodes, dtype=torch.float32)
        else:
            mask = (
                torch.rand(self.total_nodes, self.total_nodes, generator=gen) < self.sparsity_p
            ).to(torch.float32)
        mask.fill_diagonal_(0.0)
        for r in range(self.total_nodes):
            if mask[r].sum() == 0 and self.total_nodes > 1:
                c = int(torch.randint(0, self.total_nodes - 1, (1,), generator=gen).item())
                if c >= r:
                    c += 1
                mask[r, c] = 1.0
        self.register_buffer("connectome_mask", mask)

        fan_in = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        self.register_buffer("fan_in_scale", 1.0 / torch.sqrt(fan_in))

        inv_init = math.log(math.expm1(0.015))
        self.w_global_raw = nn.Parameter(
            torch.full((self.total_nodes, self.total_nodes), inv_init, dtype=torch.float32)
        )

        self.layer_nodes = nn.ModuleList(
            [
                ConnectomeLayerNodes(
                    d_model=self.d_model,
                    k_nodes=self.nodes_per_layer,
                    n_delays=self.n_delays,
                    gate_init=gate_init,
                )
                for _ in range(self.num_layers)
            ]
        )

        n_fb = max(1, self.max_train_passes - 1)
        self.td_gates = nn.Parameter(torch.full((n_fb,), 0.5, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros(n_fb, 1, 1, self.d_model, dtype=torch.float32))

        self.eval_loops: int = self.max_train_passes
        self.eval_carry_state: bool = False
        self.eval_disable_top_down: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    @property
    def scattered(self) -> "GlobalConnectomePulseLLM":
        """Compatibility alias so generic evaluators can inspect `.num_layers`."""
        return self

    def effective_connectome(self) -> torch.Tensor:
        """Signed `(N, N)` effective synaptic weight matrix respecting Dale's Law & fan-in."""
        return (
            torch.clamp(F.softplus(self.w_global_raw), max=0.50)
            * self.connectome_mask
            * self.ei_sign.view(1, -1)
            * self.fan_in_scale
        )

    def reset_states(self) -> None:
        for mod in self.layer_nodes:
            mod.reset_state()  # type: ignore[operator]

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def remove_hooks(self) -> None:
        """Global connectome drives layers explicitly in `forward_passes`; no persistent hooks."""
        return None

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _run_tf_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        causal_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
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

        if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and h.requires_grad:
            return checkpoint(_fn, h, use_reentrant=False)  # type: ignore[return-value]
        return _fn(h)

    def active_synapse_count(self) -> int:
        return int((self.connectome_mask > 0).sum().item())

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
        """Run `n_loops` full 30-layer passes with bottom-up, lateral, and top-down talking."""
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

        llama_model = self.base_model.model  # type: ignore[attr-defined]
        lm_head = self.base_model.lm_head  # type: ignore[attr-defined]
        layers = llama_model.layers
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

        w_eff = self.effective_connectome()
        k = self.nodes_per_layer
        logits_by_pass: dict[int, torch.Tensor] = {}
        rasters_by_pass: dict[int, torch.Tensor] = {}
        final_stats: list[dict[str, float]] = []

        prev_global_pulses: torch.Tensor | None = None

        for pass_idx in range(n_passes):
            p_num = pass_idx + 1
            if pass_idx == 0:
                h = inputs_embeds
                td_scale = None
            else:
                fb_idx = min(pass_idx - 1, self.td_gates.numel() - 1)
                td_scale = torch.tanh(self.td_gates[fb_idx])
                h = inputs_embeds + self.pass_embeds[fb_idx].to(inputs_embeds.dtype)

            cur_pulses: list[torch.Tensor] = []
            pass_stats: list[dict[str, float]] = []
            collect_this = self._collect_stats and (p_num == req_passes[-1])

            for layer_idx in range(self.num_layers):
                h_tf = self._run_tf_layer(
                    layers[layer_idx],
                    h,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                )

                s_l = layer_idx * k
                e_l = s_l + k

                bu_in = torch.cat(cur_pulses, dim=-1) if layer_idx > 0 else None
                w_bu = w_eff[s_l:e_l, :s_l] if layer_idx > 0 else None

                td_off = bool(disable_top_down or self.eval_disable_top_down)
                use_td = (
                    (not td_off)
                    and (prev_global_pulses is not None)
                    and (layer_idx < self.num_layers - 1)
                )
                td_in = prev_global_pulses[:, :, e_l:] if use_td else None  # type: ignore[index]
                w_td = w_eff[s_l:e_l, e_l:] if use_td else None

                w_rec = w_eff[s_l:e_l, s_l:e_l]
                node_mod: ConnectomeLayerNodes = self.layer_nodes[layer_idx]  # type: ignore[assignment]
                h, p_l, st = node_mod.forward_node(
                    h_tf,
                    w_rec_eff=w_rec,
                    ei_sign_local=self.ei_sign[s_l:e_l],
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
                if st is not None:
                    pass_stats.append(st)

            global_cat = torch.cat(cur_pulses, dim=-1)
            if return_rasters and (p_num in req_set or p_num in (1, 2, 3, 10, 100)):
                rasters_by_pass[p_num] = global_cat.detach()
            prev_global_pulses = global_cat.detach() if detach_between_loops else global_cat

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
        """Compatibility alias so shared evaluators/trainers run identically."""
        return self.forward_passes(*args, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        disable_top_down: bool = False,
        **kwargs: Any,
    ) -> Any:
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
        return type("_ConnectomeOut", (), {"logits": logits_map[p_num]})()

    def adapter_state_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "nodes_per_layer": self.nodes_per_layer,
            "sparsity_p": self.sparsity_p,
            "excitatory_ratio": self.excitatory_ratio,
            "inhib_gain": self.inhib_gain,
            "w_global_raw": self.w_global_raw.detach().cpu(),
            "layer_nodes": {k: v.cpu() for k, v in self.layer_nodes.state_dict().items()},
            "td_gates": self.td_gates.detach().cpu(),
            "pass_embeds": self.pass_embeds.detach().cpu(),
        }

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | None = None) -> None:
        tgt = device if device is not None else self.w_global_raw.device
        with torch.no_grad():
            self.w_global_raw.copy_(state["w_global_raw"].to(device=tgt, dtype=self.w_global_raw.dtype))
            self.td_gates.copy_(state["td_gates"].to(device=tgt, dtype=self.td_gates.dtype))
            self.pass_embeds.copy_(state["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))
        self.layer_nodes.load_state_dict(
            {k: v.to(device=tgt) for k, v in state["layer_nodes"].items()},
            strict=True,
        )

    @torch.no_grad()
    def analyze_connectome(self) -> dict[str, Any]:
        """Compute `30x30` layer coupling matrices, direction shares, and Gini concentration."""
        w_eff = self.effective_connectome().detach().cpu()  # (N, N)
        k = self.nodes_per_layer
        L = self.num_layers
        # Reshape into (dst_layer, dst_node, src_layer, src_node) -> sum over nodes within block
        w_blocks = w_eff.view(L, k, L, k)
        abs_blocks = w_blocks.abs().mean(dim=(1, 3))  # (L, L): dst x src
        signed_blocks = w_blocks.mean(dim=(1, 3))

        # Directional strength totals across active edges
        edge_abs = w_eff.abs()
        layer_idx = torch.arange(L)
        src_l = layer_idx.view(1, L).expand(L, L)
        dst_l = layer_idx.view(L, 1).expand(L, L)

        bu_block_mask = (src_l < dst_l).float()
        lat_block_mask = (src_l == dst_l).float()
        td_block_mask = (src_l > dst_l).float()

        bu_mass = float((abs_blocks * bu_block_mask).sum().item())
        lat_mass = float((abs_blocks * lat_block_mask).sum().item())
        td_mass = float((abs_blocks * td_block_mask).sum().item())
        total_mass = max(bu_mass + lat_mass + td_mass, 1e-12)

        active_vals = edge_abs[self.connectome_mask.detach().cpu() > 0].sort().values
        n_e = active_vals.numel()
        if n_e > 0 and float(active_vals.sum().item()) > 0:
            idx_rank = torch.arange(1, n_e + 1, dtype=torch.float32)
            gini = float(
                ((2.0 * idx_rank - n_e - 1.0) * active_vals).sum().item()
                / (n_e * float(active_vals.sum().item()))
            )
            top_k = max(1, int(round(0.10 * n_e)))
            top10_share = float(active_vals[-top_k:].sum().item() / float(active_vals.sum().item()))
        else:
            gini = 0.0
            top10_share = 0.0

        per_layer_in_bu = (abs_blocks * bu_block_mask).sum(dim=1).tolist()
        per_layer_in_td = (abs_blocks * td_block_mask).sum(dim=1).tolist()
        per_layer_out_td = (abs_blocks * td_block_mask).sum(dim=0).tolist()

        return {
            "total_nodes": int(self.total_nodes),
            "active_synapses": self.active_synapse_count(),
            "layer_abs_matrix": abs_blocks.tolist(),
            "layer_signed_matrix": signed_blocks.tolist(),
            "bu_share": bu_mass / total_mass,
            "lat_share": lat_mass / total_mass,
            "td_share": td_mass / total_mass,
            "gini_abs_weights": gini,
            "top10pct_weight_share": top10_share,
            "per_layer_in_bu": [float(x) for x in per_layer_in_bu],
            "per_layer_in_td": [float(x) for x in per_layer_in_td],
            "per_layer_out_td": [float(x) for x in per_layer_out_td],
            "td_gates_tanh": [float(x) for x in torch.tanh(self.td_gates.detach().cpu()).tolist()],
        }

    @torch.no_grad()
    def probe_connectome_dynamics(
        self,
        tokenizer,
        prompt_ids: torch.Tensor,
        n_passes: int = 100,
        carry_pulse_state: bool = False,
    ) -> dict[str, Any]:
        """Run `n_passes` global passes, tracking stability curves, rasters, and L0..29 synchrony."""
        self.eval()
        self.set_collect_stats(False)
        del tokenizer

        if carry_pulse_state:
            self.reset_states()

        llama_model = self.base_model.model  # type: ignore[attr-defined]
        lm_head = self.base_model.lm_head  # type: ignore[attr-defined]
        layers = llama_model.layers
        inputs_embeds = llama_model.embed_tokens(prompt_ids)
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        causal_mask = create_causal_mask(
            config=llama_model.config,
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )
        position_embeddings = llama_model.rotary_emb(inputs_embeds, position_ids=position_ids)
        w_eff = self.effective_connectome()
        k = self.nodes_per_layer

        cos_to_p1: list[float] = []
        eff_ranks: list[float] = []
        entropies: list[float] = []
        rel_step_deltas: list[float] = []
        global_sparsities: list[float] = []
        e_rates: list[float] = []
        i_rates: list[float] = []
        layer_rasters: dict[str, dict[str, list[list[float]]]] = {}
        layer_corr_p3: list[list[float]] = []

        p1_vec: torch.Tensor | None = None
        prev_h: torch.Tensor | None = None
        prev_global_pulses: torch.Tensor | None = None

        e_mask = (self.ei_sign > 0).to(torch.bool)
        i_mask = ~e_mask

        for pass_idx in range(n_passes):
            p_num = pass_idx + 1
            if pass_idx == 0:
                h = inputs_embeds
                td_scale = None
            else:
                fb_idx = min(pass_idx - 1, self.td_gates.numel() - 1)
                td_scale = torch.tanh(self.td_gates[fb_idx])
                h = inputs_embeds + self.pass_embeds[fb_idx].to(inputs_embeds.dtype)

            cur_pulses: list[torch.Tensor] = []
            for layer_idx in range(self.num_layers):
                h_tf = self._run_tf_layer(
                    layers[layer_idx],
                    h,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                )
                s_l = layer_idx * k
                e_l = s_l + k
                bu_in = torch.cat(cur_pulses, dim=-1) if layer_idx > 0 else None
                w_bu = w_eff[s_l:e_l, :s_l] if layer_idx > 0 else None
                use_td = (prev_global_pulses is not None) and (layer_idx < self.num_layers - 1)
                td_in = prev_global_pulses[:, :, e_l:] if use_td else None  # type: ignore[index]
                w_td = w_eff[s_l:e_l, e_l:] if use_td else None
                node_mod: ConnectomeLayerNodes = self.layer_nodes[layer_idx]  # type: ignore[assignment]
                h, p_l, _ = node_mod.forward_node(
                    h_tf,
                    w_rec_eff=w_eff[s_l:e_l, s_l:e_l],
                    ei_sign_local=self.ei_sign[s_l:e_l],
                    n_exc=self.n_exc_per_layer,
                    n_inh=self.n_inh_per_layer,
                    bu_pulses=bu_in,
                    w_bu_eff=w_bu,
                    td_pulses=td_in,
                    w_td_eff=w_td,
                    td_scale=td_scale,
                    carry_state=bool(carry_pulse_state),
                    use_triton=self.use_triton,
                    return_stats=False,
                )
                cur_pulses.append(p_l)

            global_cat = torch.cat(cur_pulses, dim=-1)
            prev_global_pulses = global_cat.detach()

            # Sparsity & E/I rates across all N nodes
            active = (global_cat.abs() > 0.0).float()
            fire_rate = float(active.mean().item())
            global_sparsities.append(1.0 - fire_rate)
            e_rates.append(float(active[:, :, e_mask].mean().item()) if e_mask.any() else 0.0)
            i_rates.append(float(active[:, :, i_mask].mean().item()) if i_mask.any() else 0.0)

            h_f = h.float()
            last_vec = h_f[0, -1, :]
            if p1_vec is None:
                p1_vec = last_vec
                cos_to_p1.append(1.0)
            else:
                cos_to_p1.append(float(F.cosine_similarity(p1_vec, last_vec, dim=0).item()))

            if prev_h is None:
                rel_step_deltas.append(0.0)
            else:
                rel_step_deltas.append(float(((h_f - prev_h).norm() / (h_f.norm() + 1e-8)).item()))
            prev_h = h_f

            eff_ranks.append(compute_effective_rank(h_f))

            h_norm = llama_model.norm(h)
            logits_last = lm_head(h_norm)[0, -1, :].float()
            probs = F.softmax(logits_last, dim=-1)
            entropy = float(-(probs * (probs.clamp_min(1e-12).log())).sum().item())
            entropies.append(entropy)

            if p_num in (1, 2, 3, 10, 100):
                # (num_layers, T) mean abs & signed pulse across layer's k nodes
                t_len = global_cat.shape[1]
                by_layer = global_cat[0].view(t_len, self.num_layers, k).permute(1, 0, 2)  # (L, T, k)
                layer_rasters[str(p_num)] = {
                    "abs_mean": by_layer.abs().mean(dim=-1).cpu().tolist(),
                    "signed_mean": by_layer.mean(dim=-1).cpu().tolist(),
                }
                if p_num == 3:
                    # 30x30 Pearson correlation of layer-mean pulse across tokens (T>=2)
                    l_t = by_layer.abs().mean(dim=-1)  # (L, T)
                    centered = l_t - l_t.mean(dim=-1, keepdim=True)
                    norms = centered.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    corr = (centered @ centered.t()) / (norms @ norms.t())
                    layer_corr_p3 = corr.cpu().tolist()

        if carry_pulse_state:
            self.reset_states()

        return {
            "carry_pulse_state": bool(carry_pulse_state),
            "final_cos_to_p1": cos_to_p1[-1],
            "final_eff_rank": eff_ranks[-1],
            "final_entropy": entropies[-1],
            "final_step_delta": rel_step_deltas[-1],
            "final_global_sparsity": global_sparsities[-1],
            "layer_rasters": layer_rasters,
            "layer_corr_p3": layer_corr_p3,
            "curves": {
                "cos_to_p1": cos_to_p1,
                "effective_rank": eff_ranks,
                "logit_entropy": entropies,
                "rel_step_delta": rel_step_deltas,
                "global_sparsity": global_sparsities,
                "e_fire_rate": e_rates,
                "i_fire_rate": i_rates,
            },
        }
