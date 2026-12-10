"""Step 5: Iso-width +30% Bio + Random + Connectome Expansion & L11..L18 Middle-Core Looping."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask

from looped_pulse import PulseFeedbackBridge
from surgery_step2_replace import RandomSwiGLUReplacement, _causal_delay_mix
from triton_stable_bipolar_kernel import stable_bipolar_lif


class MultiGroupBioPulseBranch(nn.Module):
    """Multi-group Dale's-Law Stable Bipolar LIF branch using native Triton BLOCK_N <= 128."""

    def __init__(
        self,
        d_model: int,
        k_bio: int = 256,
        group_size: int = 128,
        excitatory_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        n_delays: int = 4,
        gate_init: float = 0.25,
        use_triton: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if group_size < 1 or group_size > 128:
            raise ValueError(f"group_size must be in [1, 128], got {group_size}")
        if k_bio % group_size != 0:
            raise ValueError(f"k_bio ({k_bio}) must be divisible by group_size ({group_size})")
        self.d_model = int(d_model)
        self.k_bio = int(k_bio)
        self.group_size = int(group_size)
        self.n_groups = self.k_bio // self.group_size
        self.n_delays = int(n_delays)
        self.use_triton = bool(use_triton)

        n_exc = max(1, int(round(excitatory_ratio * self.group_size)))
        if self.group_size >= 2:
            n_exc = min(self.group_size - 1, n_exc)
        self.n_exc_per_group = n_exc

        ei_per_group = torch.ones(self.group_size, dtype=torch.float32)
        if self.group_size - n_exc > 0:
            ei_per_group[n_exc:] = -float(inhib_gain)
        ei_sign = ei_per_group.unsqueeze(0).expand(self.n_groups, self.group_size).contiguous()
        rec_mask = (
            (torch.ones(self.group_size, self.group_size, dtype=torch.float32) - torch.eye(self.group_size))
            .unsqueeze(0)
            .expand(self.n_groups, self.group_size, self.group_size)
            .contiguous()
        )
        self.register_buffer("ei_sign", ei_sign)
        self.register_buffer("rec_mask", rec_mask)
        self.fan_in_scale = 1.0 / math.sqrt(max(self.group_size - 1, 1))

        gen = torch.Generator().manual_seed(seed)
        self.w_in = nn.Linear(self.d_model, self.k_bio, bias=True)
        nn.init.zeros_(self.w_in.bias)
        nn.init.kaiming_uniform_(self.w_in.weight, a=math.sqrt(5), generator=gen)

        self.in_delay_logits = nn.Parameter(torch.zeros(self.k_bio, self.n_delays))
        self.rec_delay_logits = nn.Parameter(torch.zeros(self.n_groups, self.n_delays, self.group_size))
        self.tau_fast_logit = nn.Parameter(
            torch.full((self.n_groups, self.group_size), math.log(0.75 / 0.25))
        )
        self.tau_slow_logit = nn.Parameter(
            torch.full((self.n_groups, self.group_size), math.log(0.96 / 0.04))
        )
        self.v_thresh = nn.Parameter(torch.full((self.n_groups, self.group_size), 0.65))
        self.slow_mix_logit = nn.Parameter(torch.zeros(self.n_groups, self.group_size))
        self.w_rec_raw = nn.Parameter(
            torch.full((self.n_groups, self.group_size, self.group_size), math.log(math.expm1(0.015)))
        )

        self.w_out = nn.Linear(self.k_bio, self.d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(
        self,
        x_norm: torch.Tensor,
        bus_drive_bio: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float] | None]:
        bsz, seq_len, _ = x_norm.shape
        x_f = x_norm.float()
        u_in = _causal_delay_mix(self.w_in(x_f), self.in_delay_logits, self.n_delays)
        if bus_drive_bio is not None:
            u_in = u_in + bus_drive_bio.float()

        w_rec_eff = (
            torch.clamp(F.softplus(self.w_rec_raw), max=0.50)
            * self.rec_mask
            * self.ei_sign.unsqueeze(1)
            * self.fan_in_scale
        )
        u_grp = u_in.view(bsz, seq_len, self.n_groups, self.group_size)
        p_grp = stable_bipolar_lif(
            u_grp,
            w_rec_eff,
            torch.sigmoid(self.tau_fast_logit),
            torch.sigmoid(self.tau_slow_logit),
            torch.clamp(self.v_thresh, min=0.20),
            F.softmax(self.rec_delay_logits, dim=1),
            0.5 * torch.sigmoid(self.slow_mix_logit),
            use_triton=bool(self.use_triton and x_norm.is_cuda),
        )
        p_bio = p_grp.reshape(bsz, seq_len, self.k_bio)
        delta = (self.gate * self.w_out(p_bio)).to(x_norm.dtype)

        stats = None
        if return_stats:
            pg = p_grp.detach()
            active = (pg != 0.0).float()
            n_exc = self.n_exc_per_group
            fire_rate = float(active.mean().item())
            stats = {
                "fire_rate": fire_rate,
                "sparsity": 1.0 - fire_rate,
                "e_fire_rate": float(active[:, :, :, :n_exc].mean().item()) if n_exc > 0 else 0.0,
                "i_fire_rate": (
                    float(active[:, :, :, n_exc:].mean().item())
                    if (self.group_size - n_exc) > 0
                    else 0.0
                ),
                "bio_rel_delta_norm": float(
                    (delta.detach().float().norm() / (x_f.detach().norm() + 1e-8)).item()
                ),
            }
        return delta, p_bio, stats


class ExpandedConnectedLayer(nn.Module):
    """Wraps frozen base/pruned MLP with parallel MultiGroup Bio + Random SwiGLU + Cortical Bus."""

    def __init__(
        self,
        base_mlp: nn.Module,
        d_model: int,
        k_bio: int = 256,
        bio_group_size: int = 128,
        k_rand: int = 464,
        c_bus: int = 64,
        excitatory_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        n_delays: int = 4,
        gate_init: float = 0.25,
        use_triton: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        for p in self.base_mlp.parameters():
            p.requires_grad = False

        self.k_bio = int(k_bio)
        self.k_rand = int(k_rand)
        self.c_bus = int(c_bus)
        self.n_delays = int(n_delays)

        self.bio_branch = (
            MultiGroupBioPulseBranch(
                d_model=d_model,
                k_bio=self.k_bio,
                group_size=bio_group_size,
                excitatory_ratio=excitatory_ratio,
                inhib_gain=inhib_gain,
                n_delays=n_delays,
                gate_init=gate_init,
                use_triton=use_triton,
                seed=seed,
            )
            if self.k_bio > 0
            else None
        )
        self.rand_branch = (
            RandomSwiGLUReplacement(
                d_model=d_model,
                k_rand=self.k_rand,
                gate_init=gate_init,
                seed=seed + 1000,
            )
            if self.k_rand > 0
            else None
        )

        self.tx_proj = nn.Linear(self.k_bio + self.k_rand, self.c_bus, bias=False)
        with torch.no_grad():
            gen = torch.Generator().manual_seed(seed + 2000)
            nn.init.kaiming_uniform_(self.tx_proj.weight, a=math.sqrt(5), generator=gen)
            self.tx_proj.weight.mul_(0.5)

        self.bu_delay_logits = nn.Parameter(torch.zeros(self.c_bus, self.n_delays))
        self.td_delay_logits = nn.Parameter(torch.zeros(self.c_bus, self.n_delays))

        if self.k_bio > 0:
            self.rx_bio = nn.Linear(self.c_bus, self.k_bio, bias=False)
            gen_b = torch.Generator().manual_seed(seed + 3000)
            nn.init.kaiming_uniform_(self.rx_bio.weight, a=math.sqrt(5), generator=gen_b)
        else:
            self.rx_bio = None

        if self.k_rand > 0:
            self.rx_rand = nn.Linear(self.c_bus, self.k_rand, bias=False)
            gen_r = torch.Generator().manual_seed(seed + 4000)
            nn.init.kaiming_uniform_(self.rx_rand.weight, a=math.sqrt(5), generator=gen_r)
        else:
            self.rx_rand = None

        self._ctx_bu_bus: torch.Tensor | None = None
        self._ctx_w_bu: torch.Tensor | None = None
        self._ctx_td_bus: torch.Tensor | None = None
        self._ctx_w_td: torch.Tensor | None = None
        self._ctx_td_scale: torch.Tensor | None = None
        self._ctx_collect_stats: bool = False
        self._out_tx_bus: torch.Tensor | None = None
        self._out_stats: dict[str, float] | None = None

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        out = self.base_mlp(x_norm)

        drive: torch.Tensor | None = None
        if self._ctx_bu_bus is not None and self._ctx_w_bu is not None:
            bu_raw = F.linear(self._ctx_bu_bus.float(), self._ctx_w_bu)
            bu_mix = _causal_delay_mix(bu_raw, self.bu_delay_logits, self.n_delays)
            drive = bu_mix if drive is None else drive + bu_mix
        if self._ctx_td_bus is not None and self._ctx_w_td is not None:
            td_raw = F.linear(self._ctx_td_bus.float(), self._ctx_w_td)
            td_mix = _causal_delay_mix(td_raw, self.td_delay_logits, self.n_delays)
            if self._ctx_td_scale is not None:
                td_mix = td_mix * self._ctx_td_scale
            drive = td_mix if drive is None else drive + td_mix

        p_bio: torch.Tensor | None = None
        z_rand: torch.Tensor | None = None
        stats: dict[str, float] = {}

        if self.bio_branch is not None:
            bus_bio = self.rx_bio(drive) if (drive is not None and self.rx_bio is not None) else None
            d_bio, p_bio, bio_st = self.bio_branch(
                x_norm, bus_drive_bio=bus_bio, return_stats=self._ctx_collect_stats
            )
            out = out + d_bio
            if bio_st is not None:
                stats.update(bio_st)

        if self.rand_branch is not None:
            x_f = x_norm.float()
            gate_pre = self.rand_branch.gate_proj(x_f)
            if drive is not None and self.rx_rand is not None:
                gate_pre = gate_pre + self.rx_rand(drive)
            z_rand = F.silu(gate_pre) * self.rand_branch.up_proj(x_f)
            d_rand = (self.rand_branch.gate * self.rand_branch.down_proj(z_rand)).to(x_norm.dtype)
            out = out + d_rand
            if self._ctx_collect_stats:
                stats["rand_rel_delta_norm"] = float(
                    (d_rand.detach().float().norm() / (x_f.detach().norm() + 1e-8)).item()
                )

        tx_feats = [f for f in (p_bio, z_rand) if f is not None]
        self._out_tx_bus = torch.tanh(self.tx_proj(torch.cat(tx_feats, dim=-1)))
        self._out_stats = stats if self._ctx_collect_stats else None

        self._ctx_bu_bus = None
        self._ctx_w_bu = None
        self._ctx_td_bus = None
        self._ctx_w_td = None
        self._ctx_td_scale = None
        self._ctx_collect_stats = False
        return out


class SurgicalExpandedMidLoopLLM(nn.Module):
    """Frozen base/pruned LLM + expanded Bio/Random/64-Axon Connectome + L11..L18 Middle-Core Loop."""

    def __init__(
        self,
        base_model: nn.Module,
        k_bio: int = 256,
        bio_group_size: int = 128,
        k_rand: int = 464,
        c_bus: int = 64,
        loop_start: int = 11,
        loop_end: int = 19,
        k_bridge: int = 32,
        max_train_loops: int = 3,
        excitatory_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        n_delays: int = 4,
        gate_init: float = 0.25,
        use_triton: bool = True,
        seed: int = 42,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad = False

        self.num_layers = len(self.base_model.model.layers)
        self.d_model = int(self.base_model.config.hidden_size)
        self.k_bio = int(k_bio)
        self.bio_group_size = int(bio_group_size)
        self.k_rand = int(k_rand)
        self.c_bus = int(c_bus)
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.k_bridge = int(k_bridge)
        self.max_train_loops = int(max_train_loops)
        self.excitatory_ratio = float(excitatory_ratio)
        self.inhib_gain = float(inhib_gain)
        self.use_triton = bool(use_triton)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        if self.max_train_loops < 2:
            raise ValueError(f"max_train_loops must be >= 2, got {self.max_train_loops}")
        if not (0 < self.loop_start < self.loop_end < self.num_layers):
            raise ValueError(
                f"Require 0 < loop_start < loop_end < num_layers, got "
                f"{self.loop_start}, {self.loop_end}, {self.num_layers}"
            )

        core_layer_fraction = (self.loop_end - self.loop_start) / float(self.num_layers)
        total_base_wt = sum(p.numel() for p in self.base_model.parameters())
        core_base_wt = sum(
            p.numel()
            for i in range(self.loop_start, self.loop_end)
            for p in self.base_model.model.layers[i].parameters()
        )
        core_weight_fraction = core_base_wt / max(1, total_base_wt)
        limit = (1.0 / 3.0) + 1e-6
        if core_layer_fraction > limit:
            raise ValueError(f"Core layer fraction {core_layer_fraction:.4f} exceeds 1/3")
        if core_weight_fraction > limit:
            raise ValueError(f"Core weight fraction {core_weight_fraction:.4f} exceeds 1/3")
        self.core_layer_fraction = float(core_layer_fraction)
        self.core_weight_fraction = float(core_weight_fraction)

        self.total_bus_axons = self.num_layers * self.c_bus
        n_exc = max(1, int(round(self.c_bus * self.excitatory_ratio)))
        if self.c_bus >= 2:
            n_exc = min(self.c_bus - 1, n_exc)
        ei_per_layer = torch.ones(self.c_bus, dtype=torch.float32)
        if self.c_bus - n_exc > 0:
            ei_per_layer[n_exc:] = -float(self.inhib_gain)
        self.register_buffer("ei_sign", ei_per_layer.repeat(self.num_layers))

        n_axons = self.total_bus_axons
        mask = torch.ones(n_axons, n_axons, dtype=torch.float32)
        mask.fill_diagonal_(0.0)
        self.register_buffer("connectome_mask", mask)
        fan_in = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        self.register_buffer("fan_in_scale", 1.0 / torch.sqrt(fan_in))
        self.w_global_raw = nn.Parameter(
            torch.full((n_axons, n_axons), math.log(math.expm1(0.015)), dtype=torch.float32)
        )

        self.repl_layers: list[ExpandedConnectedLayer] = []
        for i, layer in enumerate(self.base_model.model.layers):
            wrapped = ExpandedConnectedLayer(
                base_mlp=layer.mlp,
                d_model=self.d_model,
                k_bio=self.k_bio,
                bio_group_size=self.bio_group_size,
                k_rand=self.k_rand,
                c_bus=self.c_bus,
                excitatory_ratio=self.excitatory_ratio,
                inhib_gain=self.inhib_gain,
                n_delays=n_delays,
                gate_init=gate_init,
                use_triton=self.use_triton,
                seed=seed + i,
            )
            layer.mlp = wrapped
            self.repl_layers.append(wrapped)

        core_ei_signs = self.ei_sign[self.loop_start * self.c_bus : self.loop_end * self.c_bus]
        self.bridge = PulseFeedbackBridge(
            d_model=self.d_model,
            k_nodes=self.k_bridge,
            n_prev_nodes=int(core_ei_signs.numel()),
            prev_ei_signs=core_ei_signs,
            seed=seed + 700,
        )
        self.bridge.group.use_triton = self.use_triton

        n_fb = self.max_train_loops - 1
        self.loop_gates = nn.Parameter(torch.full((n_fb,), 0.5, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros(n_fb, self.d_model, dtype=torch.float32))
        self.core_td_gates = nn.Parameter(torch.zeros(n_fb, dtype=torch.float32))

        self.eval_loops = 1
        self.eval_carry_state = False
        self.eval_disable_core_td = False
        self._collect_stats = False
        self._last_stats: list[dict[str, float]] = []
        self._last_bridge_stats: dict[str, float] | None = None

    def effective_connectome(self) -> torch.Tensor:
        return (
            torch.clamp(F.softplus(self.w_global_raw), max=0.50)
            * self.connectome_mask
            * self.ei_sign.view(1, -1)
            * self.fan_in_scale
        )

    def active_synapse_count(self) -> int:
        return int((self.connectome_mask > 0).sum().item())

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []
            self._last_bridge_stats = None

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def get_last_bridge_stats(self) -> dict[str, float] | None:
        return dict(self._last_bridge_stats) if self._last_bridge_stats is not None else None

    def optimizer_param_groups(
        self,
        bridge_lr: float = 8e-4,
        bio_bus_lr: float = 4e-4,
        rand_lr: float = 2e-4,
    ) -> list[dict[str, Any]]:
        bridge_params: list[nn.Parameter] = [p for p in self.bridge.parameters() if p.requires_grad]
        for extra in (self.loop_gates, self.pass_embeds, self.core_td_gates):
            if extra.requires_grad:
                bridge_params.append(extra)

        rand_params: list[nn.Parameter] = []
        bio_bus_params: list[nn.Parameter] = [self.w_global_raw] if self.w_global_raw.requires_grad else []
        for rep in self.repl_layers:
            for name, p in rep.named_parameters():
                if not p.requires_grad:
                    continue
                if "rand_branch" in name or "rx_rand" in name:
                    rand_params.append(p)
                else:
                    bio_bus_params.append(p)

        groups: list[dict[str, Any]] = []
        if bridge_params:
            groups.append({"params": bridge_params, "lr": float(bridge_lr)})
        if bio_bus_params:
            groups.append({"params": bio_bus_params, "lr": float(bio_bus_lr)})
        if rand_params:
            groups.append({"params": rand_params, "lr": float(rand_lr)})
        return groups

    def _run_tf_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        causal_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        allow_checkpoint: bool = True,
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

        if allow_checkpoint and self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(_fn, h, use_reentrant=False)  # type: ignore[return-value]
        return _fn(h)

    def forward_middle_loops(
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
        for p_idx in req_passes:
            if not (1 <= p_idx <= n_passes):
                raise ValueError(f"readout pass {p_idx} out of range [1, {n_passes}]")
        req_set = set(req_passes)

        self.bridge.set_carry_state(bool(carry_pulse_state))
        if carry_pulse_state:
            self.bridge.reset_state()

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
        c_bus = self.c_bus
        td_off = bool(disable_core_top_down or self.eval_disable_core_td)

        saved_cores: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]] = {}
        core_hiddens: list[torch.Tensor] = []
        logits_by_pass: dict[int, torch.Tensor] = {}
        final_stats: list[dict[str, float]] = []
        last_bridge_stats: dict[str, float] | None = None

        def _clear_ctx(rep: ExpandedConnectedLayer) -> None:
            rep._ctx_bu_bus = None
            rep._ctx_w_bu = None
            rep._ctx_td_bus = None
            rep._ctx_w_td = None
            rep._ctx_td_scale = None
            rep._ctx_collect_stats = False
            rep._out_tx_bus = None
            rep._out_stats = None

        try:
            # Stage 1: Prelude (0 .. loop_start - 1)
            h_cur = inputs_embeds
            prelude_bus: list[torch.Tensor] = []
            prelude_stats: list[dict[str, float]] = []
            for layer_idx in range(0, self.loop_start):
                rep = self.repl_layers[layer_idx]
                s_l, e_l = layer_idx * c_bus, (layer_idx + 1) * c_bus
                rep._ctx_bu_bus = torch.cat(prelude_bus, dim=-1) if layer_idx > 0 else None
                rep._ctx_w_bu = w_eff[s_l:e_l, :s_l] if layer_idx > 0 else None
                rep._ctx_td_bus = None
                rep._ctx_w_td = None
                rep._ctx_td_scale = None
                rep._ctx_collect_stats = self._collect_stats
                h_cur = self._run_tf_layer(
                    layers[layer_idx],
                    h_cur,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                )
                prelude_bus.append(rep._out_tx_bus)  # type: ignore[arg-type]
                if rep._out_stats is not None:
                    prelude_stats.append(dict(rep._out_stats))
                _clear_ctx(rep)

            h_pre = h_cur
            h_pre_rms = h_pre.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)

            # Stage 2: Looped Middle Core (loop_start .. loop_end - 1)
            h_core: torch.Tensor | None = None
            prev_core_bus: list[torch.Tensor] | None = None
            core_bus_cat: torch.Tensor | None = None
            e_core = self.loop_end * c_bus

            for pass_idx in range(n_passes):
                p_num = pass_idx + 1
                if pass_idx == 0:
                    h_in = h_pre
                    td_scale = None
                else:
                    fb_idx = min(pass_idx - 1, self.loop_gates.numel() - 1)
                    gate = torch.tanh(self.loop_gates[fb_idx])
                    td_scale = torch.tanh(self.core_td_gates[fb_idx])
                    h_delta = h_core - h_pre  # type: ignore[operator]
                    h_src = h_delta.detach() if detach_between_loops else h_delta
                    h_src = h_src + self.pass_embeds[fb_idx].view(1, 1, -1).to(h_src.dtype)
                    p_src = (
                        (core_bus_cat.detach() if detach_between_loops else core_bus_cat)
                        if core_bus_cat is not None
                        else None
                    )
                    delta_core = self.bridge(h_src, prev_pulses=p_src, return_stats=self._collect_stats)
                    if self._collect_stats and self.bridge.last_stats is not None:
                        last_bridge_stats = dict(self.bridge.last_stats)
                    scale = (0.25 * gate).to(h_pre.dtype) * h_pre_rms.to(h_pre.dtype)
                    h_in = h_pre + scale * delta_core.to(h_pre.dtype)

                cur_cb: list[torch.Tensor] = []
                c_stats: list[dict[str, float]] = []
                h_pass = h_in
                for layer_idx in range(self.loop_start, self.loop_end):
                    rep = self.repl_layers[layer_idx]
                    s_l, e_l = layer_idx * c_bus, (layer_idx + 1) * c_bus
                    rep._ctx_bu_bus = torch.cat(prelude_bus + cur_cb, dim=-1)
                    rep._ctx_w_bu = w_eff[s_l:e_l, :s_l]
                    use_core_td = (
                        (not td_off)
                        and (prev_core_bus is not None)
                        and (layer_idx < self.loop_end - 1)
                    )
                    if use_core_td:
                        rel_next = (layer_idx + 1) - self.loop_start
                        rep._ctx_td_bus = torch.cat(prev_core_bus[rel_next:], dim=-1)  # type: ignore[index]
                        rep._ctx_w_td = w_eff[s_l:e_l, e_l:e_core]
                        rep._ctx_td_scale = td_scale
                    else:
                        rep._ctx_td_bus = None
                        rep._ctx_w_td = None
                        rep._ctx_td_scale = None
                    rep._ctx_collect_stats = self._collect_stats
                    h_pass = self._run_tf_layer(
                        layers[layer_idx],
                        h_pass,
                        causal_mask=causal_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                    )
                    cur_cb.append(rep._out_tx_bus)  # type: ignore[arg-type]
                    if rep._out_stats is not None:
                        c_stats.append(dict(rep._out_stats))
                    _clear_ctx(rep)

                h_core = h_pass
                if return_core_hiddens:
                    core_hiddens.append(h_core.detach())
                prev_core_bus = [b.detach() for b in cur_cb] if detach_between_loops else cur_cb
                core_bus_cat = torch.cat(cur_cb, dim=-1)
                if p_num in req_set:
                    saved_cores[p_num] = (h_core, list(cur_cb), list(c_stats))

            # Stage 3: Coda (loop_end .. num_layers - 1) once per requested readout pass
            for p_num in req_passes:
                h_coda_cur, core_bus_p, core_st_p = saved_cores[p_num]
                coda_bus: list[torch.Tensor] = []
                coda_stats: list[dict[str, float]] = []
                for layer_idx in range(self.loop_end, self.num_layers):
                    rep = self.repl_layers[layer_idx]
                    s_l, e_l = layer_idx * c_bus, (layer_idx + 1) * c_bus
                    rep._ctx_bu_bus = torch.cat(prelude_bus + core_bus_p + coda_bus, dim=-1)
                    rep._ctx_w_bu = w_eff[s_l:e_l, :s_l]
                    rep._ctx_td_bus = None
                    rep._ctx_w_td = None
                    rep._ctx_td_scale = None
                    rep._ctx_collect_stats = self._collect_stats
                    h_coda_cur = self._run_tf_layer(
                        layers[layer_idx],
                        h_coda_cur,
                        causal_mask=causal_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                    )
                    coda_bus.append(rep._out_tx_bus)  # type: ignore[arg-type]
                    if rep._out_stats is not None:
                        coda_stats.append(dict(rep._out_stats))
                    _clear_ctx(rep)

                logits_by_pass[p_num] = lm_head(llama_model.norm(h_coda_cur))
                if p_num == req_passes[-1]:
                    final_stats = list(prelude_stats) + list(core_st_p) + list(coda_stats)
        finally:
            if carry_pulse_state:
                self.bridge.reset_state()

        self._last_stats = final_stats
        self._last_bridge_stats = last_bridge_stats
        if return_core_hiddens:
            return logits_by_pass, core_hiddens
        return logits_by_pass

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        disable_core_top_down: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del kwargs
        n_loops = int(self.eval_loops)
        lg = self.forward_middle_loops(
            input_ids=input_ids,
            attention_mask=attention_mask,
            n_loops=n_loops,
            detach_between_loops=True,
            carry_pulse_state=bool(self.eval_carry_state),
            readout_passes=(n_loops,),
            disable_core_top_down=disable_core_top_down,
        )[n_loops]
        return SimpleNamespace(logits=lg)

    @torch.no_grad()
    def analyze_connectome(self) -> dict[str, Any]:
        w_eff = self.effective_connectome().detach().cpu()
        L, c = self.num_layers, self.c_bus
        abs_blocks = w_eff.view(L, c, L, c).abs().mean(dim=(1, 3))
        layer_idx = torch.arange(L)
        src_l = layer_idx.view(1, L).expand(L, L)
        dst_l = layer_idx.view(L, 1).expand(L, L)
        bu_mass = float((abs_blocks * (src_l < dst_l).float()).sum().item())
        lat_mass = float((abs_blocks * (src_l == dst_l).float()).sum().item())
        td_mass = float((abs_blocks * (src_l > dst_l).float()).sum().item())
        total_mass = max(bu_mass + lat_mass + td_mass, 1e-12)
        active_vals = w_eff.abs()[self.connectome_mask.detach().cpu() > 0].sort().values
        n_e = active_vals.numel()
        idx_rank = torch.arange(1, n_e + 1, dtype=torch.float32)
        gini = float(
            ((2.0 * idx_rank - n_e - 1.0) * active_vals).sum().item()
            / max(n_e * float(active_vals.sum().item()), 1e-12)
        )
        top_k = max(1, int(round(0.10 * n_e)))
        top10 = float(active_vals[-top_k:].sum().item() / max(float(active_vals.sum().item()), 1e-12))
        return {
            "total_bus_axons": int(self.total_bus_axons),
            "active_synapses": self.active_synapse_count(),
            "layer_abs_matrix": abs_blocks.tolist(),
            "bu_share": bu_mass / total_mass,
            "lat_share": lat_mass / total_mass,
            "td_share": td_mass / total_mass,
            "gini_abs_weights": gini,
            "top10pct_weight_share": top10,
            "loop_gates_tanh": [float(x) for x in torch.tanh(self.loop_gates.detach().cpu()).tolist()],
            "core_td_gates_tanh": [float(x) for x in torch.tanh(self.core_td_gates.detach().cpu()).tolist()],
        }

    @torch.no_grad()
    def probe_midloop_stability(self, prompt_ids: torch.Tensor, n_passes: int = 100) -> dict[str, Any]:
        self.eval()
        self.set_collect_stats(False)
        _, core_hiddens = self.forward_middle_loops(
            prompt_ids,
            n_loops=n_passes,
            detach_between_loops=True,
            carry_pulse_state=False,
            readout_passes=(1, n_passes),
            return_core_hiddens=True,
        )
        norms: list[float] = []
        step_deltas: list[float] = []
        nan_or_inf = False
        prev_h: torch.Tensor | None = None
        for h in core_hiddens:
            hf = h.float()
            if not torch.isfinite(hf).all():
                nan_or_inf = True
            norms.append(float(hf.norm(dim=-1).mean().item()))
            step_deltas.append(
                0.0 if prev_h is None else float(((hf - prev_h).norm() / (prev_h.norm() + 1e-8)).item())
            )
            prev_h = hf

        cos_1_100 = 1.0
        cos_99_100 = 1.0
        if len(core_hiddens) >= 2:
            v1 = core_hiddens[0].float().reshape(1, -1)
            v_last = core_hiddens[-1].float().reshape(1, -1)
            v_prev = core_hiddens[-2].float().reshape(1, -1)
            cos_1_100 = float(F.cosine_similarity(v1, v_last).item())
            cos_99_100 = float(F.cosine_similarity(v_prev, v_last).item())

        return {
            "n_passes": int(n_passes),
            "max_norm": max(norms) if norms else 0.0,
            "final_norm": norms[-1] if norms else 0.0,
            "nan_or_inf": bool(nan_or_inf),
            "cos_99_100": cos_99_100,
            "cos_1_100": cos_1_100,
            "norms": norms,
            "step_deltas": step_deltas,
        }

    def expanded_state_dict(self) -> dict[str, Any]:
        layers_state: dict[int, dict[str, Any]] = {}
        for idx, rep in enumerate(self.repl_layers):
            sub: dict[str, Any] = {
                "tx_proj": {k: v.detach().cpu() for k, v in rep.tx_proj.state_dict().items()},
                "bu_delay_logits": rep.bu_delay_logits.detach().cpu(),
                "td_delay_logits": rep.td_delay_logits.detach().cpu(),
            }
            if rep.bio_branch is not None:
                sub["bio"] = {k: v.detach().cpu() for k, v in rep.bio_branch.state_dict().items()}
            if rep.rand_branch is not None:
                sub["rand"] = {k: v.detach().cpu() for k, v in rep.rand_branch.state_dict().items()}
            if rep.rx_bio is not None:
                sub["rx_bio"] = {k: v.detach().cpu() for k, v in rep.rx_bio.state_dict().items()}
            if rep.rx_rand is not None:
                sub["rx_rand"] = {k: v.detach().cpu() for k, v in rep.rx_rand.state_dict().items()}
            layers_state[idx] = sub
        return {
            "config": {
                "k_bio": self.k_bio,
                "bio_group_size": self.bio_group_size,
                "k_rand": self.k_rand,
                "c_bus": self.c_bus,
                "loop_start": self.loop_start,
                "loop_end": self.loop_end,
                "k_bridge": self.k_bridge,
                "max_train_loops": self.max_train_loops,
            },
            "w_global_raw": self.w_global_raw.detach().cpu(),
            "bridge": {k: v.detach().cpu() for k, v in self.bridge.state_dict().items()},
            "loop_gates": self.loop_gates.detach().cpu(),
            "pass_embeds": self.pass_embeds.detach().cpu(),
            "core_td_gates": self.core_td_gates.detach().cpu(),
            "layers": layers_state,
        }

    def load_expanded_state_dict(self, state: dict[str, Any], device: torch.device | None = None) -> None:
        tgt = device if device is not None else self.w_global_raw.device
        with torch.no_grad():
            self.w_global_raw.copy_(state["w_global_raw"].to(device=tgt, dtype=self.w_global_raw.dtype))
            self.loop_gates.copy_(state["loop_gates"].to(device=tgt, dtype=self.loop_gates.dtype))
            self.pass_embeds.copy_(state["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))
            self.core_td_gates.copy_(state["core_td_gates"].to(device=tgt, dtype=self.core_td_gates.dtype))
        self.bridge.load_state_dict({k: v.to(device=tgt) for k, v in state["bridge"].items()}, strict=True)
        for idx, sub in state["layers"].items():
            rep = self.repl_layers[int(idx)]
            rep.tx_proj.load_state_dict({k: v.to(device=tgt) for k, v in sub["tx_proj"].items()})
            with torch.no_grad():
                rep.bu_delay_logits.copy_(sub["bu_delay_logits"].to(device=tgt, dtype=rep.bu_delay_logits.dtype))
                rep.td_delay_logits.copy_(sub["td_delay_logits"].to(device=tgt, dtype=rep.td_delay_logits.dtype))
            if rep.bio_branch is not None and "bio" in sub:
                rep.bio_branch.load_state_dict({k: v.to(device=tgt) for k, v in sub["bio"].items()})
            if rep.rand_branch is not None and "rand" in sub:
                rep.rand_branch.load_state_dict({k: v.to(device=tgt) for k, v in sub["rand"].items()})
            if rep.rx_bio is not None and "rx_bio" in sub:
                rep.rx_bio.load_state_dict({k: v.to(device=tgt) for k, v in sub["rx_bio"].items()})
            if rep.rx_rand is not None and "rx_rand" in sub:
                rep.rx_rand.load_state_dict({k: v.to(device=tgt) for k, v in sub["rx_rand"].items()})
