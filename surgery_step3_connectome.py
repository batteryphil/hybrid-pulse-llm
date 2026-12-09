from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.masking_utils import create_causal_mask

from run_feedback_experiment import compute_effective_rank
from surgery_step2_replace import IsolatedBioPulseReplacement, RandomSwiGLUReplacement, _causal_delay_mix
from triton_stable_bipolar_kernel import stable_bipolar_lif


class ConnectedReplacementLayer(nn.Module):
    def __init__(
        self,
        pruned_mlp: nn.Module,
        k_bio: int = 115,
        k_rand: int = 115,
        c_bus: int = 32,
        n_delays: int = 4,
        bio_branch: IsolatedBioPulseReplacement | None = None,
        rand_branch: RandomSwiGLUReplacement | None = None,
    ) -> None:
        super().__init__()
        self.pruned_mlp = pruned_mlp
        for p in self.pruned_mlp.parameters():
            p.requires_grad = False
        self.k_bio = k_bio
        self.k_rand = k_rand
        self.c_bus = c_bus
        self.n_delays = n_delays
        self.bio_branch = bio_branch
        self.rand_branch = rand_branch

        # Cross-layer bus Tx/Rx projections
        self.tx_proj = nn.Linear(k_bio + k_rand, c_bus, bias=False)
        with torch.no_grad():
            self.tx_proj.weight.mul_(0.5)
            nn.init.kaiming_uniform_(self.tx_proj.weight, a=math.sqrt(5))
            self.tx_proj.weight.mul_(0.5)
        self.tx_proj.weight.data = self.tx_proj.weight.data.float()
        self.tx_proj = self.tx_proj.to(torch.float32)

        self.bu_delay_logits = nn.Parameter(torch.zeros(c_bus, n_delays))
        self.td_delay_logits = nn.Parameter(torch.zeros(c_bus, n_delays))

        if k_bio > 0:
            self.rx_bio = nn.Linear(c_bus, k_bio, bias=False)
            nn.init.kaiming_uniform_(self.rx_bio.weight, a=math.sqrt(5))
            self.rx_bio = self.rx_bio.to(torch.float32)
        else:
            self.rx_bio = None

        if k_rand > 0:
            dtype = rand_branch.gate_proj.weight.dtype if rand_branch is not None else torch.float32
            self.rx_rand = nn.Linear(c_bus, k_rand, bias=False)
            nn.init.kaiming_uniform_(self.rx_rand.weight, a=math.sqrt(5))
            self.rx_rand = self.rx_rand.to(dtype)
        else:
            self.rx_rand = None

        # Transient context slots set by SurgicalConnectomeLLM during forward_passes
        self._ctx_bu_bus = None
        self._ctx_w_bu = None
        self._ctx_td_bus = None
        self._ctx_w_td = None
        self._ctx_td_scale = None
        self._ctx_collect_stats = False
        self._out_tx_bus = None
        self._out_stats = None

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        base_out = self.pruned_mlp(x_norm)
        out = base_out

        drive = None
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

        p_bio = None
        z_rand = None

        if self.bio_branch is not None:
            bio = self.bio_branch
            u_in = _causal_delay_mix(
                bio.w_in(x_norm.float()),
                bio.in_delay_logits,
                bio.n_delays,
            )
            if drive is not None and self.rx_bio is not None:
                u_in = u_in + self.rx_bio(drive)
            w_rec_eff = (
                torch.clamp(F.softplus(bio.w_rec_raw), max=0.50)
                * bio.rec_mask
                * bio.ei_sign.view(1, -1)
                * bio.fan_in_scale
            )
            p_bio = stable_bipolar_lif(
                u_in.unsqueeze(2),
                w_rec_eff.unsqueeze(0),
                torch.sigmoid(bio.tau_fast_logit),
                torch.sigmoid(bio.tau_slow_logit),
                torch.clamp(bio.v_thresh, min=0.20),
                F.softmax(bio.rec_delay_logits, dim=1),
                0.5 * torch.sigmoid(bio.slow_mix_logit),
                use_triton=bool(bio.use_triton and x_norm.is_cuda),
            ).squeeze(2)
            d_bio = bio.gate * bio.w_out(p_bio)
            out = out + d_bio.to(x_norm.dtype)
            if self._ctx_collect_stats:
                p_det = p_bio.detach()
                pos = (p_det > 0.0).float()
                neg = (p_det < 0.0).float()
                active = pos + neg
                n_exc = max(1, int(round(0.8 * bio.k_bio)))
                if bio.k_bio >= 2:
                    n_exc = min(bio.k_bio - 1, n_exc)
                fire_rate = float(active.mean().item())
                self._out_stats = {
                    "fire_rate": fire_rate,
                    "sparsity": 1.0 - fire_rate,
                    "e_fire_rate": float(active[:, :, :n_exc].mean().item()) if n_exc > 0 else 0.0,
                    "i_fire_rate": float(active[:, :, n_exc:].mean().item()) if (bio.k_bio - n_exc) > 0 else 0.0,
                    "bio_rel_delta_norm": float((d_bio.detach().float().norm() / (x_norm.detach().float().norm() + 1e-8)).item()),
                }

        if self.rand_branch is not None:
            gate_pre = self.rand_branch.gate_proj(x_norm)
            if drive is not None and self.rx_rand is not None:
                gate_pre = gate_pre + self.rx_rand(drive.to(gate_pre.dtype))
            z_rand = F.silu(gate_pre) * self.rand_branch.up_proj(x_norm)
            d_rand = (self.rand_branch.gate.to(z_rand.dtype) * self.rand_branch.down_proj(z_rand)).to(x_norm.dtype)
            out = out + d_rand
            if self._ctx_collect_stats:
                rel_delta = float((d_rand.detach().float().norm() / (x_norm.detach().float().norm() + 1e-8)).item())
                self._out_stats = dict(self._out_stats or {})
                self._out_stats["rand_rel_delta_norm"] = rel_delta

        tx_feats = [f for f in (p_bio, z_rand.float() if z_rand is not None else None) if f is not None]
        tx_cat = torch.cat(tx_feats, dim=-1)
        self._out_tx_bus = torch.tanh(self.tx_proj(tx_cat))

        self._ctx_bu_bus = None
        self._ctx_w_bu = None
        self._ctx_td_bus = None
        self._ctx_w_td = None
        self._ctx_td_scale = None
        self._ctx_collect_stats = False

        return out


class SurgicalConnectomeLLM(nn.Module):
    def __init__(
        self,
        pruned_base_model: nn.Module,
        k_bio: int = 115,
        k_rand: int = 115,
        c_bus: int = 32,
        excitatory_ratio: float = 0.8,
        inhib_gain: float = 1.2,
        n_delays: int = 4,
        max_train_passes: int = 3,
        gate_init: float = 0.25,
        use_triton: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.base_model = pruned_base_model
        for p in self.base_model.parameters():
            p.requires_grad = False

        self.num_layers = len(self.base_model.model.layers)
        self.d_model = int(self.base_model.config.hidden_size)
        self.k_bio = int(k_bio)
        self.k_rand = int(k_rand)
        self.c_bus = int(c_bus)
        self.excitatory_ratio = float(excitatory_ratio)
        self.inhib_gain = float(inhib_gain)
        self.total_bus_axons = self.num_layers * self.c_bus

        torch.manual_seed(seed)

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

        self.w_global_raw = nn.Parameter(torch.full((n_axons, n_axons), math.log(math.expm1(0.015)), dtype=torch.float32))
        n_fb = max(1, max_train_passes - 1)
        self.td_gates = nn.Parameter(torch.full((n_fb,), 0.5, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros(n_fb, 1, 1, self.d_model, dtype=torch.float32))

        self.eval_loops = 1
        self.eval_disable_top_down = False
        self._collect_stats = False
        self._last_stats: list[dict[str, float]] = []

        self.repl_layers: list[ConnectedReplacementLayer] = []
        for i, layer in enumerate(self.base_model.model.layers):
            mlp = layer.mlp
            target_dtype = mlp.gate_proj.weight.dtype if hasattr(mlp, "gate_proj") else torch.float32
            bio_branch = (
                IsolatedBioPulseReplacement(
                    self.d_model,
                    k_bio=self.k_bio,
                    excitatory_ratio=self.excitatory_ratio,
                    inhib_gain=self.inhib_gain,
                    n_delays=n_delays,
                    gate_init=gate_init,
                    use_triton=use_triton,
                    seed=seed + i,
                )
                if self.k_bio > 0
                else None
            )
            rand_branch = (
                RandomSwiGLUReplacement(
                    self.d_model,
                    k_rand=self.k_rand,
                    gate_init=gate_init,
                    seed=seed + 1000 + i,
                ).to(target_dtype)
                if self.k_rand > 0
                else None
            )
            wrapped = ConnectedReplacementLayer(
                mlp,
                k_bio=self.k_bio,
                k_rand=self.k_rand,
                c_bus=self.c_bus,
                n_delays=n_delays,
                bio_branch=bio_branch,
                rand_branch=rand_branch,
            )
            layer.mlp = wrapped
            self.repl_layers.append(wrapped)

    def effective_connectome(self) -> torch.Tensor:
        return torch.clamp(F.softplus(self.w_global_raw), max=0.50) * self.connectome_mask * self.ei_sign.view(1, -1) * self.fan_in_scale

    def active_synapse_count(self) -> int:
        return int((self.connectome_mask > 0).sum().item())

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)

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
    ) -> dict[int, torch.Tensor]:
        del carry_pulse_state
        n_passes = int(self.eval_loops if n_loops is None else n_loops)
        req_passes = (n_passes,) if readout_passes is None else tuple(readout_passes)
        req_set = set(req_passes)

        llama_model = self.base_model.model
        lm_head = self.base_model.lm_head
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

        logits_by_pass: dict[int, torch.Tensor] = {}
        prev_global_bus: torch.Tensor | None = None
        final_stats: list[dict[str, float]] = []

        for pass_idx in range(n_passes):
            p_num = pass_idx + 1
            if pass_idx == 0:
                h = inputs_embeds
                td_scale = None
            else:
                fb_idx = min(pass_idx - 1, self.td_gates.numel() - 1)
                h = inputs_embeds + self.pass_embeds[fb_idx].to(inputs_embeds.dtype)
                td_scale = torch.tanh(self.td_gates[fb_idx])

            cur_bus: list[torch.Tensor] = []
            pass_stats: list[dict[str, float]] = []
            collect_this = self._collect_stats and (p_num == req_passes[-1])
            td_off = bool(disable_top_down or self.eval_disable_top_down)

            for layer_idx in range(self.num_layers):
                s_l = layer_idx * self.c_bus
                e_l = s_l + self.c_bus
                rep = self.repl_layers[layer_idx]
                rep._ctx_bu_bus = torch.cat(cur_bus, dim=-1) if layer_idx > 0 else None
                rep._ctx_w_bu = w_eff[s_l:e_l, :s_l] if layer_idx > 0 else None
                use_td = (not td_off) and (prev_global_bus is not None) and (layer_idx < self.num_layers - 1)
                rep._ctx_td_bus = prev_global_bus[:, :, e_l:] if use_td else None
                rep._ctx_w_td = w_eff[s_l:e_l, e_l:] if use_td else None
                rep._ctx_td_scale = td_scale
                rep._ctx_collect_stats = collect_this

                h = layers[layer_idx](
                    h,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                )
                cur_bus.append(rep._out_tx_bus)  # type: ignore[arg-type]
                if rep._out_stats is not None:
                    pass_stats.append(rep._out_stats)
                    rep._out_stats = None

            global_cat = torch.cat(cur_bus, dim=-1)
            prev_global_bus = global_cat.detach() if detach_between_loops else global_cat
            if p_num in req_set:
                logits_by_pass[p_num] = lm_head(llama_model.norm(h))
                if p_num == req_passes[-1]:
                    final_stats = pass_stats

        self._last_stats = final_stats
        return logits_by_pass

    def forward_middle_loops(self, *args: Any, **kwargs: Any) -> Any:
        """Compatibility alias so shared reasoning evaluators/trainers run identically."""
        return self.forward_passes(*args, **kwargs)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> Any:
        del kwargs
        p_num = int(self.eval_loops)
        lg = self.forward_passes(
            input_ids,
            attention_mask=attention_mask,
            n_loops=p_num,
            detach_between_loops=True,
            readout_passes=(p_num,),
        )[p_num]
        return SimpleNamespace(logits=lg)

    def adapter_state_dict(self) -> dict[str, Any]:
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
            "k_bio": self.k_bio,
            "k_rand": self.k_rand,
            "c_bus": self.c_bus,
            "w_global_raw": self.w_global_raw.detach().cpu(),
            "td_gates": self.td_gates.detach().cpu(),
            "pass_embeds": self.pass_embeds.detach().cpu(),
            "layers": layers_state,
        }

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | None = None) -> None:
        tgt = device if device is not None else self.w_global_raw.device
        with torch.no_grad():
            self.w_global_raw.copy_(state["w_global_raw"].to(device=tgt, dtype=self.w_global_raw.dtype))
            self.td_gates.copy_(state["td_gates"].to(device=tgt, dtype=self.td_gates.dtype))
            self.pass_embeds.copy_(state["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))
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
        gini = float(((2.0 * idx_rank - n_e - 1.0) * active_vals).sum().item() / max(n_e * float(active_vals.sum().item()), 1e-12))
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
            "td_gates_tanh": [float(x) for x in torch.tanh(self.td_gates.detach().cpu()).tolist()],
        }

    @torch.no_grad()
    def probe_connectome_dynamics(self, prompt_ids: torch.Tensor, n_passes: int = 100) -> dict[str, Any]:
        self.eval()
        self.set_collect_stats(False)
        llama_model = self.base_model.model
        lm_head = self.base_model.lm_head
        layers = llama_model.layers
        inputs_embeds = llama_model.embed_tokens(prompt_ids)
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        causal_mask = create_causal_mask(config=llama_model.config, inputs_embeds=inputs_embeds, attention_mask=None, cache=None, position_ids=position_ids)
        position_embeddings = llama_model.rotary_emb(inputs_embeds, position_ids=position_ids)
        w_eff = self.effective_connectome()

        cos_to_p1, eff_ranks, entropies, rel_step_deltas, global_sparsities = [], [], [], [], []
        p1_vec, prev_h, prev_global_bus = None, None, None
        for pass_idx in range(n_passes):
            if pass_idx == 0:
                h, td_scale = inputs_embeds, None
            else:
                fb_idx = min(pass_idx - 1, self.td_gates.numel() - 1)
                h = inputs_embeds + self.pass_embeds[fb_idx].to(inputs_embeds.dtype)
                td_scale = torch.tanh(self.td_gates[fb_idx])
            cur_bus, fire_rates = [], []
            for layer_idx in range(self.num_layers):
                s_l, e_l = layer_idx * self.c_bus, (layer_idx + 1) * self.c_bus
                rep = self.repl_layers[layer_idx]
                rep._ctx_bu_bus = torch.cat(cur_bus, dim=-1) if layer_idx > 0 else None
                rep._ctx_w_bu = w_eff[s_l:e_l, :s_l] if layer_idx > 0 else None
                use_td = (prev_global_bus is not None) and (layer_idx < self.num_layers - 1)
                rep._ctx_td_bus = prev_global_bus[:, :, e_l:] if use_td else None
                rep._ctx_w_td = w_eff[s_l:e_l, e_l:] if use_td else None
                rep._ctx_td_scale = td_scale
                rep._ctx_collect_stats = (self.k_bio > 0)
                h = layers[layer_idx](h, attention_mask=causal_mask, position_embeddings=position_embeddings, position_ids=position_ids, cache=None, use_cache=False)
                cur_bus.append(rep._out_tx_bus)  # type: ignore[arg-type]
                if rep._out_stats is not None:
                    fire_rates.append(float(rep._out_stats.get("fire_rate", 0.0)))
                    rep._out_stats = None
            prev_global_bus = torch.cat(cur_bus, dim=-1)
            h_norm = llama_model.norm(h)
            v = h_norm.float().reshape(1, -1)
            if p1_vec is None:
                p1_vec = v
            cos_to_p1.append(float(F.cosine_similarity(v, p1_vec).item()))
            eff_ranks.append(float(compute_effective_rank(h_norm)))
            rel_step_deltas.append(0.0 if prev_h is None else float(((h_norm.float() - prev_h.float()).norm() / (prev_h.float().norm() + 1e-8)).item()))
            prev_h = h_norm
            probs = F.softmax(lm_head(h_norm)[0, -1, :].float(), dim=-1)
            entropies.append(float(-(probs * probs.clamp_min(1e-12).log()).sum().item()))
            global_sparsities.append(1.0 - float(np.mean(fire_rates)) if fire_rates else 0.0) if "np" in globals() else global_sparsities.append(1.0 - (sum(fire_rates) / max(len(fire_rates), 1) if fire_rates else 1.0))

        return {
            "final_cos_to_p1": cos_to_p1[-1],
            "final_eff_rank": eff_ranks[-1],
            "final_entropy": entropies[-1],
            "final_step_delta": rel_step_deltas[-1],
            "final_global_sparsity": global_sparsities[-1],
            "curves": {
                "cos_to_p1": cos_to_p1,
                "effective_rank": eff_ranks,
                "logit_entropy": entropies,
                "rel_step_delta": rel_step_deltas,
                "global_sparsity": global_sparsities,
            },
        }
