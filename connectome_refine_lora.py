"""Combined 30L All-to-All Biological Connectome + L11..L18 Pass-Gated Refinement LoRA.

Uses the learned Global 30-layer all-to-all connectome for Pass 1 (`1.00x`, bottom-up
all-to-all + lateral LIF) cleanly respecting its emergent `L10` boundary, and loops only
the middle core (`L11..L18` <= 1/3 depth/weights) on Pass 2/3+ with:
- Pass-gated `r=16` LoRA (`enabled` only for Pass >= 2 so Pass 1 stays 100% pure)
- RMS-matched `PulseFeedbackBridge` (`delta_core` + `pass_embeds` + core pulses)
- Optional selective intra-core top-down fibers (`L12..18 -> L11..17`) gated from `0.0`
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask

from global_connectome_pulse import ConnectomeLayerNodes, GlobalConnectomePulseLLM
from looped_pulse import PulseFeedbackBridge
from lora_middle_loop import inject_middle_core_lora


class ConnectomeMidLoopLoRALLM(nn.Module):
    """Combines a 30L GlobalConnectomePulseLLM with <=1/3 Pass-Gated Refinement LoRA."""

    def __init__(
        self,
        connectome: GlobalConnectomePulseLLM,
        k_bridge: int = 32,
        max_train_loops: int = 3,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_active_from_pass: int = 2,
        loop_start: int | None = None,
        loop_end: int | None = None,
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
                loop_start, loop_end = 11, 19  # directly after emergent L10 boundary (8/30 = 26.7%)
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
            # Ensure connectome base stays frozen while connectome synapses/nodes remain trainable
            for p in self.connectome.base_model.parameters():
                p.requires_grad_(False)

        self.lora_modules = inject_middle_core_lora(
            connectome.base_model,
            loop_start=self.loop_start,
            loop_end=self.loop_end,
            rank=self.lora_rank,
            alpha=self.lora_alpha,
        )
        self._set_lora_enabled(pass_num=1)

        k_per = connectome.nodes_per_layer
        s_core = self.loop_start * k_per
        e_core = self.loop_end * k_per
        core_ei_signs = connectome.ei_sign[s_core:e_core].detach().clone()
        n_core_nodes = int(core_ei_signs.numel())

        d_model = connectome.d_model
        self.bridge = PulseFeedbackBridge(
            d_model=d_model,
            k_nodes=self.k_bridge,
            n_prev_nodes=n_core_nodes,
            prev_ei_signs=core_ei_signs,
            seed=seed,
        )

        n_fb = self.max_train_loops - 1
        self.loop_gates = nn.Parameter(torch.full((n_fb,), 0.5, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros(n_fb, d_model, dtype=torch.float32))
        self.core_td_gates = nn.Parameter(torch.zeros(n_fb, dtype=torch.float32))

        self.eval_loops: int = self.max_train_loops
        self.eval_carry_state: bool = False
        self.eval_disable_core_td: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

    @property
    def scattered(self) -> GlobalConnectomePulseLLM:
        return self.connectome

    def _set_lora_enabled(self, pass_num: int) -> None:
        active = pass_num >= self.lora_active_from_pass
        for _, mod in self.lora_modules:
            mod.enabled = active

    def _run_tf_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        causal_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        pass_num: int = 1,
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
                for (_, m), en in zip(self.lora_modules, prev):
                    m.enabled = en

        if allow_checkpoint and self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(_fn, h, use_reentrant=False)  # type: ignore[return-value]
        return _fn(h)

    def lora_parameter_count(self) -> int:
        return sum(mod.lora_A.numel() + mod.lora_B.numel() for _, mod in self.lora_modules)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def remove_hooks(self) -> None:
        return None

    def optimizer_param_groups(
        self,
        lora_lr: float = 3e-4,
        bridge_lr: float = 8e-4,
        connectome_lr: float = 0.0,
    ) -> list[dict[str, Any]]:
        lora_params: list[nn.Parameter] = []
        lora_ids: set[int] = set()
        for _, mod in self.lora_modules:
            for p in (mod.lora_A, mod.lora_B):
                if p.requires_grad:
                    lora_params.append(p)
                    lora_ids.add(id(p))

        bridge_params: list[nn.Parameter] = [
            p for p in self.bridge.parameters() if p.requires_grad and id(p) not in lora_ids
        ]
        for extra in (self.loop_gates, self.pass_embeds, self.core_td_gates):
            if extra.requires_grad:
                bridge_params.append(extra)

        conn_params: list[nn.Parameter] = []
        if not self.freeze_connectome and connectome_lr > 0.0:
            conn_params = [
                p for p in self.connectome.parameters() if p.requires_grad and id(p) not in lora_ids
            ]

        groups: list[dict[str, Any]] = []
        if lora_params:
            groups.append({"params": lora_params, "lr": float(lora_lr)})
        if bridge_params:
            groups.append({"params": bridge_params, "lr": float(bridge_lr)})
        if conn_params:
            groups.append({"params": conn_params, "lr": float(connectome_lr)})
        return groups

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
            self.connectome.reset_states()
            self.bridge.reset_state()

        llama_model = self.connectome.base_model.model  # type: ignore[attr-defined]
        lm_head = self.connectome.base_model.lm_head  # type: ignore[attr-defined]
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

        w_eff = self.connectome.effective_connectome()
        k_per = self.connectome.nodes_per_layer
        use_triton = self.connectome.use_triton

        saved_cores: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]] = {}
        core_hiddens: list[torch.Tensor] = []
        prelude_pulses: list[torch.Tensor] = []
        prelude_stats: list[dict[str, float]] = []
        logits_by_pass: dict[int, torch.Tensor] = {}
        final_stats: list[dict[str, float]] = []
        last_bridge_stats: dict[str, float] | None = None

        td_off = bool(disable_core_top_down or self.eval_disable_core_td)
        locked_p1_no_grad = bool(self.freeze_connectome and self.lora_active_from_pass >= 2)

        def _run_prelude() -> tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]:
            h_cur = inputs_embeds
            p_list: list[torch.Tensor] = []
            st_list: list[dict[str, float]] = []
            for layer_idx in range(0, self.loop_start):
                h_tf = self._run_tf_layer(
                    layers[layer_idx],
                    h_cur,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    pass_num=1,
                    allow_checkpoint=not locked_p1_no_grad,
                )
                s_l, e_l = layer_idx * k_per, (layer_idx + 1) * k_per
                bu_in = torch.cat(p_list, dim=-1) if layer_idx > 0 else None
                w_bu = w_eff[s_l:e_l, :s_l] if layer_idx > 0 else None
                node_mod: ConnectomeLayerNodes = self.connectome.layer_nodes[layer_idx]  # type: ignore[assignment]
                h_cur, p_l, st = node_mod.forward_node(
                    h_tf,
                    w_rec_eff=w_eff[s_l:e_l, s_l:e_l],
                    ei_sign_local=self.connectome.ei_sign[s_l:e_l],
                    n_exc=self.connectome.n_exc_per_layer,
                    n_inh=self.connectome.n_inh_per_layer,
                    bu_pulses=bu_in,
                    w_bu_eff=w_bu,
                    carry_state=bool(carry_pulse_state),
                    use_triton=use_triton,
                    return_stats=self._collect_stats,
                )
                p_list.append(p_l)
                if st is not None:
                    st_list.append(st)
            return h_cur, p_list, st_list

        def _run_core_pass(
            p_idx: int,
            h_in_pass: torch.Tensor,
            td_sc: torch.Tensor | None,
            prev_cp: list[torch.Tensor] | None,
        ) -> tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]:
            cur_cp: list[torch.Tensor] = []
            c_stats: list[dict[str, float]] = []
            h_cur = h_in_pass
            allow_ckpt = not (p_idx == 0 and locked_p1_no_grad)

            for layer_idx in range(self.loop_start, self.loop_end):
                h_tf = self._run_tf_layer(
                    layers[layer_idx],
                    h_cur,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    pass_num=p_idx + 1,
                    allow_checkpoint=allow_ckpt,
                )
                s_l, e_l = layer_idx * k_per, (layer_idx + 1) * k_per
                bu_in = torch.cat(prelude_pulses + cur_cp, dim=-1)
                w_bu = w_eff[s_l:e_l, :s_l]

                use_core_td = (
                    (not td_off)
                    and (prev_cp is not None)
                    and (layer_idx < self.loop_end - 1)
                )
                if use_core_td:
                    rel_end = (layer_idx + 1) - self.loop_start
                    td_in = torch.cat(prev_cp[rel_end:], dim=-1)  # type: ignore[index]
                    e_core = self.loop_end * k_per
                    w_td = w_eff[s_l:e_l, e_l:e_core]
                else:
                    td_in = None
                    w_td = None

                node_mod = self.connectome.layer_nodes[layer_idx]  # type: ignore[assignment]
                h_cur, p_l, st = node_mod.forward_node(
                    h_tf,
                    w_rec_eff=w_eff[s_l:e_l, s_l:e_l],
                    ei_sign_local=self.connectome.ei_sign[s_l:e_l],
                    n_exc=self.connectome.n_exc_per_layer,
                    n_inh=self.connectome.n_inh_per_layer,
                    bu_pulses=bu_in,
                    w_bu_eff=w_bu,
                    td_pulses=td_in,
                    w_td_eff=w_td,
                    td_scale=td_sc,
                    carry_state=bool(carry_pulse_state),
                    use_triton=use_triton,
                    return_stats=self._collect_stats,
                )
                cur_cp.append(p_l)
                if st is not None:
                    c_stats.append(st)
            return h_cur, cur_cp, c_stats

        def _run_coda_pass(
            p_num_coda: int,
            h_coda_in: torch.Tensor,
            core_p_in: list[torch.Tensor],
        ) -> tuple[torch.Tensor, list[dict[str, float]]]:
            h_coda_cur = h_coda_in
            coda_pulses: list[torch.Tensor] = []
            coda_stats_cur: list[dict[str, float]] = []
            allow_ckpt = not (p_num_coda == 1 and locked_p1_no_grad)

            for layer_idx in range(self.loop_end, self.connectome.num_layers):
                h_tf = self._run_tf_layer(
                    layers[layer_idx],
                    h_coda_cur,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    pass_num=1,
                    allow_checkpoint=allow_ckpt,
                )
                s_l, e_l = layer_idx * k_per, (layer_idx + 1) * k_per
                bu_in = torch.cat(prelude_pulses + core_p_in + coda_pulses, dim=-1)
                w_bu = w_eff[s_l:e_l, :s_l]
                node_mod = self.connectome.layer_nodes[layer_idx]  # type: ignore[assignment]
                h_coda_cur, p_l, st = node_mod.forward_node(
                    h_tf,
                    w_rec_eff=w_eff[s_l:e_l, s_l:e_l],
                    ei_sign_local=self.connectome.ei_sign[s_l:e_l],
                    n_exc=self.connectome.n_exc_per_layer,
                    n_inh=self.connectome.n_inh_per_layer,
                    bu_pulses=bu_in,
                    w_bu_eff=w_bu,
                    carry_state=bool(carry_pulse_state),
                    use_triton=use_triton,
                    return_stats=self._collect_stats,
                )
                coda_pulses.append(p_l)
                if st is not None:
                    coda_stats_cur.append(st)

            h_norm = llama_model.norm(h_coda_cur)
            return lm_head(h_norm), coda_stats_cur

        try:
            # 1. Prelude (0 .. loop_start - 1): run ONCE (no LoRA)
            self._set_lora_enabled(pass_num=1)
            if locked_p1_no_grad:
                with torch.no_grad():
                    h_pre, prelude_pulses, prelude_stats = _run_prelude()
            else:
                h_pre, prelude_pulses, prelude_stats = _run_prelude()

            h_pre_rms = h_pre.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)

            # 2. Looped Middle Core (loop_start .. loop_end - 1)
            h_core: torch.Tensor | None = None
            prev_core_pulses: list[torch.Tensor] | None = None
            core_pulse_cat: torch.Tensor | None = None

            for pass_idx in range(n_passes):
                p_num = pass_idx + 1
                self._set_lora_enabled(pass_num=p_num)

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
                        (core_pulse_cat.detach() if detach_between_loops else core_pulse_cat)
                        if core_pulse_cat is not None
                        else None
                    )
                    delta_core = self.bridge(h_src, prev_pulses=p_src, return_stats=self._collect_stats)
                    if self._collect_stats and self.bridge.last_stats is not None:
                        last_bridge_stats = dict(self.bridge.last_stats)
                    scale = (0.25 * gate).to(h_pre.dtype) * h_pre_rms.to(h_pre.dtype)
                    h_in = h_pre + scale * delta_core.to(h_pre.dtype)

                if pass_idx == 0 and locked_p1_no_grad:
                    with torch.no_grad():
                        h_core, cur_core_pulses, core_stats = _run_core_pass(
                            pass_idx, h_in, td_scale, prev_core_pulses
                        )
                else:
                    h_core, cur_core_pulses, core_stats = _run_core_pass(
                        pass_idx, h_in, td_scale, prev_core_pulses
                    )

                if return_core_hiddens:
                    core_hiddens.append(h_core.detach())
                prev_core_pulses = cur_core_pulses
                core_pulse_cat = torch.cat(cur_core_pulses, dim=-1)
                if p_num in req_set:
                    saved_cores[p_num] = (h_core, list(cur_core_pulses), list(core_stats))

            # 3. Coda (loop_end .. num_layers - 1): runs once per requested pass (no LoRA)
            self._set_lora_enabled(pass_num=1)
            for p_num in req_passes:
                if carry_pulse_state:
                    for c_idx in range(self.loop_end, self.connectome.num_layers):
                        self.connectome.layer_nodes[c_idx].reset_state()  # type: ignore[operator]
                h_coda, core_p, core_st = saved_cores[p_num]
                if p_num == 1 and locked_p1_no_grad:
                    with torch.no_grad():
                        logits_out, coda_stats = _run_coda_pass(p_num, h_coda, core_p)
                else:
                    logits_out, coda_stats = _run_coda_pass(p_num, h_coda, core_p)

                logits_by_pass[p_num] = logits_out
                if p_num == req_passes[-1]:
                    combined = list(prelude_stats) + list(core_st) + list(coda_stats)
                    if last_bridge_stats is not None:
                        combined.append(last_bridge_stats)
                    final_stats = combined
        finally:
            self._set_lora_enabled(pass_num=1)
            if carry_pulse_state:
                self.connectome.reset_states()
                self.bridge.reset_state()

        self._last_stats = final_stats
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
        logits_map = self.forward_middle_loops(
            input_ids=input_ids,
            attention_mask=attention_mask,
            n_loops=n_loops,
            detach_between_loops=True,
            carry_pulse_state=bool(self.eval_carry_state),
            readout_passes=(n_loops,),
            disable_core_top_down=disable_core_top_down,
        )
        return SimpleNamespace(logits=logits_map[n_loops])

    def state_dict_payload(self) -> dict[str, Any]:
        lora_sd = {
            name: {
                "lora_A": mod.lora_A.detach().cpu(),
                "lora_B": mod.lora_B.detach().cpu(),
            }
            for name, mod in self.lora_modules
        }
        return {
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_active_from_pass": self.lora_active_from_pass,
            "freeze_connectome": self.freeze_connectome,
            "connectome_state": self.connectome.adapter_state_dict(),
            "lora_state": lora_sd,
            "bridge": {k: v.detach().cpu() for k, v in self.bridge.state_dict().items()},
            "loop_gates": self.loop_gates.detach().cpu(),
            "pass_embeds": self.pass_embeds.detach().cpu(),
            "core_td_gates": self.core_td_gates.detach().cpu(),
        }

    def load_state_dict_payload(
        self,
        payload: dict[str, Any],
        device: torch.device | None = None,
    ) -> None:
        tgt = device if device is not None else self.loop_gates.device
        self.connectome.load_adapter_state_dict(payload["connectome_state"], device=tgt)
        self.bridge.load_state_dict({k: v.to(device=tgt) for k, v in payload["bridge"].items()}, strict=True)
        with torch.no_grad():
            self.loop_gates.copy_(payload["loop_gates"].to(device=tgt, dtype=self.loop_gates.dtype))
            self.pass_embeds.copy_(payload["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))
            self.core_td_gates.copy_(payload["core_td_gates"].to(device=tgt, dtype=self.core_td_gates.dtype))
            lora_sd = payload["lora_state"]
            for name, mod in self.lora_modules:
                entry = lora_sd[name]
                mod.lora_A.copy_(entry["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(entry["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        self._set_lora_enabled(pass_num=1)
