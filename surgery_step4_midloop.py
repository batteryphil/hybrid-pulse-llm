"""Step 4 zero-LoRA middle-core looping wrapper around SurgicalConnectomeLLM."""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask

from looped_pulse import PulseFeedbackBridge
from surgery_step3_connectome import SurgicalConnectomeLLM


class SurgicalMidLoopLLM(nn.Module):
    """Wraps a SurgicalConnectomeLLM for Step 4 zero-LoRA middle-core looping."""

    def __init__(
        self,
        connectome: SurgicalConnectomeLLM,
        k_bridge: int = 32,
        max_train_loops: int = 3,
        loop_start: int = 11,
        loop_end: int = 19,
        freeze_connectome: bool = True,
        seed: int = 777,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if max_train_loops < 2:
            raise ValueError(f"max_train_loops must be >= 2, got {max_train_loops}")
        if not (0 < loop_start < loop_end < connectome.num_layers):
            raise ValueError(
                f"Require 0 < loop_start < loop_end < num_layers; got "
                f"loop_start={loop_start}, loop_end={loop_end}, num_layers={connectome.num_layers}"
            )

        self.connectome = connectome
        self.k_bridge = int(k_bridge)
        self.max_train_loops = int(max_train_loops)
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.freeze_connectome = bool(freeze_connectome)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.num_layers = connectome.num_layers
        self.d_model = connectome.d_model
        self.c_bus = connectome.c_bus

        core_layer_fraction = (self.loop_end - self.loop_start) / self.num_layers
        total_weight = sum(p.numel() for p in connectome.base_model.parameters())
        core_weight = sum(
            p.numel()
            for i in range(self.loop_start, self.loop_end)
            for p in connectome.base_model.model.layers[i].parameters()
        )
        core_weight_fraction = core_weight / max(1, total_weight)
        limit = (1.0 / 3.0) + 1e-6
        if core_layer_fraction > limit:
            raise ValueError(f"Core layer fraction {core_layer_fraction:.4f} exceeds 1/3")
        if core_weight_fraction > limit:
            raise ValueError(f"Core weight fraction {core_weight_fraction:.4f} exceeds 1/3")
        self.core_layer_fraction = float(core_layer_fraction)
        self.core_weight_fraction = float(core_weight_fraction)

        # Freeze everything inside connectome by default, then selectively unfreeze core in co-adapt mode
        for p in self.connectome.parameters():
            p.requires_grad = False

        if not self.freeze_connectome:
            for i in range(self.loop_start, self.loop_end):
                rep = self.connectome.repl_layers[i]
                for name, p in rep.named_parameters():
                    if name.startswith("pruned_mlp.") or name == "pruned_mlp":
                        continue
                    p.requires_grad = True
            self.connectome.w_global_raw.requires_grad = True

        core_ei_signs = self.connectome.ei_sign[
            self.loop_start * self.c_bus : self.loop_end * self.c_bus
        ]
        self.bridge = PulseFeedbackBridge(
            d_model=self.d_model,
            k_nodes=self.k_bridge,
            n_prev_nodes=int(core_ei_signs.numel()),
            prev_ei_signs=core_ei_signs,
            seed=seed,
        )
        bio_branch = self.connectome.repl_layers[0].bio_branch
        self.bridge.group.use_triton = bool(bio_branch.use_triton) if bio_branch is not None else False

        n_fb = self.max_train_loops - 1
        self.loop_gates = nn.Parameter(torch.full((n_fb,), 0.5, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros(n_fb, self.d_model, dtype=torch.float32))
        self.core_td_gates = nn.Parameter(torch.zeros(n_fb, dtype=torch.float32))

        self.eval_loops = self.max_train_loops
        self.eval_carry_state = False
        self.eval_disable_core_td = False
        self._collect_stats = False
        self._last_stats: list[dict[str, float]] = []
        self._last_bridge_stats: dict[str, float] | None = None

    @property
    def base_model(self) -> nn.Module:
        return self.connectome.base_model

    @property
    def repl_layers(self) -> list[Any]:
        return self.connectome.repl_layers

    # ---------------- stats / counts ----------------
    def set_collect_stats(self, enabled: bool) -> None:
        self._collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []
            self._last_bridge_stats = None

    def get_last_stats(self) -> list[dict[str, float]]:
        return list(self._last_stats)

    def get_last_bridge_stats(self) -> dict[str, float] | None:
        return dict(self._last_bridge_stats) if self._last_bridge_stats is not None else None

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def new_midloop_parameter_count(self) -> int:
        return (
            sum(p.numel() for p in self.bridge.parameters())
            + self.loop_gates.numel()
            + self.pass_embeds.numel()
            + self.core_td_gates.numel()
        )

    def optimizer_param_groups(
        self, bridge_lr: float = 8e-4, core_lr: float = 2e-4
    ) -> list[dict[str, Any]]:
        bridge_params: list[nn.Parameter] = [
            p for p in self.bridge.parameters() if p.requires_grad
        ]
        for extra in (self.loop_gates, self.pass_embeds, self.core_td_gates):
            if extra.requires_grad:
                bridge_params.append(extra)
        groups: list[dict[str, Any]] = []
        if bridge_params:
            groups.append({"params": bridge_params, "lr": float(bridge_lr)})
        if not self.freeze_connectome and core_lr > 0.0:
            conn_params = [p for p in self.connectome.parameters() if p.requires_grad]
            if conn_params:
                groups.append({"params": conn_params, "lr": float(core_lr)})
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

    # ---------------- forward ----------------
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
        c_bus = self.c_bus
        td_off = bool(disable_core_top_down or self.eval_disable_core_td)
        locked_p1_no_grad = bool(self.freeze_connectome)

        saved_cores: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]] = {}
        core_hiddens: list[torch.Tensor] = []
        logits_by_pass: dict[int, torch.Tensor] = {}
        final_stats: list[dict[str, float]] = []
        last_bridge_stats: dict[str, float] | None = None

        def _clear_layer_ctx(rep: Any) -> None:
            rep._ctx_bu_bus = None
            rep._ctx_w_bu = None
            rep._ctx_td_bus = None
            rep._ctx_w_td = None
            rep._ctx_td_scale = None
            rep._ctx_collect_stats = False
            rep._out_tx_bus = None
            rep._out_stats = None

        def _run_prelude() -> tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]:
            h_cur = inputs_embeds
            p_list: list[torch.Tensor] = []
            st_list: list[dict[str, float]] = []
            for layer_idx in range(0, self.loop_start):
                rep = self.connectome.repl_layers[layer_idx]
                s_l, e_l = layer_idx * c_bus, (layer_idx + 1) * c_bus
                rep._ctx_bu_bus = torch.cat(p_list, dim=-1) if layer_idx > 0 else None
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
                    allow_checkpoint=not locked_p1_no_grad,
                )
                p_list.append(rep._out_tx_bus)  # type: ignore[arg-type]
                if rep._out_stats is not None:
                    st_list.append(dict(rep._out_stats))
                _clear_layer_ctx(rep)
            return h_cur, p_list, st_list

        def _run_core_pass(
            pass_idx: int,
            h_in_pass: torch.Tensor,
            prelude_bus: list[torch.Tensor],
            td_sc: torch.Tensor | None,
            prev_core_bus: list[torch.Tensor] | None,
        ) -> tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]:
            cur_cb: list[torch.Tensor] = []
            c_stats: list[dict[str, float]] = []
            h_cur = h_in_pass
            allow_ckpt = not (pass_idx == 0 and locked_p1_no_grad)
            e_core = self.loop_end * c_bus
            for layer_idx in range(self.loop_start, self.loop_end):
                rep = self.connectome.repl_layers[layer_idx]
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
                    rep._ctx_td_scale = td_sc
                else:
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
                    allow_checkpoint=allow_ckpt,
                )
                cur_cb.append(rep._out_tx_bus)  # type: ignore[arg-type]
                if rep._out_stats is not None:
                    c_stats.append(dict(rep._out_stats))
                _clear_layer_ctx(rep)
            return h_cur, cur_cb, c_stats

        def _run_coda_pass(
            p_num_coda: int,
            h_coda_in: torch.Tensor,
            prelude_bus: list[torch.Tensor],
            core_bus_for_pass: list[torch.Tensor],
        ) -> tuple[torch.Tensor, list[dict[str, float]]]:
            h_coda_cur = h_coda_in
            coda_bus: list[torch.Tensor] = []
            coda_stats: list[dict[str, float]] = []
            allow_ckpt = not (p_num_coda == 1 and locked_p1_no_grad)
            for layer_idx in range(self.loop_end, self.num_layers):
                rep = self.connectome.repl_layers[layer_idx]
                s_l, e_l = layer_idx * c_bus, (layer_idx + 1) * c_bus
                rep._ctx_bu_bus = torch.cat(prelude_bus + core_bus_for_pass + coda_bus, dim=-1)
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
                    allow_checkpoint=allow_ckpt,
                )
                coda_bus.append(rep._out_tx_bus)  # type: ignore[arg-type]
                if rep._out_stats is not None:
                    coda_stats.append(dict(rep._out_stats))
                _clear_layer_ctx(rep)
            logits_out = lm_head(llama_model.norm(h_coda_cur))
            return logits_out, coda_stats

        try:
            # Stage 1: Prelude (L0 .. loop_start - 1) run ONCE
            if locked_p1_no_grad:
                with torch.no_grad():
                    h_pre, prelude_bus, prelude_stats = _run_prelude()
            else:
                h_pre, prelude_bus, prelude_stats = _run_prelude()

            h_pre_rms = h_pre.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)

            # Stage 2: Looped Middle Core (loop_start .. loop_end - 1)
            h_core: torch.Tensor | None = None
            prev_core_bus: list[torch.Tensor] | None = None
            core_bus_cat: torch.Tensor | None = None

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

                if pass_idx == 0 and locked_p1_no_grad:
                    with torch.no_grad():
                        h_core, cur_core_bus, core_stats = _run_core_pass(
                            pass_idx, h_in, prelude_bus, td_scale, prev_core_bus
                        )
                else:
                    h_core, cur_core_bus, core_stats = _run_core_pass(
                        pass_idx, h_in, prelude_bus, td_scale, prev_core_bus
                    )

                if return_core_hiddens:
                    core_hiddens.append(h_core.detach())
                prev_core_bus = (
                    [b.detach() for b in cur_core_bus] if detach_between_loops else cur_core_bus
                )
                core_bus_cat = torch.cat(cur_core_bus, dim=-1)
                if p_num in req_set:
                    saved_cores[p_num] = (h_core, list(cur_core_bus), list(core_stats))

            # Stage 3: Coda (loop_end .. num_layers - 1) once per requested pass
            for p_num in req_passes:
                h_coda, core_bus_p, core_st_p = saved_cores[p_num]
                if p_num == 1 and locked_p1_no_grad:
                    with torch.no_grad():
                        logits_out, coda_stats = _run_coda_pass(
                            p_num, h_coda, prelude_bus, core_bus_p
                        )
                else:
                    logits_out, coda_stats = _run_coda_pass(
                        p_num, h_coda, prelude_bus, core_bus_p
                    )
                logits_by_pass[p_num] = logits_out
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

    def midloop_state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "config": {
                "loop_start": self.loop_start,
                "loop_end": self.loop_end,
                "k_bridge": self.k_bridge,
                "max_train_loops": self.max_train_loops,
                "freeze_connectome": self.freeze_connectome,
            },
            "bridge": {k: v.detach().cpu() for k, v in self.bridge.state_dict().items()},
            "loop_gates": self.loop_gates.detach().cpu(),
            "pass_embeds": self.pass_embeds.detach().cpu(),
            "core_td_gates": self.core_td_gates.detach().cpu(),
        }
        if not self.freeze_connectome:
            payload["connectome_adapter"] = self.connectome.adapter_state_dict()
        return payload

    def load_midloop_state_dict(
        self, state: dict[str, Any], device: torch.device | None = None
    ) -> None:
        tgt = device if device is not None else self.loop_gates.device
        if "connectome_adapter" in state:
            self.connectome.load_adapter_state_dict(state["connectome_adapter"], device=tgt)
        self.bridge.load_state_dict(
            {k: v.to(device=tgt) for k, v in state["bridge"].items()}, strict=True
        )
        with torch.no_grad():
            self.loop_gates.copy_(state["loop_gates"].to(device=tgt, dtype=self.loop_gates.dtype))
            self.pass_embeds.copy_(state["pass_embeds"].to(device=tgt, dtype=self.pass_embeds.dtype))
            self.core_td_gates.copy_(
                state["core_td_gates"].to(device=tgt, dtype=self.core_td_gates.dtype)
            )

    @torch.no_grad()
    def probe_midloop_stability(
        self, prompt_ids: torch.Tensor, n_passes: int = 100
    ) -> dict[str, Any]:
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
            if prev_h is None:
                step_deltas.append(0.0)
            else:
                step_deltas.append(
                    float(((hf - prev_h).norm() / (prev_h.norm() + 1e-8)).item())
                )
            prev_h = hf

        cos_1_100 = 1.0
        cos_99_100 = 1.0
        if len(core_hiddens) >= 2:
            v1 = core_hiddens[0].float().reshape(1, -1)
            v_last = core_hiddens[-1].float().reshape(1, -1)
            v_prev = core_hiddens[-2].float().reshape(1, -1)
            cos_1_100 = float(torch.nn.functional.cosine_similarity(v1, v_last).item())
            cos_99_100 = float(torch.nn.functional.cosine_similarity(v_prev, v_last).item())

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
