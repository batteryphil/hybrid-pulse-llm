"""Inkling-style Prelude -> Looped Middle Core (<= 1/3 weights) -> Coda with sparse scattered pulse nodes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from transformers.masking_utils import create_causal_mask

from looped_pulse import DenseFeedbackBridge, PulseFeedbackBridge
from scattered_pulse import ScatteredHybridLLM


class MiddleLoopHybridLLM(nn.Module):
    """Loops only the center layers (<= 1/3 of model weights/layers) while keeping sparse nodes everywhere."""

    def __init__(
        self,
        scattered: ScatteredHybridLLM,
        bridge_type: str,
        k_bridge: int = 32,
        max_train_loops: int = 3,
        loop_start: int | None = None,
        loop_end: int | None = None,
        seed: int = 777,
        rms_match_bridge: bool = False,
        use_delta_input: bool = False,
        use_pass_embed: bool = False,
        use_pulse_feedback: bool = False,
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
        self.rms_match_bridge = bool(rms_match_bridge)
        self.use_delta_input = bool(use_delta_input)
        self.use_pass_embed = bool(use_pass_embed)
        self.use_pulse_feedback = bool(use_pulse_feedback) and (bridge_type == "pulse") and (scattered.mode != "scattered_dense_mlp")

        num_layers = scattered.num_layers
        if loop_start is None and loop_end is None:
            n_mid = min(8, num_layers // 3) if num_layers == 30 else max(1, num_layers // 3)
            loop_start = (num_layers - n_mid) // 2
            loop_end = loop_start + n_mid
        elif loop_start is None or loop_end is None:
            raise ValueError("Specify both loop_start and loop_end, or neither.")

        if not (1 <= loop_start < loop_end < num_layers):
            raise ValueError(
                f"Invalid core bounds [{loop_start}, {loop_end}) for {num_layers} layers; need prelude & coda non-empty."
            )

        n_mid = loop_end - loop_start
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.looped_layer_fraction = float(n_mid / num_layers)

        layers = scattered.base_model.model.layers
        total_base_params = sum(p.numel() for p in scattered.base_model.parameters())
        looped_base_params = sum(
            p.numel() for idx in range(self.loop_start, self.loop_end) for p in layers[idx].parameters()
        )
        self.looped_weight_fraction = float(looped_base_params / max(total_base_params, 1))

        limit = (1.0 / 3.0) + 1e-9
        if self.looped_layer_fraction > limit or self.looped_weight_fraction > limit:
            raise ValueError(
                f"Looped middle core [{self.loop_start}:{self.loop_end}) violates <= 1/3 guardrail: "
                f"layers={self.looped_layer_fraction:.3f}, weights={self.looped_weight_fraction:.3f}"
            )

        d_model = scattered.d_model
        if bridge_type == "dense":
            self.bridge: nn.Module = DenseFeedbackBridge(d_model=d_model, d_hidden=k_bridge)
        else:
            n_core_nodes = 0
            core_ei_signs: torch.Tensor | None = None
            if self.use_pulse_feedback:
                self.scattered.record_emitted_pulses = True
                core_mods = self.scattered.modules_per_layer[self.loop_start : self.loop_end]
                signs_list = [mod.node_signs.detach().clone() for mod in core_mods]  # type: ignore[union-attr]
                core_ei_signs = torch.cat(signs_list, dim=0)
                n_core_nodes = int(core_ei_signs.numel())
            self.bridge = PulseFeedbackBridge(
                d_model=d_model,
                k_nodes=k_bridge,
                n_prev_nodes=n_core_nodes,
                prev_ei_signs=core_ei_signs,
                seed=seed,
            )

        self.loop_gates = nn.Parameter(torch.full((max_train_loops - 1,), 0.5))
        if self.use_pass_embed:
            self.pass_embeds: nn.Parameter | None = nn.Parameter(torch.zeros(max_train_loops - 1, d_model))
        else:
            self.pass_embeds = None
        self.eval_loops: int = max_train_loops
        self.eval_carry_state: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []
        self._pass_start_callback: Any = None

    def forward_middle_loops(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int = 3,
        detach_between_loops: bool = False,
        carry_pulse_state: bool = False,
        readout_passes: tuple[int, ...] | None = None,
        return_core_hiddens: bool = False,
    ) -> dict[int, torch.Tensor] | tuple[dict[int, torch.Tensor], list[torch.Tensor]]:
        """Run Prelude once, loop Middle Core `n_loops` times, and read out requested passes via Coda."""
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")

        req_passes = (n_loops,) if readout_passes is None else tuple(readout_passes)
        for p_idx in req_passes:
            if not (1 <= p_idx <= n_loops):
                raise ValueError(f"readout pass {p_idx} out of range [1, {n_loops}]")
        req_set = set(req_passes)

        self.scattered.set_carry_state(bool(carry_pulse_state))
        self.bridge.set_carry_state(bool(carry_pulse_state))  # type: ignore[operator]
        if carry_pulse_state:
            self.scattered.reset_states()
            self.bridge.reset_state()  # type: ignore[operator]

        self.scattered.set_collect_stats(self._collect_stats)
        self.scattered._emitted_pulses = []
        self.scattered._last_stats = []

        llama_model = self.scattered.base_model.model
        lm_head = self.scattered.base_model.lm_head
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

        saved_cores: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[dict[str, float]]]] = {}
        core_hiddens: list[torch.Tensor] = []
        last_bridge_stats: dict[str, float] | None = None

        try:
            # 1. Prelude: run L0 .. loop_start - 1 once
            h = inputs_embeds
            for idx in range(0, self.loop_start):
                h = layers[idx](
                    h,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                )
            h_pre = h
            h_pre_rms = h_pre.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
            prelude_pulses = list(self.scattered._emitted_pulses)
            prelude_stats = list(self.scattered._last_stats)

            # 2. Looped Middle Core: run L[loop_start .. loop_end - 1] `n_loops` times
            h_core: torch.Tensor | None = None
            core_pulse_cat: torch.Tensor | None = None
            for k in range(n_loops):
                if k == 0:
                    h_in = h_pre
                else:
                    gate_idx = min(k - 1, self.loop_gates.numel() - 1)
                    gate = torch.tanh(self.loop_gates[gate_idx])
                    h_base = (h_core - h_pre) if self.use_delta_input else h_core  # type: ignore[operator]
                    h_src = h_base.detach() if detach_between_loops else h_base  # type: ignore[union-attr]
                    if self.pass_embeds is not None:
                        h_src = h_src + self.pass_embeds[gate_idx].to(h_src.dtype)
                    p_src = (
                        (core_pulse_cat.detach() if detach_between_loops else core_pulse_cat)
                        if (self.use_pulse_feedback and core_pulse_cat is not None)
                        else None
                    )
                    delta_core = self.bridge(h_src, prev_pulses=p_src, return_stats=self._collect_stats)
                    if self._collect_stats and self.bridge.last_stats is not None:  # type: ignore[attr-defined]
                        last_bridge_stats = dict(self.bridge.last_stats)  # type: ignore[arg-type]
                    if self.rms_match_bridge:
                        scale = (0.25 * gate).to(h_pre.dtype) * h_pre_rms.to(h_pre.dtype)
                        h_in = h_pre + scale * delta_core.to(h_pre.dtype)
                    else:
                        h_in = h_pre + gate.to(h_pre.dtype) * delta_core.to(h_pre.dtype)

                if self._pass_start_callback is not None:
                    self._pass_start_callback(k + 1)
                self.scattered._emitted_pulses = list(prelude_pulses)
                self.scattered._last_stats = list(prelude_stats)
                h_cur = h_in
                for idx in range(self.loop_start, self.loop_end):
                    h_cur = layers[idx](
                        h_cur,
                        attention_mask=causal_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        cache=None,
                        use_cache=False,
                    )
                h_core = h_cur
                if self.use_pulse_feedback:
                    core_pulse_cat = torch.cat(
                        self.scattered._emitted_pulses[self.loop_start : self.loop_end], dim=-1
                    )
                if return_core_hiddens:
                    core_hiddens.append(h_core)
                pass_num = k + 1
                if pass_num in req_set:
                    saved_cores[pass_num] = (
                        h_core,
                        list(self.scattered._emitted_pulses),
                        list(self.scattered._last_stats),
                    )

            # 3. Coda: run L[loop_end .. num_layers - 1] + norm + lm_head for requested passes
            logits_by_pass: dict[int, torch.Tensor] = {}
            final_stats: list[dict[str, float]] = []
            for p_num in req_passes:
                h_mid, mid_pulses, mid_stats = saved_cores[p_num]
                self.scattered._emitted_pulses = list(mid_pulses)
                self.scattered._last_stats = list(mid_stats)
                h_coda = h_mid
                for idx in range(self.loop_end, self.scattered.num_layers):
                    h_coda = layers[idx](
                        h_coda,
                        attention_mask=causal_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        cache=None,
                        use_cache=False,
                    )
                h_norm = llama_model.norm(h_coda)
                logits_by_pass[p_num] = lm_head(h_norm)
                if p_num == req_passes[-1]:
                    final_stats = list(self.scattered._last_stats)
        finally:
            self.scattered._emitted_pulses = []
            if self._pass_start_callback is not None:
                self._pass_start_callback(1)

        if self._collect_stats:
            if last_bridge_stats is not None:
                final_stats.append(last_bridge_stats)
            self._last_stats = final_stats
        else:
            self._last_stats = []

        if return_core_hiddens:
            return logits_by_pass, core_hiddens
        return logits_by_pass

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        n_loops: int | None = None,
        carry_pulse_state: bool | None = None,
    ) -> SimpleNamespace:
        loops = self.eval_loops if n_loops is None else int(n_loops)
        carry = self.eval_carry_state if carry_pulse_state is None else bool(carry_pulse_state)
        logits_by_pass = self.forward_middle_loops(
            input_ids,
            attention_mask=attention_mask,
            n_loops=loops,
            detach_between_loops=True,
            carry_pulse_state=carry,
            readout_passes=(loops,),
            return_core_hiddens=False,
        )
        return SimpleNamespace(logits=logits_by_pass[loops])  # type: ignore[index]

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

    def parameter_groups(self, bridge_lr: float, adapter_lr: float) -> list[dict[str, Any]]:
        """Split trainable parameters into fresh bridge params and warm-started adapter params."""
        bridge_params = [p for p in self.bridge.parameters() if p.requires_grad]
        if self.loop_gates.requires_grad:
            bridge_params.append(self.loop_gates)
        if self.pass_embeds is not None and self.pass_embeds.requires_grad:
            bridge_params.append(self.pass_embeds)
        adapter_params = [p for p in self.scattered.modules_per_layer.parameters() if p.requires_grad]
        return [
            {"params": bridge_params, "lr": bridge_lr},
            {"params": adapter_params, "lr": adapter_lr},
        ]

    def adapter_state_dict(self) -> dict[str, Any]:
        """Serialize trainable scattered adapters + middle-core bridge + loop gates (+ optional pass_embeds)."""
        sd: dict[str, Any] = {
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "scattered_modules": {
                k: v.detach().cpu() for k, v in self.scattered.modules_per_layer.state_dict().items()
            },
            "bridge": {k: v.detach().cpu() for k, v in self.bridge.state_dict().items()},
            "loop_gates": self.loop_gates.detach().cpu(),
        }
        if self.pass_embeds is not None:
            sd["pass_embeds"] = self.pass_embeds.detach().cpu()
        return sd

    def load_adapter_state_dict(self, sd: dict[str, Any], device: torch.device | None = None) -> None:
        """Load saved adapter modules + middle-core bridge + loop gates cleanly."""
        self.scattered.modules_per_layer.load_state_dict(sd["scattered_modules"], strict=True)
        self.bridge.load_state_dict(sd["bridge"], strict=True)
        gates = sd["loop_gates"]
        if device is not None:
            gates = gates.to(device)
        with torch.no_grad():
            self.loop_gates.copy_(gates.to(self.loop_gates.dtype))
            if self.pass_embeds is not None and "pass_embeds" in sd:
                pe = sd["pass_embeds"]
                if device is not None:
                    pe = pe.to(device)
                self.pass_embeds.copy_(pe.to(self.pass_embeds.dtype))
