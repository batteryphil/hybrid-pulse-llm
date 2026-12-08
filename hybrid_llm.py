"""Grafting wrappers for integrating NumericalPulseLayer modules into HuggingFace LLMs."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pulse_layers import (
    BipolarPulseLayer,
    DenseAdapterControl,
    FusedNumericalPulseLayer,
    NumericalPulseLayer,
    StableBipolarPulseLayer,
)


VALID_MODES = (
    "baseline_frozen",
    "control_dense_mlp",
    "hybrid_interleaved_sparse",
    "hybrid_parallel_stream",
    "hybrid_all_to_all_neurons",
    "hybrid_all_layer_hub",
    "mixed_mlp_and_pulse",
)


def _extract_tensor(out: Any) -> tuple[torch.Tensor, bool]:
    if torch.is_tensor(out):
        return out, False
    return out[0], True


def _replace_tensor(out: Any, new_tensor: torch.Tensor, is_tuple: bool) -> Any:
    if not is_tuple:
        return new_tensor
    return (new_tensor,) + tuple(out[1:])


class HybridPulseLLM(nn.Module):
    """Wraps a frozen causal LLM with interleaved, parallel, all-to-all, or all-layer pulse modules."""

    def __init__(
        self,
        base_model: nn.Module,
        mode: str,
        hook_layers: list[int] | None = None,
        d_hidden_control: int = 185,
        seed: int = 42,
        use_fused: bool = False,
        gate_init: float = 0.1,
        pulse_variant: str | None = None,
        persistent_state: bool = False,
    ) -> None:
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_MODES}")

        self.base_model = base_model
        self.mode = mode
        if pulse_variant is None:
            pulse_variant = "fused" if use_fused else "v1"
        if pulse_variant not in ("v1", "fused", "bipolar", "stable_bipolar"):
            raise ValueError(f"Unknown pulse_variant={pulse_variant!r}")
        self.pulse_variant = pulse_variant
        self.use_fused = pulse_variant != "v1"
        self.gate_init = gate_init
        self.persistent_state = persistent_state
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        cfg = self.base_model.config
        self.d_model = int(cfg.hidden_size)
        self.num_layers = int(cfg.num_hidden_layers)

        if hook_layers is None:
            if self.num_layers >= 24:
                self.hook_layers = [7, 15, 23]
            else:
                self.hook_layers = [
                    max(0, self.num_layers // 4),
                    self.num_layers // 2,
                    min(self.num_layers - 1, (3 * self.num_layers) // 4),
                ]
        else:
            self.hook_layers = list(hook_layers)

        self.pulse_layers = nn.ModuleList()
        self.dense_controls = nn.ModuleList()
        self.layer_mix_logits: nn.Parameter | None = None

        self.enable_fast_stdp: bool = False
        self.collect_stats: bool = False

        self._handles: list[Any] = []
        self._captured_embed: torch.Tensor | None = None
        self._captured_layers: list[torch.Tensor | None] = [None] * self.num_layers
        self._last_stats: list[dict[str, float]] = []

        self._build_and_attach(d_hidden_control=d_hidden_control, seed=seed)

    def _make_pulse_layer(
        self, n_neurons: int, connectivity: str, seed: int
    ) -> NumericalPulseLayer | FusedNumericalPulseLayer | BipolarPulseLayer | StableBipolarPulseLayer:
        if self.pulse_variant == "stable_bipolar":
            return StableBipolarPulseLayer(
                d_model=self.d_model,
                n_neurons=n_neurons,
                n_delays=4,
                connectivity=connectivity,
                sparsity_p=0.15,
                gate_init=self.gate_init,
                seed=seed,
            )
        if self.pulse_variant == "bipolar":
            return BipolarPulseLayer(
                d_model=self.d_model,
                n_neurons=n_neurons,
                n_delays=4,
                connectivity=connectivity,
                sparsity_p=0.15,
                gate_init=self.gate_init,
                seed=seed,
            )
        if self.pulse_variant == "fused":
            return FusedNumericalPulseLayer(
                d_model=self.d_model,
                n_neurons=n_neurons,
                n_delays=4,
                connectivity=connectivity,
                sparsity_p=0.15,
                gate_init=self.gate_init,
                seed=seed,
            )
        return NumericalPulseLayer(
            d_model=self.d_model,
            n_neurons=n_neurons,
            n_delays=4,
            connectivity=connectivity,
            sparsity_p=0.15,
            seed=seed,
        )

    def _build_and_attach(self, d_hidden_control: int, seed: int) -> None:
        model_core = self.base_model.model
        layers = model_core.layers

        if self.mode == "baseline_frozen":
            return

        if self.mode == "control_dense_mlp":
            for idx, layer_idx in enumerate(self.hook_layers):
                ctrl = DenseAdapterControl(
                    self.d_model, d_hidden=d_hidden_control, gate_init=self.gate_init
                )
                self.dense_controls.append(ctrl)
                self._handles.append(
                    layers[layer_idx].register_forward_hook(self._make_dense_hook(idx))
                )
            return

        if self.mode in ("hybrid_interleaved_sparse", "hybrid_all_to_all_neurons"):
            conn = "sparse" if self.mode == "hybrid_interleaved_sparse" else "all_to_all"
            for idx, layer_idx in enumerate(self.hook_layers):
                pl = self._make_pulse_layer(128, conn, seed + idx)
                self.pulse_layers.append(pl)
                self._handles.append(
                    layers[layer_idx].register_forward_hook(self._make_interleaved_hook(idx))
                )
            return

        if self.mode == "mixed_mlp_and_pulse":
            # Stable sparse pulse at layers [0] and [2], Dense GELU MLP at middle layer [1]
            pl0 = self._make_pulse_layer(128, "sparse", seed)
            ctrl = DenseAdapterControl(
                self.d_model, d_hidden=d_hidden_control, gate_init=self.gate_init
            )
            pl1 = self._make_pulse_layer(128, "sparse", seed + 2)
            self.pulse_layers.extend([pl0, pl1])
            self.dense_controls.append(ctrl)
            self._handles.append(
                layers[self.hook_layers[0]].register_forward_hook(self._make_interleaved_hook(0))
            )
            self._handles.append(
                layers[self.hook_layers[1]].register_forward_hook(self._make_dense_hook(0))
            )
            self._handles.append(
                layers[self.hook_layers[2]].register_forward_hook(self._make_interleaved_hook(1))
            )
            return

        if self.mode == "hybrid_parallel_stream":
            pl = self._make_pulse_layer(256, "sparse", seed)
            self.pulse_layers.append(pl)
            self._handles.append(
                model_core.embed_tokens.register_forward_hook(self._capture_embed_hook)
            )
            self._handles.append(
                model_core.norm.register_forward_hook(self._parallel_fuse_hook)
            )
            return

        if self.mode == "hybrid_all_layer_hub":
            pl = self._make_pulse_layer(128, "all_to_all", seed)
            self.pulse_layers.append(pl)
            self.layer_mix_logits = nn.Parameter(torch.zeros(self.num_layers))
            for layer_idx in range(self.num_layers):
                self._handles.append(
                    layers[layer_idx].register_forward_hook(self._make_capture_layer_hook(layer_idx))
                )
            self._handles.append(
                model_core.norm.register_forward_hook(self._all_layer_fuse_hook)
            )
            return

    def _run_pulse_module(
        self,
        mod: NumericalPulseLayer | FusedNumericalPulseLayer | BipolarPulseLayer,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(mod, BipolarPulseLayer):
            out = mod(
                x,
                enable_fast_stdp=self.enable_fast_stdp,
                return_stats=self.collect_stats,
                persistent_state=self.persistent_state,
            )
        else:
            out = mod(
                x,
                enable_fast_stdp=self.enable_fast_stdp,
                return_stats=self.collect_stats,
            )
        if self.collect_stats:
            out_t, stats = out  # type: ignore[misc]
            self._last_stats.append(stats)
            return out_t
        return out  # type: ignore[return-value]

    def _make_dense_hook(self, ctrl_idx: int):
        def hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h, is_tuple = _extract_tensor(out)
            h_new = self.dense_controls[ctrl_idx](h)
            return _replace_tensor(out, h_new, is_tuple)

        return hook

    def _make_interleaved_hook(self, pulse_idx: int):
        def hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if pulse_idx == 0:
                self._last_stats = []
            h, is_tuple = _extract_tensor(out)
            h_new = self._run_pulse_module(self.pulse_layers[pulse_idx], h)
            return _replace_tensor(out, h_new, is_tuple)

        return hook

    def _capture_embed_hook(self, _mod: nn.Module, _inp: Any, out: Any) -> None:
        self._last_stats = []
        h, _ = _extract_tensor(out)
        self._captured_embed = h

    def _parallel_fuse_hook(self, _mod: nn.Module, _inp: Any, out: Any) -> Any:
        h_norm, is_tuple = _extract_tensor(out)
        h0 = self._captured_embed
        self._captured_embed = None
        if h0 is None:
            return out
        pl = self.pulse_layers[0]
        pl_out = self._run_pulse_module(pl, h0)
        delta = pl_out - h0
        return _replace_tensor(out, h_norm + delta.to(h_norm.dtype), is_tuple)

    def _make_capture_layer_hook(self, layer_idx: int):
        def hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            if layer_idx == 0:
                self._last_stats = []
                self._captured_layers = [None] * self.num_layers
            h, _ = _extract_tensor(out)
            self._captured_layers[layer_idx] = h

        return hook

    def _all_layer_fuse_hook(self, _mod: nn.Module, _inp: Any, out: Any) -> Any:
        h_norm, is_tuple = _extract_tensor(out)
        captured = self._captured_layers
        self._captured_layers = [None] * self.num_layers
        if any(t is None for t in captured) or self.layer_mix_logits is None:
            return out

        weights = F.softmax(self.layer_mix_logits, dim=0)
        h_mix = torch.zeros_like(captured[0], dtype=torch.float32)  # type: ignore[arg-type]
        for i, h_i in enumerate(captured):
            h_mix = h_mix + weights[i] * h_i.float()  # type: ignore[union-attr]

        pl = self.pulse_layers[0]
        h_mix_typed = h_mix.to(h_norm.dtype)
        pl_out = self._run_pulse_module(pl, h_mix_typed)
        delta = pl_out - h_mix_typed
        return _replace_tensor(out, h_norm + delta.to(h_norm.dtype), is_tuple)

    def set_fast_stdp(self, enabled: bool) -> None:
        """Toggle test-time local STDP fast weights and reset buffers."""
        self.enable_fast_stdp = bool(enabled)
        for pl in self.pulse_layers:
            pl.reset_fast_weights()

    def set_persistent_state(self, enabled: bool) -> None:
        """Toggle cross-chunk persistent streaming state and reset buffers."""
        self.persistent_state = bool(enabled)
        self.reset_stream_state()

    def reset_stream_state(self) -> None:
        """Clear carried streaming state across all BipolarPulseLayer modules."""
        for pl in self.pulse_layers:
            if isinstance(pl, BipolarPulseLayer):
                pl.reset_stream_state()

    def set_collect_stats(self, enabled: bool) -> None:
        """Toggle pulse firing/sparsity statistics collection."""
        self.collect_stats = bool(enabled)
        if not enabled:
            self._last_stats = []

    def get_last_stats(self) -> list[dict[str, float]]:
        """Return stats dicts collected during the most recent forward pass."""
        return list(self._last_stats)

    def trainable_parameter_count(self) -> int:
        """Return total number of trainable parameters in the grafted modules."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass through the frozen LLM with grafted hooks."""
        self._captured_embed = None
        self._captured_layers = [None] * self.num_layers
        self._last_stats = []
        try:
            return self.base_model(*args, **kwargs)
        finally:
            self._captured_embed = None
            self._captured_layers = [None] * self.num_layers

    @torch.no_grad()
    def generate(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate autoregressive generation to base_model (hooks stay active)."""
        for pl in self.pulse_layers:
            pl.reset_fast_weights()
        return self.base_model.generate(*args, **kwargs)
