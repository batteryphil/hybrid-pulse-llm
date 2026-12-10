"""Streaming-State & Algorithmic State-Tracking ISO-Parameter Model Suite.

Tests frozen HuggingFaceTB/SmolLM2-135M with 4 strictly parameter-matched adapters
(with `StreamingBioLIFLM` intentionally given the FEWEST parameters):
1. `ChunkedKVLoRALM` (`rank=10`, 3,052,800 params): Standard stateless all-30L LoRA baseline.
2. `IsoDiagSSMLM` (`k_ssm=48`, 2,509,950 params): Mamba/RG-LRU-style positive-decay diagonal SSM.
3. `IsoDenseGRULM` (`k_gru=56`, 2,528,910 params): Full dense continuous `nn.GRU` control.
4. `StreamingBioLIFLM` (`nodes=64`, 2,392,350 params): Triton-fused Bipolar `{-1, 0, +1}` E/I LIF
   with multi-scale slow membrane spectrum `[0.90, 0.995]` and full-gain Dale's-law recurrence.

All 4 expose:
- `forward(input_ids, attention_mask=None)` (full-window attention + continuous adapter)
- `forward_chunked_kv(input_ids, chunk_size=64)` (hard KV-cache wipe every `chunk_size` tokens
  across transformer layers, while stateful adapters bridge continuously across chunk boundaries)
- `forward_streaming_step(chunk_ids, states=None)` -> `(logits, next_states)` (exact online loop)
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from awakened_connectome import (
    IsoLoRALM,
    _init_ei_sparse_masks,
    _prepare_llama_inputs,
    _run_tf_layer,
)
from global_connectome_pulse import ConnectomeLayerNodes, _causal_delay_mix
from triton_stable_bipolar_kernel import (
    stable_bipolar_lif,
    stable_bipolar_lif_infer_stateful,
    stable_bipolar_lif_reference,
)


def _split_chunk_grid(input_ids: torch.Tensor, chunk_size: int) -> tuple[torch.Tensor | None, torch.Tensor | None, int, int]:
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    n_full = seq_len // chunk_size
    full_len = n_full * chunk_size
    full_chunks = input_ids[:, :full_len].reshape(bsz * n_full, chunk_size) if n_full > 0 else None
    tail = input_ids[:, full_len:] if full_len < seq_len else None
    return full_chunks, tail, bsz, n_full


def _run_chunked_tf_layer(
    layer: nn.Module,
    h_seq: torch.Tensor,
    chunk_size: int,
    full_meta: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    tail_meta: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    n_full: int,
    use_ckpt: bool = False,
) -> torch.Tensor:
    """Apply `layer` independently inside each `chunk_size` window (exact KV eviction)."""
    bsz, seq_len, d_model = int(h_seq.shape[0]), int(h_seq.shape[1]), int(h_seq.shape[2])
    parts: list[torch.Tensor] = []
    full_len = n_full * chunk_size
    if n_full > 0 and full_meta is not None:
        cm, pe, pids = full_meta
        hc = h_seq[:, :full_len, :].reshape(bsz * n_full, chunk_size, d_model)
        hc_out = _run_tf_layer(layer, hc, cm, pe, pids, use_ckpt=use_ckpt and hc.requires_grad)
        parts.append(hc_out.reshape(bsz, full_len, d_model))
    if full_len < seq_len and tail_meta is not None:
        cm, pe, pids = tail_meta
        ht = h_seq[:, full_len:, :]
        ht_out = _run_tf_layer(layer, ht, cm, pe, pids, use_ckpt=use_ckpt and ht.requires_grad)
        parts.append(ht_out)
    return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]


def _prepare_chunked_llama_inputs(
    base_model: nn.Module,
    input_ids: torch.Tensor,
    chunk_size: int,
) -> tuple[
    torch.Tensor,
    int,
    tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None,
]:
    full_chunks, tail, bsz, n_full = _split_chunk_grid(input_ids, chunk_size)
    emb_parts: list[torch.Tensor] = []
    full_meta = None
    tail_meta = None
    if full_chunks is not None:
        emb_f, cm_f, pe_f, pid_f = _prepare_llama_inputs(base_model, full_chunks, None)
        emb_parts.append(emb_f.reshape(bsz, n_full * chunk_size, -1))
        full_meta = (cm_f, pe_f, pid_f)
    if tail is not None:
        emb_t, cm_t, pe_t, pid_t = _prepare_llama_inputs(base_model, tail, None)
        emb_parts.append(emb_t)
        tail_meta = (cm_t, pe_t, pid_t)
    h0 = torch.cat(emb_parts, dim=1) if len(emb_parts) > 1 else emb_parts[0]
    return h0, n_full, full_meta, tail_meta


# ---------------------------------------------------------------------------
# 1. ChunkedKVLoRALM (Stateless LoRA Control)
# ---------------------------------------------------------------------------

class ChunkedKVLoRALM(IsoLoRALM):
    """Standard LoRA over all 30 layers with stateless chunked-KV & streaming API."""

    def forward_chunked_kv(self, input_ids: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        h, n_full, full_meta, tail_meta = _prepare_chunked_llama_inputs(self.base_model, input_ids, chunk_size)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for l in range(self.num_layers):
            h = _run_chunked_tf_layer(layers[l], h, chunk_size, full_meta, tail_meta, n_full, use_ckpt=use_ckpt)
        h = self.base_model.model.norm(h)  # type: ignore[attr-defined]
        return self.base_model.lm_head(h)  # type: ignore[attr-defined]

    def forward_streaming_step(
        self,
        chunk_ids: torch.Tensor,
        states: list[Any] | None = None,
    ) -> tuple[torch.Tensor, None]:
        del states
        logits = self.base_model(input_ids=chunk_ids, attention_mask=None, use_cache=False).logits
        return logits, None


# ---------------------------------------------------------------------------
# 2. IsoDiagSSMLM (Positive-Decay Diagonal SSM Control, Mamba/RG-LRU style)
# ---------------------------------------------------------------------------

class DiagSSMAdapter(nn.Module):
    """Per-layer linear positive-decay diagonal SSM with exact parallel Conv1d execution."""

    def __init__(self, d_model: int, k_ssm: int = 48, gate_init: float = 1.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.k_ssm = int(k_ssm)
        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, 2 * k_ssm, bias=True)
        nn.init.kaiming_normal_(self.w_in.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w_in.bias)

        decays = torch.linspace(0.90, 0.995, k_ssm, dtype=torch.float32)
        self.a_logit = nn.Parameter(torch.logit(decays))
        self.w_out = nn.Linear(k_ssm, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.scale = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float] | None]:
        bsz, seq_len, _ = h.shape
        x_f = h.float()
        ug = self.w_in(self.norm(x_f))
        u_raw, g_raw = ug.chunk(2, dim=-1)
        u = F.silu(u_raw)
        gate = torch.sigmoid(g_raw)

        a = torch.sigmoid(self.a_logit)  # (K,) in (0, 1)
        b = u * torch.sqrt((1.0 - a * a).clamp_min(1e-6)).view(1, 1, -1)  # (B, T, K)

        if seq_len == 1:
            prev = init_state if init_state is not None else torch.zeros(bsz, self.k_ssm, device=h.device, dtype=torch.float32)
            h_seq = (prev * a.view(1, -1)).unsqueeze(1) + b
        else:
            pows = torch.arange(seq_len - 1, -1, -1, device=h.device, dtype=torch.float32)
            kern = (a.unsqueeze(1) ** pows.unsqueeze(0)).unsqueeze(1)  # (K, 1, T)
            b_t = b.transpose(1, 2)  # (B, K, T)
            b_pad = F.pad(b_t, (seq_len - 1, 0))
            conv_out = F.conv1d(b_pad, kern, groups=self.k_ssm)  # (B, K, T)
            if init_state is not None:
                init_pows = torch.arange(1, seq_len + 1, device=h.device, dtype=torch.float32)
                conv_out = conv_out + init_state.unsqueeze(-1) * (a.unsqueeze(1) ** init_pows.unsqueeze(0)).unsqueeze(0)
            h_seq = conv_out.transpose(1, 2)  # (B, T, K)

        next_st = h_seq[:, -1, :].detach() if return_state else None
        y = h_seq * gate
        delta = self.scale * self.w_out(y)
        out = h + delta.to(h.dtype)

        st: dict[str, float] | None = None
        if return_stats:
            st = {
                "fire_rate": 1.0,
                "sparsity": 0.0,
                "rel_delta_norm": float((delta.detach().norm() / (x_f.norm() + 1e-8)).item()),
            }
        return out, next_st, st


class IsoDiagSSMLM(nn.Module):
    """Frozen LLM with per-layer Positive-Decay Diagonal SSM adapters."""

    def __init__(
        self,
        base_model: nn.Module,
        k_ssm: int = 48,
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
        self.k_ssm = int(k_ssm)
        self.gate_init = float(gate_init)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.adapters = nn.ModuleList(
            [DiagSSMAdapter(self.d_model, k_ssm=self.k_ssm, gate_init=self.gate_init) for _ in range(self.num_layers)]
        )
        self._collect_stats = False
        self._last_stats: list[dict[str, float]] = []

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

    def reset_states(self) -> None:
        return None

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> SimpleNamespace:
        del kwargs
        h, cm, pe, pids = _prepare_llama_inputs(self.base_model, input_ids, attention_mask)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_tf_layer(layers[l], h, cm, pe, pids, use_ckpt=use_ckpt and h.requires_grad)
            h, _, st = self.adapters[l](h, init_state=None, return_state=False, return_stats=self._collect_stats)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        logits = self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]
        return SimpleNamespace(logits=logits)

    def forward_chunked_kv(self, input_ids: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        h, n_full, full_meta, tail_meta = _prepare_chunked_llama_inputs(self.base_model, input_ids, chunk_size)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_chunked_tf_layer(layers[l], h, chunk_size, full_meta, tail_meta, n_full, use_ckpt=use_ckpt)
            h, _, st = self.adapters[l](h, init_state=None, return_state=False, return_stats=self._collect_stats)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        return self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]

    def forward_streaming_step(
        self,
        chunk_ids: torch.Tensor,
        states: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        h, cm, pe, pids = _prepare_llama_inputs(self.base_model, chunk_ids, None)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        next_states: list[torch.Tensor | None] = []
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_tf_layer(layers[l], h, cm, pe, pids, use_ckpt=False)
            in_st = states[l] if states is not None else None
            h, nxt, st = self.adapters[l](h, init_state=in_st, return_state=True, return_stats=self._collect_stats)
            next_states.append(nxt)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        logits = self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]
        return logits, next_states

    def adapter_state_dict(self) -> dict[str, Any]:
        return {"k_ssm": self.k_ssm, "adapters": {k: v.cpu() for k, v in self.adapters.state_dict().items()}}

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        tgt = torch.device(device) if device is not None else self.adapters[0].a_logit.device
        self.adapters.load_state_dict({k: v.to(device=tgt) for k, v in state["adapters"].items()}, strict=True)


# ---------------------------------------------------------------------------
# 3. IsoDenseGRULM (Dense Continuous GRU Control)
# ---------------------------------------------------------------------------

class DenseGRUAdapter(nn.Module):
    """Per-layer dense continuous GRU residual adapter."""

    def __init__(self, d_model: int, k_gru: int = 56, gate_init: float = 1.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.k_gru = int(k_gru)
        self.norm = nn.RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, k_gru, bias=True)
        nn.init.kaiming_normal_(self.w_in.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w_in.bias)
        self.gru = nn.GRU(k_gru, k_gru, batch_first=True)
        self.w_out = nn.Linear(k_gru, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)
        self.scale = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float] | None]:
        x_f = h.float()
        u = self.w_in(self.norm(x_f))
        y, next_h = self.gru(u, init_state)
        delta = self.scale * self.w_out(y)
        out = h + delta.to(h.dtype)
        st: dict[str, float] | None = None
        if return_stats:
            st = {
                "fire_rate": 1.0,
                "sparsity": 0.0,
                "rel_delta_norm": float((delta.detach().norm() / (x_f.norm() + 1e-8)).item()),
            }
        return out, (next_h.detach() if return_state else None), st


class IsoDenseGRULM(nn.Module):
    """Frozen LLM with per-layer Dense Continuous GRU adapters."""

    def __init__(
        self,
        base_model: nn.Module,
        k_gru: int = 56,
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
        self.k_gru = int(k_gru)
        self.gate_init = float(gate_init)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.adapters = nn.ModuleList(
            [DenseGRUAdapter(self.d_model, k_gru=self.k_gru, gate_init=self.gate_init) for _ in range(self.num_layers)]
        )
        self._collect_stats = False
        self._last_stats: list[dict[str, float]] = []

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

    def reset_states(self) -> None:
        return None

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> SimpleNamespace:
        del kwargs
        h, cm, pe, pids = _prepare_llama_inputs(self.base_model, input_ids, attention_mask)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_tf_layer(layers[l], h, cm, pe, pids, use_ckpt=use_ckpt and h.requires_grad)
            h, _, st = self.adapters[l](h, init_state=None, return_state=False, return_stats=self._collect_stats)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        logits = self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]
        return SimpleNamespace(logits=logits)

    def forward_chunked_kv(self, input_ids: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        h, n_full, full_meta, tail_meta = _prepare_chunked_llama_inputs(self.base_model, input_ids, chunk_size)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_chunked_tf_layer(layers[l], h, chunk_size, full_meta, tail_meta, n_full, use_ckpt=use_ckpt)
            h, _, st = self.adapters[l](h, init_state=None, return_state=False, return_stats=self._collect_stats)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        return self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]

    def forward_streaming_step(
        self,
        chunk_ids: torch.Tensor,
        states: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        h, cm, pe, pids = _prepare_llama_inputs(self.base_model, chunk_ids, None)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        next_states: list[torch.Tensor | None] = []
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_tf_layer(layers[l], h, cm, pe, pids, use_ckpt=False)
            in_st = states[l] if states is not None else None
            h, nxt, st = self.adapters[l](h, init_state=in_st, return_state=True, return_stats=self._collect_stats)
            next_states.append(nxt)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        logits = self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]
        return logits, next_states

    def adapter_state_dict(self) -> dict[str, Any]:
        return {"k_gru": self.k_gru, "adapters": {k: v.cpu() for k, v in self.adapters.state_dict().items()}}

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        tgt = torch.device(device) if device is not None else self.adapters[0].scale.device
        self.adapters.load_state_dict({k: v.to(device=tgt) for k, v in state["adapters"].items()}, strict=True)


# ---------------------------------------------------------------------------
# 4. StreamingBioLIFLM (Sparse 1.58-bit Bipolar E/I LIF with Multi-Scale Spectrum)
# ---------------------------------------------------------------------------

class StreamingBioLIFLM(nn.Module):
    """Frozen LLM with sparse Bipolar E/I LIF nodes tuned for long-horizon state & streaming."""

    def __init__(
        self,
        base_model: nn.Module,
        nodes_per_layer: int = 64,
        rec_sparsity_p: float = 0.25,
        excitatory_ratio: float = 0.80,
        inhib_gain: float = 1.2,
        rec_scale: float = 1.20,
        n_delays: int = 4,
        gate_init: float = 1.0,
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
        self.rec_sparsity_p = float(rec_sparsity_p)
        self.excitatory_ratio = float(excitatory_ratio)
        self.inhib_gain = float(inhib_gain)
        self.rec_scale = float(rec_scale)
        self.n_delays = int(n_delays)
        self.gate_init = float(gate_init)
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

        slow_spectrum = torch.logit(torch.linspace(0.90, 0.995, self.nodes_per_layer, dtype=torch.float32)).unsqueeze(0)
        nodes: list[ConnectomeLayerNodes] = []
        for _ in range(self.num_layers):
            node = ConnectomeLayerNodes(
                d_model=self.d_model,
                k_nodes=self.nodes_per_layer,
                n_delays=self.n_delays,
                gate_init=self.gate_init,
            )
            with torch.no_grad():
                node.tau_slow_logit.copy_(slow_spectrum)
            nodes.append(node)
        self.layer_nodes = nn.ModuleList(nodes)

        self.eval_wipe_state_at_chunks: bool = False
        self._collect_stats: bool = False
        self._last_stats: list[dict[str, float]] = []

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

    def reset_states(self) -> None:
        for mod in self.layer_nodes:
            mod.reset_state()  # type: ignore[operator]

    def effective_w_rec(self, layer_idx: int) -> torch.Tensor:
        return (
            self.rec_scale
            * torch.sigmoid(self.w_rec_raw[layer_idx])
            * self.rec_mask[layer_idx]
            * self.ei_sign[layer_idx].view(1, -1)
            * self.rec_fan_scale[layer_idx]
        )

    def _run_node(
        self,
        layer_idx: int,
        h_tf: torch.Tensor,
        state: tuple[tuple[torch.Tensor, ...] | None, torch.Tensor | None] | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, ...] | None, torch.Tensor | None] | None, dict[str, float] | None]:
        node: ConnectomeLayerNodes = self.layer_nodes[layer_idx]  # type: ignore[assignment]
        w_rec = self.effective_w_rec(layer_idx)

        if not return_state and state is None:
            h_out, _, st = node.forward_node(
                h_tf,
                w_rec_eff=w_rec,
                ei_sign_local=self.ei_sign[layer_idx],
                n_exc=self.n_exc_per_layer,
                n_inh=self.n_inh_per_layer,
                carry_state=False,
                use_triton=self.use_triton,
                return_stats=self._collect_stats,
            )
            return h_out, None, st

        # Streaming state mode: carries BOTH 6-tuple LIF membrane/history state AND (n_delays - 1) input tail
        h_f = h_tf.float()
        u_raw = node.w_in(node.norm(h_f))
        lif_st = state[0] if state is not None else None
        u_tail_prev = state[1] if state is not None else None

        tail_len = max(0, self.n_delays - 1)
        if tail_len > 0:
            if u_tail_prev is not None:
                u_cat = torch.cat([u_tail_prev.to(device=u_raw.device, dtype=u_raw.dtype), u_raw], dim=1)
                u_in = _causal_delay_mix(u_cat, node.in_delay_logits, self.n_delays)[:, tail_len:, :]
            else:
                u_in = _causal_delay_mix(u_raw, node.in_delay_logits, self.n_delays)
            if u_raw.shape[1] >= tail_len:
                new_tail = u_raw[:, -tail_len:, :].detach().clone()
            elif u_tail_prev is not None:
                new_tail = torch.cat([u_tail_prev, u_raw], dim=1)[:, -tail_len:, :].detach().clone()
            else:
                pad_z = torch.zeros(u_raw.shape[0], tail_len - u_raw.shape[1], self.nodes_per_layer, device=u_raw.device, dtype=u_raw.dtype)
                new_tail = torch.cat([pad_z, u_raw], dim=1).detach().clone()
        else:
            u_in = u_raw
            new_tail = None

        u_g = u_in.unsqueeze(2)
        w_rec_g = w_rec.unsqueeze(0)
        decay_fast = torch.sigmoid(node.tau_fast_logit)
        decay_slow = torch.sigmoid(node.tau_slow_logit)
        thresh = torch.clamp(node.v_thresh, min=0.20)
        alpha = F.softmax(node.rec_delay_logits, dim=1)
        beta_slow = 0.5 * torch.sigmoid(node.slow_mix_logit)
        triton_active = bool(self.use_triton and h_tf.is_cuda)

        if not torch.is_grad_enabled():
            p_raw, next_lif = stable_bipolar_lif_infer_stateful(
                u_g, w_rec_g, decay_fast, decay_slow, thresh, alpha, beta_slow, init_state=lif_st, use_triton=triton_active
            )
        else:
            p_raw, next_lif = stable_bipolar_lif_reference(
                u_g,
                w_rec_g,
                decay_fast,
                decay_slow,
                thresh,
                alpha,
                beta_slow,
                init_state=lif_st,  # type: ignore[arg-type]
                return_state=True,
            )
            next_lif = tuple(t.detach() for t in next_lif)  # type: ignore[assignment]

        p = p_raw.squeeze(2)
        delta = node.gate * node.w_out(p)
        out = h_tf + delta.to(h_tf.dtype)

        st: dict[str, float] | None = None
        if self._collect_stats:
            active = (p.detach() != 0.0).float()
            fr = float(active.mean().item())
            st = {
                "fire_rate": fr,
                "sparsity": 1.0 - fr,
                "rel_delta_norm": float((delta.detach().norm() / (h_f.norm() + 1e-8)).item()),
            }
        return out, (next_lif, new_tail), st

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> SimpleNamespace:
        del kwargs
        h, cm, pe, pids = _prepare_llama_inputs(self.base_model, input_ids, attention_mask)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_tf_layer(layers[l], h, cm, pe, pids, use_ckpt=use_ckpt and h.requires_grad)
            h, _, st = self._run_node(l, h, state=None, return_state=False)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        logits = self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]
        return SimpleNamespace(logits=logits)

    def forward_chunked_kv(self, input_ids: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        h, n_full, full_meta, tail_meta = _prepare_chunked_llama_inputs(self.base_model, input_ids, chunk_size)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        stats: list[dict[str, float]] = []
        bsz, seq_len, d_model = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
        full_len = n_full * chunk_size

        for l in range(self.num_layers):
            h = _run_chunked_tf_layer(layers[l], h, chunk_size, full_meta, tail_meta, n_full, use_ckpt=use_ckpt)
            if not self.eval_wipe_state_at_chunks:
                h, _, st = self._run_node(l, h, state=None, return_state=False)
                if st is not None:
                    stats.append(st)
            else:
                parts: list[torch.Tensor] = []
                if n_full > 0:
                    hc = h[:, :full_len, :].reshape(bsz * n_full, chunk_size, d_model)
                    hc_o, _, st_f = self._run_node(l, hc, state=None, return_state=False)
                    parts.append(hc_o.reshape(bsz, full_len, d_model))
                    if st_f is not None:
                        stats.append(st_f)
                if full_len < seq_len:
                    ht = h[:, full_len:, :]
                    ht_o, _, _ = self._run_node(l, ht, state=None, return_state=False)
                    parts.append(ht_o)
                h = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

        if self._collect_stats:
            self._last_stats = stats
        return self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]

    def forward_streaming_step(
        self,
        chunk_ids: torch.Tensor,
        states: list[Any] | None = None,
    ) -> tuple[torch.Tensor, list[Any]]:
        h, cm, pe, pids = _prepare_llama_inputs(self.base_model, chunk_ids, None)
        layers = self.base_model.model.layers  # type: ignore[attr-defined]
        next_states: list[Any] = []
        stats: list[dict[str, float]] = []
        for l in range(self.num_layers):
            h = _run_tf_layer(layers[l], h, cm, pe, pids, use_ckpt=False)
            in_st = states[l] if states is not None else None
            h, nxt, st = self._run_node(l, h, state=in_st, return_state=True)
            next_states.append(nxt)
            if st is not None:
                stats.append(st)
        if self._collect_stats:
            self._last_stats = stats
        logits = self.base_model.lm_head(self.base_model.model.norm(h))  # type: ignore[attr-defined]
        return logits, next_states

    def adapter_state_dict(self) -> dict[str, Any]:
        return {
            "nodes_per_layer": self.nodes_per_layer,
            "w_rec_raw": self.w_rec_raw.detach().cpu(),
            "layer_nodes": {k: v.cpu() for k, v in self.layer_nodes.state_dict().items()},
        }

    def load_adapter_state_dict(self, state: dict[str, Any], device: torch.device | str | None = None) -> None:
        tgt = torch.device(device) if device is not None else self.w_rec_raw.device
        with torch.no_grad():
            self.w_rec_raw.copy_(state["w_rec_raw"].to(device=tgt, dtype=self.w_rec_raw.dtype))
            self.layer_nodes.load_state_dict({k: v.to(device=tgt) for k, v in state["layer_nodes"].items()}, strict=True)
