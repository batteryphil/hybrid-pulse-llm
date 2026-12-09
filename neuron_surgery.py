"""Profiling and physically pruning lazy SwiGLU MLP neurons in HuggingFace causal LMs."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


class EvalCompatWrapper(nn.Module):
    """Compatibility wrapper exposing a stable eval/stats interface."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def set_collect_stats(self, enabled: bool) -> None:
        del enabled

    def get_last_stats(self) -> list[dict[str, float]]:
        return []

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)


@torch.no_grad()
def profile_mlp_neurons(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
    near_zero_eps: float = 0.05,
) -> dict[str, Any]:
    """Profile per-neuron activation statistics across all MLP layers."""
    layers = model.model.layers
    num_layers = len(layers)
    inter_size = int(layers[0].mlp.down_proj.in_features)

    act_sq_sum = torch.zeros(num_layers, inter_size, dtype=torch.float32, device=device)
    act_abs_sum = torch.zeros(num_layers, inter_size, dtype=torch.float32, device=device)
    act_sum = torch.zeros(num_layers, inter_size, dtype=torch.float32, device=device)
    near_zero_count = torch.zeros(num_layers, inter_size, dtype=torch.float32, device=device)
    total_tokens = 0

    handles = []

    def _make_hook(l_idx: int):
        def hook(module, args):
            z = args[0].detach().float().reshape(-1, inter_size)
            act_sq_sum[l_idx] += (z * z).sum(dim=0)
            act_abs_sum[l_idx] += z.abs().sum(dim=0)
            act_sum[l_idx] += z.sum(dim=0)
            near_zero_count[l_idx] += (z.abs() < near_zero_eps).float().sum(dim=0)
        return hook

    for l_idx, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_hook(l_idx)))

    try:
        model.eval()
        n_chunks = int(calib_chunks.shape[0])
        for start in range(0, n_chunks, batch_size):
            batch = calib_chunks[start:start + batch_size].to(device)
            model(batch)
            total_tokens += int(batch.shape[0] * batch.shape[1])
    finally:
        for h in handles:
            h.remove()

    down_col_norm = torch.stack(
        [layer.mlp.down_proj.weight.detach().float().norm(dim=0).cpu() for layer in layers],
        dim=0,
    )
    denom = max(float(total_tokens), 1.0)
    act_rms = torch.sqrt((act_sq_sum.cpu() / denom).clamp_min(0.0))
    contribution_rms = act_rms * down_col_norm
    mean_abs_act = act_abs_sum.cpu() / denom
    mean_act = act_sum.cpu() / denom
    std_act = torch.sqrt(((act_sq_sum.cpu() / denom) - mean_act * mean_act).clamp_min(0.0))
    near_zero_frac = near_zero_count.cpu() / denom

    per_layer_summary = []
    for l in range(num_layers):
        contrib = contribution_rms[l]
        nz = near_zero_frac[l]
        frac_gt90pct_zero = float((contrib <= torch.quantile(contrib, 0.10)).float().mean()) if contrib.numel() > 1 else 0.0
        # simpler: fraction of neurons below p10 threshold
        q10 = float(torch.quantile(contrib, 0.10))
        q90 = float(torch.quantile(contrib, 0.90))
        frac_gt90pct_zero = float((nz > 0.90).float().mean())
        frac_gt80pct_zero = float((nz > 0.80).float().mean())
        per_layer_summary.append({
            "layer": l,
            "inter_size": inter_size,
            "contrib_p10": q10,
            "contrib_median": float(torch.median(contrib)),
            "contrib_mean": float(contrib.mean()),
            "contrib_p90": q90,
            "near_zero_mean": float(nz.mean()),
            "frac_gt90pct_zero": frac_gt90pct_zero,
            "frac_gt80pct_zero": frac_gt80pct_zero,
        })

    return {
        "num_layers": num_layers,
        "inter_size": inter_size,
        "total_neurons": num_layers * inter_size,
        "total_tokens": total_tokens,
        "contribution_rms": contribution_rms,
        "act_rms": act_rms,
        "down_col_norm": down_col_norm,
        "mean_abs_act": mean_abs_act,
        "std_act": std_act,
        "near_zero_frac": near_zero_frac,
        "per_layer_summary": per_layer_summary,
    }


def select_pruned_neurons(
    profile: dict[str, Any],
    prune_fraction: float,
    mode: str = "global",
    metric: str = "contribution_rms",
    min_keep_per_layer: int = 64,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Select neurons to prune from a profiling result."""
    if not (0.0 <= prune_fraction < 1.0):
        raise ValueError(f"prune_fraction must be in [0.0, 1.0), got {prune_fraction}")
    if mode not in ("global", "uniform"):
        raise ValueError(f"mode must be 'global' or 'uniform', got {mode!r}")

    num_layers = int(profile["num_layers"])
    inter_size = int(profile["inter_size"])
    score_mat = profile[metric].float().clone()

    if prune_fraction == 0.0:
        keep_indices = [torch.arange(inter_size, dtype=torch.long) for _ in range(num_layers)]
        prune_indices = [torch.empty(0, dtype=torch.long) for _ in range(num_layers)]
        return keep_indices, prune_indices

    if mode == "uniform":
        keep_indices = []
        prune_indices = []
        for l in range(num_layers):
            n_prune = min(inter_size - min_keep_per_layer, max(0, int(round(inter_size * prune_fraction))))
            sorted_idx = torch.argsort(score_mat[l], descending=False)
            prune_idx = sorted_idx[:n_prune].sort().values
            keep_idx = sorted_idx[n_prune:].sort().values
            keep_indices.append(keep_idx)
            prune_indices.append(prune_idx)
        return keep_indices, prune_indices

    target_total_prune = min(
        num_layers * (inter_size - min_keep_per_layer),
        max(0, int(round(num_layers * inter_size * prune_fraction))),
    )
    flat_scores = score_mat.reshape(-1)
    flat_order = torch.argsort(flat_scores, descending=False)

    keep_counts = [inter_size] * num_layers
    pruned_mask = torch.zeros(num_layers, inter_size, dtype=torch.bool)
    pruned_total = 0
    for flat_idx in flat_order.tolist():
        l = flat_idx // inter_size
        j = flat_idx % inter_size
        if keep_counts[l] <= min_keep_per_layer:
            continue
        pruned_mask[l, j] = True
        keep_counts[l] -= 1
        pruned_total += 1
        if pruned_total >= target_total_prune:
            break

    keep_indices = []
    prune_indices = []
    for l in range(num_layers):
        prune_idx = torch.nonzero(pruned_mask[l], as_tuple=False).flatten().sort().values
        keep_idx = torch.nonzero(~pruned_mask[l], as_tuple=False).flatten().sort().values
        keep_indices.append(keep_idx)
        prune_indices.append(prune_idx)
    return keep_indices, prune_indices


def _clone_linear_subset(proj: nn.Linear, keep: torch.Tensor, dim: int) -> nn.Linear:
    """Clone an nn.Linear restricted to a subset of rows (dim=0) or columns (dim=1)."""
    keep_dev = keep.to(proj.weight.device)
    new_proj = nn.Linear(
        proj.in_features if dim == 0 else len(keep),
        len(keep) if dim == 0 else proj.out_features,
        bias=(proj.bias is not None),
        device=proj.weight.device,
        dtype=proj.weight.dtype,
    )
    if dim == 0:
        new_proj.weight.data = proj.weight.data[keep_dev].clone()
        if proj.bias is not None:
            new_proj.bias.data = proj.bias.data[keep_dev].clone()
    else:
        new_proj.weight.data = proj.weight.data[:, keep_dev].clone()
        if proj.bias is not None:
            new_proj.bias.data = proj.bias.data.clone()
    new_proj.requires_grad_(proj.weight.requires_grad)
    return new_proj


def physically_prune_mlp_neurons(
    model: nn.Module,
    keep_indices: list[torch.Tensor],
    in_place: bool = False,
) -> nn.Module:
    """Physically prune MLP neurons by replacing gate/up/down projections."""
    m = model if in_place else copy.deepcopy(model)
    layers = m.model.layers
    for l_idx, layer in enumerate(layers):
        mlp = layer.mlp
        keep = keep_indices[l_idx]
        mlp.gate_proj = _clone_linear_subset(mlp.gate_proj, keep, dim=0)
        mlp.up_proj = _clone_linear_subset(mlp.up_proj, keep, dim=0)
        mlp.down_proj = _clone_linear_subset(mlp.down_proj, keep, dim=1)
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = int(len(keep))
    m.pruned_mlp_widths = [int(len(k)) for k in keep_indices]
    return m


def save_pruned_checkpoint(
    path: Path,
    model_id: str,
    keep_indices: list[torch.Tensor],
    prune_indices: list[torch.Tensor],
    profile: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Save deterministic pruning indices and per-neuron profiling telemetry to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_id": str(model_id),
        "keep_indices": [k.detach().cpu().to(torch.long) for k in keep_indices],
        "prune_indices": [p.detach().cpu().to(torch.long) for p in prune_indices],
        "contribution_rms": profile["contribution_rms"].detach().cpu(),
        "near_zero_frac": profile["near_zero_frac"].detach().cpu(),
        "per_layer_summary": profile["per_layer_summary"],
        "metadata": dict(metadata),
    }
    torch.save(payload, path)


def load_pruned_model_from_checkpoint(
    path: Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct an exact physically pruned CausalLM from a Step-1 pruning checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    base = AutoModelForCausalLM.from_pretrained(payload["model_id"], dtype=dtype, local_files_only=True)
    pruned = physically_prune_mlp_neurons(base, payload["keep_indices"], in_place=True).to(device).eval()
    return pruned, payload
