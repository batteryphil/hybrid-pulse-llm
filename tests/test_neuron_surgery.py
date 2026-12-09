"""CPU unit tests for lazy SwiGLU MLP neuron profiling and physical pruning (`neuron_surgery.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuron_surgery import (
    load_pruned_model_from_checkpoint,
    physically_prune_mlp_neurons,
    profile_mlp_neurons,
    save_pruned_checkpoint,
    select_pruned_neurons,
)


def _tiny_llama(seed: int = 7) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def test_profile_detects_synthetic_lazy_neurons() -> None:
    model = _tiny_llama(seed=11)
    lazy_idx = torch.tensor([2, 9, 17, 25, 33, 41, 49, 58], dtype=torch.long)
    with torch.no_grad():
        mlp1 = model.model.layers[1].mlp
        mlp1.gate_proj.weight[lazy_idx] = 0.0
        mlp1.down_proj.weight[:, lazy_idx] = 0.0

    calib = torch.randint(0, 128, (6, 16), dtype=torch.long)
    profile = profile_mlp_neurons(model, calib, torch.device("cpu"), batch_size=3)

    assert profile["total_tokens"] == 6 * 16
    assert tuple(profile["contribution_rms"].shape) == (4, 64)
    assert torch.all(profile["contribution_rms"][1, lazy_idx] == 0.0)
    assert float(profile["near_zero_frac"][1, lazy_idx].min().item()) == 1.0

    # Global pruning of 8 / (4 * 64) = 8 neurons must select all 8 zeroed neurons in layer 1
    keep_g, prune_g = select_pruned_neurons(
        profile, prune_fraction=8.0 / 256.0, mode="global", min_keep_per_layer=16
    )
    assert torch.equal(prune_g[1], lazy_idx)
    assert all(len(p) == 0 for li, p in enumerate(prune_g) if li != 1)
    assert len(keep_g[1]) == 56

    # Uniform pruning of 8 / 64 = 12.5% per layer must select the exact 8 zeroed neurons in layer 1
    keep_u, prune_u = select_pruned_neurons(
        profile, prune_fraction=0.125, mode="uniform", min_keep_per_layer=16
    )
    assert torch.equal(prune_u[1], lazy_idx)
    assert all(len(k) == 56 for k in keep_u)


def test_physical_pruning_lossless_on_zero_neurons_and_roundtrip(tmp_path: Path) -> None:
    model = _tiny_llama(seed=19)
    lazy_idx = torch.tensor([0, 5, 12, 18, 27, 36, 44, 60], dtype=torch.long)
    with torch.no_grad():
        mlp2 = model.model.layers[2].mlp
        mlp2.up_proj.weight[lazy_idx] = 0.0
        mlp2.down_proj.weight[:, lazy_idx] = 0.0

    base_params = sum(p.numel() for p in model.parameters())
    calib = torch.randint(0, 128, (4, 16), dtype=torch.long)
    profile = profile_mlp_neurons(model, calib, torch.device("cpu"), batch_size=2)
    keep_idx, prune_idx = select_pruned_neurons(
        profile, prune_fraction=8.0 / 256.0, mode="global", min_keep_per_layer=16
    )

    pruned = physically_prune_mlp_neurons(model, keep_idx, in_place=False)
    pruned_params = sum(p.numel() for p in pruned.parameters())
    assert base_params - pruned_params == 8 * 3 * 32
    assert pruned.model.layers[2].mlp.gate_proj.out_features == 56
    assert pruned.model.layers[2].mlp.down_proj.in_features == 56
    assert pruned.pruned_mlp_widths == [64, 64, 56, 64]

    x = torch.randint(0, 128, (2, 12), dtype=torch.long)
    with torch.no_grad():
        logits_intact = model(x).logits
        logits_pruned = pruned(x).logits
    assert torch.allclose(logits_intact, logits_pruned, atol=1e-6, rtol=1e-6)

    # Save checkpoint & verify load + prune reproduction
    ckpt = tmp_path / "pruned_step1.pt"
    model_dir = tmp_path / "tiny_llama_hf"
    model.save_pretrained(model_dir)
    save_pruned_checkpoint(
        ckpt,
        model_id=str(model_dir),
        keep_indices=keep_idx,
        prune_indices=prune_idx,
        profile=profile,
        metadata={"mode": "global", "prune_fraction": 8.0 / 256.0},
    )
    loaded, payload = load_pruned_model_from_checkpoint(ckpt, torch.device("cpu"), dtype=torch.float32)
    assert payload["metadata"]["mode"] == "global"
    with torch.no_grad():
        assert torch.allclose(loaded(x).logits, logits_pruned, atol=1e-6, rtol=1e-6)
