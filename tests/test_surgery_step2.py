"""CPU unit tests for Step 2 surgical neuron replacement (`surgery_step2_replace.py`)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuron_surgery import physically_prune_mlp_neurons
from surgery_step2_replace import SurgicalReplacedLLM


def _pruned_tiny_llama(seed: int = 5) -> LlamaForCausalLM:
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
    base = LlamaForCausalLM(cfg).eval()
    keep = [torch.arange(54, dtype=torch.long) for _ in range(4)]
    return physically_prune_mlp_neurons(base, keep, in_place=True).eval()


def test_step2_zero_init_causality_and_grad_flow_all_modes() -> None:
    pruned = _pruned_tiny_llama(seed=5)
    x = torch.randint(0, 128, (2, 16))
    x_fut = x.clone()
    x_fut[:, 7:] = (x_fut[:, 7:] + 5) % 128
    with torch.no_grad():
        ref_logits = pruned(x).logits

    modes = [
        ("random_only", 0, 10),
        ("bio_only", 16, 0),
        ("bio_plus_random", 8, 8),
    ]
    for name, k_bio, k_rand in modes:
        model = SurgicalReplacedLLM(
            copy.deepcopy(pruned),
            k_bio=k_bio,
            k_rand=k_rand,
            gate_init=1.0,
            use_triton=False,
            seed=11,
        )
        assert model.trainable_parameter_count() > 0
        # Surviving base weights must remain strictly frozen
        for l_idx, layer in enumerate(model.base_model.model.layers):
            assert not layer.mlp.pruned_mlp.gate_proj.weight.requires_grad, name
            assert not layer.mlp.pruned_mlp.down_proj.weight.requires_grad, name
            assert layer.mlp.pruned_mlp.gate_proj.out_features == 54, f"{name} L{l_idx}"

        with torch.no_grad():
            out0 = model(x).logits
        assert torch.allclose(out0, ref_logits, atol=1e-6), f"zero-init mismatch in {name}"

        # Activate output weights and test strict causality + stats + grad flow
        with torch.no_grad():
            for w in model._mlp_wrappers:
                if w.bio_branch is not None:
                    w.bio_branch.w_out.weight.normal_(0.0, 0.05)
                if w.rand_branch is not None:
                    w.rand_branch.down_proj.weight.normal_(0.0, 0.05)

        model.set_collect_stats(True)
        model.train()
        logits = model(x).logits
        stats = model.get_last_stats()
        assert len(stats) == 4
        if k_bio > 0:
            assert "fire_rate" in stats[0]
        if k_rand > 0:
            assert "rand_rel_delta_norm" in stats[0]
        loss = logits.float().pow(2).mean()
        loss.backward()
        for w in model._mlp_wrappers:
            if w.bio_branch is not None:
                assert w.bio_branch.w_in.weight.grad is not None and torch.isfinite(w.bio_branch.w_in.weight.grad).all()
            if w.rand_branch is not None:
                assert w.rand_branch.gate_proj.weight.grad is not None and torch.isfinite(w.rand_branch.gate_proj.weight.grad).all()

        model.eval()
        model.set_collect_stats(False)
        with torch.no_grad():
            p1 = model(x).logits[:, :7]
            p2 = model(x_fut).logits[:, :7]
        assert float((p1 - p2).abs().max().item()) == 0.0, f"causality violated in {name}"


def test_step2_adapter_state_dict_roundtrip() -> None:
    pruned = _pruned_tiny_llama(seed=9)
    m1 = SurgicalReplacedLLM(copy.deepcopy(pruned), k_bio=8, k_rand=8, use_triton=False, seed=3)
    with torch.no_grad():
        for w in m1._mlp_wrappers:
            w.bio_branch.w_out.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]
            w.rand_branch.down_proj.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]

    m2 = SurgicalReplacedLLM(copy.deepcopy(pruned), k_bio=8, k_rand=8, use_triton=False, seed=99)
    m2.load_adapter_state_dict(m1.adapter_state_dict())

    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        assert torch.allclose(m1(x).logits, m2(x).logits, atol=1e-6)
        assert torch.allclose(m1.forward_passes(x)[1], m2(x).logits, atol=1e-6)
