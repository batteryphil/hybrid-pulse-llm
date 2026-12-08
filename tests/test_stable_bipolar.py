"""CPU and ROCm GPU tests for StableBipolarPulseLayer and Triton kernels."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hybrid_llm import HybridPulseLLM
from pulse_layers import StableBipolarPulseLayer
from triton_stable_bipolar_kernel import (
    stable_bipolar_lif,
    stable_bipolar_lif_reference,
)


def _tiny_llama(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def test_stable_bipolar_zero_init_causality_and_bounds_cpu() -> None:
    """Verify zero-init identity, mixed mode causality, and explosion-proof bounds on CPU."""
    x = torch.randint(0, 128, (2, 16))
    base = HybridPulseLLM(_tiny_llama(seed=1), mode="baseline_frozen")
    with torch.no_grad():
        ref_logits = base(x).logits

    for mode in ("hybrid_interleaved_sparse", "mixed_mlp_and_pulse"):
        wrapped = HybridPulseLLM(
            _tiny_llama(seed=1),
            mode=mode,
            pulse_variant="stable_bipolar",
            gate_init=1.0,
        )
        with torch.no_grad():
            assert torch.allclose(wrapped(x).logits, ref_logits, atol=1e-6)
            for pl in wrapped.pulse_layers:
                assert isinstance(pl, StableBipolarPulseLayer)
                pl.w_out.weight.normal_(std=0.05)
            for ctrl in wrapped.dense_controls:
                ctrl.fc2.weight.normal_(std=0.05)

        x_fut = x.clone()
        x_fut[:, 6:] = (x_fut[:, 6:] + 7) % 128
        with torch.no_grad():
            o1 = wrapped(x).logits[:, :6]
            o2 = wrapped(x_fut).logits[:, :6]
        assert float((o1 - o2).abs().max().item()) == 0.0
        wrapped.remove_hooks()

    # Extreme shock test: input * 100.0 must stay strictly finite and bounded
    torch.manual_seed(3)
    layer = StableBipolarPulseLayer(d_model=32, n_neurons=128, connectivity="all_to_all")
    with torch.no_grad():
        layer.w_in.weight.mul_(5.0)
        layer.w_rec_raw.fill_(1.0)  # hits max clamp 0.35
        layer.w_out.weight.normal_(std=0.1)
    shock = torch.randn(2, 32, 32) * 100.0
    with torch.no_grad():
        out, stats = layer(shock, return_stats=True)
    assert torch.isfinite(out).all()
    assert stats["pos_fire_rate"] > 0.0 and stats["neg_fire_rate"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_stable_bipolar_triton_matches_pytorch() -> None:
    """Verify forward P and all 7 backward gradients match reference on RX 9060 XT."""
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    bsz, seq_len, n_groups, n_neurons = 4, 32, 2, 128

    ref_vars = [
        (torch.randn(bsz, seq_len, n_groups, n_neurons, device=device) * 0.7).detach().requires_grad_(True),
        (torch.randn(n_groups, n_neurons, n_neurons, device=device) * 0.04).detach().requires_grad_(True),
        torch.full((n_groups, n_neurons), 0.75, device=device).requires_grad_(True),
        torch.full((n_groups, n_neurons), 0.96, device=device).requires_grad_(True),
        torch.full((n_groups, n_neurons), 0.65, device=device).requires_grad_(True),
        torch.softmax(torch.randn(n_groups, 4, n_neurons, device=device) * 0.2, dim=1).detach().requires_grad_(True),
        torch.full((n_groups, n_neurons), 0.25, device=device).requires_grad_(True),
    ]
    tri_vars = [v.detach().clone().requires_grad_(True) for v in ref_vars]

    p_ref = stable_bipolar_lif_reference(*ref_vars, bf16_dot=True)
    p_tri = stable_bipolar_lif(*tri_vars, use_triton=True)

    assert torch.allclose(p_tri, p_ref, atol=2e-2, rtol=2e-2)

    grad_w = torch.randn_like(p_ref) / float(p_ref.numel())
    (p_ref * grad_w).sum().backward()
    (p_tri * grad_w).sum().backward()

    names = ["u", "W_rec", "decay_fast", "decay_slow", "thresh", "alpha", "beta_slow"]
    for name, vt, vr in zip(names, tri_vars, ref_vars):
        assert vt.grad is not None and vr.grad is not None
        cos = float(
            torch.nn.functional.cosine_similarity(
                vt.grad.flatten(), vr.grad.flatten(), dim=0
            ).item()
        )
        rel_l2 = float(((vt.grad - vr.grad).norm() / (vr.grad.norm() + 1e-8)).item())
        assert cos > 0.999, f"{name}.grad cos={cos:.6f}, rel_l2={rel_l2:.5f}"
        assert rel_l2 < 1e-2, f"{name}.grad rel_l2={rel_l2:.5f}"
