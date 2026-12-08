"""CPU and ROCm GPU tests for randomly scattered pulse nodes and BLOCK_N=32 Triton kernel."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hybrid_llm import HybridPulseLLM
from scattered_pulse import SCATTERED_MODES, ScatteredHybridLLM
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


def test_scattered_modes_zero_init_and_causality_cpu() -> None:
    """Verify zero-init identity, causality (incl. cross-layer fibers), and gradient flow."""
    x = torch.randint(0, 128, (2, 14))
    targets = torch.randint(0, 128, (2, 14))
    base = HybridPulseLLM(_tiny_llama(seed=1), mode="baseline_frozen")
    with torch.no_grad():
        ref_logits = base(x).logits

    for mode in SCATTERED_MODES:
        wrapped = ScatteredHybridLLM(_tiny_llama(seed=1), mode=mode, seed=42)
        with torch.no_grad():
            assert torch.allclose(wrapped(x).logits, ref_logits, atol=1e-6), f"{mode} broke zero-init"

        # Verify gradient flow across 2 optimizer steps
        opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=1e-2)
        wrapped.train()
        for step in range(2):
            opt.zero_grad()
            logits = wrapped(x).logits
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            loss.backward()
            if step == 1:
                grads = [p.grad for p in wrapped.parameters() if p.requires_grad]
                assert all(g is not None and torch.isfinite(g).all() for g in grads)
                assert sum(float(g.abs().sum().item()) for g in grads if g is not None) > 0.0
            opt.step()

        # Verify strict autoregressive causality (perturbing t >= 5 leaves 0..4 exact)
        wrapped.eval()
        x_fut = x.clone()
        x_fut[:, 5:] = (x_fut[:, 5:] + 11) % 128
        with torch.no_grad():
            o1 = wrapped(x).logits[:, :5]
            o2 = wrapped(x_fut).logits[:, :5]
        assert float((o1 - o2).abs().max().item()) == 0.0, f"{mode} leaked future tokens"
        wrapped.remove_hooks()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_triton_block32_matches_pytorch() -> None:
    """Verify N=13 (padded to BLOCK_N=32) matches PyTorch reference on fwd + all 7 grads."""
    torch.manual_seed(13)
    device = torch.device("cuda:0")
    bsz, seq_len, n_groups, n_neurons = 4, 24, 1, 13

    ref_vars = [
        (torch.randn(bsz, seq_len, n_groups, n_neurons, device=device) * 0.7).detach().requires_grad_(True),
        (torch.randn(n_groups, n_neurons, n_neurons, device=device) * 0.05).detach().requires_grad_(True),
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
