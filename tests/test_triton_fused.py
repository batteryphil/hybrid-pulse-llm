"""CPU and ROCm GPU tests for FusedNumericalPulseLayer and Triton LIF kernels."""

from __future__ import annotations

import time

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hybrid_llm import HybridPulseLLM, VALID_MODES
from pulse_layers import FusedNumericalPulseLayer, NumericalPulseLayer
from triton_pulse_kernel import fused_pulse_lif, pulse_lif_reference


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
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def test_fused_layer_zero_init_and_causality_cpu() -> None:
    """Verify zero-init identity, Dale's law E/I signs, masks, and causality on CPU."""
    x = torch.randint(0, 128, (2, 12))
    base_model = HybridPulseLLM(_tiny_llama(seed=1), mode="baseline_frozen")
    with torch.no_grad():
        ref_logits = base_model(x).logits

    for mode in VALID_MODES:
        if mode == "baseline_frozen":
            continue
        wrapped = HybridPulseLLM(
            _tiny_llama(seed=1), mode=mode, use_fused=True, gate_init=1.0
        )
        with torch.no_grad():
            logits = wrapped(x).logits
        assert torch.allclose(logits, ref_logits, atol=1e-6), f"{mode} broke zero-init"

        # Check E/I signs and masks on FusedNumericalPulseLayer
        for pl in wrapped.pulse_layers:
            assert isinstance(pl, FusedNumericalPulseLayer)
            w_eff = pl.effective_rec_weights().detach()
            for g in range(pl.n_groups):
                assert torch.all(torch.diag(w_eff[g]) == 0.0)
                assert torch.all(w_eff[g, :, : pl.n_exc_per_group] >= 0.0)
                assert torch.all(w_eff[g, :, pl.n_exc_per_group :] <= 0.0)
                if pl.connectivity == "sparse":
                    dens = float(pl.rec_mask[g].mean().item())
                    assert 0.10 < dens < 0.20
                else:
                    expected = (128 * 127) / (128 * 128)
                    assert float(pl.rec_mask[g].mean().item()) == pytest.approx(expected, rel=1e-6)

        # Activate non-zero output weights and verify strict causality
        with torch.no_grad():
            for pl in wrapped.pulse_layers:
                pl.w_out.weight.normal_(std=0.05)
            for ctrl in wrapped.dense_controls:
                ctrl.fc2.weight.normal_(std=0.05)
        x_future = x.clone()
        x_future[:, 5:] = (x_future[:, 5:] + 9) % 128
        with torch.no_grad():
            out1 = wrapped(x).logits[:, :5, :]
            out2 = wrapped(x_future).logits[:, :5, :]
        assert float((out1 - out2).abs().max().item()) == 0.0, f"{mode} leaked future tokens"
        wrapped.remove_hooks()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_triton_fwd_bwd_matches_pytorch() -> None:
    """Compare Triton fused forward+backward vs PyTorch reference on (B=4, T=32, G=2, N=128)."""
    torch.manual_seed(11)
    device = torch.device("cuda:0")
    bsz, seq_len, n_groups, n_neurons = 4, 32, 2, 128

    u_ref = (torch.randn(bsz, seq_len, n_groups, n_neurons, device=device) * 0.6 + 0.35).detach().requires_grad_(True)
    w_ref = (torch.randn(n_groups, n_neurons, n_neurons, device=device) * 0.04).detach().requires_grad_(True)
    d_ref = torch.full((n_groups, n_neurons), 0.85, device=device).requires_grad_(True)
    th_ref = torch.full((n_groups, n_neurons), 0.85, device=device).requires_grad_(True)
    al_ref = torch.softmax(torch.randn(n_groups, 4, n_neurons, device=device) * 0.2, dim=1).detach().requires_grad_(True)

    u_tri = u_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)
    d_tri = d_ref.detach().clone().requires_grad_(True)
    th_tri = th_ref.detach().clone().requires_grad_(True)
    al_tri = al_ref.detach().clone().requires_grad_(True)

    p_ref = pulse_lif_reference(u_ref, w_ref, d_ref, th_ref, al_ref, bf16_dot=True)
    p_tri = fused_pulse_lif(u_tri, w_tri, d_tri, th_tri, al_tri, use_triton=True)

    assert torch.allclose(p_tri, p_ref, atol=2e-2, rtol=2e-2)

    grad_out = torch.randn_like(p_ref)
    (p_ref * grad_out).sum().backward()
    (p_tri * grad_out).sum().backward()

    for name, g_tri, g_ref in (
        ("u.grad", u_tri.grad, u_ref.grad),
        ("W_rec.grad", w_tri.grad, w_ref.grad),
        ("decay.grad", d_tri.grad, d_ref.grad),
        ("thresh.grad", th_tri.grad, th_ref.grad),
        ("alpha.grad", al_tri.grad, al_ref.grad),
    ):
        assert g_tri is not None and g_ref is not None
        cos = float(torch.nn.functional.cosine_similarity(g_tri.flatten(), g_ref.flatten(), dim=0).item())
        max_diff = float((g_tri - g_ref).abs().max().item())
        assert cos > 0.995, f"{name} cosine={cos:.5f}, max_diff={max_diff:.5f}"
        assert torch.allclose(g_tri, g_ref, atol=5e-2, rtol=5e-2), f"{name} max_diff={max_diff:.5f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_triton_speedup_over_python_loop() -> None:
    """Verify Triton-fused FusedNumericalPulseLayer achieves >=5x speedup over Python loop."""
    device = torch.device("cuda:0")
    x = torch.randn(4, 256, 576, device=device, dtype=torch.bfloat16)

    py_layer = NumericalPulseLayer(d_model=576, n_neurons=128, n_delays=4).to(device)
    tri_layer = FusedNumericalPulseLayer(d_model=576, n_neurons=128, n_delays=4, use_triton=True).to(device)
    with torch.no_grad():
        py_layer.w_out.weight.normal_(std=0.02)
        tri_layer.w_out.weight.normal_(std=0.02)

    def bench_fwd_bwd(mod: torch.nn.Module) -> float:
        for _ in range(2):
            mod.zero_grad(set_to_none=True)
            out = mod(x)
            out.square().mean().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(6):
            mod.zero_grad(set_to_none=True)
            out = mod(x)
            out.square().mean().backward()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 6.0

    t_py = bench_fwd_bwd(py_layer)
    t_tri = bench_fwd_bwd(tri_layer)
    speedup = t_py / t_tri
    assert speedup >= 5.0, f"Expected >=5x speedup, got {speedup:.2f}x ({t_py*1000:.2f}ms vs {t_tri*1000:.2f}ms)"
