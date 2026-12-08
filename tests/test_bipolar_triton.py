"""CPU and ROCm GPU tests for BipolarPulseLayer and carried-state Triton kernels."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hybrid_llm import HybridPulseLLM
from pulse_layers import BipolarPulseLayer
from triton_bipolar_pulse_kernel import (
    bipolar_pulse_lif,
    bipolar_pulse_lif_reference,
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


def test_bipolar_layer_identity_causality_and_streaming_cpu() -> None:
    """Verify zero-init identity, causality, bipolar (+/-) emission, and 2x8 == 16 streaming."""
    x = torch.randint(0, 128, (2, 16))
    base = HybridPulseLLM(_tiny_llama(seed=1), mode="baseline_frozen")
    with torch.no_grad():
        ref_logits = base(x).logits

    wrapped = HybridPulseLLM(
        _tiny_llama(seed=1),
        mode="hybrid_interleaved_sparse",
        pulse_variant="bipolar",
        gate_init=1.0,
    )
    with torch.no_grad():
        assert torch.allclose(wrapped(x).logits, ref_logits, atol=1e-6)
    wrapped.remove_hooks()

    # Standalone BipolarPulseLayer: bipolar output, causality, and 2x8 streaming equivalence
    torch.manual_seed(5)
    layer = BipolarPulseLayer(d_model=32, n_neurons=128, n_delays=4, connectivity="sparse")
    with torch.no_grad():
        layer.w_in.weight.mul_(2.5)
        layer.w_out.weight.normal_(std=0.05)
    layer.eval()

    x_hid = torch.randn(2, 16, 32)
    x_fut = x_hid.clone()
    x_fut[:, 6:] += 3.0
    with torch.no_grad():
        y_full, stats = layer(x_hid, persistent_state=False, return_stats=True)
        y_fut = layer(x_fut, persistent_state=False)
    assert float((y_full[:, :6] - y_fut[:, :6]).abs().max().item()) == 0.0
    assert stats["pos_fire_rate"] > 0.0 and stats["neg_fire_rate"] > 0.0

    # 2 x 8-token streaming chunks with persistent_state=True must match single 16-token pass
    layer.reset_stream_state()
    with torch.no_grad():
        y_c0 = layer(x_hid[:, :8], persistent_state=True)
        y_c1 = layer(x_hid[:, 8:], persistent_state=True)
    y_stream = torch.cat([y_c0, y_c1], dim=1)
    assert torch.allclose(y_stream, y_full, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_bipolar_triton_matches_pytorch_chained_chunks() -> None:
    """Run 2 chained streaming chunks on RX 9060 XT and verify all 10 gradients match reference."""
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    bsz, chunk_t, n_groups, n_neurons = 4, 16, 2, 128

    def make_inputs():
        u0 = (torch.randn(bsz, chunk_t, n_groups, n_neurons, device=device) * 0.65).detach().requires_grad_(True)
        u1 = (torch.randn(bsz, chunk_t, n_groups, n_neurons, device=device) * 0.65).detach().requires_grad_(True)
        w = (torch.randn(n_groups, n_neurons, n_neurons, device=device) * 0.04).detach().requires_grad_(True)
        df = torch.full((n_groups, n_neurons), 0.75, device=device).requires_grad_(True)
        ds = torch.full((n_groups, n_neurons), 0.96, device=device).requires_grad_(True)
        th = torch.full((n_groups, n_neurons), 0.65, device=device).requires_grad_(True)
        al = torch.softmax(torch.randn(n_groups, 4, n_neurons, device=device) * 0.2, dim=1).detach().requires_grad_(True)
        bs = torch.full((n_groups, n_neurons), 0.25, device=device).requires_grad_(True)
        vi = (torch.randn(bsz, n_groups, n_neurons, device=device) * 0.3).detach().requires_grad_(True)
        mi = (torch.randn(bsz, n_groups, n_neurons, device=device) * 0.2).detach().requires_grad_(True)
        phi = (torch.randn(bsz, 4, n_groups, n_neurons, device=device) * 0.3).detach().requires_grad_(True)
        return u0, u1, w, df, ds, th, al, bs, vi, mi, phi

    ref_vars = make_inputs()
    tri_vars = tuple(v.detach().clone().requires_grad_(True) for v in ref_vars)

    def run_chained(vars_tuple, use_triton: bool):
        u0, u1, w, df, ds, th, al, bs, vi, mi, phi = vars_tuple
        fn = (
            (lambda *a: bipolar_pulse_lif(*a, use_triton=True))
            if use_triton
            else (lambda *a: bipolar_pulse_lif_reference(*a, bf16_dot=True))
        )
        p0, v1, m1, ph1 = fn(u0, w, df, ds, th, al, bs, vi, mi, phi)
        p1, v2, m2, ph2 = fn(u1, w, df, ds, th, al, bs, v1, m1, ph1)
        return p0, p1, v2, m2, ph2

    outs_ref = run_chained(ref_vars, use_triton=False)
    outs_tri = run_chained(tri_vars, use_triton=True)

    for idx, (o_tri, o_ref) in enumerate(zip(outs_tri, outs_ref)):
        assert torch.allclose(o_tri, o_ref, atol=2e-2, rtol=2e-2), f"Forward out[{idx}] mismatch"

    scale = 1.0 / float(outs_ref[0].numel())
    weights = [torch.randn_like(o) * scale for o in outs_ref]
    sum((o * g).sum() for o, g in zip(outs_ref, weights)).backward()
    sum((o * g).sum() for o, g in zip(outs_tri, weights)).backward()

    names = [
        "u0", "u1", "W_rec", "decay_fast", "decay_slow",
        "thresh", "alpha", "beta_slow", "v_init", "m_init", "p_hist_init",
    ]
    for name, v_tri, v_ref in zip(names, tri_vars, ref_vars):
        assert v_tri.grad is not None and v_ref.grad is not None
        cos = float(
            torch.nn.functional.cosine_similarity(
                v_tri.grad.flatten(), v_ref.grad.flatten(), dim=0
            ).item()
        )
        rel_l2 = float(
            ((v_tri.grad - v_ref.grad).norm() / (v_ref.grad.norm() + 1e-8)).item()
        )
        assert cos > 0.9999, f"{name}.grad cosine={cos:.6f}, rel_l2={rel_l2:.5f}"
        assert rel_l2 < 1e-2, f"{name}.grad rel_l2={rel_l2:.5f}"
        assert torch.allclose(v_tri.grad, v_ref.grad, atol=5e-3, rtol=2e-2), (
            f"{name}.grad max_diff={float((v_tri.grad - v_ref.grad).abs().max().item()):.5f}"
        )
