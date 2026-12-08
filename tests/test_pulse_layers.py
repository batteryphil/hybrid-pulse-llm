"""CPU unit tests for NumericalPulseLayer and HybridPulseLLM grafting modes."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hybrid_llm import HybridPulseLLM, VALID_MODES
from pulse_layers import NumericalPulseLayer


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


def test_zero_init_identity() -> None:
    """All 5 grafted modes match baseline_frozen logits at initialization."""
    x = torch.randint(0, 128, (2, 12))
    base_model = HybridPulseLLM(_tiny_llama(seed=1), mode="baseline_frozen")
    with torch.no_grad():
        ref_logits = base_model(x).logits

    for mode in VALID_MODES:
        if mode == "baseline_frozen":
            continue
        wrapped = HybridPulseLLM(_tiny_llama(seed=1), mode=mode)
        with torch.no_grad():
            logits = wrapped(x).logits
        assert torch.allclose(logits, ref_logits, atol=1e-6), f"{mode} broke zero-init identity"
        wrapped.remove_hooks()


def test_surrogate_gradient_flow() -> None:
    """Surrogate backward pass yields non-zero finite gradients across all pulse modes."""
    x = torch.randint(0, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 16))

    pulse_modes = [
        "hybrid_interleaved_sparse",
        "hybrid_parallel_stream",
        "hybrid_all_to_all_neurons",
        "hybrid_all_layer_hub",
    ]

    for mode in pulse_modes:
        wrapped = HybridPulseLLM(_tiny_llama(seed=2), mode=mode)
        # Boost w_in gain slightly so synthetic tiny hidden states reliably cross threshold
        for pl in wrapped.pulse_layers:
            with torch.no_grad():
                pl.w_in.weight.mul_(2.5)

        opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=1e-2)
        wrapped.train()

        # Step 1 updates w_out away from exact 0; Step 2 checks upstream gradient flow
        for step in range(2):
            opt.zero_grad()
            logits = wrapped(x).logits
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            loss.backward()
            if step == 1:
                for pl in wrapped.pulse_layers:
                    for name in ("w_in", "w_rec_raw", "w_out", "tau_logit", "gate"):
                        param = pl.w_in.weight if name == "w_in" else (
                            pl.w_out.weight if name == "w_out" else getattr(pl, name)
                        )
                        assert param.grad is not None, f"{mode}: {name}.grad is None"
                        assert torch.isfinite(param.grad).all(), f"{mode}: {name}.grad non-finite"
                        assert param.grad.abs().sum().item() > 0.0, f"{mode}: {name}.grad is zero"
                if mode == "hybrid_all_layer_hub":
                    assert wrapped.layer_mix_logits is not None
                    assert wrapped.layer_mix_logits.grad is not None
                    assert wrapped.layer_mix_logits.grad.abs().sum().item() > 0.0
            opt.step()
        wrapped.remove_hooks()


def test_sparse_vs_all_to_all_masks_and_ei_signs() -> None:
    """Verify sparse/all-to-all masks, zero self-loops, and exact E/I Dale's law signs."""
    n_neurons = 64
    n_delays = 4
    n_exc = int(round(n_neurons * 0.8))

    sparse_layer = NumericalPulseLayer(
        d_model=32, n_neurons=n_neurons, n_delays=n_delays, connectivity="sparse", sparsity_p=0.15
    )
    dense_layer = NumericalPulseLayer(
        d_model=32, n_neurons=n_neurons, n_delays=n_delays, connectivity="all_to_all"
    )

    # Check densities
    sparse_density = float(sparse_layer.rec_mask.mean().item())
    assert 0.10 < sparse_density < 0.20

    expected_dense = (n_neurons * (n_neurons - 1)) / (n_neurons * n_neurons)
    assert float(dense_layer.rec_mask.mean().item()) == pytest.approx(expected_dense, rel=1e-6)

    # Check zero self-loops and exact E/I signs across every delay block
    for layer in (sparse_layer, dense_layer):
        w_eff = layer.effective_rec_weights().detach()
        for d in range(n_delays):
            block_mask = layer.rec_mask[:, d * n_neurons : (d + 1) * n_neurons]
            block_w = w_eff[:, d * n_neurons : (d + 1) * n_neurons]
            assert torch.all(torch.diag(block_mask) == 0.0)
            assert torch.all(torch.diag(block_w) == 0.0)
            assert torch.all(block_w[:, :n_exc] >= 0.0)
            assert torch.all(block_w[:, n_exc:] <= 0.0)


def test_strict_autoregressive_causality() -> None:
    """Perturbing future tokens t >= 5 produces exact zero change at tokens 0..4."""
    torch.manual_seed(3)
    x1 = torch.randint(0, 128, (2, 12))
    x2 = x1.clone()
    x2[:, 5:] = (x2[:, 5:] + 7) % 128

    for mode in VALID_MODES:
        if mode == "baseline_frozen":
            continue
        wrapped = HybridPulseLLM(_tiny_llama(seed=3), mode=mode)
        # Activate non-zero output weights so hooks genuinely contribute
        with torch.no_grad():
            for pl in wrapped.pulse_layers:
                pl.w_in.weight.mul_(2.5)
                pl.w_out.weight.normal_(std=0.05)
            for ctrl in wrapped.dense_controls:
                ctrl.fc2.weight.normal_(std=0.05)
        wrapped.eval()

        with torch.no_grad():
            out1 = wrapped(x1).logits[:, :5, :]
            out2 = wrapped(x2).logits[:, :5, :]
        max_diff = float((out1 - out2).abs().max().item())
        assert max_diff == 0.0, f"{mode} leaked future tokens: max_diff={max_diff}"
        wrapped.remove_hooks()


def test_fast_stdp_bounded_and_non_mutating() -> None:
    """Test-time fast STDP changes outputs slightly without mutating w_rec_raw."""
    torch.manual_seed(4)
    layer = NumericalPulseLayer(d_model=32, n_neurons=64, n_delays=4, connectivity="sparse")
    with torch.no_grad():
        layer.w_in.weight.mul_(3.0)
        layer.w_out.weight.normal_(std=0.08)
    layer.eval()

    w_rec_before = layer.w_rec_raw.detach().clone()
    x = torch.randn(2, 24, 32)

    with torch.no_grad():
        out_off = layer(x, enable_fast_stdp=False)
        out_on = layer(x, enable_fast_stdp=True)

    assert torch.equal(layer.w_rec_raw.detach(), w_rec_before)
    assert float(layer.w_fast.abs().max().item()) <= 0.15 + 1e-6
    assert float(layer.w_fast.abs().sum().item()) > 0.0
    assert not torch.allclose(out_off, out_on, atol=1e-6)
