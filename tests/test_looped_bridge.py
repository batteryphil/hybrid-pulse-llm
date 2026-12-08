"""CPU unit tests for learned Feedback Bridge zero-init, gradient flow, causality, and checkpointing."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from looped_pulse import LoopedHybridLLM
from scattered_pulse import ScatteredHybridLLM


def _tiny_llama(seed: int = 5) -> LlamaForCausalLM:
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


@pytest.mark.parametrize(
    "scattered_mode,bridge_type",
    [
        ("scattered_dense_mlp", "dense"),
        ("scattered_random_nodes", "pulse"),
        ("scattered_cross_layer_mesh", "pulse"),
    ],
)
def test_looped_bridge_zero_init_identity_and_causality(
    scattered_mode: str, bridge_type: str
) -> None:
    """Verify 3-pass zero-init identity, multi-pass gradients, strict causality, and save/load parity."""
    torch.manual_seed(17)
    x = torch.randint(0, 128, (2, 12))
    targets = torch.randint(0, 128, (2, 12))

    base_ref = _tiny_llama(seed=5)
    with torch.no_grad():
        ref_logits = base_ref(x).logits

    scattered = ScatteredHybridLLM(_tiny_llama(seed=5), mode=scattered_mode, seed=42)
    looped = LoopedHybridLLM(scattered, bridge_type=bridge_type, k_bridge=16, max_train_loops=3, seed=77)
    looped.eval()

    # 1. Exact zero-init identity across all 3 passes
    with torch.no_grad():
        logits_list = looped.forward_loops(x, n_loops=3)
        assert isinstance(logits_list, list) and len(logits_list) == 3
        for idx, lg in enumerate(logits_list):
            assert torch.allclose(lg, ref_logits, atol=1e-6), f"pass {idx+1} broke zero-init"

    # 2. Gradient flow into BOTH bridge/loop_gates AND scattered layers across 2 AdamW steps
    params = [p for p in looped.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-2)
    looped.train()
    for step in range(2):
        opt.zero_grad()
        l1, l2, l3 = looped.forward_loops(x, n_loops=3, detach_between_loops=True)
        loss = (
            0.2 * torch.nn.functional.cross_entropy(l1.view(-1, l1.size(-1)), targets.view(-1))
            + 0.3 * torch.nn.functional.cross_entropy(l2.view(-1, l2.size(-1)), targets.view(-1))
            + 0.5 * torch.nn.functional.cross_entropy(l3.view(-1, l3.size(-1)), targets.view(-1))
        )
        loss.backward()
        if step == 1:
            bridge_grads = [p.grad for p in looped.bridge.parameters() if p.requires_grad]
            scat_grads = [p.grad for p in looped.scattered.modules_per_layer.parameters() if p.requires_grad]
            assert looped.loop_gates.grad is not None and torch.isfinite(looped.loop_gates.grad).all()
            assert float(looped.loop_gates.grad.abs().sum().item()) > 0.0
            assert all(g is not None and torch.isfinite(g).all() for g in bridge_grads)
            assert sum(float(g.abs().sum().item()) for g in bridge_grads if g is not None) > 0.0
            assert sum(float(g.abs().sum().item()) for g in scat_grads if g is not None) > 0.0
        opt.step()

    # After 2 steps, Pass 3 should diverge meaningfully from Pass 1
    looped.eval()
    with torch.no_grad():
        l1_post, _, l3_post = looped.forward_loops(x, n_loops=3)
        assert float((l3_post - l1_post).abs().max().item()) > 1e-4

        # 3. Strict autoregressive causality across all 3 loops (perturbing t >= 5 leaves 0..4 exact)
        x_fut = x.clone()
        x_fut[:, 5:] = (x_fut[:, 5:] + 9) % 128
        o1 = looped.forward_loops(x, n_loops=3)[-1][:, :5]
        o2 = looped.forward_loops(x_fut, n_loops=3)[-1][:, :5]
        assert float((o1 - o2).abs().max().item()) == 0.0, "3-loop feedback leaked future tokens"

        # 4. Save/load round-trip via adapter_state_dict
        sd = looped.adapter_state_dict()
        fresh_scat = ScatteredHybridLLM(_tiny_llama(seed=5), mode=scattered_mode, seed=42)
        fresh_looped = LoopedHybridLLM(fresh_scat, bridge_type=bridge_type, k_bridge=16, max_train_loops=3, seed=77)
        fresh_looped.load_adapter_state_dict(sd)
        fresh_looped.eval()
        o_reload = fresh_looped.forward_loops(x, n_loops=3)[-1]
        assert torch.allclose(l3_post, o_reload, atol=1e-6)
        fresh_looped.remove_hooks()

    looped.remove_hooks()
