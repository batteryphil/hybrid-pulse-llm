"""CPU unit tests for Inkling-style Prelude -> Looped Middle Core (<= 1/3 weights) -> Coda."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from middle_loop_pulse import MiddleLoopHybridLLM
from scattered_pulse import ScatteredHybridLLM


def _tiny_llama(seed: int = 9, num_layers: int = 6) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def test_middle_loop_weight_budget_guardrail() -> None:
    """Verify default core stays <= 1/3 of weights/layers and oversized cores raise ValueError."""
    scat = ScatteredHybridLLM(_tiny_llama(num_layers=6), mode="scattered_random_nodes", seed=42)
    mid = MiddleLoopHybridLLM(scat, bridge_type="pulse", k_bridge=16, max_train_loops=3)
    assert mid.looped_layer_fraction <= (1.0 / 3.0) + 1e-9
    assert mid.looped_weight_fraction <= (1.0 / 3.0) + 1e-9
    mid.remove_hooks()

    scat_bad = ScatteredHybridLLM(_tiny_llama(num_layers=6), mode="scattered_random_nodes", seed=42)
    with pytest.raises(ValueError, match="violates <= 1/3"):
        MiddleLoopHybridLLM(
            scat_bad,
            bridge_type="pulse",
            k_bridge=16,
            max_train_loops=3,
            loop_start=1,
            loop_end=5,
        )
    scat_bad.remove_hooks()


@pytest.mark.parametrize(
    "scattered_mode,bridge_type",
    [
        ("scattered_dense_mlp", "dense"),
        ("scattered_random_nodes", "pulse"),
        ("scattered_cross_layer_mesh", "pulse"),
    ],
)
def test_middle_loop_zero_init_end_to_end_bptt_and_causality(
    scattered_mode: str, bridge_type: str
) -> None:
    """Verify zero-init identity, true un-detached BPTT through Prelude/Middle/Bridge/Coda, causality, and save/load."""
    torch.manual_seed(19)
    x = torch.randint(0, 128, (2, 12))
    targets = torch.randint(0, 128, (2, 12))

    base_ref = _tiny_llama(seed=9, num_layers=6)
    with torch.no_grad():
        ref_logits = base_ref(x).logits

    scat = ScatteredHybridLLM(_tiny_llama(seed=9, num_layers=6), mode=scattered_mode, seed=42)
    mid = MiddleLoopHybridLLM(scat, bridge_type=bridge_type, k_bridge=16, max_train_loops=3, seed=77)
    mid.eval()

    # 1. Exact zero-init identity across passes 1, 2, 3
    with torch.no_grad():
        l_map = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        for p_num in (1, 2, 3):
            assert torch.allclose(l_map[p_num], ref_logits, atol=1e-6), f"pass {p_num} broke zero-init"

    # 2. True un-detached BPTT from Pass 3 ONLY must flow into Prelude, Middle, Bridge, loop_gates, and Coda
    params = [p for p in mid.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-2)
    mid.train()
    for step in range(2):
        opt.zero_grad()
        out_p3 = mid.forward_middle_loops(
            x,
            n_loops=3,
            detach_between_loops=False,
            readout_passes=(3,),
        )[3]
        loss = torch.nn.functional.cross_entropy(out_p3.view(-1, out_p3.size(-1)), targets.view(-1))
        loss.backward()
        if step == 1:
            assert mid.loop_gates.grad is not None and float(mid.loop_gates.grad.abs().sum().item()) > 0.0
            bridge_grad = sum(float(p.grad.abs().sum().item()) for p in mid.bridge.parameters() if p.grad is not None)
            pre_grad = sum(float(p.grad.abs().sum().item()) for m in mid.scattered.modules_per_layer[: mid.loop_start] for p in m.parameters() if p.grad is not None)
            core_grad = sum(float(p.grad.abs().sum().item()) for m in mid.scattered.modules_per_layer[mid.loop_start : mid.loop_end] for p in m.parameters() if p.grad is not None)
            coda_grad = sum(float(p.grad.abs().sum().item()) for m in mid.scattered.modules_per_layer[mid.loop_end :] for p in m.parameters() if p.grad is not None)
            assert bridge_grad > 0.0
            assert pre_grad > 0.0
            assert core_grad > 0.0
            assert coda_grad > 0.0
        opt.step()

    # 3. Post-train divergence, strict causality, stateful middle carry, and save/load parity
    mid.eval()
    with torch.no_grad():
        res_post = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 3))
        assert float((res_post[3] - res_post[1]).abs().max().item()) > 1e-4

        x_fut = x.clone()
        x_fut[:, 5:] = (x_fut[:, 5:] + 7) % 128
        o1 = mid.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3][:, :5]
        o2 = mid.forward_middle_loops(x_fut, n_loops=3, readout_passes=(3,))[3][:, :5]
        assert float((o1 - o2).abs().max().item()) == 0.0, "middle loop leaked future tokens"

        if bridge_type == "pulse":
            res_stateful = mid.forward_middle_loops(x, n_loops=3, carry_pulse_state=True, readout_passes=(3,))[3]
            assert torch.isfinite(res_stateful).all()

        sd = mid.adapter_state_dict()
        fresh_scat = ScatteredHybridLLM(_tiny_llama(seed=9, num_layers=6), mode=scattered_mode, seed=42)
        fresh_mid = MiddleLoopHybridLLM(fresh_scat, bridge_type=bridge_type, k_bridge=16, max_train_loops=3, seed=77)
        fresh_mid.load_adapter_state_dict(sd)
        fresh_mid.eval()
        o_reload = fresh_mid.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3]
        assert torch.allclose(res_post[3], o_reload, atol=1e-6)
        fresh_mid.remove_hooks()

    mid.remove_hooks()


@pytest.mark.parametrize(
    "scattered_mode,bridge_type",
    [
        ("scattered_dense_mlp", "dense"),
        ("scattered_random_nodes", "pulse"),
        ("scattered_cross_layer_mesh", "pulse"),
    ],
)
def test_middle_loop_v2_rms_match_pulse_feedback_and_causality(
    scattered_mode: str, bridge_type: str
) -> None:
    """Verify v2 rms-match, delta-input, pass_embeds, pulse_feedback w_cross grads, causality, and save/load."""
    torch.manual_seed(23)
    x = torch.randint(0, 128, (2, 12))
    targets = torch.randint(0, 128, (2, 12))

    base_ref = _tiny_llama(seed=9, num_layers=6)
    with torch.no_grad():
        ref_logits = base_ref(x).logits

    scat = ScatteredHybridLLM(_tiny_llama(seed=9, num_layers=6), mode=scattered_mode, seed=42)
    mid = MiddleLoopHybridLLM(
        scat,
        bridge_type=bridge_type,
        k_bridge=16,
        max_train_loops=3,
        seed=77,
        rms_match_bridge=True,
        use_delta_input=True,
        use_pass_embed=True,
        use_pulse_feedback=(bridge_type == "pulse"),
    )
    mid.eval()

    # 1. Exact zero-init identity across Passes 1, 2, 3
    with torch.no_grad():
        l_map = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        for p_num in (1, 2, 3):
            assert torch.allclose(l_map[p_num], ref_logits, atol=1e-6), f"v2 pass {p_num} broke zero-init"

    # 2. Verify parameter_groups partition 100% of trainable params without overlap
    pgs = mid.parameter_groups(bridge_lr=1e-3, adapter_lr=2e-4)
    pg_ids = [id(p) for g in pgs for p in g["params"]]
    all_ids = [id(p) for p in mid.parameters() if p.requires_grad]
    assert len(pg_ids) == len(set(pg_ids)) == len(all_ids)
    assert set(pg_ids) == set(all_ids)

    # Give middle adapters small input drive so pulse neurons cross threshold during grad test
    if scattered_mode != "scattered_dense_mlp":
        for m in mid.scattered.modules_per_layer:
            torch.nn.init.normal_(m.w_in.weight, std=0.4)  # type: ignore[attr-defined]
            torch.nn.init.normal_(m.w_out.weight, std=0.05)  # type: ignore[attr-defined]

    opt = torch.optim.AdamW(mid.parameter_groups(bridge_lr=5e-2, adapter_lr=2e-2))
    mid.train()
    for step in range(2):
        opt.zero_grad()
        l_tr = mid.forward_middle_loops(
            x,
            n_loops=3,
            detach_between_loops=False,
            readout_passes=(1, 2, 3),
        )
        loss = (
            0.15 * torch.nn.functional.cross_entropy(l_tr[1].view(-1, l_tr[1].size(-1)), targets.view(-1))
            + 0.30 * torch.nn.functional.cross_entropy(l_tr[2].view(-1, l_tr[2].size(-1)), targets.view(-1))
            + 0.55 * torch.nn.functional.cross_entropy(l_tr[3].view(-1, l_tr[3].size(-1)), targets.view(-1))
        )
        loss.backward()
        if step == 1:
            assert mid.pass_embeds is not None and mid.pass_embeds.grad is not None
            assert float(mid.pass_embeds.grad.abs().sum().item()) > 0.0
            assert mid.loop_gates.grad is not None and float(mid.loop_gates.grad.abs().sum().item()) > 0.0
            bridge_grad = sum(float(p.grad.abs().sum().item()) for p in mid.bridge.parameters() if p.grad is not None)
            assert bridge_grad > 0.0
            if bridge_type == "pulse":
                w_cr = mid.bridge.group.w_cross_raw  # type: ignore[union-attr]
                assert w_cr is not None and w_cr.grad is not None
                assert torch.isfinite(w_cr.grad).all() and float(w_cr.grad.abs().sum().item()) > 0.0
        opt.step()

    # 3. Causality & adapter_state_dict save/load round-trip
    mid.eval()
    with torch.no_grad():
        res_post = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        assert float((res_post[3] - res_post[1]).abs().max().item()) > 1e-4

        x_fut = x.clone()
        x_fut[:, 5:] = (x_fut[:, 5:] + 11) % 128
        o1 = mid.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3][:, :5]
        o2 = mid.forward_middle_loops(x_fut, n_loops=3, readout_passes=(3,))[3][:, :5]
        assert float((o1 - o2).abs().max().item()) == 0.0, "v2 middle loop leaked future tokens"

        sd = mid.adapter_state_dict()
        assert "pass_embeds" in sd
        fresh_scat = ScatteredHybridLLM(_tiny_llama(seed=9, num_layers=6), mode=scattered_mode, seed=42)
        fresh_mid = MiddleLoopHybridLLM(
            fresh_scat,
            bridge_type=bridge_type,
            k_bridge=16,
            max_train_loops=3,
            seed=77,
            rms_match_bridge=True,
            use_delta_input=True,
            use_pass_embed=True,
            use_pulse_feedback=(bridge_type == "pulse"),
        )
        fresh_mid.load_adapter_state_dict(sd)
        fresh_mid.eval()
        o_reload = fresh_mid.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3]
        assert torch.allclose(res_post[3], o_reload, atol=1e-6)
        fresh_mid.remove_hooks()

    mid.remove_hooks()
