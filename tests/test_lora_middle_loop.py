"""CPU unit tests for LoRA Middle-Core Looping (L11..18) + Scattered Cross-Layer Pulse Mesh."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from lora_middle_loop import (
    FrozenScatteredBase,
    LoRALinear,
    LoRAMiddleLoopWrapper,
)
from middle_loop_pulse import MiddleLoopHybridLLM
from scattered_pulse import ScatteredHybridLLM


def _tiny_llama(seed: int = 11, num_layers: int = 6) -> LlamaForCausalLM:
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


def test_lora_linear_zero_init_grad_and_merge() -> None:
    """Verify LoRALinear exact step-0 identity, gradient flow, merge parity, and unmerge restore."""
    torch.manual_seed(4)
    base = torch.nn.Linear(32, 48, bias=True)
    orig_weight = base.weight.detach().clone()
    x = torch.randn(3, 8, 32)
    with torch.no_grad():
        ref_out = base(x)

    lora = LoRALinear(base, rank=8, alpha=16.0)
    with torch.no_grad():
        assert torch.allclose(lora(x), ref_out, atol=1e-6)

    opt = torch.optim.AdamW([lora.lora_A, lora.lora_B], lr=5e-2)
    for _ in range(3):
        opt.zero_grad()
        loss = (lora(x) - 0.5).pow(2).mean()
        loss.backward()
        assert lora.lora_B.grad is not None and torch.isfinite(lora.lora_B.grad).all()
        opt.step()

    with torch.no_grad():
        unmerged_out = lora(x)
        assert float((unmerged_out - ref_out).abs().max().item()) > 1e-3
        lora.merge()
        merged_out = lora(x)
        assert torch.allclose(unmerged_out, merged_out, atol=1e-5)
        lora.unmerge()
        assert torch.allclose(base.weight, orig_weight, atol=1e-6)
        assert torch.allclose(unmerged_out, lora(x), atol=1e-6)


@pytest.mark.parametrize(
    "scattered_mode,bridge_type",
    [
        ("none", "dense"),
        ("scattered_dense_mlp", "dense"),
        ("scattered_cross_layer_mesh", "pulse"),
    ],
)
def test_lora_middle_loop_scope_bptt_causality_and_save_load(
    scattered_mode: str, bridge_type: str
) -> None:
    """Verify LoRA targets ONLY middle layers, end-to-end BPTT from L2+L3, causality, merge, and save/load."""
    torch.manual_seed(31)
    x = torch.randint(0, 128, (2, 12))
    targets = torch.randint(0, 128, (2, 12))

    base_ref = _tiny_llama(seed=11, num_layers=6)
    with torch.no_grad():
        ref_logits = base_ref(x).logits

    base = _tiny_llama(seed=11, num_layers=6)
    scattered = (
        FrozenScatteredBase(base)
        if scattered_mode == "none"
        else ScatteredHybridLLM(base, mode=scattered_mode, seed=42)
    )
    mid = MiddleLoopHybridLLM(
        scattered,  # type: ignore[arg-type]
        bridge_type=bridge_type,
        k_bridge=16,
        max_train_loops=3,
        seed=77,
        rms_match_bridge=True,
        use_delta_input=True,
        use_pass_embed=True,
        use_pulse_feedback=(bridge_type == "pulse"),
    )
    wrap = LoRAMiddleLoopWrapper(mid, lora_rank=8, lora_alpha=16.0)
    wrap.eval()

    # 1. LoRA must exist ONLY inside layers [loop_start, loop_end)
    layers = wrap.middle.scattered.base_model.model.layers
    for idx, lyr in enumerate(layers):
        has_lora = any(isinstance(m, LoRALinear) for m in lyr.modules())
        if mid.loop_start <= idx < mid.loop_end:
            assert has_lora, f"Expected LoRALinear in middle layer {idx}"
        else:
            assert not has_lora, f"Unexpected LoRALinear outside middle core in layer {idx}"

    # 2. Exact zero-init identity across Passes 1, 2, 3
    with torch.no_grad():
        l_init = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        for p_num in (1, 2, 3):
            assert torch.allclose(l_init[p_num], ref_logits, atol=1e-6)

    # 3. Verify optimizer_param_groups covers 100% of trainable params cleanly
    pgs = wrap.optimizer_param_groups()
    pg_ids = [id(p) for g in pgs for p in g["params"]]
    all_ids = [id(p) for p in wrap.parameters() if p.requires_grad]
    assert len(pg_ids) == len(set(pg_ids)) == len(all_ids)
    assert set(pg_ids) == set(all_ids)

    # Give pulse layers tiny input drive so core pulses fire on step 1
    if scattered_mode != "none" and scattered_mode != "scattered_dense_mlp":
        for m in wrap.middle.scattered.modules_per_layer:
            torch.nn.init.normal_(m.w_in.weight, std=0.4)  # type: ignore[attr-defined]
            torch.nn.init.normal_(m.w_out.weight, std=0.05)  # type: ignore[attr-defined]

    # 4. Loop-focused BPTT (0.15*L2 + 0.85*L3, NO L1 loss) flows into LoRA, Bridge, and 30L adapters
    opt = torch.optim.AdamW(wrap.optimizer_param_groups(lora_lr=2e-2, bridge_lr=5e-2, adapter_lr=2e-2))
    wrap.train()
    for step in range(2):
        opt.zero_grad()
        l_tr = wrap.forward_middle_loops(
            x,
            n_loops=3,
            detach_between_loops=False,
            readout_passes=(2, 3),
        )
        loss = (
            0.15 * torch.nn.functional.cross_entropy(l_tr[2].view(-1, l_tr[2].size(-1)), targets.view(-1))
            + 0.85 * torch.nn.functional.cross_entropy(l_tr[3].view(-1, l_tr[3].size(-1)), targets.view(-1))
        )
        loss.backward()
        if step == 1:
            lora_a_grad = sum(float(m.lora_A.grad.abs().sum().item()) for _, m in wrap.lora_modules if m.lora_A.grad is not None)
            lora_b_grad = sum(float(m.lora_B.grad.abs().sum().item()) for _, m in wrap.lora_modules if m.lora_B.grad is not None)
            bridge_grad = sum(float(p.grad.abs().sum().item()) for p in wrap.middle.bridge.parameters() if p.grad is not None)
            assert lora_a_grad > 0.0 and lora_b_grad > 0.0 and bridge_grad > 0.0
            assert wrap.middle.pass_embeds is not None and float(wrap.middle.pass_embeds.grad.abs().sum().item()) > 0.0  # type: ignore[union-attr]
            if scattered_mode != "none":
                pre_g = sum(float(p.grad.abs().sum().item()) for m in wrap.middle.scattered.modules_per_layer[: mid.loop_start] for p in m.parameters() if p.grad is not None)
                mid_g = sum(float(p.grad.abs().sum().item()) for m in wrap.middle.scattered.modules_per_layer[mid.loop_start : mid.loop_end] for p in m.parameters() if p.grad is not None)
                coda_g = sum(float(p.grad.abs().sum().item()) for m in wrap.middle.scattered.modules_per_layer[mid.loop_end :] for p in m.parameters() if p.grad is not None)
                assert pre_g > 0.0 and mid_g > 0.0 and coda_g > 0.0
            if bridge_type == "pulse":
                w_cr = wrap.middle.bridge.group.w_cross_raw  # type: ignore[union-attr]
                assert w_cr is not None and w_cr.grad is not None and float(w_cr.grad.abs().sum().item()) > 0.0
        opt.step()

    # 5. Merge parity, strict causality, and save/load round-trip
    wrap.eval()
    with torch.no_grad():
        unmerged_p3 = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3]

        x_fut = x.clone()
        x_fut[:, 5:] = (x_fut[:, 5:] + 13) % 128
        o1 = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3][:, :5]
        o2 = wrap.forward_middle_loops(x_fut, n_loops=3, readout_passes=(3,))[3][:, :5]
        assert float((o1 - o2).abs().max().item()) == 0.0, "LoRA middle loop leaked future tokens"

        payload = wrap.state_dict_payload()

        wrap.merge_lora()
        merged_p3 = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3]
        assert torch.allclose(unmerged_p3, merged_p3, atol=1e-5)

        fresh_base = _tiny_llama(seed=11, num_layers=6)
        fresh_scat = (
            FrozenScatteredBase(fresh_base)
            if scattered_mode == "none"
            else ScatteredHybridLLM(fresh_base, mode=scattered_mode, seed=42)
        )
        fresh_mid = MiddleLoopHybridLLM(
            fresh_scat,  # type: ignore[arg-type]
            bridge_type=bridge_type,
            k_bridge=16,
            max_train_loops=3,
            seed=77,
            rms_match_bridge=True,
            use_delta_input=True,
            use_pass_embed=True,
            use_pulse_feedback=(bridge_type == "pulse"),
        )
        fresh_wrap = LoRAMiddleLoopWrapper(fresh_mid, lora_rank=8, lora_alpha=16.0)
        fresh_wrap.load_state_dict_payload(payload)
        fresh_wrap.eval()
        o_reload = fresh_wrap.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3]
        assert torch.allclose(unmerged_p3, o_reload, atol=1e-6)
        fresh_wrap.remove_hooks()

    wrap.remove_hooks()


def test_pass_gated_refinement_lora_keeps_pass1_pure_and_refines_pass2_3() -> None:
    import pytest
    import torch.nn.functional as F

    torch.manual_seed(17)
    base = _tiny_llama(seed=17, num_layers=6)
    scat = ScatteredHybridLLM(base, mode="scattered_cross_layer_mesh", seed=42)
    for p in scat.modules_per_layer.parameters():
        p.requires_grad_(False)

    mid = MiddleLoopHybridLLM(
        scat,
        bridge_type="pulse",
        k_bridge=16,
        max_train_loops=3,
        seed=77,
        rms_match_bridge=True,
        use_delta_input=True,
        use_pass_embed=True,
        use_pulse_feedback=True,
    )
    wrap = LoRAMiddleLoopWrapper(
        mid,
        lora_rank=8,
        lora_alpha=16.0,
        lora_active_from_pass=2,
    )
    assert wrap.lora_active_from_pass == 2

    with pytest.raises(ValueError, match="Cannot merge pass-gated LoRA"):
        wrap.merge_lora()

    x = torch.randint(0, 128, (2, 10), dtype=torch.long)
    targets = torch.randint(0, 128, (2, 10), dtype=torch.long)

    wrap.eval()
    with torch.no_grad():
        pass1_before = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))[1].clone()

    wrap.train()
    opt = torch.optim.AdamW(wrap.optimizer_param_groups(lora_lr=5e-3, bridge_lr=5e-3, adapter_lr=0.0))
    for step_idx in range(3):
        opt.zero_grad()
        outs = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3), detach_between_loops=False)
        loss = (
            0.10 * F.cross_entropy(outs[1].view(-1, 128), targets.view(-1))
            + 0.25 * F.cross_entropy(outs[2].view(-1, 128), targets.view(-1))
            + 0.65 * F.cross_entropy(outs[3].view(-1, 128), targets.view(-1))
        )
        loss.backward()

        assert any(mod.lora_B.grad is not None and mod.lora_B.grad.abs().sum().item() > 0 for _, mod in wrap.lora_modules)
        if step_idx >= 1:
            assert any(mod.lora_A.grad is not None and mod.lora_A.grad.abs().sum().item() > 0 for _, mod in wrap.lora_modules)
            assert mid.loop_gates.grad is not None and mid.loop_gates.grad.abs().sum().item() > 0
            assert mid.pass_embeds is not None and mid.pass_embeds.grad is not None and mid.pass_embeds.grad.abs().sum().item() > 0
            w_cr = mid.bridge.group.w_cross_raw  # type: ignore[union-attr]
            assert w_cr is not None and w_cr.grad is not None and w_cr.grad.abs().sum().item() > 0
        opt.step()

    wrap.eval()
    with torch.no_grad():
        outs_after = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        pass1_diff = float((outs_after[1] - pass1_before).abs().max().item())
        assert pass1_diff == 0.0, f"Pass 1 drifted despite frozen scattered base + pass-2 LoRA gating: {pass1_diff}"

        assert float((outs_after[2] - outs_after[1]).abs().max().item()) > 1e-4
        assert float((outs_after[3] - outs_after[2]).abs().max().item()) > 1e-4

        x_fut = x.clone()
        x_fut[:, 5:] = (x_fut[:, 5:] + 19) % 128
        o1 = wrap.forward_middle_loops(x, n_loops=3, readout_passes=(3,))[3][:, :5]
        o2 = wrap.forward_middle_loops(x_fut, n_loops=3, readout_passes=(3,))[3][:, :5]
        assert float((o1 - o2).abs().max().item()) == 0.0, "Pass-gated Refinement LoRA leaked future tokens"

        payload = wrap.state_dict_payload()
        assert payload["lora_active_from_pass"] == 2

        fresh_base = _tiny_llama(seed=17, num_layers=6)
        fresh_scat = ScatteredHybridLLM(fresh_base, mode="scattered_cross_layer_mesh", seed=42)
        fresh_mid = MiddleLoopHybridLLM(
            fresh_scat,
            bridge_type="pulse",
            k_bridge=16,
            max_train_loops=3,
            seed=77,
            rms_match_bridge=True,
            use_delta_input=True,
            use_pass_embed=True,
            use_pulse_feedback=True,
        )
        fresh_wrap = LoRAMiddleLoopWrapper(
            fresh_mid,
            lora_rank=8,
            lora_alpha=16.0,
            lora_active_from_pass=2,
        )
        fresh_wrap.load_state_dict_payload(payload)
        fresh_wrap.eval()
        o_reload = fresh_wrap.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            assert torch.allclose(outs_after[p], o_reload[p], atol=1e-6)
        fresh_wrap.remove_hooks()

    wrap.remove_hooks()

