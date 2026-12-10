"""CPU unit tests for Step 4 mid-loop surgical connectome (`surgery_step4_midloop.py`)."""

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
from surgery_step3_connectome import SurgicalConnectomeLLM
from surgery_step4_midloop import SurgicalMidLoopLLM


def _pruned_tiny_llama(seed: int = 7) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    base = LlamaForCausalLM(cfg).eval()
    keep = [torch.arange(54, dtype=torch.long) for _ in range(12)]
    return physically_prune_mlp_neurons(base, keep, in_place=True).eval()


def _make_step3(pruned: LlamaForCausalLM, seed: int = 13) -> SurgicalConnectomeLLM:
    return SurgicalConnectomeLLM(
        copy.deepcopy(pruned),
        k_bio=8,
        k_rand=8,
        c_bus=8,
        use_triton=False,
        seed=seed,
    )


def test_midloop_guardrail_enforced() -> None:
    pruned = _pruned_tiny_llama(seed=7)
    try:
        SurgicalMidLoopLLM(
            _make_step3(pruned),
            loop_start=3,
            loop_end=8,
            freeze_connectome=True,
            seed=13,
        )
        raise AssertionError("expected ValueError for 5/12 > 1/3")
    except ValueError:
        pass

    mid = SurgicalMidLoopLLM(
        _make_step3(pruned),
        loop_start=4,
        loop_end=8,
        freeze_connectome=True,
        seed=13,
    )
    assert mid.core_layer_fraction <= (1.0 / 3.0) + 1e-6
    assert mid.core_weight_fraction <= (1.0 / 3.0) + 1e-6


def test_midloop_locked_p1_bit_identical_to_step3() -> None:
    pruned = _pruned_tiny_llama(seed=7)
    x = torch.randint(0, 128, (2, 16))

    step3 = _make_step3(pruned, seed=13)
    with torch.no_grad():
        for rep in step3.repl_layers:
            if rep.bio_branch is not None:
                rep.bio_branch.w_out.weight.normal_(0.0, 0.04)
            if rep.rand_branch is not None:
                rep.rand_branch.down_proj.weight.normal_(0.0, 0.04)
        ref_p1 = step3.forward_passes(x, n_loops=1, readout_passes=(1,))[1]

    mid = SurgicalMidLoopLLM(
        copy.deepcopy(step3),
        k_bridge=8,
        max_train_loops=3,
        loop_start=4,
        loop_end=8,
        freeze_connectome=True,
        seed=13,
    )

    with torch.no_grad():
        p_map0 = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        assert torch.allclose(p_map0[1], ref_p1, atol=1e-5)
        assert float((p_map0[1] - p_map0[2]).abs().max().item()) < 1e-5
        assert float((p_map0[1] - p_map0[3]).abs().max().item()) < 1e-5

        mid.bridge.group.w_out.weight.normal_(0.0, 0.05)
        mid.loop_gates.normal_(0.0, 0.1)
        mid.core_td_gates.normal_(0.0, 0.1)
        mid.pass_embeds.normal_(0.0, 0.05)

        p_map1 = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        assert torch.allclose(p_map1[1], ref_p1, atol=1e-5)


def test_midloop_strict_token_causality() -> None:
    pruned = _pruned_tiny_llama(seed=11)
    x = torch.randint(0, 128, (2, 16))
    x_fut = x.clone()
    x_fut[:, 7:] = (x_fut[:, 7:] + 3) % 128

    mid = SurgicalMidLoopLLM(
        _make_step3(pruned, seed=17),
        k_bridge=8,
        max_train_loops=3,
        loop_start=4,
        loop_end=8,
        freeze_connectome=True,
        seed=17,
    )
    with torch.no_grad():
        for rep in mid.repl_layers:
            if rep.bio_branch is not None:
                rep.bio_branch.w_out.weight.normal_(0.0, 0.05)
            if rep.rand_branch is not None:
                rep.rand_branch.down_proj.weight.normal_(0.0, 0.05)
        mid.bridge.group.w_out.weight.normal_(0.0, 0.05)
        mid.core_td_gates.fill_(0.3)

    mid.eval()
    with torch.no_grad():
        intact_map = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        fut_map = mid.forward_middle_loops(x_fut, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            assert float((intact_map[p][:, :7] - fut_map[p][:, :7]).abs().max().item()) == 0.0


def test_midloop_core_td_causal_lesion() -> None:
    pruned = _pruned_tiny_llama(seed=19)
    x = torch.randint(0, 128, (2, 16))

    mid = SurgicalMidLoopLLM(
        _make_step3(pruned, seed=23),
        k_bridge=8,
        max_train_loops=3,
        loop_start=4,
        loop_end=8,
        freeze_connectome=True,
        seed=23,
    )
    with torch.no_grad():
        for rep in mid.repl_layers:
            if rep.bio_branch is not None:
                rep.bio_branch.w_out.weight.normal_(0.0, 0.05)
            if rep.rand_branch is not None:
                rep.rand_branch.down_proj.weight.normal_(0.0, 0.05)
        mid.core_td_gates.fill_(0.4)

    mid.eval()
    with torch.no_grad():
        intact_map = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        mid.eval_disable_core_td = True
        lesion_map = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        mid.eval_disable_core_td = False

        assert float((intact_map[1] - lesion_map[1]).abs().max().item()) == 0.0
        assert float((intact_map[2] - lesion_map[2]).abs().max().item()) > 1e-6
        assert float((intact_map[3] - lesion_map[3]).abs().max().item()) > 1e-6


def test_midloop_locked_p1_vs_coadapt_gradients() -> None:
    pruned = _pruned_tiny_llama(seed=29)
    x = torch.randint(0, 128, (2, 16))

    # 1. Locked-P1
    s3_locked = _make_step3(pruned, seed=31)
    with torch.no_grad():
        for rep in s3_locked.repl_layers:
            if rep.bio_branch is not None:
                rep.bio_branch.w_out.weight.normal_(0.0, 0.04)
            if rep.rand_branch is not None:
                rep.rand_branch.down_proj.weight.normal_(0.0, 0.04)

    locked = SurgicalMidLoopLLM(
        s3_locked,
        k_bridge=8,
        max_train_loops=3,
        loop_start=4,
        loop_end=8,
        freeze_connectome=True,
        seed=31,
    )
    assert locked.connectome.trainable_parameter_count() == 0

    with torch.no_grad():
        locked.bridge.group.w_out.weight.normal_(0.0, 0.05)
        locked.core_td_gates.fill_(0.15)

    locked.train()
    out_map = locked.forward_middle_loops(x, n_loops=3, detach_between_loops=False, readout_passes=(1, 2, 3))
    loss = 0.3 * out_map[2].float().pow(2).mean() + 0.7 * out_map[3].float().pow(2).mean()
    loss.backward()

    for p_name, param in (
        ("bridge.w_out", locked.bridge.group.w_out.weight),
        ("loop_gates", locked.loop_gates),
        ("core_td_gates", locked.core_td_gates),
        ("pass_embeds", locked.pass_embeds),
    ):
        assert param.grad is not None, p_name
        assert torch.isfinite(param.grad).all(), p_name
        assert float(param.grad.abs().max().item()) > 0.0, p_name

    # 2. Co-adapted
    s3_co = _make_step3(pruned, seed=37)
    with torch.no_grad():
        for rep in s3_co.repl_layers:
            if rep.bio_branch is not None:
                rep.bio_branch.w_out.weight.normal_(0.0, 0.04)
            if rep.rand_branch is not None:
                rep.rand_branch.down_proj.weight.normal_(0.0, 0.04)

    co = SurgicalMidLoopLLM(
        s3_co,
        k_bridge=8,
        max_train_loops=3,
        loop_start=4,
        loop_end=8,
        freeze_connectome=False,
        seed=37,
    )

    for layer_idx in list(range(0, 4)) + list(range(8, 12)):
        for p in co.repl_layers[layer_idx].parameters():
            assert not p.requires_grad, f"prelude/coda layer {layer_idx} should be frozen"
    for layer_idx in range(4, 8):
        rep = co.repl_layers[layer_idx]
        for p in rep.pruned_mlp.parameters():
            assert not p.requires_grad, f"core pruned_mlp layer {layer_idx} should be frozen"
        assert rep.tx_proj.weight.requires_grad
        assert rep.bio_branch is not None and rep.bio_branch.w_out.weight.requires_grad
        assert rep.rand_branch is not None and rep.rand_branch.down_proj.weight.requires_grad

    assert co.connectome.w_global_raw.requires_grad
    assert not co.connectome.td_gates.requires_grad
    assert not co.connectome.pass_embeds.requires_grad

    with torch.no_grad():
        co.bridge.group.w_out.weight.normal_(0.0, 0.05)

    co.train()
    co_map = co.forward_middle_loops(x, n_loops=3, detach_between_loops=False, readout_passes=(1, 2, 3))
    loss_co = 0.2 * co_map[1].float().pow(2).mean() + 0.3 * co_map[2].float().pow(2).mean() + 0.5 * co_map[3].float().pow(2).mean()
    loss_co.backward()

    assert co.connectome.w_global_raw.grad is not None and float(co.connectome.w_global_raw.grad.abs().max().item()) > 0.0
    assert co.repl_layers[5].tx_proj.weight.grad is not None and float(co.repl_layers[5].tx_proj.weight.grad.abs().max().item()) > 0.0
    assert co.bridge.group.w_out.weight.grad is not None and float(co.bridge.group.w_out.weight.grad.abs().max().item()) > 0.0


def test_midloop_state_dict_roundtrip_and_stability() -> None:
    pruned = _pruned_tiny_llama(seed=41)
    x = torch.randint(0, 128, (2, 12))

    for freeze_flag in (True, False):
        s3_base = _make_step3(pruned, seed=43)
        with torch.no_grad():
            for rep in s3_base.repl_layers:
                if rep.bio_branch is not None:
                    rep.bio_branch.w_out.weight.normal_(0.0, 0.04)
                if rep.rand_branch is not None:
                    rep.rand_branch.down_proj.weight.normal_(0.0, 0.04)

        m1 = SurgicalMidLoopLLM(
            copy.deepcopy(s3_base),
            k_bridge=8,
            max_train_loops=3,
            loop_start=4,
            loop_end=8,
            freeze_connectome=freeze_flag,
            seed=43,
        )
        with torch.no_grad():
            m1.bridge.group.w_out.weight.normal_(0.0, 0.04)
            m1.core_td_gates.fill_(0.2)
            m1.loop_gates.fill_(0.35)

        m2 = SurgicalMidLoopLLM(
            copy.deepcopy(s3_base) if freeze_flag else _make_step3(pruned, seed=99),
            k_bridge=8,
            max_train_loops=3,
            loop_start=4,
            loop_end=8,
            freeze_connectome=freeze_flag,
            seed=99,
        )
        m2.load_midloop_state_dict(m1.midloop_state_dict())

        m1.eval()
        m2.eval()
        with torch.no_grad():
            assert torch.allclose(m1(x).logits, m2(x).logits, atol=1e-6)

        stab = m1.probe_midloop_stability(x[:1], n_passes=6)
        assert stab["nan_or_inf"] is False
        assert stab["n_passes"] == 6
        assert len(stab["norms"]) == 6
        assert torch.isfinite(torch.tensor(stab["cos_99_100"]))
