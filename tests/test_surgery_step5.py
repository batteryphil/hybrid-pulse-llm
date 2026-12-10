"""Unit tests for Step 5 iso-width +30% expansion + middle-core loop (`surgery_step5_expand.py`)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuron_surgery import physically_prune_mlp_neurons
from surgery_step5_expand import MultiGroupBioPulseBranch, SurgicalExpandedMidLoopLLM


def _tiny_llama(seed: int = 7, prune_keep: int | None = None) -> LlamaForCausalLM:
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
    if prune_keep is not None:
        keep = [torch.arange(prune_keep, dtype=torch.long) for _ in range(12)]
        return physically_prune_mlp_neurons(base, keep, in_place=True).eval()
    return base


def test_step5_zero_init_identity_pruned_and_intact() -> None:
    x = torch.randint(0, 128, (2, 16))
    for prune_keep, k_rand in ((54, 20), (None, 10)):
        base = _tiny_llama(seed=7, prune_keep=prune_keep)
        with torch.no_grad():
            ref = base(x).logits

        try:
            SurgicalExpandedMidLoopLLM(
                copy.deepcopy(base),
                k_bio=16,
                bio_group_size=8,
                k_rand=k_rand,
                c_bus=8,
                loop_start=3,
                loop_end=8,
                use_triton=False,
            )
            raise AssertionError("expected ValueError for 5/12 > 1/3")
        except ValueError:
            pass

        model = SurgicalExpandedMidLoopLLM(
            copy.deepcopy(base),
            k_bio=16,
            bio_group_size=8,
            k_rand=k_rand,
            c_bus=8,
            loop_start=4,
            loop_end=8,
            k_bridge=8,
            max_train_loops=3,
            use_triton=False,
            seed=13,
        )
        assert model.core_layer_fraction <= (1.0 / 3.0) + 1e-6
        assert model.core_weight_fraction <= (1.0 / 3.0) + 1e-6
        with torch.no_grad():
            lg_map = model.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
            for p in (1, 2, 3):
                assert torch.allclose(lg_map[p], ref, atol=1e-5)


def test_step5_strict_token_causality_3pass() -> None:
    base = _tiny_llama(seed=11, prune_keep=54)
    model = SurgicalExpandedMidLoopLLM(
        base,
        k_bio=16,
        bio_group_size=8,
        k_rand=20,
        c_bus=8,
        loop_start=4,
        loop_end=8,
        k_bridge=8,
        max_train_loops=3,
        use_triton=False,
        seed=17,
    )
    with torch.no_grad():
        for rep in model.repl_layers:
            rep.bio_branch.w_out.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]
            rep.rand_branch.down_proj.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]
        model.bridge.group.w_out.weight.normal_(0.0, 0.04)
        model.core_td_gates.fill_(0.3)

    x = torch.randint(0, 128, (2, 16))
    x_fut = x.clone()
    x_fut[:, 7:] = (x_fut[:, 7:] + 5) % 128

    model.eval()
    with torch.no_grad():
        m1 = model.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        m2 = model.forward_middle_loops(x_fut, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            assert float((m1[p][:, :7] - m2[p][:, :7]).abs().max().item()) == 0.0


def test_step5_core_td_lesion_and_frozen_base_grads() -> None:
    base = _tiny_llama(seed=19, prune_keep=None)
    model = SurgicalExpandedMidLoopLLM(
        base,
        k_bio=16,
        bio_group_size=8,
        k_rand=10,
        c_bus=8,
        loop_start=4,
        loop_end=8,
        k_bridge=8,
        max_train_loops=3,
        use_triton=False,
        seed=23,
    )
    for n, p in model.base_model.named_parameters():
        if "bio_branch" not in n and "rand_branch" not in n and "tx_proj" not in n and "rx_" not in n and "_delay_logits" not in n:
            assert not p.requires_grad, f"{n} must remain frozen"

    with torch.no_grad():
        for rep in model.repl_layers:
            rep.bio_branch.w_out.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
            rep.rand_branch.down_proj.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
        model.bridge.group.w_out.weight.normal_(0.0, 0.04)
        model.core_td_gates.fill_(0.35)

    x = torch.randint(0, 128, (2, 14))
    model.eval()
    with torch.no_grad():
        intact = model.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        model.eval_disable_core_td = True
        lesion = model.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        model.eval_disable_core_td = False
        assert float((intact[1] - lesion[1]).abs().max().item()) == 0.0
        assert float((intact[2] - lesion[2]).abs().max().item()) > 1e-6
        assert float((intact[3] - lesion[3]).abs().max().item()) > 1e-6

    model.train()
    out_map = model.forward_middle_loops(x, n_loops=3, detach_between_loops=False, readout_passes=(1, 2, 3))
    loss = 0.2 * out_map[1].float().pow(2).mean() + 0.3 * out_map[2].float().pow(2).mean() + 0.5 * out_map[3].float().pow(2).mean()
    loss.backward()

    for label, param in (
        ("bio.w_out", model.repl_layers[5].bio_branch.w_out.weight),  # type: ignore[union-attr]
        ("rand.down", model.repl_layers[5].rand_branch.down_proj.weight),  # type: ignore[union-attr]
        ("tx_proj", model.repl_layers[5].tx_proj.weight),
        ("rx_bio", model.repl_layers[5].rx_bio.weight),  # type: ignore[union-attr]
        ("rx_rand", model.repl_layers[5].rx_rand.weight),  # type: ignore[union-attr]
        ("w_global", model.w_global_raw),
        ("bridge.w_out", model.bridge.group.w_out.weight),
        ("loop_gates", model.loop_gates),
        ("core_td_gates", model.core_td_gates),
        ("pass_embeds", model.pass_embeds),
    ):
        assert param.grad is not None, label
        assert torch.isfinite(param.grad).all(), label
        assert float(param.grad.abs().max().item()) > 0.0, label


def test_step5_state_dict_roundtrip_and_diagnostics() -> None:
    base = _tiny_llama(seed=29, prune_keep=54)
    m1 = SurgicalExpandedMidLoopLLM(
        copy.deepcopy(base),
        k_bio=16,
        bio_group_size=8,
        k_rand=20,
        c_bus=8,
        loop_start=4,
        loop_end=8,
        k_bridge=8,
        max_train_loops=3,
        use_triton=False,
        seed=31,
    )
    with torch.no_grad():
        for rep in m1.repl_layers:
            rep.bio_branch.w_out.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]
            rep.rand_branch.down_proj.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]
        m1.bridge.group.w_out.weight.normal_(0.0, 0.04)
        m1.core_td_gates.fill_(0.2)
    m1.eval_loops = 3

    m2 = SurgicalExpandedMidLoopLLM(
        copy.deepcopy(base),
        k_bio=16,
        bio_group_size=8,
        k_rand=20,
        c_bus=8,
        loop_start=4,
        loop_end=8,
        k_bridge=8,
        max_train_loops=3,
        use_triton=False,
        seed=99,
    )
    m2.load_expanded_state_dict(m1.expanded_state_dict())
    m2.eval_loops = 3

    x = torch.randint(0, 128, (2, 12))
    m1.eval()
    m2.eval()
    with torch.no_grad():
        assert torch.allclose(m1(x).logits, m2(x).logits, atol=1e-6)

    diag = m1.analyze_connectome()
    assert diag["total_bus_axons"] == 12 * 8
    assert len(diag["layer_abs_matrix"]) == 12
    stab = m1.probe_midloop_stability(x[:1], n_passes=6)
    assert stab["nan_or_inf"] is False
    assert stab["n_passes"] == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for Triton parity test")
def test_step5_triton_multigroup_256_parity() -> None:
    torch.backends.cuda.preferred_blas_library("hipblas") if getattr(torch.version, "hip", None) else None
    device = torch.device("cuda")
    torch.manual_seed(123)
    b_tri = MultiGroupBioPulseBranch(d_model=64, k_bio=256, group_size=128, use_triton=True, seed=123).to(device)
    with torch.no_grad():
        b_tri.w_out.weight.normal_(0.0, 0.05)
    b_ref = copy.deepcopy(b_tri).to(device)
    b_ref.use_triton = False

    x = torch.randn(2, 24, 64, device=device, dtype=torch.bfloat16) * 0.4
    drv = torch.randn(2, 24, 256, device=device, dtype=torch.float32) * 0.2
    x_tri = x.clone().detach().requires_grad_(True)
    x_ref = x.clone().detach().requires_grad_(True)

    d_tri, p_tri, _ = b_tri(x_tri, bus_drive_bio=drv, return_stats=False)
    d_ref, p_ref, _ = b_ref(x_ref, bus_drive_bio=drv, return_stats=False)

    assert torch.allclose(p_tri, p_ref, atol=5e-2, rtol=5e-2)
    assert torch.allclose(d_tri.float(), d_ref.float(), atol=2e-2, rtol=2e-2)

    (d_tri.float().pow(2).sum()).backward()
    (d_ref.float().pow(2).sum()).backward()

    assert torch.allclose(b_tri.w_out.weight.grad, b_ref.w_out.weight.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(b_tri.w_in.weight.grad, b_ref.w_in.weight.grad, atol=3e-2, rtol=3e-2)
