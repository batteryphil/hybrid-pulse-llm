"""CPU unit tests for Step 3 all-to-all bidirectional surgical connectome (`surgery_step3_connectome.py`)."""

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


def _pruned_tiny_llama(seed: int = 7) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    base = LlamaForCausalLM(cfg).eval()
    keep = [torch.arange(54, dtype=torch.long) for _ in range(4)]
    return physically_prune_mlp_neurons(base, keep, in_place=True).eval()


def test_step3_zero_init_causality_topdown_lesion_and_grads() -> None:
    pruned = _pruned_tiny_llama(seed=7)
    x = torch.randint(0, 128, (2, 16))
    x_fut = x.clone()
    x_fut[:, 7:] = (x_fut[:, 7:] + 3) % 128
    with torch.no_grad():
        ref_logits = pruned(x).logits

    for name, k_bio, k_rand in (("bio_all2all", 16, 0), ("bio_plus_random_all2all", 8, 8)):
        conn = SurgicalConnectomeLLM(
            copy.deepcopy(pruned),
            k_bio=k_bio,
            k_rand=k_rand,
            c_bus=8,
            gate_init=0.25,
            use_triton=False,
            seed=13,
        )
        assert conn.active_synapse_count() == (4 * 8) * (4 * 8 - 1)
        assert conn.trainable_parameter_count() > 0
        for n, p in conn.base_model.named_parameters():
            if "bio_branch" not in n and "rand_branch" not in n and "tx_proj" not in n and "rx_" not in n and "_delay_logits" not in n:
                assert not p.requires_grad, f"{name}: {n}"

        with torch.no_grad():
            p_map0 = conn.forward_passes(x, n_loops=2, readout_passes=(1, 2))
            assert torch.allclose(p_map0[1], ref_logits, atol=1e-5), f"{name} P1 init"
            assert torch.allclose(p_map0[2], ref_logits, atol=1e-5), f"{name} P2 init"

        # Activate output heads & test causality + top-down causal lesion + multi-pass grads
        with torch.no_grad():
            for rep in conn.repl_layers:
                if rep.bio_branch is not None:
                    rep.bio_branch.w_out.weight.normal_(0.0, 0.05)
                if rep.rand_branch is not None:
                    rep.rand_branch.down_proj.weight.normal_(0.0, 0.05)

        conn.eval()
        with torch.no_grad():
            conn.eval_disable_top_down = False
            intact_map = conn.forward_passes(x, n_loops=2, readout_passes=(1, 2))
            conn.eval_disable_top_down = True
            lesion_map = conn.forward_passes(x, n_loops=2, readout_passes=(1, 2))
            conn.eval_disable_top_down = False

            assert float((intact_map[1] - lesion_map[1]).abs().max().item()) == 0.0, name
            assert float((intact_map[2] - lesion_map[2]).abs().max().item()) > 1e-6, name

            fut_map = conn.forward_passes(x_fut, n_loops=2, readout_passes=(1, 2))
            assert float((intact_map[1][:, :7] - fut_map[1][:, :7]).abs().max().item()) == 0.0, name
            assert float((intact_map[2][:, :7] - fut_map[2][:, :7]).abs().max().item()) == 0.0, name

        conn.train()
        out_map = conn.forward_passes(x, n_loops=2, detach_between_loops=False, readout_passes=(1, 2))
        loss = 0.4 * out_map[1].float().pow(2).mean() + 0.6 * out_map[2].float().pow(2).mean()
        loss.backward()

        assert conn.w_global_raw.grad is not None and float(conn.w_global_raw.grad.abs().max().item()) > 0.0
        assert conn.td_gates.grad is not None and torch.isfinite(conn.td_gates.grad).all()
        rep0 = conn.repl_layers[0]
        assert rep0.tx_proj.weight.grad is not None and torch.isfinite(rep0.tx_proj.weight.grad).all()
        if k_bio > 0:
            assert rep0.rx_bio is not None and rep0.rx_bio.weight.grad is not None
        if k_rand > 0:
            assert rep0.rx_rand is not None and rep0.rx_rand.weight.grad is not None


def test_step3_adapter_state_dict_and_diagnostics() -> None:
    pruned = _pruned_tiny_llama(seed=19)
    m1 = SurgicalConnectomeLLM(copy.deepcopy(pruned), k_bio=8, k_rand=8, c_bus=8, use_triton=False, seed=21)
    with torch.no_grad():
        for rep in m1.repl_layers:
            rep.bio_branch.w_out.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]
            rep.rand_branch.down_proj.weight.normal_(0.0, 0.04)  # type: ignore[union-attr]

    m2 = SurgicalConnectomeLLM(copy.deepcopy(pruned), k_bio=8, k_rand=8, c_bus=8, use_triton=False, seed=99)
    m2.load_adapter_state_dict(m1.adapter_state_dict())

    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        assert torch.allclose(m1(x).logits, m2(x).logits, atol=1e-6)

    diag = m1.analyze_connectome()
    assert diag["total_bus_axons"] == 32
    assert len(diag["layer_abs_matrix"]) == 4
    assert len(diag["layer_abs_matrix"][0]) == 4

    dyn = m1.probe_connectome_dynamics(x[:1], n_passes=6)
    assert len(dyn["curves"]["rel_step_delta"]) == 6
    assert torch.isfinite(torch.tensor(dyn["final_cos_to_p1"]))
