"""CPU unit tests for stateful LIF carry, membrane telemetry, and feedback dynamical helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from run_feedback_experiment import (
    compute_effective_rank,
    compute_fft_peak,
    detect_cycle_period,
)
from scattered_pulse import ScatteredHybridLLM, ScatteredPulseNodeGroup
from triton_stable_bipolar_kernel import (
    stable_bipolar_lif_infer_stateful,
    stable_bipolar_lif_reference,
)


def _tiny_llama(seed: int = 3) -> LlamaForCausalLM:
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
    return LlamaForCausalLM(cfg).eval()


def test_stable_bipolar_lif_state_carry() -> None:
    """Verify split [0:12] + [12:24] with carried init_state matches single [0:24] call."""
    torch.manual_seed(7)
    bsz, seq_len, n_groups, n_neurons = 2, 24, 1, 13
    u = torch.randn(bsz, seq_len, n_groups, n_neurons) * 0.85
    w_rec = torch.randn(n_groups, n_neurons, n_neurons) * 0.08
    df = torch.full((n_groups, n_neurons), 0.75)
    ds = torch.full((n_groups, n_neurons), 0.96)
    th = torch.full((n_groups, n_neurons), 0.55)
    alpha = torch.softmax(torch.randn(n_groups, 4, n_neurons) * 0.3, dim=1)
    bs = torch.full((n_groups, n_neurons), 0.25)

    with torch.no_grad():
        p_full, state_full = stable_bipolar_lif_reference(
            u, w_rec, df, ds, th, alpha, bs, return_state=True
        )
        p_a, state_a = stable_bipolar_lif_reference(
            u[:, :12], w_rec, df, ds, th, alpha, bs, return_state=True
        )
        p_b, state_b = stable_bipolar_lif_reference(
            u[:, 12:], w_rec, df, ds, th, alpha, bs, init_state=state_a, return_state=True
        )

    p_cat = torch.cat([p_a, p_b], dim=1)
    assert float((p_full - p_cat).abs().max().item()) < 1e-5
    for sf, sb in zip(state_full, state_b):
        assert float((sf - sb).abs().max().item()) < 1e-5


def test_scattered_group_stateful_carry_and_membrane_stats() -> None:
    """Verify stateful LIF carry, reset_state, snapshot/restore, and membrane stats telemetry."""
    torch.manual_seed(11)
    grp = ScatteredPulseNodeGroup(d_model=32, k_nodes=12, gate_init=1.0, use_triton=False)
    torch.nn.init.normal_(grp.w_in.weight, std=0.4)
    torch.nn.init.normal_(grp.w_out.weight, std=0.1)

    x1 = torch.randn(1, 16, 32)
    x2 = torch.randn(1, 16, 32)

    with torch.no_grad():
        grp.carry_state = False
        grp.record_membrane_stats = True
        out_stateless_1, p_stateless_1 = grp(x1, return_stats=True)
        stats = grp.last_stats
        assert stats is not None
        for key in ("v_abs_mean", "v_abs_max", "m_abs_mean", "m_mean", "sparsity"):
            assert key in stats and math.isfinite(stats[key])

        out_stateless_2, p_stateless_2 = grp(x2, return_stats=True)

        # Carry state across x1 -> x2
        grp.reset_state()
        grp.carry_state = True
        out_car_1, p_car_1 = grp(x1, return_stats=True)
        assert torch.allclose(out_stateless_1, out_car_1, atol=1e-6)
        assert torch.allclose(p_stateless_1, p_car_1, atol=1e-6)

        snap_after_1 = grp.get_state()
        out_car_2, p_car_2 = grp(x2, return_stats=True)
        assert float((p_car_2 - p_stateless_2).abs().max().item()) > 1e-4

        # Restore snapshot and confirm identical second call
        grp.set_state(snap_after_1)
        out_car_2b, p_car_2b = grp(x2, return_stats=False)
        assert torch.allclose(out_car_2, out_car_2b, atol=1e-6)
        assert torch.allclose(p_car_2, p_car_2b, atol=1e-6)

        # Reset restores exact first-call behavior
        grp.reset_state()
        out_reset_2, _ = grp(x2, return_stats=False)
        assert torch.allclose(out_stateless_2, out_reset_2, atol=1e-6)

    # Also test wrapper snapshot/restore across ScatteredHybridLLM
    wrapped = ScatteredHybridLLM(_tiny_llama(), mode="scattered_cross_layer_mesh", seed=42)
    for mod in wrapped.modules_per_layer:
        mod.use_triton = False  # type: ignore[attr-defined]
        torch.nn.init.normal_(mod.w_in.weight, std=0.3)  # type: ignore[attr-defined]
        torch.nn.init.normal_(mod.w_out.weight, std=0.05)  # type: ignore[attr-defined]

    wrapped.eval()
    wrapped.set_carry_state(True)
    wrapped.set_record_membrane_stats(True)
    toks = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        _ = wrapped(toks)
        snap = wrapped.snapshot_states()
        out_a = wrapped(toks).logits
        wrapped.restore_states(snap)
        out_b = wrapped(toks).logits
        assert torch.allclose(out_a, out_b, atol=1e-6)
    wrapped.remove_hooks()


def test_feedback_dynamical_helpers() -> None:
    """Verify SVD effective rank, exact/vector cycle detection, and FFT frequency detection."""
    # Effective rank: rank-1 vs 4-orthogonal
    v = torch.randn(1, 32)
    rank1 = v.repeat(8, 1)
    assert abs(compute_effective_rank(rank1) - 1.0) < 1e-4

    q, _ = torch.linalg.qr(torch.randn(16, 4))
    ortho = q.T  # (4, 16) orthonormal rows -> all 4 singular values = 1.0
    assert abs(compute_effective_rank(ortho) - 4.0) < 1e-4

    # Cycle detection: fixed point & period-4 loop
    assert detect_cycle_period(["a", "b", "c", "c"]) == (3, 1)
    assert detect_cycle_period(["x0", "A", "B", "C", "D", "A"]) == (5, 4)
    assert detect_cycle_period(["u", "v", "w"]) == (None, None)

    vec_cycle = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([-1.0, 0.0]), np.array([0.0, -1.0]), np.array([1.01, 0.0])]
    assert detect_cycle_period(vec_cycle, tol=0.05) == (4, 4)

    # FFT peak: 100-sample sine wave of period 10 -> freq = 0.10
    t = np.arange(100, dtype=np.float64)
    sine = (0.5 + 0.25 * np.sin(2.0 * math.pi * 0.1 * t)).tolist()
    fft_info = compute_fft_peak(sine)
    assert abs(fft_info["dominant_freq"] - 0.1) < 1e-4
    assert abs(fft_info["dominant_period"] - 10.0) < 1e-2
    assert fft_info["power_ratio"] > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_triton_stateful_infer_matches_reference() -> None:
    """Verify Triton stateful inference kernel (runtime T=11 then T=17, N=13) matches reference."""
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    bsz, n_groups, n_neurons = 2, 1, 13
    u_a = torch.randn(bsz, 11, n_groups, n_neurons, device=device) * 0.85
    u_b = torch.randn(bsz, 17, n_groups, n_neurons, device=device) * 0.85
    w_rec = torch.randn(n_groups, n_neurons, n_neurons, device=device) * 0.08
    df = torch.full((n_groups, n_neurons), 0.75, device=device)
    ds = torch.full((n_groups, n_neurons), 0.96, device=device)
    th = torch.full((n_groups, n_neurons), 0.55, device=device)
    alpha = torch.softmax(torch.randn(n_groups, 4, n_neurons, device=device) * 0.3, dim=1)
    bs = torch.full((n_groups, n_neurons), 0.25, device=device)

    with torch.no_grad():
        p_ref_a, st_ref_a = stable_bipolar_lif_reference(
            u_a, w_rec, df, ds, th, alpha, bs, bf16_dot=True, return_state=True
        )
        p_ref_b, st_ref_b = stable_bipolar_lif_reference(
            u_b, w_rec, df, ds, th, alpha, bs, bf16_dot=True, init_state=st_ref_a, return_state=True
        )

        p_tri_a, st_tri_a = stable_bipolar_lif_infer_stateful(
            u_a, w_rec, df, ds, th, alpha, bs, init_state=None, use_triton=True
        )
        p_tri_b, st_tri_b = stable_bipolar_lif_infer_stateful(
            u_b, w_rec, df, ds, th, alpha, bs, init_state=st_tri_a, use_triton=True
        )

    assert float((p_ref_a - p_tri_a).abs().max().item()) < 1e-2
    assert float((p_ref_b - p_tri_b).abs().max().item()) < 1e-2
    for sr, st in zip(st_ref_b, st_tri_b):
        assert float((sr - st).abs().max().item()) < 1e-2

