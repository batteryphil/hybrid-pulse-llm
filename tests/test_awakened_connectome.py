"""Unit tests for 4 models in awakened_connectome.py."""

from __future__ import annotations

import os

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from awakened_connectome import (
    AwakenedConnectomePulseLLM,
    AwakenedMidLoopLoRALLM,
    IsoDenseAdapterLM,
    IsoLoRALM,
    LoRAMidLoopControlLM,
)


def _tiny_llama(seed: int = 7) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def test_param_ordering_and_zero_init_identity() -> None:
    # Exact SmolLM2-135M layer geometry (small vocab for fast test) to assert parameter ordering
    smol_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=576,
        intermediate_size=1536,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        max_position_embeddings=32,
    )
    m_lora = IsoLoRALM(LlamaForCausalLM(smol_cfg), rank=10, alpha=20.0)
    m_dense = IsoDenseAdapterLM(LlamaForCausalLM(smol_cfg), k_dense=84)
    m_local = AwakenedConnectomePulseLLM(
        LlamaForCausalLM(smol_cfg), nodes_per_layer=64, r_bus=128, use_axonal_bus=False, use_triton=False
    )
    m_awake = AwakenedConnectomePulseLLM(
        LlamaForCausalLM(smol_cfg), nodes_per_layer=64, r_bus=128, use_axonal_bus=True, use_triton=False
    )
    assert (
        m_local.trainable_parameter_count()
        < m_awake.trainable_parameter_count()
        < m_dense.trainable_parameter_count()
        < m_lora.trainable_parameter_count()
    )

    base = _tiny_llama(seed=7)
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        ref_logits = base(x).logits

    iso_lora = IsoLoRALM(copy.deepcopy(base), rank=8, alpha=16.0)
    iso_dense = IsoDenseAdapterLM(copy.deepcopy(base), k_dense=64)
    conn = AwakenedConnectomePulseLLM(
        copy.deepcopy(base),
        nodes_per_layer=64,
        r_bus=128,
        use_axonal_bus=True,
        max_train_passes=3,
        use_triton=False,
        seed=42,
    )
    mid = AwakenedMidLoopLoRALLM(
        connectome=conn,
        loop_start=4,
        loop_end=8,
        k_bridge=32,
        max_train_loops=3,
        lora_rank=8,
        lora_alpha=16.0,
        lora_active_from_pass=2,
        freeze_connectome=True,
    )

    # Zero-init identity for all four models
    with torch.no_grad():
        init_map = conn.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.allclose(init_map[1], ref_logits, atol=1e-5)
        assert torch.allclose(init_map[2], ref_logits, atol=1e-5)

        iso_lora_map = iso_lora.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.allclose(iso_lora_map[1], ref_logits, atol=1e-5)

        iso_dense_map = iso_dense.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.allclose(iso_dense_map[1], ref_logits, atol=1e-5)

        mid_map = mid.forward_passes(x, n_loops=3, readout_passes=(1, 2, 3))
        assert torch.allclose(mid_map[1], ref_logits, atol=1e-5)

    # adapter_state_dict / load_adapter_state_dict round-trip
    sd = conn.adapter_state_dict()
    conn2 = AwakenedConnectomePulseLLM(
        copy.deepcopy(base),
        nodes_per_layer=64,
        r_bus=128,
        use_axonal_bus=True,
        max_train_passes=3,
        use_triton=False,
        seed=42,
    )
    conn2.load_adapter_state_dict(sd)
    with torch.no_grad():
        out_a = conn.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        out_b = conn2.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.allclose(out_a[1], out_b[1], atol=1e-5)
        assert torch.allclose(out_a[2], out_b[2], atol=1e-5)

    sd_iso = iso_lora.adapter_state_dict()
    iso_lora2 = IsoLoRALM(copy.deepcopy(base), rank=8, alpha=16.0)
    iso_lora2.load_adapter_state_dict(sd_iso)
    with torch.no_grad():
        o_a = iso_lora.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        o_b = iso_lora2.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.allclose(o_a[1], o_b[1], atol=1e-5)

    sd_dense = iso_dense.adapter_state_dict()
    iso_dense2 = IsoDenseAdapterLM(copy.deepcopy(base), k_dense=64)
    iso_dense2.load_adapter_state_dict(sd_dense)
    with torch.no_grad():
        d_a = iso_dense.forward_passes(x, n_loops=1, readout_passes=(1,))
        d_b = iso_dense2.forward_passes(x, n_loops=1, readout_passes=(1,))
        assert torch.allclose(d_a[1], d_b[1], atol=1e-5)


def test_awakened_bus_unchoked_and_gradients() -> None:
    base = _tiny_llama(seed=7)
    x = torch.randint(0, 256, (2, 16))
    conn = AwakenedConnectomePulseLLM(
        copy.deepcopy(base),
        nodes_per_layer=64,
        r_bus=128,
        use_axonal_bus=True,
        max_train_passes=3,
        use_triton=False,
        seed=42,
    )
    conn.set_collect_stats(True)
    with torch.no_grad():
        conn.forward_passes(x, n_loops=2, readout_passes=(1,))
    stats = conn.get_last_stats()
    assert len(stats) >= 2
    mean_bu = sum(st["bu_drive_rms"] for st in stats[1:]) / len(stats[1:])
    assert mean_bu > 0.08

    opt = torch.optim.AdamW(conn.parameters(), lr=1e-2)
    for step in range(2):
        conn.zero_grad()
        out = conn.forward_passes(x, n_loops=2, detach_between_loops=False, readout_passes=(1, 2))
        loss = 0.4 * out[1].float().pow(2).mean() + 0.6 * out[2].float().pow(2).mean()
        loss.backward()
        opt.step()
        if step == 0:
            with torch.no_grad():
                for node in conn.layer_nodes:
                    node.w_out.weight.normal_(0.0, 0.03)

    # after step 2 (non-zero w_out), check gradients
    conn.zero_grad()
    out = conn.forward_passes(x, n_loops=2, detach_between_loops=False, readout_passes=(1, 2))
    loss = 0.4 * out[1].float().pow(2).mean() + 0.6 * out[2].float().pow(2).mean()
    loss.backward()
    for p in [
        conn.bus_write[0].weight,
        conn.bus_read[1].weight,
        conn.bu_gates,
        conn.td_gates,
        conn.w_rec_raw,
        conn.layer_nodes[0].w_in.weight,
        conn.layer_nodes[0].w_out.weight,
    ]:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 0.0

    # causal lesions: eval with bus disabled vs rec disabled
    conn.eval()
    conn.eval_loops = 1
    with torch.no_grad():
        logits_full = conn(x).logits
        conn.eval_disable_bus = True
        logits_no_bus = conn(x).logits
        conn.eval_disable_bus = False
        conn.eval_disable_rec = True
        logits_no_rec = conn(x).logits
        conn.eval_disable_rec = False
    assert float((logits_full - logits_no_bus).abs().max().item()) > 1e-4
    assert float((logits_full - logits_no_rec).abs().max().item()) > 1e-4


def test_awakened_midloop_locked_p1_and_stateful() -> None:
    base = _tiny_llama(seed=7)
    x = torch.randint(0, 256, (2, 16))
    conn = AwakenedConnectomePulseLLM(
        copy.deepcopy(base),
        nodes_per_layer=64,
        r_bus=128,
        use_axonal_bus=True,
        max_train_passes=3,
        use_triton=False,
        seed=42,
    )
    with torch.no_grad():
        for node in conn.layer_nodes:
            node.w_out.weight.normal_(0.0, 0.03)
        conn_p1 = conn.forward_passes(x, n_loops=1, readout_passes=(1,))[1]

    mid = AwakenedMidLoopLoRALLM(
        connectome=conn,
        loop_start=4,
        loop_end=8,
        k_bridge=32,
        max_train_loops=3,
        lora_rank=8,
        lora_alpha=16.0,
        lora_active_from_pass=2,
        freeze_connectome=True,
    )
    with torch.no_grad():
        for _, mod in mid.lora_modules:
            mod.lora_A.normal_(0.0, 0.05)
            mod.lora_B.normal_(0.0, 0.05)
        mid.bridge_node.w_out.weight.normal_(0.0, 0.04)
        mid.core_td_gates.fill_(0.25)

    mid.train()
    out = mid.forward_passes(x, n_loops=3, carry_pulse_state=True, readout_passes=(1, 2, 3))
    assert torch.allclose(out[1], conn_p1, atol=1e-5)
    assert float((out[1] - out[2]).abs().max().item()) > 1e-4

    loss = 0.25 * out[2].float().pow(2).mean() + 0.75 * out[3].float().pow(2).mean()
    loss.backward()
    assert mid.bridge_bus_read is not None and mid.bridge_bus_read.weight.grad is not None
    for p in (mid.bridge_bus_read.weight, mid.bridge_w_rec_raw, mid.loop_gates, mid.core_td_gates):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 0.0
    lora_grad_max = max(float(m.lora_B.weight.grad.abs().max().item()) if hasattr(m.lora_B, "weight") else float(m.lora_B.grad.abs().max().item()) for _, m in mid.lora_modules if m.lora_B.grad is not None)
    assert lora_grad_max > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
def test_awakened_gpu_triton_and_controls() -> None:
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    device = torch.device("cuda")
    base = _tiny_llama(seed=19).to(torch.bfloat16).to(device)
    x = torch.randint(0, 256, (2, 20), device=device)

    conn_tri = AwakenedConnectomePulseLLM(
        copy.deepcopy(base), nodes_per_layer=64, r_bus=128, use_axonal_bus=True, use_triton=True, seed=23
    ).to(device)
    with torch.no_grad():
        for node in conn_tri.layer_nodes:
            node.w_out.weight.normal_(0.0, 0.03)
    conn_ref = AwakenedConnectomePulseLLM(
        copy.deepcopy(base), nodes_per_layer=64, r_bus=128, use_axonal_bus=True, use_triton=False, seed=23
    ).to(device)
    conn_ref.load_adapter_state_dict(conn_tri.adapter_state_dict(), device=device)

    with torch.no_grad():
        lg_tri = conn_tri.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        lg_ref = conn_ref.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        cos_p2 = float(F.cosine_similarity(lg_tri[2].float().flatten(), lg_ref[2].float().flatten(), dim=0).item())
        assert cos_p2 > 0.90

    for mdl in (
        conn_tri,
        IsoLoRALM(copy.deepcopy(base), rank=8, alpha=16.0).to(device),
        IsoDenseAdapterLM(copy.deepcopy(base), k_dense=64).to(device),
    ):
        mdl.train()
        out = mdl.forward_passes(x, n_loops=1, readout_passes=(1,))[1]
        out.float().pow(2).mean().backward()
        grads = [p.grad for p in mdl.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)

    mid = AwakenedMidLoopLoRALLM(
        conn_tri, loop_start=4, loop_end=8, k_bridge=32, max_train_loops=3, lora_rank=8, lora_alpha=16.0
    ).to(device)
    mid.train()
    out_m = mid.forward_passes(x, n_loops=3, carry_pulse_state=True, readout_passes=(2, 3))
    loss_m = 0.35 * out_m[2].float().pow(2).mean() + 0.65 * out_m[3].float().pow(2).mean()
    loss_m.backward()
    assert mid.loop_gates.grad is not None and torch.isfinite(mid.loop_gates.grad).all()



def test_lora_midloop_control_locked_p1_and_param_parity() -> None:
    smol_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=576,
        intermediate_size=1536,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        max_position_embeddings=32,
    )
    bio_s1 = AwakenedConnectomePulseLLM(LlamaForCausalLM(smol_cfg), nodes_per_layer=64, use_axonal_bus=False, use_triton=False)
    bio_s1_cnt = bio_s1.trainable_parameter_count()
    bio_mid = AwakenedMidLoopLoRALLM(bio_s1, loop_start=11, loop_end=19, k_bridge=32, lora_rank=12, lora_alpha=24.0)
    total_bio_hybrid = bio_s1_cnt + bio_mid.trainable_parameter_count()

    lora_s1 = IsoLoRALM(LlamaForCausalLM(smol_cfg), rank=8, alpha=16.0)
    lora_s1_cnt = lora_s1.trainable_parameter_count()
    lora_mid = LoRAMidLoopControlLM(lora_s1, loop_start=11, loop_end=19, k_bridge=32, lora_rank=12, lora_alpha=24.0)
    total_lora_loop = lora_s1_cnt + lora_mid.trainable_parameter_count()

    lora_large = IsoLoRALM(LlamaForCausalLM(smol_cfg), rank=12, alpha=24.0).trainable_parameter_count()
    assert abs(total_bio_hybrid - total_lora_loop) / max(total_bio_hybrid, 1) < 0.02
    assert total_bio_hybrid < lora_large and total_lora_loop < lora_large

    base = _tiny_llama(seed=11)
    x = torch.randint(0, 256, (2, 16))
    s1 = IsoLoRALM(copy.deepcopy(base), rank=8, alpha=16.0)
    with torch.no_grad():
        for _, m in s1.lora_modules:
            m.lora_B.normal_(0.0, 0.04)
        s1_p1 = s1.forward_passes(x, n_loops=1, readout_passes=(1,))[1]

    ctrl = LoRAMidLoopControlLM(copy.deepcopy(s1), loop_start=4, loop_end=7, k_bridge=32, lora_rank=8, lora_alpha=16.0)
    with torch.no_grad():
        for _, m in ctrl.lora_modules:
            m.lora_B.normal_(0.0, 0.04)
        ctrl.bridge.w_out.weight.normal_(0.0, 0.04)
        ctrl_p = ctrl.forward_passes(x, n_loops=3, readout_passes=(1, 2, 3))
        assert torch.allclose(ctrl_p[1], s1_p1, atol=1e-5)
        assert float((ctrl_p[1] - ctrl_p[2]).abs().max().item()) > 1e-4

    ctrl.train()
    out = ctrl.forward_passes(x, n_loops=3, detach_between_loops=False, readout_passes=(1, 2, 3))
    loss = 0.35 * out[2].float().pow(2).mean() + 0.65 * out[3].float().pow(2).mean()
    loss.backward()
    for p in (ctrl.bridge.w_out.weight, ctrl.loop_gates):
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
    assert max(float(m.lora_B.grad.abs().max().item()) for _, m in ctrl.lora_modules if m.lora_B.grad is not None) > 0.0

    sd = ctrl.adapter_state_dict()
    ctrl2 = LoRAMidLoopControlLM(copy.deepcopy(s1), loop_start=4, loop_end=7, k_bridge=32, lora_rank=8, lora_alpha=16.0)
    ctrl2.load_adapter_state_dict(sd)
    with torch.no_grad():
        c2_out = ctrl2.forward_passes(x, n_loops=3, readout_passes=(1, 3))
        assert torch.allclose(c2_out[3], out[3], atol=1e-5)
