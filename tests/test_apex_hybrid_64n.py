"""Unit tests for 64-node GlobalConnectomePulseLLM + Locked-P1 ConnectomeMidLoopLoRALLM."""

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

from connectome_refine_lora import ConnectomeMidLoopLoRALLM
from global_connectome_pulse import GlobalConnectomePulseLLM


def _tiny_llama(seed: int = 7) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def test_apex_64n_zero_init_and_locked_p1_parity() -> None:
    base = _tiny_llama(seed=7)
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        ref_logits = base(x).logits

    conn = GlobalConnectomePulseLLM(
        copy.deepcopy(base),
        nodes_per_layer=64,
        sparsity_p=1.0,
        max_train_passes=3,
        use_triton=False,
        seed=13,
    )
    assert conn.total_nodes == 12 * 64
    assert conn.active_synapse_count() == (12 * 64) * (12 * 64 - 1)

    with torch.no_grad():
        init_map = conn.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.allclose(init_map[1], ref_logits, atol=1e-5)
        assert torch.allclose(init_map[2], ref_logits, atol=1e-5)

        for node in conn.layer_nodes:
            node.w_out.weight.normal_(0.0, 0.03)
        s1_p1 = conn.forward_passes(x, n_loops=1, readout_passes=(1,))[1]

    mid = ConnectomeMidLoopLoRALLM(
        connectome=conn,
        k_bridge=32,
        max_train_loops=3,
        lora_rank=8,
        lora_alpha=16.0,
        lora_active_from_pass=2,
        loop_start=4,
        loop_end=8,
        freeze_connectome=True,
        seed=777,
    )
    assert mid.connectome.trainable_parameter_count() == mid.lora_parameter_count()
    assert not mid.connectome.w_global_raw.requires_grad
    assert all(not p.requires_grad for p in mid.connectome.layer_nodes.parameters())

    with torch.no_grad():
        for _, mod in mid.lora_modules:
            mod.lora_A.normal_(0.0, 0.05)
            mod.lora_B.normal_(0.0, 0.05)
        mid.bridge.group.w_out.weight.normal_(0.0, 0.04)
        mid.core_td_gates.fill_(0.25)

        m_map = mid.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        assert torch.allclose(m_map[1], s1_p1, atol=1e-5)
        assert float((m_map[1] - m_map[2]).abs().max().item()) > 1e-4

    mid.train()
    out = mid.forward_middle_loops(x, n_loops=3, detach_between_loops=False, readout_passes=(1, 2, 3))
    loss = 0.25 * out[2].float().pow(2).mean() + 0.75 * out[3].float().pow(2).mean()
    loss.backward()
    assert mid.bridge.group.w_out.weight.grad is not None
    assert torch.isfinite(mid.bridge.group.w_out.weight.grad).all()
    assert mid.core_td_gates.grad is not None and float(mid.core_td_gates.grad.abs().max().item()) > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for 64-node Triton parity")
def test_apex_64n_triton_stage1_and_stage2_gpu_grads() -> None:
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    device = torch.device("cuda")
    base = _tiny_llama(seed=19).to(torch.bfloat16).to(device)
    x = torch.randint(0, 128, (2, 20), device=device)

    conn_tri = GlobalConnectomePulseLLM(
        copy.deepcopy(base),
        nodes_per_layer=64,
        sparsity_p=1.0,
        max_train_passes=3,
        use_triton=True,
        seed=23,
    ).to(device)
    with torch.no_grad():
        for node in conn_tri.layer_nodes:
            node.w_out.weight.normal_(0.0, 0.03)
    conn_ref = copy.deepcopy(conn_tri).to(device)
    conn_ref.use_triton = False

    # Verify native BLOCK_N=64 Triton parity directly on layer 0 (atol=1e-2 vs FP32 reference)
    h_in = torch.randn(2, 20, 64, device=device, dtype=torch.bfloat16) * 0.3
    w_rec = conn_tri.effective_connectome()[:64, :64]
    o_t, p_t, _ = conn_tri.layer_nodes[0].forward_node(
        h_in, w_rec_eff=w_rec, ei_sign_local=conn_tri.ei_sign[:64], n_exc=51, n_inh=13, use_triton=True
    )
    o_r, p_r, _ = conn_ref.layer_nodes[0].forward_node(
        h_in, w_rec_eff=w_rec, ei_sign_local=conn_ref.ei_sign[:64], n_exc=51, n_inh=13, use_triton=False
    )
    assert torch.allclose(p_t, p_r, atol=2e-2, rtol=2e-2)
    assert torch.allclose(o_t.float(), o_r.float(), atol=2e-2, rtol=2e-2)

    with torch.no_grad():
        lt = conn_tri.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        lr = conn_ref.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.isfinite(lt[1]).all() and torch.isfinite(lt[2]).all()
        assert F.cosine_similarity(lt[1].float().reshape(1, -1), lr[1].float().reshape(1, -1)).item() > 0.90

    conn_tri.train()
    out1 = conn_tri.forward_passes(x, n_loops=2, detach_between_loops=False, readout_passes=(1, 2))
    loss1 = 0.4 * out1[1].float().pow(2).mean() + 0.6 * out1[2].float().pow(2).mean()
    loss1.backward()
    assert conn_tri.w_global_raw.grad is not None and torch.isfinite(conn_tri.w_global_raw.grad).all()
    assert float(conn_tri.w_global_raw.grad.abs().max().item()) > 0.0

    conn_tri.zero_grad()
    mid = ConnectomeMidLoopLoRALLM(
        connectome=conn_tri,
        k_bridge=32,
        max_train_loops=3,
        lora_rank=8,
        lora_alpha=16.0,
        lora_active_from_pass=2,
        loop_start=4,
        loop_end=8,
        freeze_connectome=True,
        seed=777,
    ).to(device)
    mid.bridge.group.use_triton = True
    mid.train()
    out2 = mid.forward_middle_loops(x, n_loops=3, detach_between_loops=False, readout_passes=(1, 2, 3))
    loss2 = 0.3 * out2[2].float().pow(2).mean() + 0.7 * out2[3].float().pow(2).mean()
    loss2.backward()
    assert mid.bridge.group.w_out.weight.grad is not None
    assert torch.isfinite(mid.bridge.group.w_out.weight.grad).all()
