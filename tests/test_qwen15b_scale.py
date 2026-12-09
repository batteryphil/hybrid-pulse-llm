"""CPU unit tests for Qwen2.5-1.5B scaling upgrades (bf16, gradient checkpointing, Locked-P1 no-grad, acc_norm)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from connectome_refine_lora import ConnectomeMidLoopLoRALLM
from global_connectome_pulse import GlobalConnectomePulseLLM
from reasoning_loop_trainer import compute_reasoning_mc_loss, score_mc_choices_from_logits


def _tiny_qwen2(dtype: torch.dtype = torch.bfloat16) -> Qwen2ForCausalLM:
    torch.manual_seed(11)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    return model


def test_score_mc_choices_sliced_and_acc_norm_parity() -> None:
    torch.manual_seed(3)
    C, T, V = 4, 14, 256
    prompt_len = 8
    choice_lens = [3, 5, 2, 4]
    choice_byte_lens = [11, 21, 7, 16]
    logits = torch.randn(C, T, V, dtype=torch.bfloat16, requires_grad=True)
    input_ids = torch.randint(0, V, (C, T), dtype=torch.long)

    # 1. Token-mean parity vs explicit full log_softmax
    lp = F.log_softmax(logits.detach().float(), dim=-1)
    ref_mean = []
    ref_norm = []
    for c_idx, (cl, bl) in enumerate(zip(choice_lens, choice_byte_lens)):
        tgt = input_ids[c_idx, prompt_len : prompt_len + cl]
        tok_lp = lp[c_idx, prompt_len - 1 : prompt_len + cl - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        ref_mean.append(tok_lp.mean())
        ref_norm.append(tok_lp.sum() / float(bl))

    sc_mean = score_mc_choices_from_logits(logits, input_ids, prompt_len, choice_lens)
    sc_norm = score_mc_choices_from_logits(
        logits, input_ids, prompt_len, choice_lens, choice_byte_lens=choice_byte_lens
    )
    assert torch.allclose(sc_mean, torch.stack(ref_mean), atol=1e-5, rtol=1e-5)
    assert torch.allclose(sc_norm, torch.stack(ref_norm), atol=1e-5, rtol=1e-5)
    sc_norm.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_qwen2_bf16_connectome_zero_init_and_grad_checkpoint_parity() -> None:
    torch.manual_seed(21)
    x = torch.randint(0, 256, (2, 12), dtype=torch.long)

    base_fp32 = _tiny_qwen2(dtype=torch.float32)
    base_bf16 = _tiny_qwen2(dtype=torch.bfloat16)
    with torch.no_grad():
        raw_bf16 = base_bf16(x).logits

    conn_no_ckpt = GlobalConnectomePulseLLM(
        copy.deepcopy(base_bf16),
        nodes_per_layer=8,
        sparsity_p=1.0,
        use_triton=False,
        gradient_checkpointing=False,
        seed=5,
    )
    conn_ckpt = GlobalConnectomePulseLLM(
        copy.deepcopy(base_bf16),
        nodes_per_layer=8,
        sparsity_p=1.0,
        use_triton=False,
        gradient_checkpointing=True,
        seed=5,
    )
    conn_ckpt.load_adapter_state_dict(conn_no_ckpt.adapter_state_dict())

    with torch.no_grad():
        p1_out = conn_ckpt.forward_passes(x, n_loops=2, readout_passes=(1, 2))
        assert torch.allclose(p1_out[1], raw_bf16, atol=1e-4, rtol=1e-4)

    # Activate w_out weights so top-down + bottom-up paths carry non-trivial grads
    for m1, m2 in zip(conn_no_ckpt.layer_nodes, conn_ckpt.layer_nodes):
        with torch.no_grad():
            m1.w_out.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
            m2.w_out.weight.copy_(m1.w_out.weight)  # type: ignore[union-attr]

    conn_no_ckpt.train()
    conn_ckpt.train()
    loss1 = conn_no_ckpt.forward_passes(x, n_loops=2, readout_passes=(2,))[2].float().pow(2).mean()
    loss2 = conn_ckpt.forward_passes(x, n_loops=2, readout_passes=(2,))[2].float().pow(2).mean()
    loss1.backward()
    loss2.backward()

    assert conn_ckpt.w_global_raw.grad is not None and torch.isfinite(conn_ckpt.w_global_raw.grad).all()
    assert torch.allclose(conn_no_ckpt.w_global_raw.grad, conn_ckpt.w_global_raw.grad, atol=1e-5, rtol=1e-4)  # type: ignore[arg-type]
    assert conn_ckpt.td_gates.grad is not None and torch.isfinite(conn_ckpt.td_gates.grad).all()
    del base_fp32


def test_qwen2_bf16_combined_locked_p1_checkpoint_and_no_grad_parity() -> None:
    torch.manual_seed(33)
    base_bf16 = _tiny_qwen2(dtype=torch.bfloat16)

    def _make_combined(ckpt_flag: bool) -> ConnectomeMidLoopLoRALLM:
        conn = GlobalConnectomePulseLLM(
            copy.deepcopy(base_bf16),
            nodes_per_layer=8,
            sparsity_p=1.0,
            use_triton=False,
            gradient_checkpointing=ckpt_flag,
            seed=9,
        )
        for mod in conn.layer_nodes:
            with torch.no_grad():
                mod.w_out.weight.normal_(0.0, 0.03)  # type: ignore[union-attr]
        comb = ConnectomeMidLoopLoRALLM(
            connectome=conn,
            k_bridge=16,
            max_train_loops=3,
            lora_rank=4,
            lora_alpha=8.0,
            lora_active_from_pass=2,
            freeze_connectome=True,
            gradient_checkpointing=ckpt_flag,
            seed=9,
        )
        with torch.no_grad():
            for _, lmod in comb.lora_modules:
                lmod.lora_B.normal_(0.0, 0.02)
            comb.bridge.group.w_out.weight.normal_(0.0, 0.02)
            comb.core_td_gates.fill_(0.05)
        return comb

    m_no_ckpt = _make_combined(False)
    m_ckpt = _make_combined(True)
    m_ckpt.load_state_dict_payload(m_no_ckpt.state_dict_payload())

    assert m_ckpt.loop_start == 2 and m_ckpt.loop_end == 4
    assert m_ckpt.looped_layer_fraction <= (1.0 / 3.0) + 1e-6

    input_ids = torch.randint(0, 256, (3, 12), dtype=torch.long)
    choice_lens = [3, 4, 2]
    choice_byte_lens = [10, 14, 7]

    m_no_ckpt.train()
    m_ckpt.train()
    l_no, _ = compute_reasoning_mc_loss(
        m_no_ckpt, input_ids, prompt_len=7, choice_lens=choice_lens, gold=1, train_loops=3, tau=4.0, choice_byte_lens=choice_byte_lens
    )
    l_ck, _ = compute_reasoning_mc_loss(
        m_ckpt, input_ids, prompt_len=7, choice_lens=choice_lens, gold=1, train_loops=3, tau=4.0, choice_byte_lens=choice_byte_lens
    )
    assert torch.allclose(l_no, l_ck, atol=1e-5)
    l_no.backward()
    l_ck.backward()

    # Locked connectome must have zero grad; LoRA + bridge + core_td_gates must have matching finite grads
    assert m_ckpt.connectome.w_global_raw.grad is None
    assert m_ckpt.core_td_gates.grad is not None and torch.isfinite(m_ckpt.core_td_gates.grad).all()
    assert torch.allclose(m_no_ckpt.core_td_gates.grad, m_ckpt.core_td_gates.grad, atol=1e-5, rtol=1e-4)  # type: ignore[arg-type]
    assert torch.allclose(
        m_no_ckpt.lora_modules[0][1].lora_B.grad,  # type: ignore[arg-type]
        m_ckpt.lora_modules[0][1].lora_B.grad,  # type: ignore[arg-type]
        atol=1e-5,
        rtol=1e-4,
    )
