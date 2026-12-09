"""CPU unit tests for ConnectomeMidLoopLoRALLM (30L Connectome + Pass-2/3 LoRA)."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from connectome_refine_lora import ConnectomeMidLoopLoRALLM
from global_connectome_pulse import GlobalConnectomePulseLLM
from reasoning_loop_trainer import compute_reasoning_mc_loss, encode_mc_item


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [(ord(ch) % 90) + 10 for ch in text[:20]] or [2]


def _tiny_llama(seed: int = 17, num_layers: int = 6) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
    )
    return LlamaForCausalLM(cfg)


def test_zero_init_equivalence_and_one_third_guardrail() -> None:
    base = _tiny_llama(seed=5, num_layers=6)
    conn = GlobalConnectomePulseLLM(
        base, nodes_per_layer=4, sparsity_p=1.0, max_train_loops=3 if False else 3, seed=42, use_triton=False
    ) if False else GlobalConnectomePulseLLM(
        base, nodes_per_layer=4, sparsity_p=1.0, max_train_passes=3, seed=42, use_triton=False
    )
    # Give connectome non-trivial weights first (like a warm-started checkpoint!)
    with torch.no_grad():
        for mod in conn.layer_nodes:
            mod.w_out.weight.normal_(0.0, 0.15)  # type: ignore[union-attr]
            mod.v_thresh.fill_(0.25)  # type: ignore[union-attr]

    x = torch.randint(0, 128, (2, 10), dtype=torch.long)
    conn.eval()
    with torch.no_grad():
        conn_p1 = conn.forward_passes(x, n_loops=1, readout_passes=(1,))[1].clone()

    # Over-1/3 core raises ValueError
    with pytest.raises(ValueError, match="exceeds 1/3 guardrail"):
        ConnectomeMidLoopLoRALLM(conn, k_bridge=16, loop_start=1, loop_end=4)

    comb = ConnectomeMidLoopLoRALLM(
        conn,
        k_bridge=16,
        max_train_loops=3,
        lora_rank=8,
        lora_alpha=16.0,
        lora_active_from_pass=2,
        freeze_connectome=True,
    )
    assert comb.looped_layer_fraction <= (1.0 / 3.0) + 1e-6
    assert comb.looped_weight_fraction <= (1.0 / 3.0) + 1e-6

    comb.eval()
    with torch.no_grad():
        outs = comb.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            assert torch.allclose(outs[p], conn_p1, atol=1e-5)
        outs_ch, ch_list = comb.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3), return_core_hiddens=True)
        assert len(ch_list) == 3
        assert torch.allclose(outs_ch[3], outs[3], atol=1e-6)


def test_causality_frozen_p1_invariance_core_td_lesion_and_roundtrip() -> None:
    tok = _DummyTokenizer()
    base = _tiny_llama(seed=21, num_layers=6)
    conn = GlobalConnectomePulseLLM(
        base, nodes_per_layer=4, sparsity_p=1.0, max_train_passes=3, seed=42, use_triton=False
    )
    with torch.no_grad():
        for mod in conn.layer_nodes:
            mod.w_out.weight.normal_(0.0, 0.15)  # type: ignore[union-attr]
            mod.v_thresh.fill_(0.25)  # type: ignore[union-attr]

    comb = ConnectomeMidLoopLoRALLM(
        conn,
        k_bridge=16,
        max_train_loops=3,
        lora_rank=8,
        lora_alpha=16.0,
        lora_active_from_pass=2,
        freeze_connectome=True,
    )

    x = torch.randint(0, 128, (2, 10), dtype=torch.long)
    comb.eval()
    with torch.no_grad():
        p1_before = comb.forward_middle_loops(x, n_loops=3, readout_passes=(1,))[1].clone()

    item = {"prompt": "Question: heat makes ice?", "choices": ["melt", "freeze", "boil"], "gold": 0}
    inp, p_len, c_lens = encode_mc_item(tok, item, max_len=48)

    comb.train()
    opt = torch.optim.AdamW(comb.optimizer_param_groups(lora_lr=5e-3, bridge_lr=5e-3, connectome_lr=0.0))
    for step_idx in range(3):
        opt.zero_grad()
        loss, _ = compute_reasoning_mc_loss(comb, inp, p_len, c_lens, gold=0, train_loops=3)
        assert torch.isfinite(loss)
        loss.backward()

        assert any(m.lora_B.grad is not None and m.lora_B.grad.abs().sum().item() > 0 for _, m in comb.lora_modules)
        assert comb.bridge.group.w_out.weight.grad.abs().sum().item() > 0  # type: ignore[union-attr]
        if step_idx >= 1:
            assert any(m.lora_A.grad is not None and m.lora_A.grad.abs().sum().item() > 0 for _, m in comb.lora_modules)
            assert comb.loop_gates.grad is not None and comb.loop_gates.grad.abs().sum().item() > 0
            assert comb.pass_embeds.grad is not None and comb.pass_embeds.grad.abs().sum().item() > 0
            assert comb.core_td_gates.grad is not None and comb.core_td_gates.grad.abs().sum().item() > 0
        opt.step()

    # Exact 0.0 Pass-1 invariance despite 3 training updates + non-zero P2/P3 changes
    comb.eval()
    with torch.no_grad():
        outs_after = comb.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        assert float((outs_after[1] - p1_before).abs().max().item()) == 0.0
        assert float((outs_after[2] - outs_after[1]).abs().max().item()) > 1e-4
        assert float((outs_after[3] - outs_after[2]).abs().max().item()) > 1e-4

        # Enable non-zero core_td_gates & test causal lesion + strict token causality
        comb.core_td_gates.fill_(0.8)
        o_full = comb.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3), disable_core_top_down=False)
        o_notd = comb.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3), disable_core_top_down=True)
        assert float((o_full[1] - o_notd[1]).abs().max().item()) == 0.0
        assert float((o_full[2] - o_notd[2]).abs().max().item()) > 1e-4
        assert float((o_full[3] - o_notd[3]).abs().max().item()) > 1e-4

        x_fut = x.clone()
        x_fut[:, 5:] = (x_fut[:, 5:] + 17) % 128
        o_c1 = comb.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        o_c2 = comb.forward_middle_loops(x_fut, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            diff = float((o_c1[p][:, :5] - o_c2[p][:, :5]).abs().max().item())
            assert diff == 0.0, f"Future token leak at pass {p}: {diff}"

        # Round-trip save/load
        payload = comb.state_dict_payload()
        fresh_base = _tiny_llama(seed=21, num_layers=6)
        fresh_conn = GlobalConnectomePulseLLM(
            fresh_base, nodes_per_layer=4, sparsity_p=1.0, max_train_passes=3, seed=42, use_triton=False
        )
        fresh_comb = ConnectomeMidLoopLoRALLM(
            fresh_conn,
            k_bridge=16,
            max_train_loops=3,
            lora_rank=8,
            lora_alpha=16.0,
            lora_active_from_pass=2,
            freeze_connectome=True,
        )
        fresh_comb.load_state_dict_payload(payload)
        fresh_comb.eval()
        reloaded = fresh_comb.forward_middle_loops(x, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            assert torch.allclose(o_full[p], reloaded[p], atol=1e-6)
