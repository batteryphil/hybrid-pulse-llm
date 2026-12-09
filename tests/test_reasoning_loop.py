"""CPU unit tests for multi-pass contrastive + CoT reasoning training."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from lora_middle_loop import LoRAMiddleLoopWrapper
from middle_loop_pulse import MiddleLoopHybridLLM
from reasoning_loop_trainer import (
    build_cot_batch,
    compute_cot_sft_loss,
    compute_reasoning_mc_loss,
    encode_mc_item,
    eval_reasoning_val_and_flips,
    score_mc_choices_from_logits,
)
from scattered_pulse import ScatteredHybridLLM


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids = [(ord(ch) % 90) + 10 for ch in text[:24]]
        return ids or [2]


def _tiny_llama(seed: int = 7, num_layers: int = 6) -> LlamaForCausalLM:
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


def test_score_mc_choices_matches_manual_calculation() -> None:
    torch.manual_seed(3)
    vocab = 128
    input_ids = torch.tensor(
        [
            [11, 12, 13, 21, 22, 0],
            [11, 12, 13, 31, 32, 33],
        ],
        dtype=torch.long,
    )
    prompt_len = 3
    choice_lens = [2, 3]
    logits = torch.randn(2, 6, vocab, requires_grad=True)
    scores = score_mc_choices_from_logits(logits, input_ids, prompt_len, choice_lens)

    lp = F.log_softmax(logits.detach(), dim=-1)
    manual_0 = 0.5 * (lp[0, 2, 21] + lp[0, 3, 22])
    manual_1 = (lp[1, 2, 31] + lp[1, 3, 32] + lp[1, 4, 33]) / 3.0
    assert torch.allclose(scores.detach(), torch.stack([manual_0, manual_1]), atol=1e-5)

    scores.sum().backward()
    assert logits.grad is not None and float(logits.grad.abs().sum().item()) > 0.0


def test_reasoning_mc_loss_grads_and_pass1_invariance() -> None:
    tok = _DummyTokenizer()
    item = {
        "prompt": "Question: ice melts above?",
        "choices": ["zero C", "hundred C", "minus fifty C"],
        "gold": 0,
    }
    inp, p_len, c_lens = encode_mc_item(tok, item, max_len=64)

    # 1. Non-LoRA MiddleLoopHybridLLM
    base_v2 = _tiny_llama(seed=11, num_layers=6)
    scat_v2 = ScatteredHybridLLM(base_v2, mode="scattered_cross_layer_mesh", seed=42)
    mid_v2 = MiddleLoopHybridLLM(
        scat_v2,
        bridge_type="pulse",
        k_bridge=16,
        max_train_loops=3,
        seed=77,
        rms_match_bridge=True,
        use_delta_input=True,
        use_pass_embed=True,
        use_pulse_feedback=True,
    )
    mid_v2.train()
    opt_v2 = torch.optim.AdamW([p for p in mid_v2.parameters() if p.requires_grad], lr=2e-3)
    for _ in range(2):
        opt_v2.zero_grad()
        loss_v2, info_v2 = compute_reasoning_mc_loss(mid_v2, inp, p_len, c_lens, gold=0, train_loops=3)
        assert torch.isfinite(loss_v2)
        assert set(info_v2.keys()) >= {"m1", "m2", "m3", "p1_correct", "p3_correct"}
        loss_v2.backward()
        opt_v2.step()
    mid_v2.remove_hooks()

    # 2. Pass-gated Refinement LoRA with frozen scattered adapters preserves Pass-1 exact 0.0 diff
    base_lora = _tiny_llama(seed=19, num_layers=6)
    scat_lora = ScatteredHybridLLM(base_lora, mode="scattered_cross_layer_mesh", seed=42)
    for p in scat_lora.modules_per_layer.parameters():
        p.requires_grad_(False)
    mid_lora = MiddleLoopHybridLLM(
        scat_lora,
        bridge_type="pulse",
        k_bridge=16,
        max_train_loops=3,
        seed=77,
        rms_match_bridge=True,
        use_delta_input=True,
        use_pass_embed=True,
        use_pulse_feedback=True,
    )
    wrap = LoRAMiddleLoopWrapper(mid_lora, lora_rank=8, lora_alpha=16.0, lora_active_from_pass=2)
    wrap.eval()
    with torch.no_grad():
        p1_before = wrap.forward_middle_loops(inp, n_loops=3, readout_passes=(1,))[1].clone()

    wrap.train()
    opt_l = torch.optim.AdamW(wrap.optimizer_param_groups(lora_lr=5e-3, bridge_lr=5e-3, adapter_lr=0.0))
    for step_idx in range(3):
        opt_l.zero_grad()
        loss_l, _ = compute_reasoning_mc_loss(wrap, inp, p_len, c_lens, gold=0, train_loops=3)
        assert torch.isfinite(loss_l)
        loss_l.backward()
        if step_idx >= 1:
            assert any(m.lora_B.grad is not None and m.lora_B.grad.abs().sum().item() > 0 for _, m in wrap.lora_modules)
            assert mid_lora.bridge.group.w_out.weight.grad.abs().sum().item() > 0  # type: ignore[union-attr]
        opt_l.step()

    wrap.eval()
    with torch.no_grad():
        p1_after = wrap.forward_middle_loops(inp, n_loops=3, readout_passes=(1,))[1]
        assert float((p1_after - p1_before).abs().max().item()) == 0.0
    wrap.remove_hooks()


def test_cot_sft_loss_ignores_prompt_mask_and_has_finite_grads() -> None:
    tok = _DummyTokenizer()
    ex = [
        {"prompt": "Q: 2+2?\nLet's solve step by step:\n", "target": "2+2 = 4. #### 4"},
        {"prompt": "Q: 3+5?\n", "target": "3+5 = 8."},
    ]
    batch_ids, attn_mask, loss_mask = build_cot_batch(tok, ex, max_len=64)

    base = _tiny_llama(seed=23, num_layers=6)
    scat = ScatteredHybridLLM(base, mode="scattered_cross_layer_mesh", seed=42)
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
    mid.train()
    loss_orig = compute_cot_sft_loss(mid, batch_ids, loss_mask, train_loops=3, attention_mask=attn_mask)
    assert torch.isfinite(loss_orig)

    # Zero out logits on prompt prefix positions should leave loss unchanged if only target tokens contribute
    class _FixedLogitsModel:
        def __init__(self, logits_1: torch.Tensor, logits_2: torch.Tensor, logits_3: torch.Tensor) -> None:
            self._m = {1: logits_1, 2: logits_2, 3: logits_3}

        def forward_middle_loops(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            del args, kwargs
            return self._m

    t = batch_ids.shape[1]
    l_a = torch.randn(2, t, 128, requires_grad=True)
    l_b = l_a.clone().detach().requires_grad_(True)
    loss_a = compute_cot_sft_loss(_FixedLogitsModel(l_a, l_a, l_a), batch_ids, loss_mask, train_loops=3)
    # Perturb logits on masked prompt positions (where loss_mask[:, 1:] == 0)
    perturb = torch.zeros_like(l_a)
    shifted_zero = (loss_mask[:, 1:] == 0.0)
    perturb[:, :-1, :][shifted_zero] = 25.0
    loss_b = compute_cot_sft_loss(_FixedLogitsModel(l_b + perturb, l_b + perturb, l_b + perturb), batch_ids, loss_mask, train_loops=3)
    assert torch.allclose(loss_a, loss_b, atol=1e-5)

    loss_orig.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0 for p in mid.parameters() if p.requires_grad)
    mid.remove_hooks()


def test_eval_reasoning_val_and_flips_counts_accurately() -> None:
    tok = _DummyTokenizer()
    items = [
        {"prompt": "Q1", "choices": ["alpha", "beta"], "gold": 0},   # P1 wrong (1), P2 right (0) -> w2r
        {"prompt": "Q2", "choices": ["alpha", "beta"], "gold": 1},   # P1 right (1), P2 wrong (0) -> r2w
        {"prompt": "Q3", "choices": ["alpha", "beta"], "gold": 0},   # P1 right (0), P2 right (0), P3 right (0)
        {"prompt": "Q4", "choices": ["alpha", "beta"], "gold": 1},   # P1 wrong (0), P2 wrong (0), P3 right (1)
    ]

    class _MockFlipModel:
        def __init__(self) -> None:
            self._idx = 0

        def eval(self) -> None:
            pass

        def set_collect_stats(self, enabled: bool) -> None:
            del enabled

        def forward_middle_loops(self, inp: torch.Tensor, **kwargs):  # type: ignore[no-untyped-def]
            del kwargs
            q_idx = self._idx
            self._idx += 1
            t = inp.shape[1]
            # [p1_pref, p2_pref, p3_pref] chosen choice indices per item
            prefs = [
                (1, 0, 0),  # Q1: w->r in P2 & P3
                (1, 0, 1),  # Q2: r->w in P2, recovered in P3
                (0, 0, 0),  # Q3: kept right
                (0, 0, 1),  # Q4: wrong P1/P2, fixed P3
            ][q_idx]
            outs = {}
            for p_num, pref in zip((1, 2, 3), prefs):
                lg = torch.zeros((2, t, 128))
                for pos in range(t - 1):
                    tgt = int(inp[pref, pos + 1].item())
                    lg[pref, pos, tgt] = 8.0
                outs[p_num] = lg
            return outs

    res = eval_reasoning_val_and_flips(_MockFlipModel(), items, tok, torch.device("cpu"), n_loops=3)
    assert res["n_items"] == 4
    assert abs(res["acc_by_pass"]["1"] - 0.50) < 1e-6
    assert abs(res["acc_by_pass"]["2"] - 0.50) < 1e-6
    assert abs(res["acc_by_pass"]["3"] - 1.00) < 1e-6
    assert res["flips"]["p1_to_p2"] == {
        "wrong_to_right": 1,
        "right_to_wrong": 1,
        "net_gain": 0,
        "kept_right": 1,
        "kept_wrong": 1,
    }
    assert res["flips"]["p1_to_p3"] == {
        "wrong_to_right": 2,
        "right_to_wrong": 0,
        "net_gain": 2,
        "kept_right": 2,
        "kept_wrong": 0,
    }
