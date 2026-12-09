"""CPU unit tests for the 100% Pure Biological Numerical-Pulse LM."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaAttention

from pure_pulse_lm import (
    PurePulseLM,
    build_iso_tiny_transformer,
    generate_transformer_text,
    transformer_body_parameter_count,
)


class _DummyTokenizer:
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [(ord(ch) % 90) + 10 for ch in text[:16]] or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(i) for i in ids)


@pytest.mark.parametrize("use_connectome", [True, False])
def test_zero_attention_causality_dales_law_and_grads(use_connectome: bool) -> None:
    model = PurePulseLM(
        vocab_size=128,
        d_model=32,
        num_layers=4,
        n_temporal_groups=1,
        n_inter_groups=2,
        group_size=16,
        use_connectome=use_connectome,
        use_triton=False,
    )

    # 1. Zero attention or standard transformer activation modules anywhere
    forbidden = (nn.MultiheadAttention, LlamaAttention, nn.SiLU, nn.GELU)
    for mod in model.modules():
        assert not isinstance(mod, forbidden), f"Unexpected transformer module: {type(mod)}"

    # 2. Strict token causality (0.0 diff on tokens 0..4)
    model.eval()
    x1 = torch.randint(0, 128, (2, 12), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 5:] = (x2[:, 5:] + 19) % 128
    with torch.no_grad():
        o1 = model(x1, return_stats=True, return_rasters=True)
        assert o1.layer_rasters.shape == (4, 12)
        assert len(model.get_last_stats()) == 4
        o2 = model(x2)
        diff = float((o1.logits[:, :5] - o2.logits[:, :5]).abs().max().item())
        assert diff == 0.0, f"Future token leak: {diff}"

    # 3. Dale's Law signs on cross-layer connectome columns
    if use_connectome:
        w_cr = model.layers[2].temporal_pool.effective_cross_weights()
        assert w_cr is not None
        prev_signs = model.layers[2].temporal_pool.cross_ei_sign.view(-1)  # type: ignore[union-attr]
        assert (w_cr[:, prev_signs > 0] >= 0.0).all()
        assert (w_cr[:, prev_signs < 0] <= 0.0).all()

    # 4. Finite non-zero backward gradients into embeddings, LIF, delays & connectome
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    opt.zero_grad()
    logits = model(x1).logits
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 128), x1[:, 1:].reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()

    assert model.embed_tokens.weight.grad is not None and model.embed_tokens.weight.grad.abs().sum().item() > 0
    for pool in (model.layers[1].temporal_pool, model.layers[1].inter_pool):
        assert pool.w_in.weight.grad.abs().sum().item() > 0  # type: ignore[union-attr]
        assert pool.w_out.weight.grad.abs().sum().item() > 0  # type: ignore[union-attr]
        assert pool.w_rec_raw.grad.abs().sum().item() > 0  # type: ignore[union-attr]
        assert pool.tau_fast_logit.grad.abs().sum().item() > 0  # type: ignore[union-attr]
        assert pool.tau_slow_logit.grad.abs().sum().item() > 0  # type: ignore[union-attr]
        assert pool.v_thresh.grad.abs().sum().item() > 0  # type: ignore[union-attr]
    if use_connectome:
        w_g = model.layers[2].temporal_pool.w_cross_raw.grad  # type: ignore[union-attr]
        assert w_g is not None and w_g.abs().sum().item() > 0
    opt.step()

    # 5. Generation & connectome block analysis run cleanly
    tok = _DummyTokenizer()
    txt = model.generate_text(tok, "Once upon a", max_new_tokens=6, temperature=0.0)
    assert isinstance(txt, str) and len(txt) > 0
    blocks = model.analyze_connectome_blocks()
    assert len(blocks["layer_abs_matrix"]) == 4


def test_iso_tiny_transformer_matches_body_params() -> None:
    tok = _DummyTokenizer()
    pulse = PurePulseLM(
        vocab_size=256,
        d_model=128,
        num_layers=4,
        n_temporal_groups=2,
        n_inter_groups=4,
        group_size=32,
        use_connectome=True,
        use_triton=False,
    )
    target_body = pulse.body_parameter_count()
    tf = build_iso_tiny_transformer(
        vocab_size=256,
        target_body_params=target_body,
        d_model=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
    )
    tf_body = transformer_body_parameter_count(tf)
    rel_diff = abs(tf_body - target_body) / float(target_body)
    assert rel_diff < 0.05, f"Body params mismatched: pulse={target_body}, tf={tf_body}"

    x = torch.randint(0, 256, (2, 10), dtype=torch.long)
    out = tf(x).logits
    assert out.shape == (2, 10, 256)
    out.sum().backward()
    txt = generate_transformer_text(tf, tok, "Once upon a", max_new_tokens=5, temperature=0.7)
    assert isinstance(txt, str) and len(txt) > 0
