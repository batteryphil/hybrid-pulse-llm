"""CPU unit tests for the Global 30-Layer All-to-All Biological Connectome."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from global_connectome_pulse import GlobalConnectomePulseLLM
from reasoning_loop_trainer import compute_reasoning_mc_loss, encode_mc_item


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [(ord(ch) % 90) + 10 for ch in text[:20]] or [2]


def _tiny_llama(seed: int = 11, num_layers: int = 6) -> LlamaForCausalLM:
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


def test_zero_init_identity_mask_and_dales_law_signs() -> None:
    base = _tiny_llama(seed=5, num_layers=6)
    base.eval()
    x = torch.randint(0, 128, (2, 10), dtype=torch.long)
    with torch.no_grad():
        base_logits = base(x).logits

    full_conn = GlobalConnectomePulseLLM(
        base,
        nodes_per_layer=5,
        sparsity_p=1.0,
        max_train_passes=3,
        seed=42,
        use_triton=False,
    )
    full_conn.eval()
    n = full_conn.total_nodes
    assert n == 30
    assert full_conn.active_synapse_count() == n * (n - 1)
    assert torch.all(torch.diag(full_conn.connectome_mask) == 0.0)

    # Check Dale's Law signs across all columns
    w_eff = full_conn.effective_connectome()
    e_cols = full_conn.ei_sign > 0
    i_cols = full_conn.ei_sign < 0
    assert int(e_cols.sum().item()) == 24
    assert int(i_cols.sum().item()) == 6
    assert (w_eff[:, e_cols] >= 0.0).all()
    assert (w_eff[:, i_cols] <= 0.0).all()

    with torch.no_grad():
        outs = full_conn.forward_passes(x, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            assert torch.allclose(outs[p], base_logits, atol=1e-5)

    # Sparse 15% connectome keeps every row connected and < 40% edges active
    sparse_conn = GlobalConnectomePulseLLM(
        base,
        nodes_per_layer=5,
        sparsity_p=0.15,
        max_train_passes=3,
        seed=42,
        use_triton=False,
    )
    row_sums = sparse_conn.connectome_mask.sum(dim=1)
    assert (row_sums >= 1.0).all()
    assert 0 < sparse_conn.active_synapse_count() < int(0.40 * n * (n - 1))


def test_causality_bptt_top_down_gradients_and_lesion() -> None:
    base = _tiny_llama(seed=13, num_layers=6)
    conn = GlobalConnectomePulseLLM(
        base,
        nodes_per_layer=5,
        sparsity_p=1.0,
        max_train_passes=3,
        seed=99,
        use_triton=False,
    )
    # Non-zero w_out + distinct node drive so Pass 1/2/3 signals propagate cleanly
    with torch.no_grad():
        for mod in conn.layer_nodes:
            mod.w_out.weight.normal_(0.0, 0.20)  # type: ignore[union-attr]
            mod.v_thresh.fill_(0.25)  # type: ignore[union-attr]

    # 1. Strict causality across all 3 global passes (including top-down L_high -> L_low)
    conn.eval()
    x1 = torch.randint(0, 128, (1, 10), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 5:] = (x2[:, 5:] + 23) % 128
    with torch.no_grad():
        o1 = conn.forward_passes(x1, n_loops=3, readout_passes=(1, 2, 3))
        o2 = conn.forward_passes(x2, n_loops=3, readout_passes=(1, 2, 3))
        for p in (1, 2, 3):
            diff = float((o1[p][:, :5] - o2[p][:, :5]).abs().max().item())
            assert diff == 0.0, f"Future token leak at pass {p}: {diff}"

    # 2. Causal top-down lesion: disable_top_down leaves P1 identical, changes P2/P3
    with torch.no_grad():
        o_full = conn.forward_passes(x1, n_loops=3, readout_passes=(1, 2, 3), disable_top_down=False)
        o_notd = conn.forward_passes(x1, n_loops=3, readout_passes=(1, 2, 3), disable_top_down=True)
        assert float((o_full[1] - o_notd[1]).abs().max().item()) == 0.0
        assert float((o_full[2] - o_notd[2]).abs().max().item()) > 1e-4
        assert float((o_full[3] - o_notd[3]).abs().max().item()) > 1e-4

    # 3. End-to-end BPTT grads reach bottom-up, lateral, AND top-down edges + td_gates + pass_embeds
    conn.train()
    opt = torch.optim.AdamW([p for p in conn.parameters() if p.requires_grad], lr=5e-3)
    targets = torch.randint(0, 128, (1, 10), dtype=torch.long)
    opt.zero_grad()
    logits_map = conn.forward_passes(x1, n_loops=3, detach_between_loops=False, readout_passes=(1, 2, 3))
    loss = (
        0.2 * F.cross_entropy(logits_map[1].view(-1, 128), targets.view(-1))
        + 0.3 * F.cross_entropy(logits_map[2].view(-1, 128), targets.view(-1))
        + 0.5 * F.cross_entropy(logits_map[3].view(-1, 128), targets.view(-1))
    )
    loss.backward()

    g = conn.w_global_raw.grad
    assert g is not None
    n = conn.total_nodes
    k = conn.nodes_per_layer
    idx = torch.arange(n)
    layer_id = idx // k
    src_l = layer_id.view(1, n).expand(n, n)
    dst_l = layer_id.view(n, 1).expand(n, n)
    bu_grad = float(g[src_l < dst_l].abs().sum().item())
    lat_grad = float(g[src_l == dst_l].abs().sum().item())
    td_grad = float(g[src_l > dst_l].abs().sum().item())
    assert bu_grad > 0.0, "Zero gradient on bottom-up synapses"
    assert lat_grad > 0.0, "Zero gradient on lateral synapses"
    assert td_grad > 0.0, "Zero gradient on top-down synapses"
    assert conn.td_gates.grad is not None and float(conn.td_gates.grad.abs().sum().item()) > 0.0
    assert conn.pass_embeds.grad is not None and float(conn.pass_embeds.grad.abs().sum().item()) > 0.0


def test_reasoning_loss_state_roundtrip_and_diagnostics() -> None:
    tok = _DummyTokenizer()
    base = _tiny_llama(seed=29, num_layers=6)
    conn = GlobalConnectomePulseLLM(
        base,
        nodes_per_layer=4,
        sparsity_p=1.0,
        max_train_passes=3,
        seed=7,
        use_triton=False,
    )
    conn.train()
    item = {"prompt": "Question: water freezes?", "choices": ["yes", "no", "maybe"], "gold": 0}
    inp, p_len, c_lens = encode_mc_item(tok, item, max_len=48)
    loss, info = compute_reasoning_mc_loss(conn, inp, p_len, c_lens, gold=0, train_loops=3)
    assert torch.isfinite(loss)
    assert set(info.keys()) >= {"m1", "m2", "m3"}
    loss.backward()

    # Diagnostics
    stats = conn.analyze_connectome()
    assert len(stats["layer_abs_matrix"]) == 6
    assert len(stats["layer_abs_matrix"][0]) == 6
    assert abs(stats["bu_share"] + stats["lat_share"] + stats["td_share"] - 1.0) < 1e-5

    conn.eval()
    p_ids = torch.randint(0, 128, (1, 12), dtype=torch.long)
    dyn = conn.probe_connectome_dynamics(tok, p_ids, n_passes=6, carry_pulse_state=True)
    assert len(dyn["curves"]["cos_to_p1"]) == 6
    assert "3" in dyn["layer_rasters"]
    assert len(dyn["layer_corr_p3"]) == 6

    # Adapter save/load round-trip
    with torch.no_grad():
        for mod in conn.layer_nodes:
            mod.w_out.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
        ref_out = conn.forward_passes(p_ids, n_loops=3, readout_passes=(3,))[3]

    sd = conn.adapter_state_dict()
    fresh_base = _tiny_llama(seed=29, num_layers=6)
    fresh_conn = GlobalConnectomePulseLLM(
        fresh_base,
        nodes_per_layer=4,
        sparsity_p=1.0,
        max_train_passes=3,
        seed=7,
        use_triton=False,
    )
    fresh_conn.load_adapter_state_dict(sd)
    fresh_conn.eval()
    with torch.no_grad():
        reloaded_out = fresh_conn.forward_passes(p_ids, n_loops=3, readout_passes=(3,))[3]
    assert torch.allclose(ref_out, reloaded_out, atol=1e-6)
