"""Unit tests for Track 1 & Track 2 streaming-state & state-tracking models."""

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

from streaming_state_models import (
    ChunkedKVLoRALM,
    IsoDenseGRULM,
    IsoDiagSSMLM,
    StreamingBioLIFLM,
)


def _tiny_llama(seed: int = 17) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return LlamaForCausalLM(cfg).eval()


def test_streaming_param_ordering_and_zero_init() -> None:
    smol_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=576,
        intermediate_size=1536,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        max_position_embeddings=64,
    )
    m_bio = StreamingBioLIFLM(LlamaForCausalLM(smol_cfg), nodes_per_layer=64, use_triton=False)
    m_ssm = IsoDiagSSMLM(LlamaForCausalLM(smol_cfg), k_ssm=48)
    m_gru = IsoDenseGRULM(LlamaForCausalLM(smol_cfg), k_gru=56)
    m_lora = ChunkedKVLoRALM(LlamaForCausalLM(smol_cfg), rank=10, alpha=20.0)

    assert (
        m_bio.trainable_parameter_count()
        < m_ssm.trainable_parameter_count()
        < m_gru.trainable_parameter_count()
        < m_lora.trainable_parameter_count()
    )

    base = _tiny_llama(seed=17)
    x = torch.randint(0, 256, (2, 64))
    with torch.no_grad():
        ref_full = base(x).logits

    for ctor in (
        lambda b: ChunkedKVLoRALM(b, rank=4, alpha=8.0),
        lambda b: IsoDiagSSMLM(b, k_ssm=16),
        lambda b: IsoDenseGRULM(b, k_gru=16),
        lambda b: StreamingBioLIFLM(b, nodes_per_layer=64, use_triton=False),
    ):
        mdl = ctor(copy.deepcopy(base)).eval()
        with torch.no_grad():
            assert torch.allclose(mdl(x).logits, ref_full, atol=1e-5)
            ck_ref = mdl.forward_chunked_kv(x, chunk_size=32)
            assert ck_ref.shape == ref_full.shape
        sd = mdl.adapter_state_dict()
        mdl2 = ctor(copy.deepcopy(base)).eval()
        mdl2.load_adapter_state_dict(sd)
        with torch.no_grad():
            assert torch.allclose(mdl2(x).logits, ref_full, atol=1e-5)


def test_chunked_vs_streaming_and_cross_wipe_causality_cpu() -> None:
    base = _tiny_llama(seed=23)
    x = torch.randint(0, 256, (2, 128))
    x_pert = x.clone()
    x_pert[:, 3] = (x_pert[:, 3] + 7) % 256

    builders = [
        ("lora", lambda b: ChunkedKVLoRALM(b, rank=4, alpha=8.0), 1e-4, False),
        ("ssm", lambda b: IsoDiagSSMLM(b, k_ssm=16), 1e-4, True),
        ("gru", lambda b: IsoDenseGRULM(b, k_gru=16), 1e-4, True),
        ("bio", lambda b: StreamingBioLIFLM(b, nodes_per_layer=64, use_triton=False, seed=9), 1e-3, True),
    ]

    for name, ctor, tol, expects_cross_chunk in builders:
        mdl = ctor(copy.deepcopy(base)).eval()
        with torch.no_grad():
            for n, p in mdl.named_parameters():
                if any(tok in n for tok in ("w_out", "lora_B")):
                    p.normal_(0.0, 0.04)

            full_chunked = mdl.forward_chunked_kv(x, chunk_size=32)
            st = None
            stream_parts = []
            for start in range(0, 128, 32):
                lg, st = mdl.forward_streaming_step(x[:, start : start + 32], states=st)
                stream_parts.append(lg)
            stream_cat = torch.cat(stream_parts, dim=1)
            diff = float((full_chunked - stream_cat).abs().max().item())
            assert diff < tol, f"{name} chunked vs streaming diff={diff}"

            full_pert = mdl.forward_chunked_kv(x_pert, chunk_size=32)
            chunk2_delta = float((full_chunked[:, 64:96, :] - full_pert[:, 64:96, :]).abs().max().item())
            if expects_cross_chunk:
                assert chunk2_delta > 1e-5, f"{name} failed to propagate state across KV wipe!"
            else:
                assert chunk2_delta == 0.0, f"{name} leaked across KV wipe!"

        # Check finite gradients flowing from Chunk-2 loss
        mdl.train()
        mdl.zero_grad()
        out = mdl.forward_chunked_kv(x, chunk_size=32)
        loss = out[:, 64:96, :].float().pow(2).mean()
        loss.backward()
        grads = [p.grad for p in mdl.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)
        assert max(float(g.abs().max().item()) for g in grads) > 0.0

    # Extra check: wipe ablation on StreamingBioLIFLM zeros cross-chunk coupling
    bio = StreamingBioLIFLM(copy.deepcopy(base), nodes_per_layer=64, use_triton=False, seed=9).eval()
    with torch.no_grad():
        for node in bio.layer_nodes:
            node.w_out.weight.normal_(0.0, 0.04)
        bio.eval_wipe_state_at_chunks = True
        a = bio.forward_chunked_kv(x, chunk_size=32)
        b = bio.forward_chunked_kv(x_pert, chunk_size=32)
        assert float((a[:, 64:96, :] - b[:, 64:96, :]).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
def test_streaming_models_gpu_triton_equivalence() -> None:
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    device = torch.device("cuda")
    base = _tiny_llama(seed=31).to(torch.bfloat16).to(device)
    x = torch.randint(0, 256, (2, 128), device=device)

    for ctor in (
        lambda b: ChunkedKVLoRALM(b, rank=4, alpha=8.0).to(device),
        lambda b: IsoDiagSSMLM(b, k_ssm=16).to(device),
        lambda b: IsoDenseGRULM(b, k_gru=16).to(device),
        lambda b: StreamingBioLIFLM(b, nodes_per_layer=64, use_triton=True, seed=12).to(device),
    ):
        mdl = ctor(copy.deepcopy(base)).eval()
        with torch.no_grad():
            for n, p in mdl.named_parameters():
                if any(tok in n for tok in ("w_out", "lora_B")):
                    p.normal_(0.0, 0.03)
            ck = mdl.forward_chunked_kv(x, chunk_size=32)
            st = None
            parts = []
            for start in range(0, 128, 32):
                lg, st = mdl.forward_streaming_step(x[:, start : start + 32], states=st)
                parts.append(lg)
            sc = torch.cat(parts, dim=1)
            cos = float(F.cosine_similarity(ck.float().flatten(), sc.float().flatten(), dim=0).item())
            assert cos > 0.99

        mdl.train()
        mdl.zero_grad()
        loss = mdl.forward_chunked_kv(x, chunk_size=32)[:, 64:96, :].float().pow(2).mean()
        loss.backward()
        grads = [p.grad for p in mdl.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
