"""Track 2: Cross-KV-Wipe Natural Streaming Memory & Re-Occurring Word Recall (W=64).

Tests all 4 strictly parameter-matched streaming models (`Bio-LIF` has the FEWEST trainable
parameters) on continuous natural language under hard Transformer KV-cache eviction every W=64
tokens (`base_full_kv`, `base_chunked_w64`, `ctrl_iso_lora`, `ctrl_iso_diag_ssm`,
`ctrl_iso_dense_gru`, `bio_local_lif`), with universal external causal state-wipe ablations
on ALL models across two held-out splits (`WikiText-2 Test` and `SciQ Test`).
"""

from __future__ import annotations

import os

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
except Exception:
    pass

from run_feedback_experiment import prepare_training_data
from run_reality_proof_stage1 import _cosine_warmup, mcnemar_exact
from run_smartness_benchmark import MODEL_ID, _load_rows, _texts_to_chunks
from streaming_state_models import (
    ChunkedKVLoRALM,
    IsoDenseGRULM,
    IsoDiagSSMLM,
    StreamingBioLIFLM,
)

MODEL_ORDER: list[str] = [
    "base_chunked_w64",
    "ctrl_iso_lora",
    "ctrl_iso_diag_ssm",
    "ctrl_iso_dense_gru",
    "bio_local_lif",
]

DISPLAY_LABELS: dict[str, str] = {
    "base_full_kv": "Frozen Base Full-KV (ref)",
    "base_chunked_w64": "Base Chunked W=64 (0p)",
    "ctrl_iso_lora": "Iso-LoRA r=10 (3.05M)",
    "ctrl_iso_diag_ssm": "Diag-SSM k=48 (2.51M)",
    "ctrl_iso_dense_gru": "Dense GRU k=56 (2.53M)",
    "bio_local_lif": "Bio-LIF 64n (2.39M)",
}

PLOT_COLORS: dict[str, str] = {
    "base_chunked_w64": "#64748b",
    "ctrl_iso_lora": "#dc2626",
    "ctrl_iso_diag_ssm": "#d97706",
    "ctrl_iso_dense_gru": "#7c3aed",
    "bio_local_lif": "#16a34a",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sciq_test_chunks(tokenizer: Any, seq_len: int = 256, max_chunks: int = 64) -> torch.Tensor:
    """Load strictly held-out SciQ test split formatted identically to QA chunks."""
    rows = _load_rows(
        "datasets--allenai--sciq/snapshots/*/data/test-*.parquet",
        "allenai/sciq",
        None,
        "test",
        ["question", "correct_answer"],
    )
    texts = [
        f"Question: {str(row['question']).strip()}\nAnswer: {str(row['correct_answer']).strip()}"
        for row in rows
    ]
    chunks = _texts_to_chunks(tokenizer, texts, seq_len=seq_len)
    return chunks[:max_chunks]


def _slice_masks(seq_len: int, chunk_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return boolean masks over prediction positions t=0..seq_len-2 (predicting token idx=1..seq_len-1)."""
    tgt_idx = torch.arange(1, seq_len, device=device)
    boundary = (tgt_idx >= chunk_size) & ((tgt_idx % chunk_size) < 12)
    chunk0 = tgt_idx < chunk_size
    midchunk = (tgt_idx >= chunk_size) & ((tgt_idx % chunk_size) >= 32)
    return boundary, chunk0, midchunk


def build_cross_kv_reoccur_mask(
    token_tensor: torch.Tensor,
    tokenizer: Any,
    chunk_size: int = 64,
    min_chars: int = 4,
) -> tuple[torch.Tensor, int]:
    """Boolean mask over target positions (N, seq_len-1) for cross-KV re-occurring content words.

    True at prediction offset j (predicting token at t = j + 1 >= chunk_size) iff token x[t]:
      1. appeared strictly inside an earlier KV-wiped chunk x[: (t // chunk_size) * chunk_size],
      2. did NOT appear inside the active chunk's visible KV prefix x[(t // chunk_size) * chunk_size : t],
      3. decodes (stripped) to an alphabetic content word of length >= min_chars (relaxes to 3 if < 50 hits).
    """
    seq = token_tensor.cpu()
    bsz, seq_len = int(seq.shape[0]), int(seq.shape[1])
    unique_ids = sorted(set(seq.reshape(-1).tolist()))

    def _compute(min_c: int) -> torch.Tensor:
        valid_id = {
            tid: (lambda s: len(s) >= min_c and s.isalpha())(tokenizer.decode([tid]).strip())
            for tid in unique_ids
        }
        mask = torch.zeros((bsz, seq_len - 1), dtype=torch.bool)
        for row_i in range(bsz):
            row = seq[row_i].tolist()
            prior_wiped: set[int] = set()
            local_seen: set[int] = set()
            for t in range(seq_len):
                if t > 0 and t % chunk_size == 0:
                    prior_wiped.update(local_seen)
                    local_seen.clear()
                tok = row[t]
                if t >= chunk_size and valid_id.get(tok, False) and (tok in prior_wiped) and (tok not in local_seen):
                    mask[row_i, t - 1] = True
                local_seen.add(tok)
        return mask

    chosen_min = int(min_chars)
    mask_out = _compute(chosen_min)
    if int(mask_out.sum().item()) < 50 and chosen_min > 3:
        chosen_min = 3
        mask_out = _compute(chosen_min)
    return mask_out, chosen_min


def paired_t_summary(vec_a: np.ndarray, vec_b: np.ndarray) -> dict[str, float]:
    """Two-sided paired t-test comparing vec_a vs vec_b (delta = vec_b - vec_a; negative = B has lower NLL)."""
    if vec_a.shape != vec_b.shape or vec_a.size < 2:
        return {"n": int(vec_a.size), "mean_diff": 0.0, "se": 0.0, "t_stat": 0.0, "p_value": 1.0}
    diff = vec_b.astype(np.float64) - vec_a.astype(np.float64)
    n = int(diff.size)
    mean_d = float(diff.mean())
    std_d = float(diff.std(ddof=1))
    se = std_d / math.sqrt(n)
    t_stat = mean_d / max(se, 1e-12)
    p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return {
        "n": n,
        "mean_diff": mean_d,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_val,
    }


def compute_weighted_streaming_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    input_ids: torch.Tensor,
    boundary_mask: torch.Tensor,
    boundary_weight: float = 2.0,
    temp: float = 1.5,
) -> torch.Tensor:
    """Weighted CE + full-context KL distillation over logits[:, :-1] predicting input_ids[:, 1:]."""
    s_pred = student_logits[:, :-1, :].float()
    t_pred = teacher_logits[:, :-1, :].float()
    targets = input_ids[:, 1:]

    weights = torch.ones_like(targets, dtype=torch.float32)
    weights[:, boundary_mask] = float(boundary_weight)
    w_norm = weights / weights.sum().clamp(min=1.0)

    ce_tok = F.cross_entropy(s_pred.reshape(-1, s_pred.size(-1)), targets.reshape(-1), reduction="none").view_as(targets)
    ce_loss = (ce_tok * w_norm).sum()

    s_logp = F.log_softmax(s_pred / temp, dim=-1)
    t_prob = F.softmax(t_pred / temp, dim=-1)
    kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * (temp * temp)
    kl_loss = (kl_tok * w_norm).sum()

    return 0.55 * ce_loss + 0.45 * kl_loss


@torch.no_grad()
def eval_streaming_split(
    model: torch.nn.Module,
    data_tensor: torch.Tensor,
    reoccur_mask: torch.Tensor,
    device: torch.device,
    chunk_size: int = 64,
    batch_size: int = 8,
    wipe_state_externally: bool = False,
    full_kv_mode: bool = False,
) -> tuple[dict[str, Any], np.ndarray, list[int]]:
    """Evaluate PPL breakdown + cross-KV re-occurring word recall on one split.

    Returns (metrics_dict, boundary_nll_flat_np, reoccur_top1_hits).
    Note: when wipe_state_externally=True, every W=chunk_size chunk is fed independently so
    recurrent state resets identically across ALL architectures (`Iso-LoRA`, `SSM`, `GRU`, `Bio-LIF`).
    """
    model.eval()
    seq_len = int(data_tensor.shape[1])
    if seq_len % chunk_size != 0:
        raise ValueError(f"Expected seq_len {seq_len} divisible by chunk_size {chunk_size}")
    n_chunks = seq_len // chunk_size
    b_mask, c0_mask, mid_mask = _slice_masks(seq_len, chunk_size, device)

    tot_nll, tot_n = 0.0, 0
    b_nll, b_n = 0.0, 0
    c0_nll, c0_n = 0.0, 0
    mid_nll, mid_n = 0.0, 0
    re_nll, re_n = 0.0, 0
    re_hits: list[int] = []
    boundary_nll_chunks: list[np.ndarray] = []

    for i in range(0, data_tensor.shape[0], batch_size):
        batch = data_tensor[i : i + batch_size].to(device)
        rm_b = reoccur_mask[i : i + batch_size].to(device)
        bsz = int(batch.shape[0])

        if full_kv_mode:
            logits = model(input_ids=batch, attention_mask=None, use_cache=False).logits
        elif wipe_state_externally:
            chunks = batch.reshape(bsz * n_chunks, chunk_size)
            logits = model.forward_chunked_kv(chunks, chunk_size=chunk_size).reshape(bsz, seq_len, -1)  # type: ignore[operator]
        else:
            logits = model.forward_chunked_kv(batch, chunk_size=chunk_size)  # type: ignore[operator]

        pred = logits[:, :-1, :].float()
        tgt = batch[:, 1:]
        tok_nll = F.cross_entropy(pred.reshape(-1, pred.size(-1)), tgt.reshape(-1), reduction="none").view_as(tgt)

        tot_nll += float(tok_nll.sum().item())
        tot_n += int(tok_nll.numel())

        b_vals = tok_nll[:, b_mask]
        b_nll += float(b_vals.sum().item())
        b_n += int(b_vals.numel())
        boundary_nll_chunks.append(b_vals.detach().cpu().numpy().reshape(-1))

        c0_vals = tok_nll[:, c0_mask]
        c0_nll += float(c0_vals.sum().item())
        c0_n += int(c0_vals.numel())

        mid_vals = tok_nll[:, mid_mask]
        mid_nll += float(mid_vals.sum().item())
        mid_n += int(mid_vals.numel())

        if rm_b.any():
            re_vals = tok_nll[rm_b]
            re_nll += float(re_vals.sum().item())
            re_n += int(re_vals.numel())
            top1_ok = (pred.argmax(dim=-1)[rm_b] == tgt[rm_b]).int().cpu().tolist()
            re_hits.extend(top1_ok)

    metrics = {
        "stream_ppl_w64": math.exp(min(tot_nll / max(tot_n, 1), 20.0)),
        "boundary_ppl_w64": math.exp(min(b_nll / max(b_n, 1), 20.0)),
        "chunk0_ppl": math.exp(min(c0_nll / max(c0_n, 1), 20.0)),
        "midchunk_ppl": math.exp(min(mid_nll / max(mid_n, 1), 20.0)),
        "reoccur_ppl": math.exp(min(re_nll / max(re_n, 1), 20.0)) if re_n > 0 else float("nan"),
        "reoccur_top1_acc": float(np.mean(re_hits)) if re_hits else 0.0,
        "reoccur_n_tokens": int(re_n),
        "n_sequences": int(data_tensor.shape[0]),
        "n_boundary_tokens": int(b_n),
    }
    b_flat = np.concatenate(boundary_nll_chunks, axis=0) if boundary_nll_chunks else np.zeros((0,), dtype=np.float32)
    return metrics, b_flat, re_hits


def eval_split_with_causal_wipe(
    model: torch.nn.Module,
    name: str,
    split_tensor: torch.Tensor,
    reoccur_mask: torch.Tensor,
    device: torch.device,
    chunk_size: int = 64,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[int], list[int]]:
    """Run both intact streaming AND externally state-wiped evaluation on a split."""
    intact_m, b_intact, hits_intact = eval_streaming_split(
        model, split_tensor, reoccur_mask, device, chunk_size=chunk_size, batch_size=8, wipe_state_externally=False
    )
    wiped_m, b_wiped, hits_wiped = eval_streaming_split(
        model, split_tensor, reoccur_mask, device, chunk_size=chunk_size, batch_size=8, wipe_state_externally=True
    )

    # Cross-check built-in eval_wipe_state_at_chunks on Bio-LIF matches external chunk wipe!
    internal_wipe_check_ppl = None
    if name == "bio_local_lif" and hasattr(model, "eval_wipe_state_at_chunks"):
        model.eval_wipe_state_at_chunks = True  # type: ignore[attr-defined]
        internal_m, _, _ = eval_streaming_split(
            model, split_tensor, reoccur_mask, device, chunk_size=chunk_size, batch_size=8, wipe_state_externally=False
        )
        model.eval_wipe_state_at_chunks = False  # type: ignore[attr-defined]
        internal_wipe_check_ppl = float(internal_m["boundary_ppl_w64"])

    causal_boundary = paired_t_summary(b_wiped, b_intact)  # negative diff => intact has LOWER NLL than wiped
    causal_reoccur = (
        mcnemar_exact(hits_wiped, hits_intact) if hits_wiped and len(hits_wiped) == len(hits_intact) else {"p_value": 1.0, "n01": 0, "n10": 0, "net_gain": 0}
    )

    out = {
        "intact": intact_m,
        "state_wiped": wiped_m,
        "delta_stream_ppl": float(intact_m["stream_ppl_w64"] - wiped_m["stream_ppl_w64"]),
        "delta_boundary_ppl": float(intact_m["boundary_ppl_w64"] - wiped_m["boundary_ppl_w64"]),
        "delta_reoccur_ppl": float(intact_m["reoccur_ppl"] - wiped_m["reoccur_ppl"]),
        "delta_reoccur_acc": float(intact_m["reoccur_top1_acc"] - wiped_m["reoccur_top1_acc"]),
        "causal_boundary_ttest": causal_boundary,
        "causal_reoccur_mcnemar": causal_reoccur,
    }
    if internal_wipe_check_ppl is not None:
        out["bio_internal_wipe_boundary_ppl_check"] = internal_wipe_check_ppl
    return out, b_intact, b_wiped, hits_intact, hits_wiped


@torch.no_grad()
def measure_streaming_step_metrics(
    model: torch.nn.Module,
    sample_batch: torch.Tensor,
    device: torch.device,
    chunk_size: int = 64,
    warmup: int = 2,
    iters: int = 6,
) -> dict[str, float]:
    """Measure true online chunk-by-chunk forward_streaming_step tok/s and bio stats."""
    model.eval()
    xb = sample_batch.to(device)
    seq_len = int(xb.shape[1])
    n_chunks = seq_len // chunk_size

    def _run_once() -> None:
        states = None
        for c in range(n_chunks):
            chunk = xb[:, c * chunk_size : (c + 1) * chunk_size]
            _, states = model.forward_streaming_step(chunk, states=states)  # type: ignore[operator]

    for _ in range(warmup):
        _run_once()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _run_once()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    tok_per_s = float(iters * xb.shape[0] * (n_chunks * chunk_size)) / elapsed

    fire_rate = 1.0
    sparsity = 0.0
    rel_delta_norm = 0.0
    if hasattr(model, "set_collect_stats"):
        model.set_collect_stats(True)  # type: ignore[operator]
        _ = model.forward_chunked_kv(xb[:2], chunk_size=chunk_size)  # type: ignore[operator]
        stats = model.get_last_stats()  # type: ignore[operator]
        model.set_collect_stats(False)  # type: ignore[operator]
        if stats:
            fire_rate = float(np.mean([s.get("fire_rate", 1.0) for s in stats]))
            sparsity = float(np.mean([s.get("sparsity", 0.0) for s in stats]))
            rel_delta_norm = float(np.mean([s.get("rel_delta_norm", 0.0) for s in stats]))

    return {
        "stream_tok_per_s": tok_per_s,
        "fire_rate": fire_rate,
        "sparsity": sparsity,
        "rel_delta_norm": rel_delta_norm,
    }


def _trainable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def _load_trainable_state_dict(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    del missing
    if unexpected:
        raise RuntimeError(f"Unexpected keys while loading trainable checkpoint: {unexpected}")


def train_and_eval_model(
    model_name: str,
    build_fn: Callable[[], torch.nn.Module],
    lr: float,
    base_teacher: torch.nn.Module,
    wiki_chunks: dict[str, torch.Tensor],
    qa_chunks: torch.Tensor,
    val_wiki: torch.Tensor,
    val_reoccur_mask: torch.Tensor,
    test_wiki: torch.Tensor,
    test_wiki_mask: torch.Tensor,
    sciq_test: torch.Tensor,
    sciq_test_mask: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Train one streaming model cleanly via 600 pure natural streaming steps and evaluate."""
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"track2_stream_{model_name}_s{args.seed}_best.pt"
    last_path = ckpt_dir / f"track2_stream_{model_name}_s{args.seed}_last.pt"

    set_seed(args.seed)
    model = build_fn().to(device)
    n_trainable = int(model.trainable_parameter_count())  # type: ignore[operator]
    print(f"\n=== [{model_name}] trainable={n_trainable:,} params | lr={lr:.1e} ===", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_warmup(args.steps, warmup=60, min_ratio=0.10))

    start_step = 0
    best_step = 0
    best_boundary_ppl = 1e9
    best_fallback_ppl = 1e9
    history: list[dict[str, float]] = []
    train_elapsed = 0.0
    peak_vram_mb = 0.0

    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        _load_trainable_state_dict(model, ckpt["trainable_state"])
        if ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_step = int(ckpt.get("step", 0))
        best_step = int(ckpt.get("best_step", 0))
        best_boundary_ppl = float(ckpt.get("best_boundary_ppl", 1e9))
        best_fallback_ppl = float(ckpt.get("best_fallback_ppl", 1e9))
        history = list(ckpt.get("history", []))
        train_elapsed = float(ckpt.get("train_elapsed_s", 0.0))
        peak_vram_mb = float(ckpt.get("peak_vram_mb", 0.0))
        print(f"  Resumed from {last_path.name} at step {start_step}/{args.steps}", flush=True)

    train_wiki = wiki_chunks["train"]
    b_mask_256, _, _ = _slice_masks(args.seq_len, args.chunk_size, device)
    torch_rng = torch.Generator(device="cpu").manual_seed(args.seed + 999)
    # Advance deterministic RNG cleanly to match resume step
    for _ in range(start_step * 2):
        _ = torch.randint(0, 1000, (1,), generator=torch_rng)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        nat_ids: list[torch.Tensor] = []
        for b_idx in range(2):
            if (step + b_idx) % 3 == 0:
                idx = int(torch.randint(0, qa_chunks.shape[0], (1,), generator=torch_rng).item())
                nat_ids.append(qa_chunks[idx])
            else:
                idx = int(torch.randint(0, train_wiki.shape[0], (1,), generator=torch_rng).item())
                nat_ids.append(train_wiki[idx])
        xb = torch.stack(nat_ids, dim=0).to(device)

        with torch.no_grad():
            t_logits = base_teacher(input_ids=xb, attention_mask=None, use_cache=False).logits
        s_logits = model.forward_chunked_kv(xb, chunk_size=args.chunk_size)  # type: ignore[operator]
        loss = compute_weighted_streaming_loss(s_logits, t_logits, xb, b_mask_256, boundary_weight=2.0, temp=1.5)

        if not torch.isfinite(loss):
            raise RuntimeError(f"[{model_name}] Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step == 25 and start_step == 0:
            elapsed_now = time.perf_counter() - t_start
            print(
                f"  [step {step:4d}/{args.steps}] loss={loss.item():.4f} | elapsed={elapsed_now:.1f}s "
                f"(est_total={elapsed_now * (args.steps / 25.0):.0f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            w_val, _, _ = eval_streaming_split(
                model, val_wiki, val_reoccur_mask, device, chunk_size=args.chunk_size, batch_size=8
            )
            v_ppl = float(w_val["stream_ppl_w64"])
            v_bppl = float(w_val["boundary_ppl_w64"])
            v_reppl = float(w_val["reoccur_ppl"])
            history.append(
                {
                    "step": step,
                    "loss": float(loss.item()),
                    "val_stream_ppl": v_ppl,
                    "val_boundary_ppl": v_bppl,
                    "val_reoccur_ppl": v_reppl,
                }
            )
            print(
                f"  [eval step={step:4d}] val_stream_ppl={v_ppl:.2f} | val_boundary_ppl={v_bppl:.2f} | "
                f"val_reoccur_ppl={v_reppl:.2f} | lr={scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

            is_best = False
            if v_ppl <= 28.0:
                if v_bppl < best_boundary_ppl:
                    best_boundary_ppl = v_bppl
                    best_step = step
                    is_best = True
            elif best_boundary_ppl >= 1e8 and v_ppl < best_fallback_ppl:
                best_fallback_ppl = v_ppl
                best_step = step
                is_best = True

            if is_best:
                torch.save({"step": step, "best_boundary_ppl": best_boundary_ppl, "trainable_state": _trainable_state_dict(model)}, best_path)

            cur_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
            peak_vram_mb = max(peak_vram_mb, cur_vram)
            torch.save(
                {
                    "step": step,
                    "best_step": best_step,
                    "best_boundary_ppl": best_boundary_ppl,
                    "best_fallback_ppl": best_fallback_ppl,
                    "history": history,
                    "train_elapsed_s": train_elapsed + (time.perf_counter() - t_start),
                    "peak_vram_mb": peak_vram_mb,
                    "trainable_state": _trainable_state_dict(model),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                },
                last_path,
            )

    if start_step < args.steps:
        train_elapsed += time.perf_counter() - t_start
    if torch.cuda.is_available():
        peak_vram_mb = max(peak_vram_mb, float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)))

    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        _load_trainable_state_dict(model, best_ckpt["trainable_state"])
        best_step = int(best_ckpt.get("step", best_step))
        print(f"  Loaded best checkpoint (step {best_step}) -> running held-out WikiText-2 & SciQ test + causal wipe...", flush=True)

    del optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wt_eval, wt_b_int, wt_b_wiped, wt_re_int, wt_re_wiped = eval_split_with_causal_wipe(
        model, model_name, test_wiki, test_wiki_mask, device, chunk_size=args.chunk_size
    )
    sq_eval, sq_b_int, sq_b_wiped, sq_re_int, sq_re_wiped = eval_split_with_causal_wipe(
        model, model_name, sciq_test, sciq_test_mask, device, chunk_size=args.chunk_size
    )
    perf = measure_streaming_step_metrics(model, test_wiki[:4], device, chunk_size=args.chunk_size)

    pooled_b_int = np.concatenate([wt_b_int, sq_b_int], axis=0)
    pooled_b_wiped = np.concatenate([wt_b_wiped, sq_b_wiped], axis=0)
    pooled_re_int = wt_re_int + sq_re_int
    pooled_re_wiped = wt_re_wiped + sq_re_wiped

    pooled_causal_boundary = paired_t_summary(pooled_b_wiped, pooled_b_int)
    pooled_causal_reoccur = (
        mcnemar_exact(pooled_re_wiped, pooled_re_int)
        if pooled_re_wiped and len(pooled_re_wiped) == len(pooled_re_int)
        else {"p_value": 1.0, "n01": 0, "n10": 0, "net_gain": 0}
    )

    print(
        f"  [{model_name}] WikiTest boundary={wt_eval['intact']['boundary_ppl_w64']:.2f} "
        f"(wiped={wt_eval['state_wiped']['boundary_ppl_w64']:.2f}, Δ={wt_eval['delta_boundary_ppl']:+.2f}) | "
        f"SciQ boundary={sq_eval['intact']['boundary_ppl_w64']:.2f} (wiped={sq_eval['state_wiped']['boundary_ppl_w64']:.2f}, "
        f"Δ={sq_eval['delta_boundary_ppl']:+.2f}) | sparsity={100.0 * perf['sparsity']:.1f}% | tok/s={perf['stream_tok_per_s']:.0f}",
        flush=True,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "row": {
            "model": model_name,
            "label": DISPLAY_LABELS[model_name],
            "trainable_params": n_trainable,
            "lr": lr,
            "best_step": best_step,
            "train_elapsed_s": train_elapsed,
            "peak_vram_mb": peak_vram_mb,
            "history": history,
            "wikitext_test": wt_eval,
            "sciq_test": sq_eval,
            "pooled_causal_boundary_ttest": pooled_causal_boundary,
            "pooled_causal_reoccur_mcnemar": pooled_causal_reoccur,
            "pooled_reoccur_acc_intact": float(np.mean(pooled_re_int)) if pooled_re_int else 0.0,
            "pooled_reoccur_acc_wiped": float(np.mean(pooled_re_wiped)) if pooled_re_wiped else 0.0,
            "pooled_reoccur_n_tokens": len(pooled_re_int),
            "streaming_perf": perf,
        },
        "vectors": {
            "pooled_b_intact": pooled_b_int,
            "pooled_re_intact": pooled_re_int,
        },
    }


def _compile_cross_model_stats(vectors_by_model: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute paired boundary NLL t-tests & re-occurring word McNemar tests vs Bio-LIF."""
    stats_out: dict[str, Any] = {}
    if "bio_local_lif" not in vectors_by_model:
        return stats_out
    bio_b = vectors_by_model["bio_local_lif"]["pooled_b_intact"]
    bio_re = vectors_by_model["bio_local_lif"]["pooled_re_intact"]
    for other in ("base_chunked_w64", "ctrl_iso_lora", "ctrl_iso_diag_ssm", "ctrl_iso_dense_gru"):
        if other in vectors_by_model:
            ob = vectors_by_model[other]["pooled_b_intact"]
            ore = vectors_by_model[other]["pooled_re_intact"]
            stats_out[f"bio_vs_{other}"] = {
                "boundary_nll_ttest": paired_t_summary(ob, bio_b),
                "reoccur_mcnemar": mcnemar_exact(ore, bio_re) if ore and len(ore) == len(bio_re) else None,
            }
    return stats_out


def generate_plots(summary: dict[str, Any], out_dir: Path) -> None:
    """Create two crisp 180-dpi publication figures for Track 2."""
    rows = summary["models"]
    ref_wt = summary.get("base_full_kv", {}).get("wikitext_test", {})
    ref_sq = summary.get("base_full_kv", {}).get("sciq_test", {})
    order = [m for m in MODEL_ORDER if m in rows]
    labels = [rows[m]["label"].replace(" (", "\n(") for m in order]
    x = np.arange(len(order))

    # Figure 1: Post-Wipe Boundary PPL (Intact vs State-Wiped) + Causal Gain & Throughput/Sparsity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=180)
    w = 0.21
    wt_int = [rows[m]["wikitext_test"]["intact"]["boundary_ppl_w64"] for m in order]
    wt_wip = [rows[m]["wikitext_test"]["state_wiped"]["boundary_ppl_w64"] for m in order]
    sq_int = [rows[m]["sciq_test"]["intact"]["boundary_ppl_w64"] for m in order]
    sq_wip = [rows[m]["sciq_test"]["state_wiped"]["boundary_ppl_w64"] for m in order]

    b1 = ax1.bar(x - 1.5 * w, wt_int, width=w, color="#2563eb", alpha=0.92, label="WikiText Boundary (Intact)")
    ax1.bar(x - 0.5 * w, wt_wip, width=w, color="#93c5fd", hatch="//", edgecolor="#1e40af", label="WikiText Boundary (State Wiped)")
    b3 = ax1.bar(x + 0.5 * w, sq_int, width=w, color="#16a34a", alpha=0.92, label="SciQ Boundary (Intact)")
    ax1.bar(x + 1.5 * w, sq_wip, width=w, color="#86efac", hatch="//", edgecolor="#166534", label="SciQ Boundary (State Wiped)")

    if ref_wt:
        ax1.axhline(ref_wt["boundary_ppl_w64"], color="#1e3a8a", linestyle="--", linewidth=1.1, label=f"Full-KV Oracle Wiki ({ref_wt['boundary_ppl_w64']:.1f})")
    if ref_sq:
        ax1.axhline(ref_sq["boundary_ppl_w64"], color="#14532d", linestyle=":", linewidth=1.1, label=f"Full-KV Oracle SciQ ({ref_sq['boundary_ppl_w64']:.1f})")

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for bar in b3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Post-Wipe Boundary PPL (1st 12 toks, lower better)", fontsize=9.2)
    ax1.set_title("A. Post-Wipe Boundary PPL: Intact vs State-Wiped", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(max(wt_wip), max(sq_wip)) * 1.24)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.0, ncol=2, framealpha=0.92)

    # Panel B: Causal Boundary PPL Recovery (-delta_boundary_ppl = State Wiped minus Intact) + Sparsity / Throughput
    wt_gain = [-rows[m]["wikitext_test"]["delta_boundary_ppl"] for m in order]
    sq_gain = [-rows[m]["sciq_test"]["delta_boundary_ppl"] for m in order]
    spars = [100.0 * rows[m]["streaming_perf"]["sparsity"] for m in order]
    g_bars1 = ax2.bar(x - 0.18, wt_gain, width=0.34, color="#2563eb", alpha=0.88, label="WikiText Causal State Gain (Δ PPL)")
    g_bars2 = ax2.bar(x + 0.18, sq_gain, width=0.34, color="#16a34a", alpha=0.88, label="SciQ Causal State Gain (Δ PPL)")
    ax2.axhline(0.0, color="#0f172a", linewidth=0.9)

    for bar in list(g_bars1) + list(g_bars2):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = max(max(wt_gain + sq_gain), 1.0) * 0.025 * (1 if h >= 0 else -1)
        ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}", ha="center", va=va, fontsize=7.2, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, spars, marker="D", color="#d97706", linewidth=2.0, linestyle="-", label="Bio Spike Sparsity (%)")
    for xi, sp in zip(x, spars):
        if sp > 0.5:
            ax2_r.text(xi, sp + 3.0, f"{sp:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#b45309", fontweight="bold")
    ax2_r.set_ylabel("Bio Spike Sparsity (%)", fontsize=9.2, color="#b45309")
    ax2_r.set_ylim(0, 110)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Boundary PPL Saved by Carrying State (higher better)", fontsize=9.2)
    top_g = max(max(wt_gain), max(sq_gain), 2.0) * 1.25
    bot_g = min(min(wt_gain), min(sq_gain), 0.0) - 2.0
    ax2.set_ylim(bot_g, top_g)
    ax2.set_title("B. Pure Cross-KV State Recovery (Wiped - Intact) & Sparsity", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, framealpha=0.92)

    fig.suptitle("Track 2A: Real Streaming Language Recovery Across W=64 KV-Cache Evictions", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "streaming_memory_ppl_and_boundary.png", dpi=180)
    plt.close(fig)

    # Figure 2: Cross-KV Re-Occurring Content-Word Recall & Online Streaming Speed
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=180)
    wt_re_int = [rows[m]["wikitext_test"]["intact"]["reoccur_ppl"] for m in order]
    wt_re_wip = [rows[m]["wikitext_test"]["state_wiped"]["reoccur_ppl"] for m in order]
    sq_re_int = [rows[m]["sciq_test"]["intact"]["reoccur_ppl"] for m in order]
    sq_re_wip = [rows[m]["sciq_test"]["state_wiped"]["reoccur_ppl"] for m in order]

    r1 = ax1.bar(x - 1.5 * w, wt_re_int, width=w, color="#2563eb", alpha=0.92, label="WikiText Re-Occur (Intact)")
    ax1.bar(x - 0.5 * w, wt_re_wip, width=w, color="#93c5fd", hatch="//", edgecolor="#1e40af", label="WikiText Re-Occur (State Wiped)")
    r3 = ax1.bar(x + 0.5 * w, sq_re_int, width=w, color="#16a34a", alpha=0.92, label="SciQ Re-Occur (Intact)")
    ax1.bar(x + 1.5 * w, sq_re_wip, width=w, color="#86efac", hatch="//", edgecolor="#166534", label="SciQ Re-Occur (State Wiped)")
    for bar in list(r1) + list(r3):
        h = bar.get_height()
        if math.isfinite(h):
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Cross-KV Re-Occurring Word PPL (lower better)", fontsize=9.2)
    ax1.set_title("A. Re-Occurring Prior-Chunk Word PPL (W=64)", fontsize=10.5, fontweight="bold")
    finite_re = [v for v in wt_re_int + wt_re_wip + sq_re_int + sq_re_wip if math.isfinite(v)]
    ax1.set_ylim(0, (max(finite_re) if finite_re else 100.0) * 1.24)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # Panel B: Pooled Re-Occurring Word Top-1 Accuracy (Intact vs Wiped) + Throughput annotation
    acc_int = [100.0 * rows[m]["pooled_reoccur_acc_intact"] for m in order]
    acc_wip = [100.0 * rows[m]["pooled_reoccur_acc_wiped"] for m in order]
    tps = [rows[m]["streaming_perf"]["stream_tok_per_s"] for m in order]

    a1 = ax2.bar(x - 0.18, acc_int, width=0.35, color=[PLOT_COLORS[m] for m in order], alpha=0.92, label="Cross-KV Re-Occur Top-1 (Intact)")
    a2 = ax2.bar(x + 0.18, acc_wip, width=0.35, color=[PLOT_COLORS[m] for m in order], alpha=0.40, hatch="//", edgecolor="#0f172a", label="Cross-KV Re-Occur Top-1 (Wiped)")
    for bar in list(a1) + list(a2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, tps, marker="o", color="#0f172a", linewidth=1.8, linestyle="--", label="Online Streaming tok/s")
    for xi, tv in zip(x, tps):
        ax2_r.text(xi, tv + max(tps) * 0.03, f"{tv:.0f}", ha="center", va="bottom", fontsize=7.0, color="#0f172a")
    ax2_r.set_ylabel("Online Streaming Speed (tok/s)", fontsize=9.2)
    ax2_r.set_ylim(0, max(tps) * 1.22 if tps else 8000.0)

    n_re = rows[order[0]].get("pooled_reoccur_n_tokens", 0)
    cross = summary.get("cross_model_stats", {})
    p_bio_lora = cross.get("bio_vs_ctrl_iso_lora", {}).get("boundary_nll_ttest", {}).get("p_value", 1.0)
    p_bio_ssm = cross.get("bio_vs_ctrl_iso_diag_ssm", {}).get("boundary_nll_ttest", {}).get("p_value", 1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0, max(max(acc_int), max(acc_wip), 10.0) * 1.56)
    ax2.set_ylabel("Top-1 Exact Word Recall (%)", fontsize=9.2)
    ax2.set_title(
        f"B. Pooled Cross-KV Content Recall (n={n_re}) & Throughput\n"
        f"Boundary NLL t-test: Bio vs LoRA p={p_bio_lora:.2e} | Bio vs SSM p={p_bio_ssm:.2e}",
        fontsize=9.0,
        fontweight="bold",
    )
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0, framealpha=0.92)

    fig.suptitle("Track 2B: Natural Cross-KV Word Carryover & Online Streaming Efficiency", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "streaming_memory_reoccur_recall.png", dpi=180)
    plt.close(fig)


def _compile_summary(
    args: argparse.Namespace,
    wt_min_chars: int,
    sq_min_chars: int,
    base_full_kv_summary: dict[str, Any],
    models_summary: dict[str, Any],
    cross_stats: dict[str, Any],
) -> dict[str, Any]:
    return {
        "benchmark": "track2_natural_streaming_memory",
        "model_id": MODEL_ID,
        "chunk_size": int(args.chunk_size),
        "seq_len": int(args.seq_len),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "reoccur_min_chars": {"wikitext_test": int(wt_min_chars), "sciq_test": int(sq_min_chars)},
        "base_full_kv": base_full_kv_summary,
        "models": models_summary,
        "cross_model_stats": cross_stats,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 2: Cross-KV-Wipe Natural Streaming Memory Benchmark (W=64).")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints")
    p.add_argument("--out-dir", type=str, default="results_streaming_memory")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--models", type=str, default="", help="Optional comma-separated subset of trainable models.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_streaming_memory.json"

    if args.plot_only:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        generate_plots(summary, out_dir)
        print(f"Regenerated Track 2 plots in {out_dir}")
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Track 2 (Natural Streaming) device={device} | steps={args.steps} | chunk_size={args.chunk_size} | seed={args.seed}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    val_wiki = wiki_chunks["validation"][:32]
    test_wiki = wiki_chunks["test"]
    sciq_test = load_sciq_test_chunks(tokenizer, seq_len=args.seq_len, max_chunks=64)

    val_reoccur_mask, val_min_c = build_cross_kv_reoccur_mask(val_wiki, tokenizer, chunk_size=args.chunk_size, min_chars=4)
    wt_reoccur_mask, wt_min_c = build_cross_kv_reoccur_mask(test_wiki, tokenizer, chunk_size=args.chunk_size, min_chars=4)
    sq_reoccur_mask, sq_min_c = build_cross_kv_reoccur_mask(sciq_test, tokenizer, chunk_size=args.chunk_size, min_chars=4)
    print(
        f"Loaded chunks: train_wiki={wiki_chunks['train'].shape[0]}, qa={qa_chunks.shape[0]}, "
        f"val={val_wiki.shape[0]}, test_wiki={test_wiki.shape[0]} (reoccur={int(wt_reoccur_mask.sum())}, min_c={wt_min_c}), "
        f"sciq_test={sciq_test.shape[0]} (reoccur={int(sq_reoccur_mask.sum())}, min_c={sq_min_c})",
        flush=True,
    )
    del val_min_c

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    print("\n=== Evaluating Base References (Full-KV & W=64 Chunked-KV) ===", flush=True)
    full_wt, _, _ = eval_streaming_split(base_model, test_wiki, wt_reoccur_mask, device, chunk_size=args.chunk_size, full_kv_mode=True)
    full_sq, _, _ = eval_streaming_split(base_model, sciq_test, sq_reoccur_mask, device, chunk_size=args.chunk_size, full_kv_mode=True)
    base_full_kv_summary = {"wikitext_test": full_wt, "sciq_test": full_sq}
    print(
        f"  [base_full_kv] Wiki overall={full_wt['stream_ppl_w64']:.2f}, late={full_wt['boundary_ppl_w64']:.2f}, reoccur={full_wt['reoccur_ppl']:.2f} | "
        f"SciQ overall={full_sq['stream_ppl_w64']:.2f}, late={full_sq['boundary_ppl_w64']:.2f}, reoccur={full_sq['reoccur_ppl']:.2f}",
        flush=True,
    )

    base_chunked_model = ChunkedKVLoRALM(copy.deepcopy(base_model), rank=10, alpha=20.0).to(device)
    bc_wt, bc_b_int, _, bc_re_int, _ = eval_split_with_causal_wipe(
        base_chunked_model, "base_chunked_w64", test_wiki, wt_reoccur_mask, device, chunk_size=args.chunk_size
    )
    bc_sq, bc_sq_b_int, _, bc_sq_re_int, _ = eval_split_with_causal_wipe(
        base_chunked_model, "base_chunked_w64", sciq_test, sq_reoccur_mask, device, chunk_size=args.chunk_size
    )
    bc_perf = measure_streaming_step_metrics(base_chunked_model, test_wiki[:4], device, chunk_size=args.chunk_size)
    del base_chunked_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"  [base_chunked_w64] Wiki boundary={bc_wt['intact']['boundary_ppl_w64']:.2f} (Δ={bc_wt['delta_boundary_ppl']:+.2f}) | "
        f"SciQ boundary={bc_sq['intact']['boundary_ppl_w64']:.2f} (Δ={bc_sq['delta_boundary_ppl']:+.2f})",
        flush=True,
    )

    models_summary: dict[str, Any] = {
        "base_chunked_w64": {
            "model": "base_chunked_w64",
            "label": DISPLAY_LABELS["base_chunked_w64"],
            "trainable_params": 0,
            "lr": 0.0,
            "best_step": 0,
            "train_elapsed_s": 0.0,
            "peak_vram_mb": 0.0,
            "history": [],
            "wikitext_test": bc_wt,
            "sciq_test": bc_sq,
            "pooled_causal_boundary_ttest": {"n": int(bc_b_int.size + bc_sq_b_int.size), "mean_diff": 0.0, "se": 0.0, "t_stat": 0.0, "p_value": 1.0},
            "pooled_causal_reoccur_mcnemar": {"p_value": 1.0, "n01": 0, "n10": 0, "net_gain": 0},
            "pooled_reoccur_acc_intact": float(np.mean(bc_re_int + bc_sq_re_int)) if (bc_re_int or bc_sq_re_int) else 0.0,
            "pooled_reoccur_acc_wiped": float(np.mean(bc_re_int + bc_sq_re_int)) if (bc_re_int or bc_sq_re_int) else 0.0,
            "pooled_reoccur_n_tokens": len(bc_re_int) + len(bc_sq_re_int),
            "streaming_perf": bc_perf,
        }
    }
    vectors_by_model: dict[str, dict[str, Any]] = {
        "base_chunked_w64": {
            "pooled_b_intact": np.concatenate([bc_b_int, bc_sq_b_int], axis=0),
            "pooled_re_intact": bc_re_int + bc_sq_re_int,
        }
    }

    if args.resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        if prev.get("benchmark") == "track2_natural_streaming_memory":
            for k, v in prev.get("models", {}).items():
                if k not in models_summary:
                    models_summary[k] = v

    specs: list[tuple[str, float, Callable[[], torch.nn.Module]]] = [
        ("ctrl_iso_lora", 3e-4, lambda: ChunkedKVLoRALM(copy.deepcopy(base_model), rank=10, alpha=20.0)),
        ("ctrl_iso_diag_ssm", 6e-4, lambda: IsoDiagSSMLM(base_model, k_ssm=48, gate_init=1.0)),
        ("ctrl_iso_dense_gru", 6e-4, lambda: IsoDenseGRULM(base_model, k_gru=56, gate_init=1.0)),
        (
            "bio_local_lif",
            6e-4,
            lambda: StreamingBioLIFLM(
                base_model,
                nodes_per_layer=64,
                rec_sparsity_p=0.25,
                excitatory_ratio=0.80,
                inhib_gain=1.2,
                rec_scale=0.50,
                n_delays=4,
                gate_init=1.0,
                seed=args.seed,
                use_triton=True,
            ),
        ),
    ]

    wanted = [x.strip() for x in args.models.split(",") if x.strip()]
    for name, lr, build_fn in specs:
        if wanted and name not in wanted:
            continue
        res = train_and_eval_model(
            model_name=name,
            build_fn=build_fn,
            lr=lr,
            base_teacher=base_model,
            wiki_chunks=wiki_chunks,
            qa_chunks=qa_chunks,
            val_wiki=val_wiki,
            val_reoccur_mask=val_reoccur_mask,
            test_wiki=test_wiki,
            test_wiki_mask=wt_reoccur_mask,
            sciq_test=sciq_test,
            sciq_test_mask=sq_reoccur_mask,
            args=args,
            device=device,
        )
        models_summary[name] = res["row"]
        vectors_by_model[name] = res["vectors"]

        cross_stats = _compile_cross_model_stats(vectors_by_model)
        partial = _compile_summary(args, wt_min_c, sq_min_c, base_full_kv_summary, models_summary, cross_stats)
        summary_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

    cross_stats = _compile_cross_model_stats(vectors_by_model)
    final_summary = _compile_summary(args, wt_min_c, sq_min_c, base_full_kv_summary, models_summary, cross_stats)
    summary_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    generate_plots(final_summary, out_dir)
    print(f"\nSaved Track 2 summary -> {summary_path.name} and plots in {out_dir.name}/", flush=True)


if __name__ == "__main__":
    main()
