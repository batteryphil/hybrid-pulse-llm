"""Converged 1200-step intelligence benchmark: Dense MLP vs. Stable Bipolar Sparse Pulse vs. Mixed."""

from __future__ import annotations

import gc
import glob
import json
import math
import os
from pathlib import Path
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from hybrid_llm import HybridPulseLLM
from run_hybrid_experiments import MODEL_ID, build_token_chunks


HF_HUB = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))) / "hub"
SEQ_LEN = 256
TRAIN_STEPS = 1200
BATCH_SIZE = 4
GRAD_ACCUM = 2
LR = 1e-3
WARMUP_STEPS = 60
D_HIDDEN_500K = 144
MAX_EVAL_ITEMS = 300

CONDITIONS: list[tuple[str, str, str]] = [
    ("baseline_frozen", "baseline_frozen", "Frozen\nBase"),
    ("control_dense_mlp_500k", "control_dense_mlp", "Dense MLP\n(500K)"),
    ("sparse_pulse_500k", "hybrid_interleaved_sparse", "Sparse Pulse\n(498K)"),
    ("mixed_mlp_and_pulse_500k", "mixed_mlp_and_pulse", "Mixed Pulse\n+MLP (499K)"),
]


def _load_rows(
    pattern: str,
    hf_name: str,
    hf_config: str | None,
    split: str,
    columns: list[str] | None = None,
) -> list[dict[str, object]]:
    matches = sorted(glob.glob(str(HF_HUB / pattern)))
    if matches:
        tbl = pq.read_table(matches[0], columns=columns)
        return tbl.to_pylist()

    from datasets import load_dataset

    ds = (
        load_dataset(hf_name, hf_config, split=split)
        if hf_config is not None
        else load_dataset(hf_name, split=split)
    )
    return [dict(row) for row in ds]


def _extract_choice_answer(choices_dict: dict, answer_key: str) -> str:
    labels = choices_dict["label"]
    texts = choices_dict["text"]
    idx = labels.index(answer_key)
    return str(texts[idx])


def load_qa_train_texts() -> list[str]:
    """Load strictly training splits from SciQ, OpenBookQA, ARC-E, ARC-C, and PIQA."""
    texts: list[str] = []

    for row in _load_rows(
        "datasets--allenai--sciq/snapshots/*/data/train-*.parquet",
        "allenai/sciq",
        None,
        "train",
        ["question", "correct_answer", "support"],
    ):
        q, ans, sup = row["question"], row["correct_answer"], row["support"]
        if sup and str(sup).strip():
            texts.append(f"Context: {str(sup).strip()}\nQuestion: {str(q).strip()}\nAnswer: {str(ans).strip()}")
        else:
            texts.append(f"Question: {str(q).strip()}\nAnswer: {str(ans).strip()}")

    for row in _load_rows(
        "datasets--allenai--openbookqa/snapshots/*/main/train-*.parquet",
        "allenai/openbookqa",
        "main",
        "train",
        ["question_stem", "choices", "answerKey"],
    ):
        ans = _extract_choice_answer(row["choices"], row["answerKey"])  # type: ignore[arg-type]
        texts.append(f"Question: {str(row['question_stem']).strip()}\nAnswer: {ans.strip()}")

    for arc_dir in ("ARC-Easy", "ARC-Challenge"):
        for row in _load_rows(
            f"datasets--allenai--ai2_arc/snapshots/*/{arc_dir}/train-*.parquet",
            "allenai/ai2_arc",
            arc_dir,
            "train",
            ["question", "choices", "answerKey"],
        ):
            ans = _extract_choice_answer(row["choices"], row["answerKey"])  # type: ignore[arg-type]
            texts.append(f"Question: {str(row['question']).strip()}\nAnswer: {ans.strip()}")

    for row in _load_rows(
        "datasets--baber--piqa/snapshots/*/piqa_train.parquet",
        "baber/piqa",
        None,
        "train",
        ["goal", "sol1", "sol2", "label"],
    ):
        sol = row["sol1"] if int(row["label"]) == 0 else row["sol2"]  # type: ignore[arg-type]
        texts.append(f"Goal: {str(row['goal']).strip()}\nSolution: {str(sol).strip()}")

    rng = random.Random(42)
    rng.shuffle(texts)
    return texts


def _texts_to_chunks(tokenizer, texts: list[str], seq_len: int = SEQ_LEN) -> torch.Tensor:
    eos = tokenizer.eos_token_id
    all_ids: list[int] = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if ids:
            all_ids.extend(ids)
            if eos is not None:
                all_ids.append(eos)
    n_full = len(all_ids) // seq_len
    return torch.tensor(all_ids[: n_full * seq_len], dtype=torch.long).view(n_full, seq_len)


def load_heldout_benchmarks() -> dict[str, list[dict[str, object]]]:
    """Load strictly held-out test/val items for all 6 intelligence benchmarks."""
    rng = random.Random(123)
    benchmarks: dict[str, list[dict[str, object]]] = {}

    # 1. SciQ test (no support text!)
    sciq_rows = _load_rows(
        "datasets--allenai--sciq/snapshots/*/data/test-*.parquet",
        "allenai/sciq",
        None,
        "test",
        ["question", "correct_answer", "distractor1", "distractor2", "distractor3"],
    )
    sciq_items: list[dict[str, object]] = []
    for row in sciq_rows[:MAX_EVAL_ITEMS]:
        ans = str(row["correct_answer"]).strip()
        ch = [ans, str(row["distractor1"]).strip(), str(row["distractor2"]).strip(), str(row["distractor3"]).strip()]
        rng.shuffle(ch)
        sciq_items.append({"prompt": f"Question: {str(row['question']).strip()}\nAnswer:", "choices": ch, "gold": ch.index(ans)})
    benchmarks["sciq"] = sciq_items

    # 2 & 3. ARC-Easy & ARC-Challenge test
    for key, arc_dir in (("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")):
        arc_rows = _load_rows(
            f"datasets--allenai--ai2_arc/snapshots/*/{arc_dir}/test-*.parquet",
            "allenai/ai2_arc",
            arc_dir,
            "test",
            ["question", "choices", "answerKey"],
        )
        items: list[dict[str, object]] = []
        for row in arc_rows[:MAX_EVAL_ITEMS]:
            q = str(row["question"]).strip()
            ch = row["choices"]
            ak = row["answerKey"]
            if ak not in ch["label"]:  # type: ignore[index]
                continue
            items.append({
                "prompt": f"Question: {q}\nAnswer:",
                "choices": [str(t).strip() for t in ch["text"]],  # type: ignore[index]
                "gold": ch["label"].index(ak),  # type: ignore[index]
            })
        benchmarks[key] = items

    # 4. OpenBookQA test
    obqa_rows = _load_rows(
        "datasets--allenai--openbookqa/snapshots/*/main/test-*.parquet",
        "allenai/openbookqa",
        "main",
        "test",
        ["question_stem", "choices", "answerKey"],
    )
    obqa_items: list[dict[str, object]] = []
    for row in obqa_rows[:MAX_EVAL_ITEMS]:
        q = str(row["question_stem"]).strip()
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:  # type: ignore[index]
            continue
        obqa_items.append({
            "prompt": f"Question: {q}\nAnswer:",
            "choices": [str(t).strip() for t in ch["text"]],  # type: ignore[index]
            "gold": ch["label"].index(ak),  # type: ignore[index]
        })
    benchmarks["openbookqa"] = obqa_items

    # 5. PIQA validation
    piqa_rows = _load_rows(
        "datasets--baber--piqa/snapshots/*/piqa_validation.parquet",
        "baber/piqa",
        None,
        "validation",
        ["goal", "sol1", "sol2", "label"],
    )
    piqa_items: list[dict[str, object]] = []
    for row in piqa_rows[:MAX_EVAL_ITEMS]:
        goal = str(row["goal"]).strip()
        s1 = str(row["sol1"]).strip()
        s2 = str(row["sol2"]).strip()
        lbl = int(row["label"])  # type: ignore[arg-type]
        piqa_items.append({"prompt": f"Goal: {goal}\nSolution:", "choices": [s1, s2], "gold": lbl})
    benchmarks["piqa"] = piqa_items

    # 6. LAMBADA zero-shot test
    lam_rows = _load_rows(
        "datasets--EleutherAI--lambada_openai/snapshots/*/en/test/en.parquet",
        "EleutherAI/lambada_openai",
        "en",
        "test",
        ["text"],
    )
    lam_items: list[dict[str, object]] = []
    for row in lam_rows[:MAX_EVAL_ITEMS]:
        txt = str(row["text"]).rstrip()
        idx = txt.rfind(" ")
        if idx <= 0:
            continue
        lam_items.append({"prompt": txt[:idx], "target": txt[idx:]})
    benchmarks["lambada"] = lam_items

    return benchmarks


def _compute_nll_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )


@torch.no_grad()
def eval_mc_acc_norm(
    model: HybridPulseLLM,
    tokenizer,
    items: list[dict[str, object]],
    device: torch.device,
    batch_size: int = 32,
) -> float:
    """Length-normalized conditional log-likelihood multiple-choice accuracy."""
    model.eval()
    model.set_collect_stats(False)
    pad_id = tokenizer.pad_token_id

    flat_seqs: list[list[int]] = []
    meta: list[tuple[int, int, int, int]] = []  # (item_idx, choice_idx, start_pos, c_len)

    for q_idx, it in enumerate(items):
        p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
        for c_idx, ch in enumerate(it["choices"]):  # type: ignore[arg-type]
            c_ids = tokenizer.encode(" " + str(ch).strip(), add_special_tokens=False)
            if not c_ids:
                c_ids = [pad_id]
            full = p_ids + c_ids
            if len(full) > SEQ_LEN:
                full = full[-SEQ_LEN:]
            c_len = min(len(c_ids), len(full) - 1)
            start_pos = len(full) - c_len
            flat_seqs.append(full)
            meta.append((q_idx, c_idx, start_pos, c_len))

    scores: list[dict[int, float]] = [{} for _ in range(len(items))]
    for b_start in range(0, len(flat_seqs), batch_size):
        sub_seqs = flat_seqs[b_start : b_start + batch_size]
        sub_meta = meta[b_start : b_start + batch_size]
        max_len = max(len(s) for s in sub_seqs)
        inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
        for row_i, s in enumerate(sub_seqs):
            inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn[row_i, : len(s)] = 1

        logits = model(inp, attention_mask=attn).logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        for row_i, (q_idx, c_idx, start_pos, c_len) in enumerate(sub_meta):
            if c_len <= 0:
                scores[q_idx][c_idx] = -1e9
                continue
            tok_ids = inp[row_i, start_pos : start_pos + c_len]
            pred_lp = log_probs[row_i, start_pos - 1 : start_pos - 1 + c_len, :]
            tok_lp = pred_lp.gather(1, tok_ids.unsqueeze(1)).squeeze(1)
            scores[q_idx][c_idx] = float(tok_lp.mean().item())

    correct = 0
    for q_idx, it in enumerate(items):
        sc = scores[q_idx]
        pred = max(sc.keys(), key=lambda k: sc[k])
        if pred == int(it["gold"]):  # type: ignore[arg-type]
            correct += 1
    return float(correct / max(len(items), 1))


@torch.no_grad()
def eval_lambada(
    model: HybridPulseLLM,
    tokenizer,
    items: list[dict[str, object]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float]:
    """Zero-shot LAMBADA greedy final-word accuracy and final-word perplexity."""
    model.eval()
    model.set_collect_stats(False)
    pad_id = tokenizer.pad_token_id

    seqs: list[list[int]] = []
    meta: list[tuple[int, int]] = []
    for it in items:
        p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
        t_ids = tokenizer.encode(str(it["target"]), add_special_tokens=False)
        if not t_ids:
            continue
        full = p_ids + t_ids
        if len(full) > SEQ_LEN:
            full = full[-SEQ_LEN:]
        t_len = min(len(t_ids), len(full) - 1)
        seqs.append(full)
        meta.append((len(full) - t_len, t_len))

    exact_hits = 0
    total_nll = 0.0
    total_tok = 0

    for b_start in range(0, len(seqs), batch_size):
        sub_seqs = seqs[b_start : b_start + batch_size]
        sub_meta = meta[b_start : b_start + batch_size]
        max_len = max(len(s) for s in sub_seqs)
        inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
        for row_i, s in enumerate(sub_seqs):
            inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn[row_i, : len(s)] = 1

        logits = model(inp, attention_mask=attn).logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        for row_i, (start_pos, t_len) in enumerate(sub_meta):
            target_toks = inp[row_i, start_pos : start_pos + t_len]
            pred_slice = log_probs[row_i, start_pos - 1 : start_pos - 1 + t_len, :]
            greedy_toks = pred_slice.argmax(dim=-1)
            if torch.equal(greedy_toks, target_toks):
                exact_hits += 1
            tok_lp = pred_slice.gather(1, target_toks.unsqueeze(1)).squeeze(1)
            total_nll -= float(tok_lp.sum().item())
            total_tok += t_len

    acc = float(exact_hits / max(len(seqs), 1))
    ppl = math.exp(total_nll / max(total_tok, 1))
    return acc, ppl


@torch.no_grad()
def eval_ppl_and_stats(
    model: HybridPulseLLM,
    chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
    collect_stats: bool = False,
) -> tuple[float, dict[str, float] | None]:
    model.eval()
    model.set_collect_stats(collect_stats)
    total_nll = 0.0
    total_tok = 0
    acc: dict[str, list[float]] = {}

    for start in range(0, chunks.size(0), batch_size):
        batch = chunks[start : start + batch_size].to(device, non_blocking=True)
        out = model(batch)
        loss = _compute_nll_loss(out.logits, batch)
        n_tok = int(batch.size(0) * (batch.size(1) - 1))
        total_nll += float(loss.item()) * n_tok
        total_tok += n_tok
        if collect_stats:
            for st in model.get_last_stats():
                for k, v in st.items():
                    acc.setdefault(k, []).append(float(v))

    model.set_collect_stats(False)
    ppl = math.exp(total_nll / max(total_tok, 1))
    stats = {k: float(np.mean(vs)) for k, vs in acc.items()} if (collect_stats and acc) else None
    return ppl, stats


@torch.no_grad()
def benchmark_throughput(model: HybridPulseLLM, sample_seq: torch.Tensor, device: torch.device) -> float:
    model.eval()
    model.set_collect_stats(False)
    x = sample_seq[:1].to(device)
    for _ in range(5):
        _ = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = model(x)
    torch.cuda.synchronize()
    return float((20 * x.size(1)) / (time.perf_counter() - t0))


def _lr_lambda(step: int) -> float:
    if step < WARMUP_STEPS:
        return float(step + 1) / float(max(WARMUP_STEPS, 1))
    progress = float(step - WARMUP_STEPS) / float(max(TRAIN_STEPS - WARMUP_STEPS, 1))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_condition(
    cname: str,
    mode: str,
    label: str,
    train_batches: list[tuple[str, torch.Tensor]],
    wiki_chunks: dict[str, torch.Tensor],
    qa_chunks: torch.Tensor,
    val_mix_chunks: torch.Tensor,
    benchmarks: dict[str, list[dict[str, object]]],
    tokenizer,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    model = HybridPulseLLM(
        base_model,
        mode=mode,
        d_hidden_control=D_HIDDEN_500K,
        seed=42,
        pulse_variant="stable_bipolar",
        gate_init=1.0,
    ).to(device)
    trainable_params = model.trainable_parameter_count()
    has_pulse = len(model.pulse_layers) > 0

    train_steps_log: list[int] = []
    train_losses_log: list[float] = []
    val_steps_log: list[int] = []
    val_losses_log: list[float] = []
    train_time_sec = 0.0

    val_ppl0, _ = eval_ppl_and_stats(model, val_mix_chunks, device)
    val_steps_log.append(0)
    val_losses_log.append(math.log(val_ppl0))

    if trainable_params > 0:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        t0 = time.perf_counter()
        running_loss = 0.0
        for step in range(TRAIN_STEPS):
            model.train()
            model.set_collect_stats(False)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(GRAD_ACCUM):
                src_name, idx = train_batches[step * GRAD_ACCUM + micro]
                pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
                batch = pool[idx].to(device, non_blocking=True)
                out = model(batch)
                loss = _compute_nll_loss(out.logits, batch) / GRAD_ACCUM
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {cname} at step {step}")
                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += step_loss

            if step == 0 or (step + 1) % 150 == 0:
                denom = 1.0 if step == 0 else (149.0 if step == 149 else 150.0)
                train_steps_log.append(step + 1)
                train_losses_log.append(running_loss / denom)
                running_loss = 0.0
                if (step + 1) % 150 == 0:
                    vppl, _ = eval_ppl_and_stats(model, val_mix_chunks, device)
                    val_steps_log.append(step + 1)
                    val_losses_log.append(math.log(vppl))

        torch.cuda.synchronize()
        train_time_sec = time.perf_counter() - t0

    # Evaluate all 6 held-out intelligence benchmarks + WikiText-2 test PPL
    scores: dict[str, float] = {}
    for b_name in ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa"):
        scores[b_name] = eval_mc_acc_norm(model, tokenizer, benchmarks[b_name], device)
    lam_acc, lam_ppl = eval_lambada(model, tokenizer, benchmarks["lambada"], device)
    scores["lambada"] = lam_acc
    macro_avg = float(np.mean(list(scores.values())))

    wiki_test_ppl, pulse_stats = eval_ppl_and_stats(
        model, wiki_chunks["test"], device, collect_stats=has_pulse
    )
    tok_per_sec = benchmark_throughput(model, wiki_chunks["test"], device)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

    print(
        f"[{cname}] params={trainable_params} | Macro={macro_avg*100:.2f}% | "
        f"WikiPPL={wiki_test_ppl:.2f} | train={train_time_sec:.1f}s | tok/s={tok_per_sec:.0f}",
        flush=True,
    )

    res: dict[str, object] = {
        "name": cname,
        "mode": mode,
        "label": label.replace("\n", " "),
        "trainable_params": trainable_params,
        "scores": scores,
        "macro_avg": macro_avg,
        "lambada_ppl": lam_ppl,
        "wiki_test_ppl": wiki_test_ppl,
        "tok_per_sec": tok_per_sec,
        "peak_vram_mb": peak_vram_mb,
        "train_time_sec": float(train_time_sec),
        "curves": {
            "train_steps": train_steps_log,
            "train_losses": train_losses_log,
            "val_steps": val_steps_log,
            "val_losses": val_losses_log,
        },
        "pulse_stats": pulse_stats,
    }

    model.remove_hooks()
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def make_plots(results: list[dict[str, object]], out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = ["#4c566a", "#7f8c8d", "#1f77b4", "#2ca02c"]
    bench_keys = ["sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada"]
    bench_names = ["SciQ", "ARC-Easy", "ARC-Chal", "OpenBookQA", "PIQA", "LAMBADA", "Macro Avg"]

    # 1. Intelligence Benchmarks grouped bar chart
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    gx = np.arange(len(bench_names))
    bw = 0.19
    for idx, (r, col) in enumerate(zip(results, colors)):
        sc = r["scores"]  # type: ignore[index]
        vals = [float(sc[k]) * 100.0 for k in bench_keys] + [float(r["macro_avg"]) * 100.0]  # type: ignore[index]
        offset = (idx - 1.5) * bw
        bars = ax.bar(gx + offset, vals, width=bw, color=col, edgecolor="#222", linewidth=0.6, label=r["label"])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, rotation=90)

    ax.set_xticks(gx)
    ax.set_xticklabels(bench_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Held-Out Intelligence Benchmarks After 1,200-Step Converged Training (~499K Params)", fontweight="bold")
    ax.set_ylim(0, 96)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "intelligence_benchmarks.png", dpi=160)
    plt.close(fig)

    # 2. Convergence curves
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    for r, col in zip(results[1:], colors[1:]):
        c = r["curves"]  # type: ignore[index]
        axes[0].plot(c["train_steps"], c["train_losses"], marker="o", markersize=3.5, linewidth=2.0, color=col, label=r["label"])
        axes[1].plot(c["val_steps"], c["val_losses"], marker="s", markersize=3.5, linewidth=2.0, color=col, label=r["label"])

    axes[0].set_xlabel("Optimizer Step (1,200 steps = 2.46M tokens)")
    axes[0].set_ylabel("Training Cross-Entropy Loss")
    axes[0].set_title("Training Loss Convergence", fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Held-Out Validation Loss (WikiText+SciQ)")
    axes[1].set_title("Validation Loss Convergence", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    fig.suptitle("Explosion-Proof Convergence Across 1,200 Training Steps", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "convergence_curves.png", dpi=160)
    plt.close(fig)

    # 3. Efficiency & Sparsity
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))
    short_lbls = [lbl for _, _, lbl in CONDITIONS]
    x = np.arange(len(results))
    ppls = [float(r["wiki_test_ppl"]) for r in results]
    toks = [float(r["tok_per_sec"]) for r in results]

    bars_p = axes[0].bar(x, ppls, width=0.55, color=colors, edgecolor="#222")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_lbls, fontsize=8.2)
    axes[0].set_ylabel("WikiText-2 Test PPL")
    axes[0].set_title("General Text Perplexity", fontweight="bold")
    axes[0].set_ylim(0, max(ppls) * 1.15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_p, ppls):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + max(ppls) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    bars_t = axes[1].bar(x, toks, width=0.55, color=colors, edgecolor="#222")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_lbls, fontsize=8.2)
    axes[1].set_ylabel("Throughput (tok/s, batch=1)")
    axes[1].set_title("Inference Speed on RX 9060 XT", fontweight="bold")
    axes[1].set_ylim(0, max(toks) * 1.15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_t, toks):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(toks) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    pulse_items = [r for r in results if r["pulse_stats"] is not None]
    p_lbls = [str(r["label"]) for r in pulse_items]
    pos_r = [float(r["pulse_stats"]["pos_fire_rate"]) * 100.0 for r in pulse_items]  # type: ignore[index]
    neg_r = [float(r["pulse_stats"]["neg_fire_rate"]) * 100.0 for r in pulse_items]  # type: ignore[index]
    sp_r = [float(r["pulse_stats"]["sparsity"]) * 100.0 for r in pulse_items]  # type: ignore[index]
    px = np.arange(len(pulse_items))
    axes[2].bar(px, pos_r, width=0.48, color="#1f77b4", edgecolor="#222", label="+ Spike (%)")
    axes[2].bar(px, neg_r, width=0.48, bottom=pos_r, color="#d62728", edgecolor="#222", label="- Spike (%)")
    axes[2].bar(px, sp_r, width=0.48, bottom=np.array(pos_r) + np.array(neg_r), color="#d8dee9", edgecolor="#222", label="Silent (%)")
    axes[2].set_xticks(px)
    axes[2].set_xticklabels(p_lbls, fontsize=8.2)
    axes[2].set_ylabel("Tick Distribution (%)")
    axes[2].set_title("Bipolar Pulse Activity vs. Silence", fontweight="bold")
    axes[2].set_ylim(0, 112)
    axes[2].legend(loc="upper right", fontsize=7.8)
    for xi, sv in enumerate(sp_r):
        axes[2].text(xi, 102, f"{sv:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "efficiency_and_sparsity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required; refusing CPU fallback.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    out_dir = Path(__file__).resolve().parent / "results_smart"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    wiki_chunks = build_token_chunks(tokenizer, seq_len=SEQ_LEN)
    qa_texts = load_qa_train_texts()
    qa_chunks = _texts_to_chunks(tokenizer, qa_texts, seq_len=SEQ_LEN)

    # Validation mix (32 WikiText-2 val chunks + 32 SciQ val chunks)
    sciq_val_rows = _load_rows(
        "datasets--allenai--sciq/snapshots/*/data/validation-*.parquet",
        "allenai/sciq",
        None,
        "validation",
        ["question", "correct_answer"],
    )
    sciq_val_texts = [
        f"Question: {str(row['question']).strip()}\nAnswer: {str(row['correct_answer']).strip()}"
        for row in sciq_val_rows
    ]
    sciq_val_chunks = _texts_to_chunks(tokenizer, sciq_val_texts, seq_len=SEQ_LEN)[:32]
    val_mix_chunks = torch.cat([wiki_chunks["validation"][:32], sciq_val_chunks], dim=0)

    benchmarks = load_heldout_benchmarks()

    # Deterministic 50/50 interleaved QA + WikiText batch schedule
    rng = torch.Generator().manual_seed(42)
    train_batches: list[tuple[str, torch.Tensor]] = []
    for k in range(TRAIN_STEPS * GRAD_ACCUM):
        if k % 2 == 0:
            idx = torch.randint(0, qa_chunks.size(0), (BATCH_SIZE,), generator=rng)
            train_batches.append(("qa", idx))
        else:
            idx = torch.randint(0, wiki_chunks["train"].size(0), (BATCH_SIZE,), generator=rng)
            train_batches.append(("wiki", idx))

    results = [
        run_condition(
            cname=cname,
            mode=mode,
            label=label,
            train_batches=train_batches,
            wiki_chunks=wiki_chunks,
            qa_chunks=qa_chunks,
            val_mix_chunks=val_mix_chunks,
            benchmarks=benchmarks,
            tokenizer=tokenizer,
            device=device,
        )
        for cname, mode, label in CONDITIONS
    ]

    make_plots(results, out_dir)

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seq_len": SEQ_LEN,
        "train_steps": TRAIN_STEPS,
        "tokens_trained": TRAIN_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN,
        "eval_counts": {k: len(v) for k, v in benchmarks.items()},
        "conditions": {str(r["name"]): r for r in results},
    }
    with (out_dir / "summary_smart.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Converged 1,200-Step Intelligence Benchmarks (~499K Trainable Params) ===")
    header = (
        f"{'Condition':<26} | {'Params':>7} | {'SciQ':>5} | {'ARC-E':>5} | {'ARC-C':>5} | "
        f"{'OBQA':>5} | {'PIQA':>5} | {'LAMB':>5} | {'Macro':>6} | {'WikiPPL':>7} | {'Spars%':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        sc = r["scores"]  # type: ignore[index]
        ps = r["pulse_stats"]
        sp = f"{float(ps['sparsity'])*100:5.1f}%" if ps is not None else "     -"  # type: ignore[index]
        print(
            f"{str(r['name']):<26} | {int(r['trainable_params']):7d} | "
            f"{float(sc['sciq'])*100:5.1f} | {float(sc['arc_easy'])*100:5.1f} | "
            f"{float(sc['arc_challenge'])*100:5.1f} | {float(sc['openbookqa'])*100:5.1f} | "
            f"{float(sc['piqa'])*100:5.1f} | {float(sc['lambada'])*100:5.1f} | "
            f"{float(r['macro_avg'])*100:5.2f}% | {float(r['wiki_test_ppl']):7.2f} | {sp:>6}"
        )


if __name__ == "__main__":
    main()
