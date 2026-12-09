#!/usr/bin/env python3
"""Step 2 of the SmolLM2-135M neurosurgery study: surgical neuron replacement."""
import os

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuron_surgery import (
    load_pruned_model_from_checkpoint,
    physically_prune_mlp_neurons,
    profile_mlp_neurons,
    save_pruned_checkpoint,
    select_pruned_neurons,
)
from reasoning_loop_trainer import (
    build_cot_batch,
    build_mc_attention_mask,
    encode_mc_item,
    load_ood_reasoning_benchmarks,
    load_reasoning_train_pools,
    load_reasoning_val_items,
    score_mc_choices_from_logits,
)
from run_feedback_experiment import prepare_training_data
from run_smartness_benchmark import MODEL_ID, eval_ppl_and_stats, load_heldout_benchmarks
from run_step1_lazy_pruning import CORE_6, OOD_2, _build_calib_and_wiki, evaluate_pruned_variant
from surgery_step2_replace import SurgicalReplacedLLM

CONDITIONS: list[dict[str, Any]] = [
    {"name": "step2_random_only", "label": "Random Only\n(230n)", "k_bio": 0, "k_rand": 230},
    {"name": "step2_bio_only", "label": "Bio Only\n(128n)", "k_bio": 128, "k_rand": 0},
    {"name": "step2_bio_plus_random", "label": "Bio+Random\n(115+115)", "k_bio": 115, "k_rand": 115},
]


def _cosine_warmup(max_steps: int, warmup: int = 40, min_ratio: float = 0.10):
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = min(1.0, float(step - warmup) / float(max(max_steps - warmup, 1)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cos

    return lr_lambda


@torch.no_grad()
def _eval_val(model: SurgicalReplacedLLM, val_items: list[dict[str, Any]], val_wiki: torch.Tensor, tokenizer, device: torch.device) -> tuple[float, float]:
    model.eval()
    model.set_collect_stats(False)
    correct = 0
    for item in val_items:
        inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, item, max_len=144)
        attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
        inp = inp_cpu.to(device)
        lg = model.forward_passes(inp, attention_mask=attn, n_loops=1)[1]
        sc = score_mc_choices_from_logits(lg, inp, p_len, c_lens)
        pred = int(torch.argmax(sc).item())
        if pred == int(item["gold"]):
            correct += 1
    val_acc = float(correct / max(len(val_items), 1))
    val_ppl, _ = eval_ppl_and_stats(model, val_wiki, device, batch_size=8, collect_stats=False)
    return val_acc, float(val_ppl)


@torch.no_grad()
def _collect_per_layer_eval_stats(model: SurgicalReplacedLLM, wiki_chunks: torch.Tensor, device: torch.device) -> tuple[list[dict[str, float]], dict[str, float]]:
    model.eval()
    model.set_collect_stats(True)
    n_layers = int(model.num_layers)
    per_layer_accum: list[dict[str, list[float]]] = [{} for _ in range(n_layers)]
    sub = wiki_chunks[:16]
    for start in range(0, sub.size(0), 8):
        batch = sub[start : start + 8].to(device)
        _ = model(batch)
        for l_idx, d in enumerate(model.get_last_stats()):
            for k, v in d.items():
                per_layer_accum[l_idx].setdefault(k, []).append(float(v))
    model.set_collect_stats(False)

    per_layer_mean: list[dict[str, float]] = []
    global_accum: dict[str, list[float]] = {}
    for l_idx in range(n_layers):
        row = {k: float(np.mean(vs)) for k, vs in per_layer_accum[l_idx].items()}
        per_layer_mean.append(row)
        for k, val in row.items():
            global_accum.setdefault(k, []).append(val)
    global_mean = {k: float(np.mean(vs)) for k, vs in global_accum.items()}
    return per_layer_mean, global_mean


def make_step2_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = summary["conditions"]
    order = ["intact_0pct", "pruned_uniform15pct", "step2_random_only", "step2_bio_only", "step2_bio_plus_random"]
    labels = ["Intact 0%", "Pruned 15%", "Random Only (230n)", "Bio Only (128n)", "Bio+Random (115+115)"]
    colors = ["#64748b", "#94a3b8", "#ea580c", "#16a34a", "#2563eb"]

    # 1. Per-Task Benchmarks + Aggregate Metrics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2))
    tasks = list(CORE_6) + list(OOD_2)
    t_labels = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMBADA", "BoolQ\n(OOD)", "Wino\n(OOD)"]
    x = np.arange(len(tasks)) * 1.3
    w = 0.19
    for idx, (ck, lab, col) in enumerate(zip(order, labels, colors)):
        vals = [conds[ck]["metrics"]["scores"][t] * 100.0 for t in tasks]
        bars = ax1.bar(x + (idx - 2.0) * w, vals, width=w, color=col, label=lab, alpha=0.92)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=9)
    ax1.set_ylim(20, 92)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("Per-Task Zero-Shot Scores (Intact → Pruned → Step-2 Replacements)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

    agg_keys = [("macro_6_avg", "Macro-6 Avg"), ("ood_avg", "Unseen OOD-2"), ("overall_8_avg", "Overall-8 Avg")]
    xa = np.arange(len(agg_keys)) * 1.4
    for idx, (ck, lab, col) in enumerate(zip(order, labels, colors)):
        vals = [conds[ck]["metrics"][ak] * 100.0 for ak, _ in agg_keys]
        bars = ax2.bar(xa + (idx - 2.0) * w, vals, width=w, color=col, label=lab, alpha=0.92)
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax2.set_xticks(xa)
    ax2.set_xticklabels([al for _, al in agg_keys], fontsize=9.5)
    ax2.set_ylim(38, 72)
    ax2.set_ylabel("Aggregate Accuracy (%)", fontsize=10)
    ppl_summary = "WikiText-2 PPL: " + " | ".join(f"{lab.split(' ')[0]}={conds[ck]['metrics']['wiki_ppl']:.2f}" for ck, lab in zip(order, labels))
    ax2.set_title(f"Aggregate Benchmarks & Fluency\n({ppl_summary})", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
    fig.suptitle("SmolLM2-135M Step 2: Isolated Biological vs. Random Replacement in Vacated 15% Slots", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step2_replacement_benchmarks.png", dpi=180)
    plt.close(fig)

    # 2. Training Curves (Val Acc & Val Wiki PPL) + Parameter Efficiency
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))
    train_keys = ["step2_random_only", "step2_bio_only", "step2_bio_plus_random"]
    t_cols = ["#ea580c", "#16a34a", "#2563eb"]
    t_labs = ["Random Only (230n, 11.9M)", "Bio Only (128n, 5.0M)", "Bio+Random (115+115, 10.4M)"]
    for ck, col, lab in zip(train_keys, t_cols, t_labs):
        curve = conds[ck]["val_curve"]
        ax1.plot([r["step"] for r in curve], [r["val_acc"] * 100.0 for r in curve], "o-", color=col, linewidth=2.0, label=lab)
        ax2.plot([r["step"] for r in curve], [r["val_wiki_ppl"] for r in curve], "s-", color=col, linewidth=2.0, label=lab)
    ax1.axvline(summary["phase_a_steps"], color="gray", linestyle=":", label="Phase A→B")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Unseen Val Reasoning Acc (%)")
    ax1.set_title("Validation Reasoning Curve", fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.5)

    ax2.axhline(conds["intact_0pct"]["metrics"]["wiki_ppl"], color="#64748b", linestyle="--", label="Intact Base PPL")
    ax2.axvline(summary["phase_a_steps"], color="gray", linestyle=":", label="Phase A→B")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Val WikiText-2 PPL (lower = better)")
    ax2.set_title("Perplexity Healing Curve", fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.5)

    for ck, col, lab in zip(train_keys, t_cols, t_labs):
        pm = conds[ck]["trainable_params"] / 1e6
        m6 = conds[ck]["metrics"]["macro_6_avg"] * 100.0
        ax3.scatter([pm], [m6], color=col, s=110, label=lab)
        ax3.annotate(f"{m6:.2f}% ({pm:.1f}M)", (pm, m6), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, fontweight="bold", color=col)
    ax3.axhline(conds["intact_0pct"]["metrics"]["macro_6_avg"] * 100.0, color="#64748b", linestyle="--", label="Intact Base")
    ax3.axhline(conds["pruned_uniform15pct"]["metrics"]["macro_6_avg"] * 100.0, color="#94a3b8", linestyle=":", label="Pruned 15%")
    ax3.set_xlabel("Trainable Replacement Params (M)")
    ax3.set_ylabel("6-Task Macro Avg (%)")
    ax3.set_xlim(3.5, 13.5)
    ax3.set_ylim(45.5, 53.0)
    ax3.set_title("Macro-6 Accuracy vs. Trainable Params", fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="lower right", fontsize=7.5)
    fig.suptitle("Step 2 Convergence, Perplexity Healing & Parameter Efficiency", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step2_training_curves_and_efficiency.png", dpi=180)
    plt.close(fig)

    # 3. Bio vs Random Per-Layer Anatomy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6))
    b_only_pl = conds["step2_bio_only"].get("per_layer_eval_stats", [])
    b_plus_pl = conds["step2_bio_plus_random"].get("per_layer_eval_stats", [])
    ly = np.arange(len(b_only_pl))
    if b_only_pl and b_plus_pl:
        ax1.plot(ly, [d.get("sparsity", 0.0) * 100.0 for d in b_only_pl], "o-", color="#16a34a", linewidth=2.0, label="Bio Only (128n) Silence (%)")
        ax1.plot(ly, [d.get("sparsity", 0.0) * 100.0 for d in b_plus_pl], "s--", color="#2563eb", linewidth=2.0, label="Bio+Random (115n bio) Silence (%)")
        ax1.set_xlabel("Transformer Layer (0..29)")
        ax1.set_ylabel("Biological Neuron Silence (%)")
        ax1.set_title("Per-Layer Biological Neuronal Sparsity", fontweight="bold")
        ax1.grid(alpha=0.25)
        ax1.legend(loc="best", fontsize=8.5)

        ax2.plot(ly, [d.get("bio_rel_delta_norm", 0.0) for d in b_only_pl], "o-", color="#16a34a", linewidth=1.8, label="Bio Only rel_delta_norm")
        ax2.plot(ly, [d.get("bio_rel_delta_norm", 0.0) for d in b_plus_pl], "^-", color="#2563eb", linewidth=1.8, label="Bio branch rel_delta (Bio+Rand)")
        ax2.plot(ly, [d.get("rand_rel_delta_norm", 0.0) for d in b_plus_pl], "s--", color="#ea580c", linewidth=1.8, label="Random branch rel_delta (Bio+Rand)")
        ax2.set_xlabel("Transformer Layer (0..29)")
        ax2.set_ylabel("Residual Contribution (||delta|| / ||x||)")
        ax2.set_title("Where Bio vs. Random Branches Contribute Across Depth", fontweight="bold")
        ax2.grid(alpha=0.25)
        ax2.legend(loc="best", fontsize=8.0)
    fig.suptitle("Step 2 Per-Layer Anatomical Specialization (Before Cross-Layer Wiring)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step2_bio_anatomy.png", dpi=180)
    plt.close(fig)


def run_condition(
    spec: dict[str, Any],
    pruned_ckpt_path: Path,
    ckpt_dir: Path,
    wiki_chunks: dict[str, torch.Tensor],
    qa_chunks: torch.Tensor,
    pools: dict[str, Any],
    val_items: list[dict[str, Any]],
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = str(spec["name"])
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pruned_base, _ = load_pruned_model_from_checkpoint(pruned_ckpt_path, device=device, dtype=torch.bfloat16)
    model = SurgicalReplacedLLM(
        pruned_base,
        k_bio=int(spec["k_bio"]),
        k_rand=int(spec["k_rand"]),
        gate_init=1.0,
        use_triton=True,
        seed=args.seed,
    ).to(device)

    trainable_params = model.trainable_parameter_count()
    total_params = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_warmup(args.steps, warmup=40))

    val_wiki = wiki_chunks["validation"][:16]
    val_acc0, val_ppl0 = _eval_val(model, val_items, val_wiki, tokenizer, device)
    best_key = (val_acc0, -val_ppl0)
    best_step = 0
    best_state = model.adapter_state_dict()
    val_curve: list[dict[str, Any]] = [{"step": 0, "val_acc": val_acc0, "val_wiki_ppl": val_ppl0}]
    print(
        f"\n=== {cname} ({spec['label'].replace(chr(10), ' ')}) | trainable={trainable_params:,} ({total_params:,} total) "
        f"| init ValAcc={val_acc0*100:.2f}% WikiValPPL={val_ppl0:.2f} ===",
        flush=True,
    )

    wiki_tr = wiki_chunks["train"]
    mc_pools = pools["mc_pools"]
    mc_keys = [k for k in mc_pools if mc_pools[k]]
    gsm_pool = pools["gsm8k_train"]
    grad_accum = max(1, int(args.grad_accum))
    t0 = time.time()

    for step_idx in range(args.steps):
        model.train()
        optimizer.zero_grad()
        loss_sum = 0.0
        for micro in range(grad_accum):
            if step_idx < args.phase_a_steps:
                if (step_idx * grad_accum + micro) % 2 == 0:
                    idx = torch.randint(0, wiki_tr.size(0), (4,))
                    batch = wiki_tr[idx].to(device)
                else:
                    idx = torch.randint(0, qa_chunks.size(0), (4,))
                    batch = qa_chunks[idx].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg = model(batch).logits
                    loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]).float(), batch[:, 1:].reshape(-1)) / float(grad_accum)
            else:
                r = rng.random()
                if r < 0.65:
                    tk = rng.choice(mc_keys)
                    item = rng.choice(mc_pools[tk])
                    inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, item, max_len=144)
                    attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
                    inp = inp_cpu.to(device)
                    gold = int(item["gold"])
                    gold_t = torch.tensor([gold], dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg = model(inp, attention_mask=attn).logits
                        sc = score_mc_choices_from_logits(lg, inp, p_len, c_lens)
                        loss = (F.cross_entropy((2.0 * sc).unsqueeze(0), gold_t) + 0.05 * (-sc[gold])) / float(grad_accum)
                elif r < 0.80 and gsm_pool:
                    cot_ex = [rng.choice(gsm_pool)]
                    b_ids, b_attn, b_msk = build_cot_batch(tokenizer, cot_ex, max_len=176)
                    b_ids, b_attn = b_ids.to(device), b_attn.to(device)
                    s_msk = b_msk[:, 1:].to(device) > 0.5
                    s_tg = b_ids[:, 1:]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg = model(b_ids, attention_mask=b_attn).logits
                        ce = F.cross_entropy(lg[:, :-1, :][s_msk].float(), s_tg[s_msk]) if s_msk.any() else (lg[:, :1, :1].float() * 0.0).sum()
                        loss = ce / float(grad_accum)
                else:
                    idx = torch.randint(0, wiki_tr.size(0), (2,))
                    batch = wiki_tr[idx].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg = model(batch).logits
                        loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]).float(), batch[:, 1:].reshape(-1)) / float(grad_accum)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{cname} non-finite loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.steps:
            va, vp = _eval_val(model, val_items, val_wiki, tokenizer, device)
            val_curve.append({"step": done, "val_acc": va, "val_wiki_ppl": vp})
            cand = (va, -vp)
            tag = "kept"
            if cand >= best_key:
                best_key = cand
                best_step = done
                best_state = model.adapter_state_dict()
                tag = "*NEW BEST*"
            phase = "PhaseA" if done <= args.phase_a_steps else "PhaseB"
            print(
                f"  [{cname}-{phase}] step {done:3d}/{args.steps} | loss={loss_sum:.4f} | ValAcc={va*100:.2f}% | WikiPPL={vp:.2f} | best={best_key[0]*100:.2f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    train_time_sec = time.time() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    ckpt_path = ckpt_dir / f"smollm2_{cname}.pt"
    torch.save({"adapter_state": best_state, "k_bio": int(spec["k_bio"]), "k_rand": int(spec["k_rand"]), "best_step": best_step}, ckpt_path)

    model.load_adapter_state_dict(best_state, device=device)
    metrics = evaluate_pruned_variant(model, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device)
    per_layer_eval_stats, global_eval_stats = _collect_per_layer_eval_stats(model, wiki_chunks["test"], device)
    print(
        f"-> {cname}: Macro6={metrics['macro_6_avg']*100:.2f}% | OOD={metrics['ood_avg']*100:.2f}% | All8={metrics['overall_8_avg']*100:.2f}% "
        f"| WikiPPL={metrics['wiki_ppl']:.2f} | tok/s={metrics['tok_per_sec']:.0f} | bio_stats={ {k: round(v, 4) for k, v in global_eval_stats.items()} }",
        flush=True,
    )

    del optimizer, scheduler, model, pruned_base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": spec["label"],
        "k_bio": int(spec["k_bio"]),
        "k_rand": int(spec["k_rand"]),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_step": best_step,
        "ckpt_filename": ckpt_path.name,
        "train_time_sec": train_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "val_curve": val_curve,
        "metrics": metrics,
        "per_layer_eval_stats": per_layer_eval_stats,
        "global_eval_stats": global_eval_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Replace vacated 15% lazy MLP slots with bio/random neurons")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_surgery_step2")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--phase-a-steps", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else root / args.ckpt_dir
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Step 2 Surgical Replacement on {MODEL_ID} ({device}, {gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    calib_chunks, _ = _build_calib_and_wiki(tokenizer, max_chunks=64, seed=42)
    benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)
    pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=60)

    pruned_ckpt = ckpt_dir / "smollm2_step1_pruned_uniform15.pt"
    base0 = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    intact_metrics = evaluate_pruned_variant(base0, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device)
    intact_params = sum(p.numel() for p in base0.parameters())
    print(f"-> intact_0pct: Macro6={intact_metrics['macro_6_avg']*100:.2f}% | OOD={intact_metrics['ood_avg']*100:.2f}% | WikiPPL={intact_metrics['wiki_ppl']:.2f}", flush=True)

    if not pruned_ckpt.exists():
        profile = profile_mlp_neurons(base0, calib_chunks, device, batch_size=8)
        keep_u15, prune_u15 = select_pruned_neurons(profile, prune_fraction=0.15, mode="uniform", min_keep_per_layer=64)
        save_pruned_checkpoint(
            pruned_ckpt,
            model_id=MODEL_ID,
            keep_indices=keep_u15,
            prune_indices=prune_u15,
            profile=profile,
            metadata={"mode": "uniform", "prune_fraction": 0.15, "min_keep_per_layer": 64},
        )
        print(f"Saved uniform_15pct base checkpoint -> {pruned_ckpt}", flush=True)
    del base0
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pruned_model, _ = load_pruned_model_from_checkpoint(pruned_ckpt, device=device, dtype=torch.bfloat16)
    pruned_metrics = evaluate_pruned_variant(pruned_model, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device)
    pruned_params = sum(p.numel() for p in pruned_model.parameters())
    print(f"-> pruned_uniform15pct: Macro6={pruned_metrics['macro_6_avg']*100:.2f}% | OOD={pruned_metrics['ood_avg']*100:.2f}% | WikiPPL={pruned_metrics['wiki_ppl']:.2f}", flush=True)
    del pruned_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cond_results: dict[str, Any] = {
        "intact_0pct": {"trainable_params": 0, "total_params": intact_params, "metrics": intact_metrics},
        "pruned_uniform15pct": {"trainable_params": 0, "total_params": pruned_params, "metrics": pruned_metrics},
    }
    for spec in CONDITIONS:
        cond_results[spec["name"]] = run_condition(
            spec,
            pruned_ckpt,
            ckpt_dir,
            wiki_chunks,
            qa_chunks,
            pools,
            val_items,
            benchmarks,
            ood_benchmarks,
            tokenizer,
            args,
            device,
        )

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "pruned_base_ckpt_filename": pruned_ckpt.name,
        "steps": int(args.steps),
        "phase_a_steps": int(args.phase_a_steps),
        "lr": float(args.lr),
        "conditions": cond_results,
    }
    with open(out_dir / "summary_step2_replace.json", "w") as f:
        json.dump(summary, f, indent=2)
    make_step2_plots(summary, out_dir)
    print(f"\nSaved Step 2 summary & plots -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
