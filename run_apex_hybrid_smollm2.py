"""Apex Hybrid Brain on intact SmolLM2-135M (64n Direct Biological Connectome + Locked-P1 L11..18 LoRA + KL Anchor)."""

from __future__ import annotations

import os

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from connectome_refine_lora import ConnectomeMidLoopLoRALLM
from global_connectome_pulse import GlobalConnectomePulseLLM
from neuron_surgery import EvalCompatWrapper
from reasoning_loop_trainer import (
    build_cot_batch,
    build_mc_attention_mask,
    compute_cot_sft_loss,
    compute_reasoning_mc_loss,
    encode_mc_item,
    eval_reasoning_val_and_flips,
    load_ood_reasoning_benchmarks,
    load_reasoning_train_pools,
    load_reasoning_val_items,
    score_mc_choices_from_logits,
)
from run_feedback_experiment import PROMPTS, prepare_training_data
from run_middle_loop_benchmark import eval_mid_wiki_ppl, probe_100loop_middle_core
from run_reasoning_loop_benchmark import _anchor_wiki_loss, _build_step_schedule
from run_smartness_benchmark import (
    MODEL_ID,
    SEQ_LEN,
    eval_mc_acc_norm,
    eval_ppl_and_stats,
    load_heldout_benchmarks,
)
from run_step1_lazy_pruning import CORE_6, OOD_2, evaluate_pruned_variant
from run_step4_midloop import MC_ALL_7, eval_core_td_lesion


def _cosine_warmup(max_steps: int, warmup: int = 40, min_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = min(1.0, float(step - warmup) / float(max(max_steps - warmup, 1)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_fn


def _kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_mask: torch.Tensor | None = None,
    temp: float = 1.5,
) -> torch.Tensor:
    if token_mask is not None:
        m = token_mask.bool()
        if not m.any():
            return (student_logits[:, :1, :1].float() * 0.0).sum()
        s_flat = student_logits[m].float() / temp
        t_flat = teacher_logits[m].float() / temp
    else:
        v = student_logits.shape[-1]
        s_flat = student_logits.reshape(-1, v).float() / temp
        t_flat = teacher_logits.reshape(-1, v).float() / temp
    return F.kl_div(F.log_softmax(s_flat, dim=-1), F.softmax(t_flat, dim=-1), reduction="batchmean") * (
        temp * temp
    )


@torch.no_grad()
def _collect_pulse_stats(model: Any, wiki_test: torch.Tensor, device: torch.device, n_loops: int, carry_state: bool = False) -> dict[str, float]:
    model.eval()
    model.eval_loops = int(n_loops)
    if hasattr(model, "eval_carry_state"):
        model.eval_carry_state = bool(carry_state)
    model.set_collect_stats(True)
    _, pulse_stats = eval_ppl_and_stats(model, wiki_test[:16], device, batch_size=8, collect_stats=True)
    model.set_collect_stats(False)
    if hasattr(model, "eval_carry_state"):
        model.eval_carry_state = False
    return {k: float(v) for k, v in (pulse_stats or {}).items()}


@torch.no_grad()
def eval_all_8tasks(
    model: Any,
    tokenizer,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    wiki_test: torch.Tensor,
    device: torch.device,
    pass_specs: list[tuple[str, int, bool]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for tag, n_loops, carry in pass_specs:
        model.eval()
        model.eval_loops = int(n_loops)
        if hasattr(model, "eval_carry_state"):
            model.eval_carry_state = bool(carry)
        met = evaluate_pruned_variant(model, tokenizer, benchmarks, ood_benchmarks, wiki_test, device)
        met["pulse_stats"] = _collect_pulse_stats(model, wiki_test, device, n_loops=n_loops, carry_state=carry)
        results[tag] = met
    if hasattr(model, "eval_carry_state"):
        model.eval_carry_state = False
    return results


@torch.no_grad()
def eval_flips_and_dual_pareto(
    model: ConnectomeMidLoopLoRALLM,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    tokenizer,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compute batched P1/P2/P3 item flips across 7 MC tasks + both P1->P2 and P1->P3 Pareto frontiers."""
    model.eval()
    model.set_collect_stats(False)
    model.eval_carry_state = False
    pad_id = tokenizer.pad_token_id

    all_recs: list[dict[str, Any]] = []
    per_task: dict[str, Any] = {}

    for task_name in MC_ALL_7:
        items = benchmarks[task_name] if task_name in benchmarks else ood_benchmarks[task_name]
        flat_seqs: list[list[int]] = []
        meta: list[tuple[int, int, int, int]] = []
        for q_idx, it in enumerate(items):
            p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
            for c_idx, ch in enumerate(it["choices"]):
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

        scores_by_pass: dict[int, list[dict[int, float]]] = {p: [{} for _ in range(len(items))] for p in (1, 2, 3)}
        for b_start in range(0, len(flat_seqs), batch_size):
            sub_seqs = flat_seqs[b_start : b_start + batch_size]
            sub_meta = meta[b_start : b_start + batch_size]
            max_len = max(len(s) for s in sub_seqs)
            inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
            for row_i, s in enumerate(sub_seqs):
                inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[row_i, : len(s)] = 1

            logits_map = model.forward_middle_loops(
                inp, attention_mask=attn, n_loops=3, detach_between_loops=True, readout_passes=(1, 2, 3)
            )
            for p_num in (1, 2, 3):
                log_probs = F.log_softmax(logits_map[p_num].float(), dim=-1)
                for row_i, (q_idx, c_idx, start_pos, c_len) in enumerate(sub_meta):
                    if c_len <= 0:
                        scores_by_pass[p_num][q_idx][c_idx] = -1e9
                        continue
                    tok_ids = inp[row_i, start_pos : start_pos + c_len]
                    pred_lp = log_probs[row_i, start_pos - 1 : start_pos - 1 + c_len, :]
                    scores_by_pass[p_num][q_idx][c_idx] = float(pred_lp.gather(1, tok_ids.unsqueeze(1)).squeeze(1).mean().item())

        t_recs: list[dict[str, Any]] = []
        for q_idx, it in enumerate(items):
            gold = int(it["gold"])
            s1, s2, s3 = scores_by_pass[1][q_idx], scores_by_pass[2][q_idx], scores_by_pass[3][q_idx]
            p1 = max(s1.keys(), key=lambda k: s1[k])
            p2 = max(s2.keys(), key=lambda k: s2[k])
            p3 = max(s3.keys(), key=lambda k: s3[k])
            vals1 = sorted(s1.values(), reverse=True)
            rec = {
                "task": task_name,
                "is_ood": task_name in OOD_2,
                "p1_margin": float(vals1[0] - vals1[1]) if len(vals1) >= 2 else 0.0,
                "p1_ok": int(p1 == gold),
                "p2_ok": int(p2 == gold),
                "p3_ok": int(p3 == gold),
            }
            t_recs.append(rec)
            all_recs.append(rec)

        def _fsum(recs: list[dict[str, Any]], key: str) -> dict[str, int]:
            w2r = sum(1 for r in recs if r["p1_ok"] == 0 and r[key] == 1)
            r2w = sum(1 for r in recs if r["p1_ok"] == 1 and r[key] == 0)
            return {"wrong_to_right": w2r, "right_to_wrong": r2w, "net_gain": w2r - r2w}

        per_task[task_name] = {
            "n_items": len(t_recs),
            "acc_p1": float(np.mean([r["p1_ok"] for r in t_recs])),
            "acc_p2": float(np.mean([r["p2_ok"] for r in t_recs])),
            "acc_p3": float(np.mean([r["p3_ok"] for r in t_recs])),
            "p1_to_p2": _fsum(t_recs, "p2_ok"),
            "p1_to_p3": _fsum(t_recs, "p3_ok"),
        }

    overall_p1_to_p2 = {k: sum(per_task[t]["p1_to_p2"][k] for t in MC_ALL_7) for k in ("wrong_to_right", "right_to_wrong", "net_gain")}
    overall_p1_to_p3 = {k: sum(per_task[t]["p1_to_p3"][k] for t in MC_ALL_7) for k in ("wrong_to_right", "right_to_wrong", "net_gain")}

    extra_per_loop = float(model.loop_end - model.loop_start) / float(model.connectome.num_layers)
    margins = np.array([r["p1_margin"] for r in all_recs], dtype=np.float64)
    p1_ok = np.array([r["p1_ok"] for r in all_recs], dtype=np.float64)
    p2_ok = np.array([r["p2_ok"] for r in all_recs], dtype=np.float64)
    p3_ok = np.array([r["p3_ok"] for r in all_recs], dtype=np.float64)
    is_ood = np.array([r["is_ood"] for r in all_recs], dtype=bool)

    def _sweep(tgt_arr: np.ndarray, mult: float) -> list[dict[str, float]]:
        pts: list[dict[str, float]] = []
        for q in np.linspace(0.0, 1.0, 11):
            if q == 0.0:
                tau, exit_mask = float("-inf"), np.ones_like(margins, dtype=bool)
            elif q == 1.0:
                tau, exit_mask = float("inf"), np.zeros_like(margins, dtype=bool)
            else:
                tau = float(np.quantile(margins, q))
                exit_mask = margins >= tau
            exit_frac = float(exit_mask.mean())
            comb = np.where(exit_mask, p1_ok, tgt_arr)
            pts.append(
                {
                    "quantile": float(q),
                    "threshold": tau if math.isfinite(tau) else (999.0 if tau > 0 else -999.0),
                    "exit_p1_frac": exit_frac,
                    "compute_ratio": 1.0 + (1.0 - exit_frac) * (mult * extra_per_loop),
                    "macro_mc_acc": float(comb.mean()),
                    "core5_mc_acc": float(comb[~is_ood].mean()),
                    "ood2_mc_acc": float(comb[is_ood].mean()),
                }
            )
        return pts

    return {
        "per_task": per_task,
        "overall_p1_to_p2": overall_p1_to_p2,
        "overall_p1_to_p3": overall_p1_to_p3,
        "pareto_p1_to_p2": _sweep(p2_ok, 1.0),
        "pareto_p1_to_p3": _sweep(p3_ok, 2.0),
    }


def make_apex_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = summary["references"]
    s1 = summary["stage1"]
    s2 = summary["stage2"]

    # Plot 1: Benchmarks vs History
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 6.4))
    tasks = list(CORE_6) + list(OOD_2)
    t_labels = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMB", "BoolQ\n(OOD)", "Wino\n(OOD)"]
    series = [
        ("Intact Base", refs["intact_0pct"], "#64748b"),
        ("Step 5 Intact+30% P2", refs["step5_intact_p2"], "#94a3b8"),
        ("Apex Stg1 (64n P1)", s1["passes"]["pass_1"], "#f59e0b"),
        ("Apex Stg2 P2", s2["passes"]["pass_2"], "#2563eb"),
        ("Apex Stg2 P3", s2["passes"]["pass_3"], "#10b981"),
        ("Apex Stg2 P3 Stateful", s2["passes"]["pass_3_stateful"], "#9333ea"),
    ]
    x = np.arange(len(tasks)) * 1.48
    w = 0.20
    for idx, (lab, met, col) in enumerate(series):
        vals = [met["scores"][t] * 100.0 for t in tasks]
        ax1.bar(x + (idx - 2.5) * w, vals, w, label=lab, color=col, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=9)
    ax1.set_ylim(20, 95)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("8-Task Accuracy: Apex Hybrid (64n Connectome + LoRA) vs History", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.95)

    stages = ["Intact\nBase", "Step 4\nCoAdapt", "Step 5\nIntact+30", "Prior §12\nRecord", "Apex\nStg1 P1", "Apex\nStg2 P2", "Apex\nStg2 P3"]
    # For prior §12 (which evaluated Core-6 + BoolQ/Wino separately), keep Core-6 cleanly & OOD where available
    sx = np.arange(len(stages))
    m6 = [
        refs["intact_0pct"]["macro_6_avg"] * 100.0,
        refs["step4_coadapt_p3"]["macro_6_avg"] * 100.0,
        refs["step5_intact_p2"]["macro_6_avg"] * 100.0,
        refs["prior_sec12_p2_core6"] * 100.0,
        s1["passes"]["pass_1"]["macro_6_avg"] * 100.0,
        s2["passes"]["pass_2"]["macro_6_avg"] * 100.0,
        s2["passes"]["pass_3"]["macro_6_avg"] * 100.0,
    ]
    ood_x = [0, 1, 2, 4, 5, 6]
    ood_y = [
        refs["intact_0pct"]["ood_avg"] * 100.0,
        refs["step4_coadapt_p3"]["ood_avg"] * 100.0,
        refs["step5_intact_p2"]["ood_avg"] * 100.0,
        s1["passes"]["pass_1"]["ood_avg"] * 100.0,
        s2["passes"]["pass_2"]["ood_avg"] * 100.0,
        s2["passes"]["pass_3"]["ood_avg"] * 100.0,
    ]
    ppl = [
        refs["intact_0pct"]["wiki_ppl"],
        refs["step4_coadapt_p3"]["wiki_ppl"],
        refs["step5_intact_p2"]["wiki_ppl"],
        refs["prior_sec12_ppl"],
        s1["passes"]["pass_1"]["wiki_ppl"],
        s2["passes"]["pass_2"]["wiki_ppl"],
        s2["passes"]["pass_3"]["wiki_ppl"],
    ]
    l1 = ax2.plot(sx, m6, marker="o", linewidth=2.3, color="#2563eb", label="Core-6 Macro (%)")
    l2 = ax2.plot(ood_x, ood_y, marker="s", linewidth=2.1, color="#16a34a", label="OOD-2 Avg (%)")
    for xi, yi in zip(sx, m6):
        ax2.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#1d4ed8")
    for xi, yi in zip(ood_x, ood_y):
        off = (0, -14) if (xi >= 4 or xi == 1) else (0, 8)
        ax2.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=off, ha="center", fontsize=7.8, color="#15803d")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(stages, fontsize=8.0)
    ax2.set_ylim(44, 65)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ax2.grid(alpha=0.25)

    ax2r = ax2.twinx()
    l3 = ax2r.plot(sx, ppl, marker="^", linestyle="--", linewidth=2.0, color="#dc2626", label="WikiText-2 PPL (lower better)")
    ax2r.set_ylabel("WikiText-2 Perplexity", fontsize=10, color="#dc2626")
    ax2r.tick_params(axis="y", labelcolor="#dc2626")
    ax2r.set_ylim(10, 36)
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.0, framealpha=0.95)
    ax2.set_title("Apex Hybrid vs All Prior SmolLM2-135M Milestones", fontweight="bold")
    fig.suptitle("SmolLM2-135M Apex Hybrid: 64-Node Direct Connectome + KL Anchor + L11..18 Locked-P1 LoRA", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "apex_benchmarks_vs_history.png", dpi=180)
    plt.close(fig)

    # Plot 2: Multi-pass Flips & Dual Pareto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.8))
    task_names = list(MC_ALL_7)
    short_t = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "BoolQ", "Wino"]
    tx = np.arange(len(task_names))
    fp = s2["flips_and_pareto"]["per_task"]
    n12 = [fp[t]["p1_to_p2"]["net_gain"] for t in task_names]
    n13 = [fp[t]["p1_to_p3"]["net_gain"] for t in task_names]
    ax1.bar(tx - 0.19, n12, 0.36, color="#2563eb", label=f"P1->P2 Flips (net {sum(n12):+d})")
    ax1.bar(tx + 0.19, n13, 0.36, color="#10b981", label=f"P1->P3 Flips (net {sum(n13):+d})")
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    for xi, v1, v2 in zip(tx, n12, n13):
        ax1.text(xi - 0.19, v1 + (0.25 if v1 >= 0 else -0.25), f"{v1:+d}", ha="center", va=("bottom" if v1 >= 0 else "top"), fontsize=8)
        ax1.text(xi + 0.19, v2 + (0.25 if v2 >= 0 else -0.25), f"{v2:+d}", ha="center", va=("bottom" if v2 >= 0 else "top"), fontsize=8)
    ax1.set_xticks(tx)
    ax1.set_xticklabels(short_t, fontsize=9)
    all_f = n12 + n13 + [-1, 1]
    ax1.set_ylim(min(all_f) - 1.2, max(all_f) + 1.5)
    ax1.set_ylabel("Net Item Flips (W->R minus R->W)", fontsize=10)
    ax1.set_title("Stage 2 Locked-P1 Self-Correction Flips Across 7 MC Tasks", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    all_py: list[float] = []
    for pkey, col, mark, lab in (
        ("pareto_p1_to_p2", "#2563eb", "o", "Adaptive P1->P2 (max 1.27x)"),
        ("pareto_p1_to_p3", "#10b981", "s", "Adaptive P1->P3 (max 1.53x)"),
    ):
        pts = s2["flips_and_pareto"][pkey]
        cx = [pt["compute_ratio"] for pt in pts]
        cy = [pt["macro_mc_acc"] * 100.0 for pt in pts]
        all_py.extend(cy)
        ax2.plot(cx, cy, marker=mark, linewidth=2.1, color=col, label=lab)
        best_pt = max(pts, key=lambda r: r["macro_mc_acc"])
        ax2.annotate(
            f"Peak {best_pt['macro_mc_acc']*100:.2f}%\n@{best_pt['compute_ratio']:.2f}x",
            (best_pt["compute_ratio"], best_pt["macro_mc_acc"] * 100.0),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=col,
        )
    ax2.set_ylim(min(all_py) - 0.15, max(all_py) + 0.40)
    ax2.set_xlabel("Relative Compute Ratio (1.00x = P1 -> 1.53x = P3)", fontsize=10)
    ax2.set_ylabel("Macro-7 MC Accuracy (%)", fontsize=10)
    ax2.set_title("Adaptive Margin Early-Exit Compute-Accuracy Frontier", fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Apex Stage 2 Multi-Pass Reasoning Flips & Early-Exit Frontier", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "apex_flips_and_pareto.png", dpi=180)
    plt.close(fig)

    # Plot 3: 64-Node Connectome Heatmap, Core-TD Lesion, 100-Loop Stability
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))
    mat = np.array(s1["connectome_diagnostics"]["layer_abs_matrix"], dtype=np.float64)
    vmin = float(np.percentile(mat, 2.0))
    vmax = float(np.percentile(mat, 99.5))
    im = axes[0].imshow(mat, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
    axes[0].set_xlabel("Source Layer")
    axes[0].set_ylabel("Target Layer")
    axes[0].set_title("64-Node Direct E/I Connectome (30x30)", fontweight="bold", fontsize=10)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    les = s2["core_td_lesion"]
    gx = np.arange(2)
    i4 = [les["pass_2"]["intact"]["avg_4"] * 100.0, les["pass_3"]["intact"]["avg_4"] * 100.0]
    l4 = [les["pass_2"]["no_core_td"]["avg_4"] * 100.0, les["pass_3"]["no_core_td"]["avg_4"] * 100.0]
    axes[1].bar(gx - 0.17, i4, 0.32, color="#16a34a", label="Intact Core TD")
    axes[1].bar(gx + 0.17, l4, 0.32, color="#ef4444", label="No Core TD (Lesion)")
    for xi, a, b in zip(gx, i4, l4):
        axes[1].text(xi - 0.17, a + 0.25, f"{a:.2f}%", ha="center", fontsize=8.5)
        axes[1].text(xi + 0.17, b + 0.25, f"{b:.2f}%", ha="center", fontsize=8.5)
    axes[1].set_xticks(gx)
    axes[1].set_xticklabels(["Pass 2", "Pass 3"], fontsize=9.5)
    axes[1].set_ylim(min(i4 + l4) - 2.0, max(i4 + l4) + 2.0)
    axes[1].set_ylabel("4-Task Avg (ARC-C/OBQA/BoolQ/Wino %)")
    axes[1].set_title("Stage 2 Core-TD Causal Lesion", fontweight="bold", fontsize=10)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5)

    sd = s2["stability_100"]["curves"]["rel_step_delta"]
    axes[2].plot(np.arange(1, len(sd) + 1), sd, color="#2563eb", linewidth=2.0, label="Mid-Core Step Delta")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Middle-Core Pass Index (1..100, log)")
    axes[2].set_ylabel("Relative Core Hidden Step Delta")
    axes[2].set_title(
        f"100-Loop Core Stability (cos1={s2['stability_100']['final_cos_to_p1']:.5f})",
        fontweight="bold",
        fontsize=10,
    )
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Apex Hybrid Anatomy, Intra-Core Causal Lesion & 100-Loop Contraction", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "apex_connectome_lesion_and_100loop.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apex Hybrid Brain on intact SmolLM2-135M")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_apex_smollm2")
    parser.add_argument("--nodes-per-layer", type=int, default=64)
    parser.add_argument("--s1-warmup-steps", type=int, default=100)
    parser.add_argument("--s1-steps", type=int, default=1000)
    parser.add_argument("--s2-steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-stage1", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_apex_smollm2.json"

    if args.plot_only:
        with open(summary_path) as f:
            summary = json.load(f)
        make_apex_plots(summary, out_dir)
        print(f"Re-plotted Apex figures -> {out_dir}", flush=True)
        return

    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else root / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Apex Hybrid Brain on intact {MODEL_ID} ({device}, {gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)
    pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=60)
    val_wiki = wiki_chunks["validation"][:16]

    teacher = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # ================= STAGE 1: 64-Node Direct All-to-All Connectome =================
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    base_s1 = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).to(device)
    conn = GlobalConnectomePulseLLM(
        base_model=base_s1,
        nodes_per_layer=int(args.nodes_per_layer),
        sparsity_p=1.0,
        excitatory_ratio=0.8,
        inhib_gain=1.2,
        n_delays=4,
        max_train_passes=3,
        seed=args.seed,
        gate_init=1.0,
        use_triton=True,
    ).to(device)

    s1_trainable = conn.trainable_parameter_count()
    s1_total = sum(p.numel() for p in conn.parameters())
    print(
        f"\n=== STAGE 1: {args.nodes_per_layer}n Direct Biological Connectome | trainable={s1_trainable:,} "
        f"({s1_trainable/134515008*100:.2f}% of intact) | synapses={conn.active_synapse_count():,} | total={s1_total:,} ===",
        flush=True,
    )

    s1_ckpt_path = ckpt_dir / "smollm2_apex_stage1_64n_connectome.pt"
    wiki_tr = wiki_chunks["train"]
    norm_denom = 1.85

    if args.resume_stage1 and s1_ckpt_path.exists():
        print(f"  [Resume Stage 1] Loading cached checkpoint {s1_ckpt_path.name}...", flush=True)
        s1_loaded = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
        best_s1_state = s1_loaded["adapter_state"]
        best_s1_step = int(s1_loaded.get("best_step", 0))
        s1_train_time = float(s1_loaded.get("train_time_sec", 0.0))
        s1_peak_vram = float(s1_loaded.get("peak_vram_mb", 0.0))
        s1_curve = list(s1_loaded.get("curve", []))
    else:
        t1 = time.time()
        all_s1_params = [p for p in conn.parameters() if p.requires_grad]

        # Stage 1A: Warmup LM + KL Distillation
        opt_1a = torch.optim.AdamW(all_s1_params, lr=8e-4, weight_decay=0.01)
        sched_1a = torch.optim.lr_scheduler.LambdaLR(opt_1a, _cosine_warmup(args.s1_warmup_steps, warmup=20))
        for step_idx in range(args.s1_warmup_steps):
            conn.train()
            opt_1a.zero_grad()
            loss_sum = 0.0
            for micro in range(2):
                if (step_idx * 2 + micro) % 2 == 0:
                    idx = torch.randint(0, wiki_tr.size(0), (4,))
                    batch = wiki_tr[idx].to(device)
                else:
                    idx = torch.randint(0, qa_chunks.size(0), (4,))
                    batch = qa_chunks[idx].to(device)
                with torch.no_grad():
                    t_lg = teacher(batch).logits
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    s_lg = conn.forward_passes(batch, n_loops=1, readout_passes=(1,))[1]
                    ce = F.cross_entropy(s_lg[:, :-1, :].reshape(-1, s_lg.shape[-1]).float(), batch[:, 1:].reshape(-1))
                    kl = _kl_distill_loss(s_lg, t_lg, temp=1.5)
                    loss = (0.65 * ce + 0.35 * kl) / 2.0
                loss.backward()
                loss_sum += float(loss.detach().item())
            torch.nn.utils.clip_grad_norm_(all_s1_params, 1.0)
            opt_1a.step()
            sched_1a.step()
        del opt_1a, sched_1a
        vp_1a, _ = eval_ppl_and_stats(EvalCompatWrapper(conn), val_wiki, device, batch_size=8, collect_stats=False)
        print(f"  [Stage 1A Warmup Done] {args.s1_warmup_steps} steps ({time.time()-t1:.1f}s) | WikiValPPL={vp_1a:.2f}", flush=True)

        # Stage 1B: Balanced Multi-Task Reasoning + KL Anchor
        opt_1b = torch.optim.AdamW(all_s1_params, lr=6e-4, weight_decay=0.01)
        sched_1b = torch.optim.lr_scheduler.LambdaLR(opt_1b, _cosine_warmup(args.s1_steps, warmup=40))
        s1_schedule = _build_step_schedule(
            pools["mc_pools"], pools["gsm8k_train"], wiki_tr, steps=args.s1_steps, seed=args.seed + 100
        )

        v1_0 = eval_reasoning_val_and_flips(conn, val_items, tokenizer, device, n_loops=2)
        vp1_0, _ = eval_ppl_and_stats(EvalCompatWrapper(conn), val_wiki, device, batch_size=8, collect_stats=False)
        best_s1_acc = float(v1_0["acc_by_pass"]["1"])
        best_s1_ppl = float(vp1_0)
        best_s1_step = 0
        best_s1_state = copy.deepcopy(conn.adapter_state_dict())
        s1_curve = [
            {"step": 0, "p1": best_s1_acc, "p2": float(v1_0["acc_by_pass"]["2"]), "val_wiki_ppl": best_s1_ppl}
        ]

        for step_idx in range(args.s1_steps):
            conn.train()
            opt_1b.zero_grad()
            pack = s1_schedule[step_idx]
            total_loss_v = 0.0
            n_mc_loops = 2 if (step_idx % 4 == 3) else 1
            readout_mc = (1, 2) if n_mc_loops == 2 else (1,)

            for mc_item in pack["mc"]:
                inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, mc_item, max_len=144)
                attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
                inp = inp_cpu.to(device)
                gold = int(mc_item["gold"])
                gold_t = torch.tensor([gold], dtype=torch.long, device=device)
                with torch.no_grad():
                    t_lg = teacher(inp, attention_mask=attn).logits
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = conn.forward_passes(inp, attention_mask=attn, n_loops=n_mc_loops, detach_between_loops=False, readout_passes=readout_mc)
                    loss_mc = 0.0
                    for pk in readout_mc:
                        sc = score_mc_choices_from_logits(lg_map[pk], inp, p_len, c_lens)
                        ce = F.cross_entropy((2.0 * sc).unsqueeze(0), gold_t) + 0.05 * (-sc[gold])
                        loss_mc = loss_mc + (ce if len(readout_mc) == 1 else (0.4 * ce if pk == 1 else 0.6 * ce))
                    kl_anc = _kl_distill_loss(lg_map[1], t_lg, token_mask=attn, temp=1.5)
                    sc_mc = (0.50 / norm_denom) * (loss_mc + 0.08 * kl_anc)
                if not torch.isfinite(sc_mc):
                    raise FloatingPointError(f"Stage 1B non-finite MC loss at step {step_idx + 1}")
                sc_mc.backward()
                total_loss_v += float(sc_mc.detach().item())

            cot_ids, cot_attn, cot_mask = build_cot_batch(tokenizer, pack["gsm"], max_len=208)
            cot_ids, cot_attn = cot_ids.to(device), cot_attn.to(device)
            s_msk = cot_mask[:, 1:].to(device) > 0.5
            s_tg = cot_ids[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg_cot = conn.forward_passes(cot_ids, attention_mask=cot_attn, n_loops=1, readout_passes=(1,))[1]
                ce_cot = F.cross_entropy(lg_cot[:, :-1, :][s_msk].float(), s_tg[s_msk]) if s_msk.any() else (lg_cot[:, :1, :1].float() * 0.0).sum()
                sc_cot = (0.45 / norm_denom) * ce_cot
            sc_cot.backward()
            total_loss_v += float(sc_cot.detach().item())

            wb = wiki_tr[pack["wiki_idx"], :192].to(device)
            with torch.no_grad():
                t_wlg = teacher(wb).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_wlg = conn.forward_passes(wb, n_loops=1, readout_passes=(1,))[1]
                ce_w = F.cross_entropy(s_wlg[:, :-1, :].reshape(-1, s_wlg.shape[-1]).float(), wb[:, 1:].reshape(-1))
                kl_w = _kl_distill_loss(s_wlg, t_wlg, temp=1.5)
                sc_w = (0.40 / norm_denom) * (0.60 * ce_w + 0.40 * kl_w)
            sc_w.backward()
            total_loss_v += float(sc_w.detach().item())

            torch.nn.utils.clip_grad_norm_(all_s1_params, 1.0)
            opt_1b.step()
            sched_1b.step()

            done = step_idx + 1
            if done % args.eval_every == 0 or done == args.s1_steps:
                vs = eval_reasoning_val_and_flips(conn, val_items, tokenizer, device, n_loops=2)
                conn.eval_loops = 1
                vp, _ = eval_ppl_and_stats(EvalCompatWrapper(conn), val_wiki, device, batch_size=8, collect_stats=False)
                p1v, p2v = float(vs["acc_by_pass"]["1"]), float(vs["acc_by_pass"]["2"])
                s1_curve.append({"step": done, "p1": p1v, "p2": p2v, "val_wiki_ppl": float(vp)})
                tag = "kept"
                if (float(vp) <= 17.5 and (p1v, -float(vp)) >= (best_s1_acc, -best_s1_ppl)) or (best_s1_step == 0 and done == args.eval_every):
                    best_s1_acc = p1v
                    best_s1_ppl = float(vp)
                    best_s1_step = done
                    best_s1_state = copy.deepcopy(conn.adapter_state_dict())
                    tag = "*NEW BEST*"
                print(
                    f"  [Apex-Stage1B] step {done:4d}/{args.s1_steps} | loss={total_loss_v:.4f} "
                    f"| P1/P2=[{p1v*100:.1f}, {p2v*100:.1f}]% | WikiValPPL={vp:.2f} | best={best_s1_acc*100:.2f}%@{best_s1_step} ({tag}) | {time.time()-t1:.1f}s",
                    flush=True,
                )

        s1_train_time = time.time() - t1
        s1_peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
        torch.save(
            {
                "adapter_state": best_s1_state,
                "nodes_per_layer": args.nodes_per_layer,
                "best_step": best_s1_step,
                "train_time_sec": s1_train_time,
                "peak_vram_mb": s1_peak_vram,
                "curve": s1_curve,
            },
            s1_ckpt_path,
        )
        del opt_1b, sched_1b, all_s1_params

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    conn.load_adapter_state_dict(best_s1_state, device=device)
    s1_passes = eval_all_8tasks(conn, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device, [("pass_1", 1, False), ("pass_2", 2, False)])
    conn.eval_loops = 2
    conn.eval_disable_top_down = True
    s1_td_lesion = evaluate_pruned_variant(conn, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device)
    conn.eval_disable_top_down = False
    s1_conn_diag = conn.analyze_connectome()
    p_ids = torch.tensor(tokenizer.encode(PROMPTS["science"], add_special_tokens=False)[:24], device=device).unsqueeze(0)
    s1_stab_100 = conn.probe_connectome_dynamics(tokenizer, p_ids, n_passes=100)
    print(
        f"-> STAGE 1 FINAL: P1 Core6={s1_passes['pass_1']['macro_6_avg']*100:.2f}% OOD={s1_passes['pass_1']['ood_avg']*100:.2f}% "
        f"(BoolQ={s1_passes['pass_1']['scores']['boolq']*100:.1f}% LAMB={s1_passes['pass_1']['scores']['lambada']*100:.1f}% "
        f"ARC-C={s1_passes['pass_1']['scores']['arc_challenge']*100:.1f}% OBQA={s1_passes['pass_1']['scores']['openbookqa']*100:.1f}%) "
        f"WikiPPL={s1_passes['pass_1']['wiki_ppl']:.2f} | P2 Core6={s1_passes['pass_2']['macro_6_avg']*100:.2f}% | 100L cos={s1_stab_100['final_cos_to_p1']:.5f}",
        flush=True,
    )

    # ================= STAGE 2: Locked-P1 L11..L18 Pass-Gated Refinement =================
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    probe_seq = wiki_chunks["validation"][:2, :32].to(device)
    with torch.no_grad():
        ref_p1_lg = conn.forward_passes(probe_seq, n_loops=1, readout_passes=(1,))[1].float()

    mid = ConnectomeMidLoopLoRALLM(
        connectome=conn,
        k_bridge=32,
        max_train_loops=3,
        lora_rank=int(args.lora_rank),
        lora_alpha=float(2 * args.lora_rank),
        lora_active_from_pass=2,
        loop_start=11,
        loop_end=19,
        freeze_connectome=True,
        seed=777,
    ).to(device)

    with torch.no_grad():
        mid_p1_lg = mid.forward_middle_loops(probe_seq, n_loops=1, readout_passes=(1,))[1].float()
        init_p1_diff = float((ref_p1_lg - mid_p1_lg).abs().max().item())

    s2_trainable = mid.trainable_parameter_count()
    s2_lora_params = mid.lora_parameter_count()
    print(
        f"\n=== STAGE 2: Locked-P1 L11..L18 Refinement | trainable={s2_trainable:,} (LoRA={s2_lora_params:,}) "
        f"| init_P1_diff={init_p1_diff:.2e} ===",
        flush=True,
    )

    groups = mid.optimizer_param_groups(lora_lr=2.5e-4, bridge_lr=8e-4, connectome_lr=0.0)
    all_s2_params = [p for g in groups for p in g["params"]]
    opt_2 = torch.optim.AdamW(groups, weight_decay=0.01)
    sched_2 = torch.optim.lr_scheduler.LambdaLR(opt_2, _cosine_warmup(args.s2_steps, warmup=40))
    s2_schedule = _build_step_schedule(
        pools["mc_pools"], pools["gsm8k_train"], wiki_tr, steps=args.s2_steps, seed=args.seed + 2000
    )

    v2_0 = eval_reasoning_val_and_flips(mid, val_items, tokenizer, device, n_loops=3)
    mid.eval_loops = 3
    vp2_0, _ = eval_ppl_and_stats(EvalCompatWrapper(mid), val_wiki, device, batch_size=8, collect_stats=False)
    best_s2_score = max(float(v2_0["acc_by_pass"]["2"]), float(v2_0["acc_by_pass"]["3"]))
    best_s2_net3 = int(v2_0["flips"]["p1_to_p3"]["net_gain"])
    best_s2_ppl = float(vp2_0)
    best_s2_step = 0
    best_s2_payload = copy.deepcopy(mid.state_dict_payload())
    s2_curve: list[dict[str, Any]] = [
        {"step": 0, **v2_0, "val_wiki_ppl_p3": best_s2_ppl}
    ]
    t2 = time.time()

    for step_idx in range(args.s2_steps):
        mid.train()
        opt_2.zero_grad()
        pack = s2_schedule[step_idx]
        total_loss_v = 0.0

        for mc_item in pack["mc"]:
            inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, mc_item, max_len=144)
            attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
            inp = inp_cpu.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                mc_loss, _ = compute_reasoning_mc_loss(
                    mid, inp, p_len, c_lens, gold=int(mc_item["gold"]), train_loops=3
                )
                lg13 = mid.forward_middle_loops(inp, attention_mask=attn, n_loops=3, detach_between_loops=False, readout_passes=(1, 3))
                kl_p3_p1 = _kl_distill_loss(lg13[3], lg13[1].detach(), token_mask=attn, temp=1.5)
                sc_mc = (0.50 / norm_denom) * (mc_loss + 0.06 * kl_p3_p1)
            if not torch.isfinite(sc_mc):
                raise FloatingPointError(f"Stage 2 non-finite MC loss at step {step_idx + 1}")
            sc_mc.backward()
            total_loss_v += float(sc_mc.detach().item())

        cot_ids, cot_attn, cot_mask = build_cot_batch(tokenizer, pack["gsm"], max_len=208)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cot_loss = compute_cot_sft_loss(
                mid, cot_ids.to(device), cot_mask.to(device), train_loops=3, attention_mask=cot_attn.to(device)
            )
            sc_cot = (0.45 / norm_denom) * cot_loss
        sc_cot.backward()
        total_loss_v += float(sc_cot.detach().item())

        wb = wiki_tr[pack["wiki_idx"], :192].to(device)
        with torch.no_grad():
            t_wlg = teacher(wb).logits
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            w_ce = _anchor_wiki_loss(mid, wb, train_loops=3)
            lg_w3 = mid.forward_middle_loops(wb, n_loops=3, detach_between_loops=False, readout_passes=(3,))[3]
            kl_w = _kl_distill_loss(lg_w3, t_wlg, temp=1.5)
            sc_w = (0.40 / norm_denom) * (0.65 * w_ce + 0.35 * kl_w)
        sc_w.backward()
        total_loss_v += float(sc_w.detach().item())

        torch.nn.utils.clip_grad_norm_(all_s2_params, 1.0)
        opt_2.step()
        sched_2.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.s2_steps:
            vs = eval_reasoning_val_and_flips(mid, val_items, tokenizer, device, n_loops=3)
            mid.eval_loops = 3
            vp, _ = eval_ppl_and_stats(EvalCompatWrapper(mid), val_wiki, device, batch_size=8, collect_stats=False)
            p2v = float(vs["acc_by_pass"]["2"])
            p3v = float(vs["acc_by_pass"]["3"])
            cand_sc = max(p2v, p3v)
            net3 = int(vs["flips"]["p1_to_p3"]["net_gain"])
            s2_curve.append({"step": done, **vs, "val_wiki_ppl_p3": float(vp)})
            tag = "kept"
            if (float(vp) <= 17.5 and (cand_sc, net3, -float(vp)) >= (best_s2_score, best_s2_net3, -best_s2_ppl)) or (
                best_s2_step == 0 and done == args.eval_every
            ):
                best_s2_score = cand_sc
                best_s2_net3 = net3
                best_s2_ppl = float(vp)
                best_s2_step = done
                best_s2_payload = copy.deepcopy(mid.state_dict_payload())
                tag = "*NEW BEST*"
            print(
                f"  [Apex-Stage2] step {done:4d}/{args.s2_steps} | loss={total_loss_v:.4f} "
                f"| P1/2/3={[round(vs['acc_by_pass'][str(p)]*100, 1) for p in (1,2,3)]}% (netP3={net3:+d}) "
                f"| WikiValPPL={vp:.2f} | best={best_s2_score*100:.2f}%@{best_s2_step} ({tag}) | {time.time()-t2:.1f}s",
                flush=True,
            )

    s2_train_time = time.time() - t2
    s2_peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    s2_ckpt_path = ckpt_dir / "smollm2_apex_stage2_locked_p1.pt"
    torch.save({"payload": best_s2_payload, "best_step": best_s2_step}, s2_ckpt_path)

    del opt_2, sched_2, all_s2_params, groups, teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mid.load_state_dict_payload(best_s2_payload, device=device)
    s2_passes = eval_all_8tasks(
        mid,
        tokenizer,
        benchmarks,
        ood_benchmarks,
        wiki_chunks["test"],
        device,
        [("pass_1", 1, False), ("pass_2", 2, False), ("pass_3", 3, False), ("pass_4", 4, False), ("pass_3_stateful", 3, True)],
    )
    mid.eval_carry_state = False
    mid.eval_disable_core_td = False
    pass6_wiki = float(eval_mid_wiki_ppl(mid, wiki_chunks["test"], device, n_loops=6))  # type: ignore[arg-type]
    s2_flips_pareto = eval_flips_and_dual_pareto(mid, benchmarks, ood_benchmarks, tokenizer, device, batch_size=32)
    s2_core_td_lesion = eval_core_td_lesion(mid, benchmarks, ood_benchmarks, wiki_chunks["test"], tokenizer, device)
    s2_stab_100 = probe_100loop_middle_core(mid, tokenizer, p_ids, carry_pulse_state=False, n_loops=100)  # type: ignore[arg-type]

    gates_s2 = {
        "loop_gates_tanh": [float(x) for x in torch.tanh(mid.loop_gates.detach().cpu()).tolist()],
        "core_td_gates_tanh": [float(x) for x in torch.tanh(mid.core_td_gates.detach().cpu()).tolist()],
    }

    p2m = s2_passes["pass_2"]
    p3m = s2_passes["pass_3"]
    p3s = s2_passes["pass_3_stateful"]
    print(
        f"\n-> STAGE 2 FINAL: P2 Core6={p2m['macro_6_avg']*100:.2f}% OOD={p2m['ood_avg']*100:.2f}% All8={p2m['overall_8_avg']*100:.2f}% WikiPPL={p2m['wiki_ppl']:.2f} | "
        f"P3 Core6={p3m['macro_6_avg']*100:.2f}% OOD={p3m['ood_avg']*100:.2f}% All8={p3m['overall_8_avg']*100:.2f}% | "
        f"P3 Stateful Core6={p3s['macro_6_avg']*100:.2f}% OOD={p3s['ood_avg']*100:.2f}% | "
        f"Flips P1->P2={s2_flips_pareto['overall_p1_to_p2']['net_gain']:+d} P1->P3={s2_flips_pareto['overall_p1_to_p3']['net_gain']:+d} | "
        f"P6 WikiPPL={pass6_wiki:.2f} | 100L cos={s2_stab_100['final_cos_to_p1']:.5f}",
        flush=True,
    )

    with open(root / "results_surgery_step5" / "summary_step5_expand.json") as f:
        s5_conds = json.load(f)["conditions"]
    with open(root / "results_surgery_step4" / "summary_step4_midloop.json") as f:
        s4_conds = json.load(f)["conditions"]

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "references": {
            "intact_0pct": s4_conds["intact_0pct"],
            "step4_coadapt_p3": s4_conds["step4_midloop_coadapt"]["passes"]["pass_3"],
            "step5_intact_p2": s5_conds["step5_intact0_plus30"]["passes"]["pass_2"],
            "prior_sec12_p2_core6": 0.5961,
            "prior_sec12_ppl": 16.24,
        },
        "stage1": {
            "nodes_per_layer": int(args.nodes_per_layer),
            "trainable_params": s1_trainable,
            "total_params": s1_total,
            "active_synapses": conn.active_synapse_count(),
            "ckpt_filename": s1_ckpt_path.name,
            "best_step": best_s1_step,
            "train_time_sec": s1_train_time,
            "peak_vram_mb": s1_peak_vram,
            "curve": s1_curve,
            "passes": s1_passes,
            "top_down_lesion_p2": s1_td_lesion,
            "connectome_diagnostics": s1_conn_diag,
            "stability_100": s1_stab_100,
        },
        "stage2": {
            "lora_rank": int(args.lora_rank),
            "k_bridge": 32,
            "trainable_params": s2_trainable,
            "lora_params": s2_lora_params,
            "init_p1_diff": init_p1_diff,
            "ckpt_filename": s2_ckpt_path.name,
            "best_step": best_s2_step,
            "train_time_sec": s2_train_time,
            "peak_vram_mb": s2_peak_vram,
            "curve": s2_curve,
            "passes": s2_passes,
            "pass_6_wiki_ppl": pass6_wiki,
            "flips_and_pareto": s2_flips_pareto,
            "core_td_lesion": s2_core_td_lesion,
            "gates": gates_s2,
            "stability_100": s2_stab_100,
        },
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    make_apex_plots(summary, out_dir)
    print(f"\nSaved Apex summary & plots -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()