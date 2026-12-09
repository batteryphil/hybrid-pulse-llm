"""Step 1 benchmark: lazy SwiGLU MLP neuron profiling + physical zero-training pruning sweep.

SmolLM2-135M neurosurgery study. Profiles intact model once, then sweeps
physical zero-training pruning (0% -> 30%, Global vs Per-Layer Uniform),
evaluates each variant, picks a recommended checkpoint, writes summary JSON
and plots.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuron_surgery import (
    EvalCompatWrapper,
    physically_prune_mlp_neurons,
    profile_mlp_neurons,
    save_pruned_checkpoint,
    select_pruned_neurons,
)
from reasoning_loop_trainer import load_ood_reasoning_benchmarks
from run_feedback_experiment import prepare_training_data
from run_smartness_benchmark import (
    MODEL_ID,
    SEQ_LEN,
    benchmark_throughput,
    eval_lambada,
    eval_mc_acc_norm,
    eval_ppl_and_stats,
    load_heldout_benchmarks,
)

CORE_6 = ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada")
OOD_2 = ("boolq", "winogrande")


def _build_calib_and_wiki(
    tokenizer, max_chunks: int = 64, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build calibration chunks (half wiki + half QA) and held-out WikiText test."""
    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    n_half = max_chunks // 2
    g1 = torch.Generator().manual_seed(seed)
    g2 = torch.Generator().manual_seed(seed + 1)
    wiki_train = wiki_chunks["train"]
    wiki_perm = torch.randperm(len(wiki_train), generator=g1)[:n_half]
    qa_perm = torch.randperm(len(qa_chunks), generator=g2)[:n_half]
    calib = torch.cat([wiki_train[wiki_perm], qa_chunks[qa_perm]], dim=0)
    return calib, wiki_chunks["test"]


@torch.no_grad()
def evaluate_pruned_variant(
    model: torch.nn.Module,
    tokenizer,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    wiki_test: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    compat = EvalCompatWrapper(model)
    scores = {}
    for k in ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa"):
        scores[k] = eval_mc_acc_norm(compat, tokenizer, benchmarks[k], device, batch_size=32)
    lambada_acc, lambada_ppl = eval_lambada(compat, tokenizer, benchmarks["lambada"], device, batch_size=32)
    scores["lambada"] = lambada_acc
    for k in OOD_2:
        scores[k] = eval_mc_acc_norm(compat, tokenizer, ood_benchmarks[k], device, batch_size=32)
    wiki_ppl, _ = eval_ppl_and_stats(compat, wiki_test, device, batch_size=8, collect_stats=False)
    tok_per_sec = benchmark_throughput(compat, wiki_test, device) if device.type == "cuda" else 0.0
    macro_6_avg = float(np.mean([scores[k] for k in CORE_6]))
    ood_avg = float(np.mean([scores[k] for k in OOD_2]))
    overall_8_avg = float(np.mean(list(scores.values())))
    return {
        "scores": scores,
        "macro_6_avg": macro_6_avg,
        "ood_avg": ood_avg,
        "overall_8_avg": overall_8_avg,
        "wiki_ppl": float(wiki_ppl),
        "lambada_ppl": float(lambada_ppl),
        "tok_per_sec": float(tok_per_sec),
    }


def make_step1_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_layer = summary["per_layer_summary"]
    layers = list(range(len(per_layer)))

    # --- Plot 1: laziness anatomy ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    p10 = [row["contrib_p10"] for row in per_layer]
    med = [row["contrib_median"] for row in per_layer]
    p90 = [row["contrib_p90"] for row in per_layer]
    near_zero = [row["near_zero_mean"] * 100.0 for row in per_layer]
    ax.fill_between(layers, p10, p90, color="blue", alpha=0.25, label="P10..P90")
    ax.plot(layers, med, color="blue", marker="o", label="Median")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Contribution RMS")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left")
    ax2 = ax.twinx()
    ax2.plot(layers, near_zero, color="red", linestyle="--", marker="x", label="Near-zero %")
    ax2.set_ylabel("Near-zero mean (%)", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.grid(False)
    ax2.legend(loc="upper right")
    ax.set_title("Per-layer laziness anatomy")

    ax = axes[1]
    for key, col, lab in (
        ("global_15pct", "#0284c7", "Global 15%"),
        ("global_20pct", "#2563eb", "Global 20%"),
        ("global_30pct", "#16a34a", "Global 30%"),
    ):
        if key in summary["variants"]:
            spec = summary["variants"][key]
            inter_size = spec["inter_size"]
            pct = [(1.0 - w / inter_size) * 100.0 for w in spec["widths"]]
            ax.plot(layers, pct, marker="o", markersize=4, color=col, linewidth=2.0, label=lab)
    ax.set_xlabel("Transformer Layer (0..29)")
    ax.set_ylabel("% Neurons Pruned")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_title("Where Lazy Neurons Concentrate")
    fig.suptitle("SmolLM2-135M Step 1: SwiGLU MLP Laziness Anatomy (46,080 Neurons)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step1_laziness_anatomy.png", dpi=180)
    plt.close(fig)

    # --- Plot 2: pruning curves ---
    variants = summary["variants"]
    global_keys = [k for k in variants if k == "baseline_0pct" or k.startswith("global_")]
    uniform_keys = [k for k in variants if k == "baseline_0pct" or k.startswith("uniform_")]
    panels = [
        ("macro_6_avg", "6-Task Macro Avg (%)", lambda v: v["metrics"]["macro_6_avg"] * 100.0),
        ("ood_avg", "Unseen OOD Avg (%)", lambda v: v["metrics"]["ood_avg"] * 100.0),
        ("wiki_ppl", "WikiText-2 Test PPL (lower = better)", lambda v: v["metrics"]["wiki_ppl"]),
        ("tok_per_sec", "Inference Throughput (tok/s)", lambda v: v["metrics"]["tok_per_sec"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    for ax, (_, title, fn) in zip(axes.flat, panels):
        base_val = fn(variants["baseline_0pct"])
        ax.axhline(base_val, color="gray", linestyle="--", linewidth=1.2, label="Baseline (0%)")
        for keys, col, mk, lab in (
            (global_keys, "#2563eb", "o-", "Global Adaptive"),
            (uniform_keys, "#ea580c", "s--", "Per-Layer Uniform"),
        ):
            xs = [variants[k]["actual_pruned_pct"] * 100.0 for k in keys]
            ys = [fn(variants[k]) for k in keys]
            ax.plot(xs, ys, mk, color=col, linewidth=2.0, label=lab)
        ax.set_xlabel("MLP Neurons Physically Pruned (%)")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        ax.set_title(title, fontweight="bold")
    fig.suptitle("SmolLM2-135M Zero-Training Physical Pruning Curves (0% → 30%)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "step1_pruning_curves.png", dpi=180)
    plt.close(fig)

    # --- Plot 3: per-task breakdown ---
    tasks = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMBADA", "BoolQ\n(OOD)", "Wino\n(OOD)"]
    task_keys = ["sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada", "boolq", "winogrande"]
    global_keys = ["baseline_0pct", "global_10pct", "global_15pct", "global_20pct", "global_25pct", "global_30pct"]
    labels = ["0%", "10%", "15%", "20%", "25%", "30%"]
    x = np.arange(len(tasks)) * 1.35
    width = 0.16
    fig, ax = plt.subplots(figsize=(16.0, 6.0))
    for i, (key, lab) in enumerate(zip(global_keys, labels)):
        vals = [variants[key]["metrics"]["scores"][tk] * 100.0 for tk in task_keys]
        bars = ax.bar(x + (i - 2.5) * width, vals, width, label=lab, alpha=0.92)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.8,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=9.5)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.95)
    ax.set_title("Per-Task Zero-Shot Breakdown Under Global Lazy-Neuron Pruning (No Retraining)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "step1_per_task_breakdown.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: SmolLM2-135M lazy MLP profiling and physical pruning")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_surgery_step1")
    parser.add_argument("--calib-chunks", type=int, default=64)
    parser.add_argument("--min-keep-per-layer", type=int, default=64)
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
    print(f"Step 1 Lazy-Neuron Surgery on {MODEL_ID} ({device}, {gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    calib_chunks, wiki_test = _build_calib_and_wiki(tokenizer, max_chunks=args.calib_chunks, seed=42)
    benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)

    t0 = time.time()
    profile = profile_mlp_neurons(base_model, calib_chunks, device, batch_size=8)
    print(f"Profiled {profile['total_neurons']:,} MLP neurons over {profile['total_tokens']:,} tokens in {time.time() - t0:.1f}s", flush=True)
    sorted_layers = sorted(profile["per_layer_summary"], key=lambda r: r["contrib_median"])
    print("Top 5 laziest layers (lowest median contrib_rms):", [(r["layer"], round(r["contrib_median"], 4), f"{r['near_zero_mean']*100:.1f}% zero") for r in sorted_layers[:5]], flush=True)
    print("Top 5 sharpest layers (highest median contrib_rms):", [(r["layer"], round(r["contrib_median"], 4), f"{r['near_zero_mean']*100:.1f}% zero") for r in sorted_layers[-5:]], flush=True)

    specs: list[tuple[str, str, float]] = [
        ("baseline_0pct", "global", 0.0),
        ("global_5pct", "global", 0.05),
        ("global_10pct", "global", 0.10),
        ("global_15pct", "global", 0.15),
        ("global_20pct", "global", 0.20),
        ("global_25pct", "global", 0.25),
        ("global_30pct", "global", 0.30),
        ("uniform_10pct", "uniform", 0.10),
        ("uniform_15pct", "uniform", 0.15),
        ("uniform_20pct", "uniform", 0.20),
        ("uniform_30pct", "uniform", 0.30),
    ]

    variants: dict[str, Any] = {}
    base_macro = 0.0
    base_wiki = 0.0
    inter_size = int(profile["inter_size"])
    d_model = int(base_model.config.hidden_size)
    total_neurons = int(profile["total_neurons"])

    for key, mode, frac in specs:
        keep_idx, prune_idx = select_pruned_neurons(
            profile, prune_fraction=frac, mode=mode, min_keep_per_layer=args.min_keep_per_layer
        )
        pruned = physically_prune_mlp_neurons(base_model, keep_idx, in_place=False).to(device).eval()
        metrics = evaluate_pruned_variant(pruned, tokenizer, benchmarks, ood_benchmarks, wiki_test, device)
        widths = [int(len(k)) for k in keep_idx]
        mlp_neurons_remaining = sum(widths)
        pruned_neurons = total_neurons - mlp_neurons_remaining
        actual_pct = float(pruned_neurons / max(total_neurons, 1))
        total_params = sum(p.numel() for p in pruned.parameters())
        mlp_params = sum(w * 3 * d_model for w in widths)
        variants[key] = {
            "mode": mode,
            "target_prune_pct": frac,
            "actual_pruned_pct": actual_pct,
            "inter_size": inter_size,
            "mlp_neurons_remaining": mlp_neurons_remaining,
            "pruned_neurons": pruned_neurons,
            "total_params": total_params,
            "mlp_params": mlp_params,
            "widths": widths,
            "metrics": metrics,
        }
        if key == "baseline_0pct":
            base_macro = metrics["macro_6_avg"]
            base_wiki = metrics["wiki_ppl"]
        print(
            f"  [{key:14s}] pruned={actual_pct*100:5.1f}% ({pruned_neurons:5d}n) | Macro6={metrics['macro_6_avg']*100:5.2f}% "
            f"| OOD={metrics['ood_avg']*100:5.2f}% | WikiPPL={metrics['wiki_ppl']:5.2f} | {metrics['tok_per_sec']:.0f} tok/s",
            flush=True,
        )
        del pruned
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    eligible = [
        k for k in ("global_30pct", "global_25pct", "global_20pct", "global_15pct", "global_10pct", "global_5pct")
        if variants[k]["metrics"]["macro_6_avg"] >= (base_macro - 0.005)
        and variants[k]["metrics"]["wiki_ppl"] <= (base_wiki * 1.15)
    ]
    recommended_key = eligible[0] if eligible else "global_15pct"
    rec_spec = next(s for s in specs if s[0] == recommended_key)
    rec_keep, rec_prune = select_pruned_neurons(
        profile, prune_fraction=rec_spec[2], mode=rec_spec[1], min_keep_per_layer=args.min_keep_per_layer
    )
    ckpt_path = ckpt_dir / "smollm2_step1_pruned.pt"
    save_pruned_checkpoint(
        ckpt_path,
        model_id=MODEL_ID,
        keep_indices=rec_keep,
        prune_indices=rec_prune,
        profile=profile,
        metadata={
            "recommended_key": recommended_key,
            "mode": rec_spec[1],
            "prune_fraction": float(rec_spec[2]),
            "variants_summary": variants[recommended_key],
        },
    )

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "total_neurons": total_neurons,
        "inter_size": inter_size,
        "calib_tokens": int(profile["total_tokens"]),
        "recommended_key": recommended_key,
        "ckpt_filename": ckpt_path.name,
        "per_layer_summary": profile["per_layer_summary"],
        "variants": variants,
    }
    with open(out_dir / "summary_step1_pruning.json", "w") as f:
        json.dump(summary, f, indent=2)
    make_step1_plots(summary, out_dir)
    print(f"Saved recommended pruned checkpoint ({recommended_key}) -> {ckpt_path} and plots -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
