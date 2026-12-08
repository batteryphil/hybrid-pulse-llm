"""1,200-step converged intelligence benchmark for scattered nodes across all 30 layers."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_smartness_benchmark import (
    BATCH_SIZE,
    GRAD_ACCUM,
    LR,
    MODEL_ID,
    SEQ_LEN,
    TRAIN_STEPS,
    _compute_nll_loss,
    _load_rows,
    _lr_lambda,
    _texts_to_chunks,
    benchmark_throughput,
    build_token_chunks,
    eval_lambada,
    eval_mc_acc_norm,
    eval_ppl_and_stats,
    load_heldout_benchmarks,
    load_qa_train_texts,
)
from scattered_pulse import ScatteredHybridLLM


SCATTERED_CONDITIONS: list[tuple[str, str, str]] = [
    ("scattered_dense_mlp_500k", "scattered_dense_mlp", "Scattered Dense\n(30L, 498K)"),
    ("scattered_random_nodes_500k", "scattered_random_nodes", "Scattered Pulse\n(30L, 498K)"),
    ("scattered_cross_layer_mesh_500k", "scattered_cross_layer_mesh", "Scattered Mesh\n(30L+Cross, 501K)"),
]


def run_scattered_condition(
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
    model = ScatteredHybridLLM(base_model, mode=mode, seed=42, gate_init=1.0).to(device)
    trainable_params = model.trainable_parameter_count()
    has_pulse = mode != "scattered_dense_mlp"

    train_steps_log: list[int] = []
    train_losses_log: list[float] = []
    val_steps_log: list[int] = []
    val_losses_log: list[float] = []

    val_ppl0, _ = eval_ppl_and_stats(model, val_mix_chunks, device)  # type: ignore[arg-type]
    val_steps_log.append(0)
    val_losses_log.append(math.log(val_ppl0))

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
                vppl, _ = eval_ppl_and_stats(model, val_mix_chunks, device)  # type: ignore[arg-type]
                val_steps_log.append(step + 1)
                val_losses_log.append(math.log(vppl))

    torch.cuda.synchronize()
    train_time_sec = time.perf_counter() - t0

    scores: dict[str, float] = {}
    for b_name in ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa"):
        scores[b_name] = eval_mc_acc_norm(model, tokenizer, benchmarks[b_name], device)  # type: ignore[arg-type]
    lam_acc, lam_ppl = eval_lambada(model, tokenizer, benchmarks["lambada"], device)  # type: ignore[arg-type]
    scores["lambada"] = lam_acc
    macro_avg = float(np.mean(list(scores.values())))

    # Collect per-layer pulse stats as well as overall mean
    wiki_test_ppl, pulse_stats = eval_ppl_and_stats(
        model, wiki_chunks["test"], device, collect_stats=has_pulse  # type: ignore[arg-type]
    )
    per_layer_sparsity = None
    if has_pulse:
        model.eval()
        model.set_collect_stats(True)
        with torch.no_grad():
            _ = model(wiki_chunks["test"][:8].to(device))
            per_layer_sparsity = [float(st["sparsity"]) for st in model.get_last_stats()]
        model.set_collect_stats(False)

    tok_per_sec = benchmark_throughput(model, wiki_chunks["test"], device)  # type: ignore[arg-type]
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

    print(
        f"[{cname}] params={trainable_params} nodes={sum(model.layer_node_counts)} | "
        f"Macro={macro_avg*100:.2f}% | WikiPPL={wiki_test_ppl:.2f} | train={train_time_sec:.1f}s | tok/s={tok_per_sec:.0f}",
        flush=True,
    )

    res: dict[str, object] = {
        "name": cname,
        "mode": mode,
        "label": label.replace("\n", " "),
        "trainable_params": trainable_params,
        "total_nodes": sum(model.layer_node_counts),
        "layer_node_counts": list(model.layer_node_counts),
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
        "per_layer_sparsity": per_layer_sparsity,
    }

    model.remove_hooks()
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def make_plots(all_models: list[dict[str, object]], scattered_res: list[dict[str, object]], out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = ["#4c566a", "#7f8c8d", "#1f77b4", "#a3be8c", "#2ca02c", "#9467bd"]
    bench_keys = ["sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada"]
    bench_names = ["SciQ", "ARC-Easy", "ARC-Chal", "OpenBookQA", "PIQA", "LAMBADA", "Macro Avg"]

    # 1. 6-model intelligence benchmark comparison
    fig, ax = plt.subplots(figsize=(14.5, 5.4))
    gx = np.arange(len(bench_names))
    bw = 0.135
    for idx, (r, col) in enumerate(zip(all_models, colors)):
        sc = r["scores"]  # type: ignore[index]
        vals = [float(sc[k]) * 100.0 for k in bench_keys] + [float(r["macro_avg"]) * 100.0]  # type: ignore[index]
        offset = (idx - 2.5) * bw
        bars = ax.bar(gx + offset, vals, width=bw, color=col, edgecolor="#222", linewidth=0.5, label=r["label"])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, rotation=90)

    ax.set_xticks(gx)
    ax.set_xticklabels(bench_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Concentrated (3L) vs. Randomly Scattered (30L) & Cross-Layer Mesh (~499K Params)", fontweight="bold")
    ax.set_ylim(0, 98)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(out_dir / "scattered_vs_concentrated_benchmarks.png", dpi=160)
    plt.close(fig)

    # 2. Convergence curves + Random node distribution across 30 layers
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    for r, col in zip(scattered_res, colors[3:]):
        c = r["curves"]  # type: ignore[index]
        axes[0].plot(c["val_steps"], c["val_losses"], marker="o", markersize=3.5, linewidth=2.0, color=col, label=r["label"])
    # Overlay concentrated Dense MLP & Sparse Pulse val curves for reference
    for r, ls, col in ((all_models[1], "--", "#7f8c8d"), (all_models[2], "--", "#1f77b4")):
        c = r["curves"]  # type: ignore[index]
        axes[0].plot(c["val_steps"], c["val_losses"], linestyle=ls, linewidth=1.6, color=col, label=r["label"])

    axes[0].set_xlabel("Optimizer Step (1,200 steps)")
    axes[0].set_ylabel("Validation Loss (WikiText+SciQ)")
    axes[0].set_title("Validation Loss Convergence", fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.8)

    lx = np.arange(30)
    w = 0.27
    for idx, (r, col) in enumerate(zip(scattered_res, colors[3:])):
        counts = r["layer_node_counts"]  # type: ignore[index]
        axes[1].bar(lx + (idx - 1) * w, counts, width=w, color=col, edgecolor="#222", linewidth=0.4, label=r["label"])
    axes[1].set_xlabel("Transformer Layer Index (0..29)")
    axes[1].set_ylabel("Allocated Nodes (k_L)")
    axes[1].set_title("Random Node Distribution Across All 30 Layers", fontweight="bold")
    axes[1].set_ylim(0, 24.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper center", ncol=3, fontsize=7.0, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_dir / "scattered_convergence_and_distribution.png", dpi=160)
    plt.close(fig)

    # 3. WikiText PPL, Speed, and Bipolar Sparsity
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.6))
    x = np.arange(len(all_models))
    short_lbls = [
        "Frozen",
        "3L Dense",
        "3L Pulse",
        "30L Dense",
        "30L Pulse",
        "30L Mesh",
    ]
    ppls = [float(r["wiki_test_ppl"]) for r in all_models]
    toks = [float(r["tok_per_sec"]) for r in all_models]

    bars_p = axes[0].bar(x, ppls, width=0.58, color=colors, edgecolor="#222")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_lbls, fontsize=8.0)
    axes[0].set_ylabel("WikiText-2 Test PPL")
    axes[0].set_title("General Text Perplexity", fontweight="bold")
    axes[0].set_ylim(0, max(ppls) * 1.15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_p, ppls):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + max(ppls) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    bars_t = axes[1].bar(x, toks, width=0.58, color=colors, edgecolor="#222")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_lbls, fontsize=8.0)
    axes[1].set_ylabel("Throughput (tok/s, batch=1)")
    axes[1].set_title("Inference Throughput on RX 9060 XT", fontweight="bold")
    axes[1].set_ylim(0, max(toks) * 1.15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_t, toks):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(toks) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    pulse_items = [all_models[2], scattered_res[1], scattered_res[2]]
    p_lbls = ["3L Pulse", "30L Pulse", "30L Mesh"]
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
    axes[2].set_title("Pulse Activity vs. Silence", fontweight="bold")
    axes[2].set_ylim(0, 126)
    axes[2].legend(loc="upper center", ncol=3, fontsize=7.2, framealpha=0.95)
    for xi, sv in enumerate(sp_r):
        axes[2].text(xi, 102, f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "scattered_sparsity_and_speed.png", dpi=160)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required; refusing CPU fallback.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    root = Path(__file__).resolve().parent
    out_dir = root / "results_scattered"
    out_dir.mkdir(parents=True, exist_ok=True)

    smart_path = root / "results_smart" / "summary_smart.json"
    with smart_path.open("r", encoding="utf-8") as f:
        smart_data = json.load(f)["conditions"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    wiki_chunks = build_token_chunks(tokenizer, seq_len=SEQ_LEN)
    qa_texts = load_qa_train_texts()
    qa_chunks = _texts_to_chunks(tokenizer, qa_texts, seq_len=SEQ_LEN)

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

    # Exact same seed=42 training schedule as run_smartness_benchmark.py
    rng = torch.Generator().manual_seed(42)
    train_batches: list[tuple[str, torch.Tensor]] = []
    for k in range(TRAIN_STEPS * GRAD_ACCUM):
        if k % 2 == 0:
            idx = torch.randint(0, qa_chunks.size(0), (BATCH_SIZE,), generator=rng)
            train_batches.append(("qa", idx))
        else:
            idx = torch.randint(0, wiki_chunks["train"].size(0), (BATCH_SIZE,), generator=rng)
            train_batches.append(("wiki", idx))

    scattered_results = [
        run_scattered_condition(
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
        for cname, mode, label in SCATTERED_CONDITIONS
    ]

    all_models = [
        smart_data["baseline_frozen"],
        smart_data["control_dense_mlp_500k"],
        smart_data["sparse_pulse_500k"],
        *scattered_results,
    ]
    # Normalize reference labels cleanly for plots
    all_models[1]["label"] = "Dense MLP (3L, 500K)"
    all_models[2]["label"] = "Sparse Pulse (3L, 498K)"

    make_plots(all_models, scattered_results, out_dir)

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seq_len": SEQ_LEN,
        "train_steps": TRAIN_STEPS,
        "tokens_trained": TRAIN_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN,
        "conditions": {str(r["name"]): r for r in scattered_results},
        "comparison_table": {str(r["name"]): r for r in all_models},
    }
    with (out_dir / "summary_scattered.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Concentrated (3L) vs. Randomly Scattered (30L) Intelligence Benchmarks ===")
    header = (
        f"{'Condition':<32} | {'Params':>7} | {'SciQ':>5} | {'ARC-E':>5} | {'ARC-C':>5} | "
        f"{'OBQA':>5} | {'PIQA':>5} | {'LAMB':>5} | {'Macro':>6} | {'WikiPPL':>7} | {'Spars%':>6} | {'Tok/s':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in all_models:
        sc = r["scores"]  # type: ignore[index]
        ps = r["pulse_stats"]
        sp = f"{float(ps['sparsity'])*100:5.1f}%" if ps is not None else "     -"  # type: ignore[index]
        print(
            f"{str(r['name']):<32} | {int(r['trainable_params']):7d} | "
            f"{float(sc['sciq'])*100:5.1f} | {float(sc['arc_easy'])*100:5.1f} | "
            f"{float(sc['arc_challenge'])*100:5.1f} | {float(sc['openbookqa'])*100:5.1f} | "
            f"{float(sc['piqa'])*100:5.1f} | {float(sc['lambada'])*100:5.1f} | "
            f"{float(r['macro_avg'])*100:5.2f}% | {float(r['wiki_test_ppl']):7.2f} | {sp:>6} | {float(r['tok_per_sec']):5.0f}"
        )


if __name__ == "__main__":
    main()
