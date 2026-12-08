"""v2 Inkling Middle-Loop Benchmark: RMS-matched CoreBridge + Cross-Pass Pulses + Adaptive Early Exit."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from middle_loop_pulse import MiddleLoopHybridLLM
from run_feedback_experiment import (
    PROMPTS,
    load_or_train_adapter,
    prepare_training_data,
)
from run_looped_bridge_benchmark import _prepare_fresh_batches
from run_middle_loop_benchmark import (
    eval_mid_val_ppls,
    eval_mid_wiki_ppl,
    evaluate_mid_pass_suite,
    probe_100loop_middle_core,
)
from run_smartness_benchmark import (
    BATCH_SIZE,
    GRAD_ACCUM,
    MODEL_ID,
    SEQ_LEN,
    _compute_nll_loss,
    benchmark_throughput,
    load_heldout_benchmarks,
)
from scattered_pulse import ScatteredHybridLLM


V2_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "inkling_v2_dense_537k",
        "label": "v2 Mid Dense (RMS+Δ)",
        "base_ckpt": "scattered_dense_mlp_500k",
        "mode": "scattered_dense_mlp",
        "bridge_type": "dense",
        "use_pulse_feedback": False,
        "color": "#7f8c8d",
    },
    {
        "name": "inkling_v2_pulse_542k",
        "label": "v2 Mid Pulse (RMS+Δ+P)",
        "base_ckpt": "scattered_random_nodes_500k",
        "mode": "scattered_random_nodes",
        "bridge_type": "pulse",
        "use_pulse_feedback": True,
        "color": "#2ca02c",
    },
    {
        "name": "inkling_v2_mesh_544k",
        "label": "v2 Mid Mesh (RMS+Δ+P)",
        "base_ckpt": "scattered_cross_layer_mesh_500k",
        "mode": "scattered_cross_layer_mesh",
        "bridge_type": "pulse",
        "use_pulse_feedback": True,
        "color": "#9467bd",
    },
]

ROUTING_FRACTIONS = (0.0, 0.20, 0.35, 0.50, 0.75, 1.00)


def _lr_lambda_v2(steps: int, warmup: int = 30):
    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = float(step - warmup) / float(max(steps - warmup, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return fn


@torch.no_grad()
def collect_mc_pass_outcomes(
    model: MiddleLoopHybridLLM,
    tokenizer,
    items: list[dict[str, object]],
    device: torch.device,
    batch_size: int = 16,
) -> tuple[list[float], dict[int, list[int]]]:
    """Return Pass-1 uncertainty (-margin) and per-item correctness for Passes 1, 2, 3 in one batched pass."""
    model.eval()
    model.set_collect_stats(False)
    pad_id = tokenizer.pad_token_id
    flat_seqs: list[list[int]] = []
    meta: list[tuple[int, int, int, int]] = []
    for q_idx, it in enumerate(items):
        p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
        for c_idx, c_txt in enumerate(it["choices"]):  # type: ignore[arg-type]
            c_ids = tokenizer.encode(" " + str(c_txt).strip(), add_special_tokens=False)
            full = p_ids + c_ids
            if len(full) > SEQ_LEN:
                full = full[-SEQ_LEN:]
            c_len = min(len(c_ids), len(full) - 1)
            flat_seqs.append(full)
            meta.append((q_idx, c_idx, len(full) - c_len, c_len))

    scores_by_pass: dict[int, dict[int, dict[int, float]]] = {1: {}, 2: {}, 3: {}}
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
            inp,
            attention_mask=attn,
            n_loops=3,
            detach_between_loops=True,
            carry_pulse_state=False,
            readout_passes=(1, 2, 3),
        )
        for p_num in (1, 2, 3):
            lg = logits_map.pop(p_num)  # type: ignore[union-attr]
            for row_i, (q_idx, c_idx, start_pos, c_len) in enumerate(sub_meta):
                tok_ids = inp[row_i, start_pos : start_pos + c_len]
                pred_lp = F.log_softmax(lg[row_i, start_pos - 1 : start_pos - 1 + c_len, :].float(), dim=-1)
                val = float(pred_lp.gather(1, tok_ids.unsqueeze(1)).squeeze(1).mean().item())
                scores_by_pass[p_num].setdefault(q_idx, {})[c_idx] = val
            del lg

    uncertainties: list[float] = []
    hits: dict[int, list[int]] = {1: [], 2: [], 3: []}
    for q_idx, it in enumerate(items):
        gold = int(it["gold"])  # type: ignore[arg-type]
        s1 = sorted(scores_by_pass[1][q_idx].values(), reverse=True)
        margin1 = (s1[0] - s1[1]) if len(s1) >= 2 else s1[0]
        uncertainties.append(-float(margin1))
        for p_num in (1, 2, 3):
            sc = scores_by_pass[p_num][q_idx]
            pred = max(sc.keys(), key=lambda k: sc[k])
            hits[p_num].append(1 if pred == gold else 0)
    return uncertainties, hits


@torch.no_grad()
def collect_lambada_pass_outcomes(
    model: MiddleLoopHybridLLM,
    tokenizer,
    items: list[dict[str, object]],
    device: torch.device,
    batch_size: int = 16,
) -> tuple[list[float], dict[int, list[int]]]:
    """Return Pass-1 uncertainty (1 - min_word_top1_prob) and greedy exact-word hits for Passes 1, 2, 3."""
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

    uncertainties: list[float] = []
    hits: dict[int, list[int]] = {1: [], 2: [], 3: []}
    for b_start in range(0, len(seqs), batch_size):
        sub_seqs = seqs[b_start : b_start + batch_size]
        sub_meta = meta[b_start : b_start + batch_size]
        max_len = max(len(s) for s in sub_seqs)
        inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
        for row_i, s in enumerate(sub_seqs):
            inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn[row_i, : len(s)] = 1

        logits_map = model.forward_middle_loops(
            inp,
            attention_mask=attn,
            n_loops=3,
            detach_between_loops=True,
            carry_pulse_state=False,
            readout_passes=(1, 2, 3),
        )
        for row_i, (start_pos, t_len) in enumerate(sub_meta):
            target_toks = inp[row_i, start_pos : start_pos + t_len]
            p1_slice = F.softmax(logits_map[1][row_i, start_pos - 1 : start_pos - 1 + t_len, :].float(), dim=-1)  # type: ignore[index]
            top1_p = float(p1_slice.max(dim=-1).values.mean().item())
            uncertainties.append(1.0 - top1_p)
            for p_num in (1, 2, 3):
                pred_slice = logits_map[p_num][row_i, start_pos - 1 : start_pos - 1 + t_len, :]  # type: ignore[index]
                greedy = pred_slice.argmax(dim=-1)
                hits[p_num].append(1 if bool((greedy == target_toks).all().item()) else 0)
        del logits_map
    return uncertainties, hits


def compute_adaptive_pareto_sweep(
    model: MiddleLoopHybridLLM,
    benchmarks: dict[str, list[dict[str, object]]],
    tokenizer,
    device: torch.device,
) -> dict[str, Any]:
    """Sweep Pass-1 confidence routing fractions across 6 benchmarks for target Pass 2 & Pass 3."""
    per_bench: dict[str, tuple[list[float], dict[int, list[int]]]] = {}
    for b_name in ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa"):
        per_bench[b_name] = collect_mc_pass_outcomes(model, tokenizer, benchmarks[b_name], device)
    per_bench["lambada"] = collect_lambada_pass_outcomes(model, tokenizer, benchmarks["lambada"], device)

    sweep: dict[str, list[dict[str, Any]]] = {}
    for target_p in (2, 3):
        pts: list[dict[str, Any]] = []
        extra_layer_frac = (model.loop_end - model.loop_start) * (target_p - 1) / float(model.scattered.num_layers)
        for frac in ROUTING_FRACTIONS:
            b_accs: dict[str, float] = {}
            for b_name, (uncs, hits) in per_bench.items():
                n = len(uncs)
                k_route = int(round(frac * n))
                order = np.argsort(-np.asarray(uncs, dtype=np.float64))  # highest uncertainty first
                routed = set(int(i) for i in order[:k_route])
                correct = sum(
                    hits[target_p][idx] if idx in routed else hits[1][idx] for idx in range(n)
                )
                b_accs[b_name] = float(correct / max(n, 1))
            pts.append(
                {
                    "fraction": frac,
                    "compute_mult": float(1.0 + frac * extra_layer_frac),
                    "macro_avg": float(np.mean(list(b_accs.values()))),
                    "arc_challenge": float(b_accs["arc_challenge"]),
                    "scores": b_accs,
                }
            )
        sweep[f"route_to_pass_{target_p}"] = pts
    return sweep


def make_v2_plots(
    results: dict[str, Any],
    v1_refs: dict[str, Any],
    scattered_refs: dict[str, Any],
    out_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    conds = results["conditions"]

    # ------------------------------------------------------------------
    # Plot 1: v2 Pass Progression & WikiPPL vs v1 Mesh Ref (1x2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    passes_mc = [1, 2, 3, 4]
    passes_ppl = [1, 2, 3, 4, 6]

    for spec in V2_CONDITIONS:
        cd = conds[spec["name"]]
        macros = [float(cd["passes"][f"pass_{p}"]["macro_avg"]) * 100.0 for p in passes_mc]
        ppls = [
            float(cd["passes"][f"pass_{p}"]["wiki_test_ppl"])
            if f"pass_{p}" in cd["passes"]
            else float(cd["pass_6_wiki_ppl"])
            for p in passes_ppl
        ]
        axes[0].plot(passes_mc, macros, marker="o", linewidth=2.2, color=spec["color"], label=spec["label"])
        axes[1].plot(passes_ppl, ppls, marker="o", linewidth=2.2, color=spec["color"], label=spec["label"])
        if "pass_3_stateful" in cd["passes"]:
            st3 = cd["passes"]["pass_3_stateful"]
            axes[0].scatter([3.08], [float(st3["macro_avg"]) * 100.0], marker="D", s=60, color=spec["color"], edgecolor="#111", zorder=5, label=f"{spec['label']} (Stateful P3)")
            axes[1].scatter([3.08], [float(st3["wiki_test_ppl"])], marker="D", s=60, color=spec["color"], edgecolor="#111", zorder=5)

    # Overlay v1 Mesh & v1 Pulse dashed lines for direct comparison
    v1_mesh = v1_refs["inkling_mid_mesh_539k"]
    v1_m_macros = [float(v1_mesh["passes"][f"pass_{p}"]["macro_avg"]) * 100.0 for p in passes_mc]
    v1_m_ppls = [
        float(v1_mesh["passes"][f"pass_{p}"]["wiki_test_ppl"])
        if f"pass_{p}" in v1_mesh["passes"]
        else float(v1_mesh["pass_6_wiki_ppl"])
        for p in passes_ppl
    ]
    axes[0].plot(passes_mc, v1_m_macros, linestyle="--", linewidth=1.6, color="#b48ead", label="v1 Mid Mesh Ref")
    axes[1].plot(passes_ppl, v1_m_ppls, linestyle="--", linewidth=1.6, color="#b48ead", label="v1 Mid Mesh Ref")

    axes[0].set_xticks(passes_mc)
    axes[0].set_xticklabels([f"Pass {p}" for p in passes_mc])
    axes[0].set_ylabel("6-Benchmark Macro Avg (%)")
    axes[0].set_title("v2 Middle-Loop Intelligence (Pass 1 → 4)", fontweight="bold")
    all_y0 = [float(conds[s["name"]]["passes"][f"pass_{p}"]["macro_avg"]) * 100.0 for s in V2_CONDITIONS for p in passes_mc] + v1_m_macros
    axes[0].set_ylim(min(all_y0) - 0.35, max(all_y0) + 0.65)
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper center", ncol=2, fontsize=6.6, framealpha=0.94)

    axes[1].set_xticks(passes_ppl)
    axes[1].set_xticklabels([f"Pass {p}" for p in passes_ppl])
    axes[1].set_ylabel("WikiText-2 Test PPL (lower is better)")
    axes[1].set_title("Perplexity Across Passes & Extrapolation (Pass 1 → 6)", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "v2_pass_progression_and_ppl.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: Adaptive Confidence-Gated Early-Exit Pareto Curves (1x2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    for spec in V2_CONDITIONS:
        cd = conds[spec["name"]]
        sw = cd["adaptive_early_exit"]
        for rkey, ls, tag in (("route_to_pass_2", "-", "P1→P2"), ("route_to_pass_3", "--", "P1→P3")):
            pts = sw[rkey]
            xs = [float(p["compute_mult"]) for p in pts]
            ym = [float(p["macro_avg"]) * 100.0 for p in pts]
            ya = [float(p["arc_challenge"]) * 100.0 for p in pts]
            axes[0].plot(xs, ym, marker="o", markersize=4.5, linewidth=2.0, linestyle=ls, color=spec["color"], label=f"{spec['label']} ({tag})")
            axes[1].plot(xs, ya, marker="o", markersize=4.5, linewidth=2.0, linestyle=ls, color=spec["color"], label=f"{spec['label']} ({tag})")

    axes[0].set_xlabel("Effective Compute Multiplier (1.00× = Pass 1 Only)")
    axes[0].set_ylabel("6-Benchmark Macro Avg (%)")
    axes[0].set_title("Adaptive Routing Pareto: Compute vs. Macro Avg", fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=6.8, framealpha=0.93)

    axes[1].set_xlabel("Effective Compute Multiplier (1.00× = Pass 1 Only)")
    axes[1].set_ylabel("ARC-Challenge Accuracy (%)")
    axes[1].set_title("Adaptive Routing Pareto: Compute vs. ARC-Challenge", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=6.8, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(out_dir / "v2_adaptive_compute_pareto.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: Best v1 vs v2 Benchmarks + 100-Loop Active Dynamics (1x2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0))
    bench_keys = ["sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada"]
    bench_names = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMB", "Macro"]

    def _best_pass(cd: dict[str, Any]) -> dict[str, Any]:
        return max([cd["passes"][f"pass_{p}"] for p in (1, 2, 3, 4)], key=lambda r: float(r["macro_avg"]))

    bar_items = [
        ("Frozen", scattered_refs["baseline_frozen"], "#4c566a"),
        ("v1 Mesh (Best)", _best_pass(v1_mesh), "#b48ead"),
        ("v2 Dense (Best)", _best_pass(conds["inkling_v2_dense_537k"]), "#7f8c8d"),
        ("v2 Pulse (Best)", _best_pass(conds["inkling_v2_pulse_542k"]), "#2ca02c"),
        ("v2 Mesh (Best)", _best_pass(conds["inkling_v2_mesh_544k"]), "#9467bd"),
    ]
    gx = np.arange(len(bench_names))
    bw = 0.15
    for idx, (lbl, rdata, col) in enumerate(bar_items):
        sc = rdata["scores"]
        vals = [float(sc[k]) * 100.0 for k in bench_keys] + [float(rdata["macro_avg"]) * 100.0]
        offset = (idx - (len(bar_items) - 1) / 2.0) * bw
        bars = axes[0].bar(gx + offset, vals, width=bw, color=col, edgecolor="#222", linewidth=0.45, label=lbl)
        for bar, v in zip(bars, vals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=5.9, rotation=90)
    axes[0].set_xticks(gx)
    axes[0].set_xticklabels(bench_names, fontsize=8.8, fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 99)
    axes[0].set_title("v1 vs. v2 Held-Out Benchmarks (Best Pass)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right", ncol=2, fontsize=7.0, framealpha=0.94)

    x_steps = np.arange(2, 101)
    for spec in V2_CONDITIONS:
        cd = conds[spec["name"]]
        deltas = cd["stability_100_stateless"]["curves"]["rel_step_delta"][1:]
        axes[1].plot(x_steps, np.clip(deltas, 1e-6, 1.0), linewidth=2.0, color=spec["color"], label=spec["label"])
    v1_deltas = v1_mesh["stability_100_stateless"]["curves"]["rel_step_delta"][1:]
    axes[1].plot(x_steps, np.clip(v1_deltas, 1e-6, 1.0), linewidth=1.6, linestyle="--", color="#b48ead", label="v1 Mid Mesh (Whisper 0.0004)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Middle-Core Loop (k = 2..100)")
    axes[1].set_ylabel("Relative Step Delta ||Δh||/||h|| [log]")
    axes[1].set_title("Residual Scale Fix: v1 Whisper vs. v2 Active Loop", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.2, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(out_dir / "v2_benchmarks_and_stability.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark v2 Inkling Middle-Layer Loop.")
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", type=str, default="results_middle_loop_v2")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--train-loops", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required; refusing CPU fallback.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    root = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = root / ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_cache: dict[str, Any] = {}
    for spec in V2_CONDITIONS:
        load_or_train_adapter(spec["base_ckpt"], spec["mode"], ckpt_dir, tokenizer, device, train_cache)

    if "data" in train_cache:
        _, wiki_chunks, qa_chunks, val_mix_chunks = train_cache["data"]
    else:
        _, wiki_chunks, qa_chunks, val_mix_chunks = prepare_training_data(tokenizer)
    train_batches = _prepare_fresh_batches(qa_chunks, wiki_chunks["train"], steps=args.steps, seed=303)
    benchmarks = load_heldout_benchmarks()
    sci_ids = torch.tensor(
        tokenizer.encode(PROMPTS["science"], add_special_tokens=False)[:24],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "train_steps": int(args.steps),
        "train_loops": int(args.train_loops),
        "tokens_trained": int(args.steps * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN),
        "conditions": {},
    }

    for spec in V2_CONDITIONS:
        cname = spec["name"]
        torch.cuda.reset_peak_memory_stats(device)
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
        scattered = ScatteredHybridLLM(base_model, mode=spec["mode"], seed=42, gate_init=1.0).to(device)
        warm_payload = torch.load(ckpt_dir / f"{spec['base_ckpt']}.pt", map_location="cpu", weights_only=True)
        scattered.modules_per_layer.load_state_dict(warm_payload["modules_state_dict"], strict=True)

        model = MiddleLoopHybridLLM(
            scattered=scattered,
            bridge_type=spec["bridge_type"],
            k_bridge=32,
            max_train_loops=args.train_loops,
            seed=777,
            rms_match_bridge=True,
            use_delta_input=True,
            use_pass_embed=True,
            use_pulse_feedback=bool(spec["use_pulse_feedback"]),
        ).to(device)
        trainable_params = model.trainable_parameter_count()

        ckpt_out_path = ckpt_dir / f"{cname}.pt"
        val_curve: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        if ckpt_out_path.exists():
            saved = torch.load(ckpt_out_path, map_location="cpu", weights_only=True)
            model.load_adapter_state_dict(saved["adapter_state"], device=device)
            val_curve = saved.get("val_curve", [])
            train_time_sec = float(saved.get("train_time_sec", 0.0))
            print(f"[load] Loaded cached {ckpt_out_path.name} (params={trainable_params})", flush=True)
        else:
            p0 = eval_mid_val_ppls(model, val_mix_chunks, device, n_loops=args.train_loops)
            val_curve.append({"step": 0, "val_ppl": p0})

            param_groups = model.parameter_groups(bridge_lr=1.5e-3, adapter_lr=3e-4)
            all_params = [p for g in param_groups for p in g["params"]]
            optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda_v2(args.steps, warmup=30))

            for step in range(args.steps):
                model.train()
                model.set_collect_stats(False)
                optimizer.zero_grad(set_to_none=True)
                for micro in range(GRAD_ACCUM):
                    src_name, idx = train_batches[step * GRAD_ACCUM + micro]
                    pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
                    batch = pool[idx].to(device, non_blocking=True)
                    l_map = model.forward_middle_loops(
                        batch,
                        n_loops=args.train_loops,
                        detach_between_loops=False,
                        carry_pulse_state=False,
                        readout_passes=(1, 2, 3),
                    )
                    loss = (
                        0.15 * _compute_nll_loss(l_map[1], batch)  # type: ignore[index]
                        + 0.30 * _compute_nll_loss(l_map[2], batch)  # type: ignore[index]
                        + 0.55 * _compute_nll_loss(l_map[3], batch)  # type: ignore[index]
                    ) / GRAD_ACCUM
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss in {cname} at step {step}")
                    loss.backward()

                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optimizer.step()
                scheduler.step()

                if (step + 1) % 100 == 0 or (step + 1) == args.steps:
                    vp = eval_mid_val_ppls(model, val_mix_chunks, device, n_loops=args.train_loops)
                    val_curve.append({"step": step + 1, "val_ppl": vp})

            torch.cuda.synchronize()
            train_time_sec = time.perf_counter() - t0
            torch.save(
                {
                    "name": cname,
                    "mode": spec["mode"],
                    "bridge_type": spec["bridge_type"],
                    "trainable_params": trainable_params,
                    "val_curve": val_curve,
                    "train_time_sec": train_time_sec,
                    "adapter_state": model.adapter_state_dict(),
                },
                ckpt_out_path,
            )
            print(
                f"[train] Saved {ckpt_out_path.name} ({train_time_sec:.1f}s, params={trainable_params}) | "
                f"val_ppl={[round(x, 2) for x in val_curve[-1]['val_ppl']]}",
                flush=True,
            )

        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2))
        is_pulse_model = spec["mode"] != "scattered_dense_mlp"

        passes_eval: dict[str, Any] = {}
        for p_num in (1, 2, 3, 4):
            passes_eval[f"pass_{p_num}"] = evaluate_mid_pass_suite(
                model,
                benchmarks,
                wiki_chunks["test"],
                tokenizer,
                device,
                n_loops=p_num,
                carry_pulse_state=False,
                collect_stats=is_pulse_model,
            )

        if is_pulse_model:
            passes_eval["pass_3_stateful"] = evaluate_mid_pass_suite(
                model,
                benchmarks,
                wiki_chunks["test"],
                tokenizer,
                device,
                n_loops=3,
                carry_pulse_state=True,
                collect_stats=True,
            )

        pass6_ppl = eval_mid_wiki_ppl(model, wiki_chunks["test"], device, n_loops=6)
        toks_by_pass: dict[str, float] = {}
        for p_num in (1, 2, 3):
            model.eval_loops = p_num
            model.eval_carry_state = False
            toks_by_pass[str(p_num)] = benchmark_throughput(model, wiki_chunks["test"], device)  # type: ignore[arg-type]

        torch.cuda.empty_cache()
        adaptive_sweep = compute_adaptive_pareto_sweep(model, benchmarks, tokenizer, device)
        stab_stateless = probe_100loop_middle_core(model, tokenizer, sci_ids, carry_pulse_state=False, n_loops=100)

        cond_entry: dict[str, Any] = {
            "name": cname,
            "label": spec["label"],
            "trainable_params": trainable_params,
            "loop_start": model.loop_start,
            "loop_end": model.loop_end,
            "looped_weight_fraction": model.looped_weight_fraction,
            "peak_vram_mb": peak_vram_mb,
            "train_time_sec": float(train_time_sec),
            "loop_gates_tanh": [float(torch.tanh(g).item()) for g in model.loop_gates.detach()],
            "val_curve": val_curve,
            "passes": passes_eval,
            "pass_6_wiki_ppl": pass6_ppl,
            "tok_per_sec_by_pass": toks_by_pass,
            "adaptive_early_exit": adaptive_sweep,
            "stability_100_stateless": stab_stateless,
        }
        if is_pulse_model:
            cond_entry["stability_100_stateful"] = probe_100loop_middle_core(
                model, tokenizer, sci_ids, carry_pulse_state=True, n_loops=100
            )

        results["conditions"][cname] = cond_entry
        p1_m = passes_eval["pass_1"]["macro_avg"] * 100.0
        p2_m = passes_eval["pass_2"]["macro_avg"] * 100.0
        p3_m = passes_eval["pass_3"]["macro_avg"] * 100.0
        p4_m = passes_eval["pass_4"]["macro_avg"] * 100.0
        st_m = passes_eval["pass_3_stateful"]["macro_avg"] * 100.0 if "pass_3_stateful" in passes_eval else float("nan")
        r35_p2 = next(p for p in adaptive_sweep["route_to_pass_2"] if abs(p["fraction"] - 0.35) < 1e-6)
        print(
            f"[{cname:<22}] P1={p1_m:.2f}% -> P2={p2_m:.2f}% -> P3={p3_m:.2f}% (st={st_m:.2f}%) P4={p4_m:.2f}% | "
            f"WikiPPL P1={passes_eval['pass_1']['wiki_test_ppl']:.2f} P3={passes_eval['pass_3']['wiki_test_ppl']:.2f} | "
            f"Adapt35%(1.09x)={r35_p2['macro_avg']*100:.2f}% ARC-C={r35_p2['arc_challenge']*100:.1f}% | "
            f"step_delta={stab_stateless['curves']['rel_step_delta'][1]:.4f}",
            flush=True,
        )

        model.remove_hooks()
        del model, scattered, base_model
        gc.collect()
        torch.cuda.empty_cache()

    scattered_refs = json.loads((root / "results_scattered" / "summary_scattered.json").read_text(encoding="utf-8"))["comparison_table"]
    v1_refs = json.loads((root / "results_middle_loop" / "summary_middle_loop.json").read_text(encoding="utf-8"))["conditions"]

    make_v2_plots(results, v1_refs, scattered_refs, out_dir)
    with (out_dir / "summary_middle_loop_v2.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved v2 middle-loop results to {out_dir}")


if __name__ == "__main__":
    main()
