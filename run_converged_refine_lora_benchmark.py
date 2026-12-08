"""Converged Pass-Gated Refinement LoRA (lora_active_from_pass=2) benchmark.

Warm-starts 30-layer sparse adapters from cached 1,200-step Dense and Cross-Layer
Mesh checkpoints, keeps Pass 1 completely pure of LoRA (`lora_active_from_pass=2`),
and co-trains Pass-2/3 r=16 Middle-Core Refinement LoRA (`L11..18`) + CoreBridge
+ gentle adapter co-adaptation up to `max_steps` with best-Pass-3 checkpointing
and early stopping after convergence.
"""

from __future__ import annotations

import argparse
import copy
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_middle_loop import LoRAMiddleLoopWrapper
from middle_loop_pulse import MiddleLoopHybridLLM
from run_feedback_experiment import PROMPTS, prepare_training_data
from run_looped_bridge_benchmark import _prepare_fresh_batches
from run_middle_loop_benchmark import (
    eval_mid_val_ppls,
    eval_mid_wiki_ppl,
    evaluate_mid_pass_suite,
    probe_100loop_middle_core,
)
from run_middle_loop_v2_benchmark import compute_adaptive_pareto_sweep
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


REFINE_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "converged_refine_lora_dense",
        "label": "Converged Pass-2/3 Refine LoRA + Dense",
        "mode": "scattered_dense_mlp",
        "warm_ckpt_name": "scattered_dense_mlp_500k.pt",
        "bridge_type": "dense",
        "use_pulse_feedback": False,
    },
    {
        "name": "converged_refine_lora_mesh",
        "label": "Converged Pass-2/3 Refine LoRA + Mesh",
        "mode": "scattered_cross_layer_mesh",
        "warm_ckpt_name": "scattered_cross_layer_mesh_500k.pt",
        "bridge_type": "pulse",
        "use_pulse_feedback": True,
    },
]


def _cosine_warmup_lambda(max_steps: int, warmup: int = 80, min_lr_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, max_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_fn


def _build_refine_model(
    spec: dict[str, Any],
    ckpt_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> LoRAMiddleLoopWrapper:
    warm_path = ckpt_dir / spec["warm_ckpt_name"]
    if not warm_path.exists():
        raise FileNotFoundError(
            f"Missing warm-start scattered checkpoint: {warm_path}. "
            "Run run_smartness_benchmark.py first or point --ckpt-dir to saved checkpoints."
        )

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    scattered = ScatteredHybridLLM(
        base_model,
        mode=spec["mode"],
        seed=42,
        gate_init=1.0,
    ).to(device)

    warm_payload = torch.load(warm_path, map_location="cpu", weights_only=True)
    scattered.modules_per_layer.load_state_dict(
        warm_payload["modules_state_dict"],
        strict=True,
    )

    mid = MiddleLoopHybridLLM(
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

    wrapper = LoRAMiddleLoopWrapper(
        mid,
        lora_rank=args.lora_rank,
        lora_alpha=float(2 * args.lora_rank),
        lora_active_from_pass=2,
    ).to(device)
    return wrapper


def _train_or_load_condition(
    spec: dict[str, Any],
    ckpt_dir: Path,
    wiki_chunks: dict[str, torch.Tensor],
    qa_chunks: torch.Tensor,
    val_mix_chunks: torch.Tensor,
    train_batches: list[tuple[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    ckpt_out_path = ckpt_dir / f"{cname}.pt"

    if ckpt_out_path.exists() and not args.force_retrain:
        print(f"Loading cached checkpoint {ckpt_out_path}...", flush=True)
        saved = torch.load(ckpt_out_path, map_location="cpu", weights_only=True)
        return saved

    torch.manual_seed(args.seed)
    wrapper = _build_refine_model(spec, ckpt_dir, args, device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    trainable_params = wrapper.trainable_parameter_count()
    lora_params = wrapper.lora_parameter_count()

    p0 = eval_mid_val_ppls(wrapper, val_mix_chunks, device, n_loops=args.train_loops)
    val_curve: list[dict[str, Any]] = [
        {"step": 0, "val_ppl_by_pass": [float(x) for x in p0]}
    ]
    best_val_p3 = float(p0[-1])
    best_step = 0
    best_payload = copy.deepcopy(wrapper.state_dict_payload())
    no_improve = 0

    param_groups = wrapper.optimizer_param_groups(
        lora_lr=4e-4,
        bridge_lr=1.5e-3,
        adapter_lr=1.5e-4,
    )
    all_params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        _cosine_warmup_lambda(args.max_steps, warmup=80, min_lr_ratio=0.10),
    )

    def _save_ckpt(payload_obj: dict[str, Any], steps_done: int, elapsed: float, peak_mb: float) -> None:
        torch.save(
            {
                "name": cname,
                "mode": spec["mode"],
                "warm_ckpt_name": spec["warm_ckpt_name"],
                "bridge_type": spec["bridge_type"],
                "lora_rank": args.lora_rank,
                "lora_active_from_pass": 2,
                "trainable_params": trainable_params,
                "lora_params": lora_params,
                "best_step": best_step,
                "best_val_p3": best_val_p3,
                "steps_run": steps_done,
                "val_curve": val_curve,
                "train_time_sec": elapsed,
                "peak_vram_mb": peak_mb,
                "payload": payload_obj,
            },
            ckpt_out_path,
        )

    t0 = time.time()
    steps_run = 0
    print(
        f"\n=== Training {cname} ({spec['label']}) | trainable={trainable_params:,} (LoRA={lora_params:,}) "
        f"| initial P1/P2/P3 val_ppl={[round(x, 2) for x in p0]} ===",
        flush=True,
    )

    for step in range(args.max_steps):
        wrapper.train()
        optimizer.zero_grad()
        total_loss_val = 0.0

        for micro in range(GRAD_ACCUM):
            src_name, idx = train_batches[step * GRAD_ACCUM + micro]
            pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
            batch = pool[idx].to(device)
            l_map = wrapper.forward_middle_loops(
                batch,
                n_loops=args.train_loops,
                detach_between_loops=False,
                carry_pulse_state=False,
                readout_passes=(1, 2, args.train_loops),
            )
            loss = (
                0.10 * _compute_nll_loss(l_map[1], batch)
                + 0.25 * _compute_nll_loss(l_map[2], batch)
                + 0.65 * _compute_nll_loss(l_map[args.train_loops], batch)
            ) / float(GRAD_ACCUM)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {cname} at step {step + 1}: {loss.item()}")
            loss.backward()
            total_loss_val += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        scheduler.step()
        steps_run = step + 1

        if steps_run % args.eval_every == 0 or steps_run == args.max_steps:
            vp = eval_mid_val_ppls(wrapper, val_mix_chunks, device, n_loops=args.train_loops)
            val_curve.append({"step": steps_run, "val_ppl_by_pass": [float(x) for x in vp]})
            p3_val = float(vp[-1])
            improved = p3_val < (best_val_p3 - 1e-4)
            elapsed_now = time.time() - t0
            peak_now = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if torch.cuda.is_available()
                else 0.0
            )

            if improved:
                best_val_p3 = p3_val
                best_step = steps_run
                best_payload = copy.deepcopy(wrapper.state_dict_payload())
                no_improve = 0
                _save_ckpt(best_payload, steps_run, elapsed_now, peak_now)
                tag = "*NEW BEST*"
            else:
                tag = f"stale"
                if steps_run >= args.min_steps_before_stop:
                    no_improve += 1
                    tag = f"stale ({no_improve}/{args.patience})"

            print(
                f"  [{cname}] step {steps_run:4d}/{args.max_steps} | loss={total_loss_val:.4f} "
                f"| val_ppl P1/P2/P3={[round(x, 2) for x in vp]} | best_p3={best_val_p3:.2f}@{best_step} ({tag}) "
                f"| {elapsed_now:.1f}s",
                flush=True,
            )

            if steps_run >= args.min_steps_before_stop and no_improve >= args.patience:
                print(
                    f"  Early stopping {cname} at step {steps_run}: no Pass-3 val_ppl improvement for {args.patience} evals.",
                    flush=True,
                )
                break

    elapsed_total = time.time() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if torch.cuda.is_available()
        else 0.0
    )
    _save_ckpt(best_payload, steps_run, elapsed_total, peak_vram_mb)

    wrapper.remove_hooks()
    del optimizer, scheduler, all_params, param_groups, wrapper
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    saved = torch.load(ckpt_out_path, map_location="cpu", weights_only=True)
    return saved


def _evaluate_condition(
    spec: dict[str, Any],
    ckpt_data: dict[str, Any],
    ckpt_dir: Path,
    benchmarks: dict[str, list[dict[str, object]]],
    wiki_chunks: dict[str, torch.Tensor],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    is_pulse_model = bool(spec["use_pulse_feedback"])

    wrapper = _build_refine_model(spec, ckpt_dir, args, device)
    wrapper.load_state_dict_payload(ckpt_data["payload"], device=device)
    wrapper.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    mid = wrapper.middle
    looped_weight_frac = float(mid.loop_end - mid.loop_start) / float(mid.scattered.num_layers)
    loop_gates_tanh = [float(x) for x in torch.tanh(mid.loop_gates.detach().cpu()).tolist()]

    passes_eval: dict[str, Any] = {}
    for p_num in (1, 2, 3, 4):
        passes_eval[f"pass_{p_num}"] = evaluate_mid_pass_suite(
            wrapper,  # type: ignore[arg-type]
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
            wrapper,  # type: ignore[arg-type]
            benchmarks,
            wiki_chunks["test"],
            tokenizer,
            device,
            n_loops=3,
            carry_pulse_state=True,
            collect_stats=True,
        )

    wrapper.eval_carry_state = False
    pass6_wiki = eval_mid_wiki_ppl(
        wrapper,  # type: ignore[arg-type]
        wiki_chunks["test"],
        device,
        n_loops=6,
    )

    toks_by_pass: dict[str, float] = {}
    for p_num in (1, 2, 3):
        wrapper.eval_loops = p_num
        wrapper.eval_carry_state = False
        toks_by_pass[str(p_num)] = float(benchmark_throughput(wrapper, wiki_chunks["test"], device))

    wrapper.eval_loops = 3
    wrapper.eval_carry_state = False
    adaptive_sweep = compute_adaptive_pareto_sweep(
        wrapper,  # type: ignore[arg-type]
        benchmarks,
        tokenizer,
        device,
    )

    prompt_ids = torch.tensor(
        tokenizer.encode(PROMPTS["science"], add_special_tokens=False)[:24],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    stab_stateless = probe_100loop_middle_core(
        wrapper,  # type: ignore[arg-type]
        tokenizer,
        prompt_ids,
        carry_pulse_state=False,
        n_loops=100,
    )
    entry: dict[str, Any] = {
        "name": cname,
        "label": spec["label"],
        "mode": spec["mode"],
        "bridge_type": spec["bridge_type"],
        "lora_rank": int(ckpt_data.get("lora_rank", args.lora_rank)),
        "lora_active_from_pass": int(ckpt_data.get("lora_active_from_pass", 2)),
        "trainable_params": int(ckpt_data.get("trainable_params", wrapper.trainable_parameter_count())),
        "lora_params": int(ckpt_data.get("lora_params", wrapper.lora_parameter_count())),
        "loop_start": int(mid.loop_start),
        "loop_end": int(mid.loop_end),
        "looped_weight_fraction": looped_weight_frac,
        "best_step": int(ckpt_data.get("best_step", 0)),
        "best_val_p3": float(ckpt_data.get("best_val_p3", 0.0)),
        "steps_run": int(ckpt_data.get("steps_run", 0)),
        "train_time_sec": float(ckpt_data.get("train_time_sec", 0.0)),
        "peak_vram_mb": float(
            max(
                float(ckpt_data.get("peak_vram_mb", 0.0)),
                float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() else 0.0,
            )
        ),
        "loop_gates_tanh": loop_gates_tanh,
        "val_curve": ckpt_data.get("val_curve", []),
        "passes": passes_eval,
        "pass_6_wiki_ppl": float(pass6_wiki),
        "tok_per_sec_by_pass": toks_by_pass,
        "adaptive_early_exit": adaptive_sweep,
        "stability_100_stateless": stab_stateless,
    }
    if is_pulse_model:
        entry["stability_100_stateful"] = probe_100loop_middle_core(
            wrapper,  # type: ignore[arg-type]
            tokenizer,
            prompt_ids,
            carry_pulse_state=True,
            n_loops=100,
        )

    wrapper.remove_hooks()
    del wrapper, mid
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    p_macros = [passes_eval[f"pass_{p}"]["macro_avg"] * 100.0 for p in (1, 2, 3, 4)]
    p_wikis = [passes_eval[f"pass_{p}"]["wiki_test_ppl"] for p in (1, 2, 3, 4)]
    print(
        f"-> {cname}: best@{entry['best_step']} (steps={entry['steps_run']}) "
        f"| Macro P1..P4={[round(v, 2) for v in p_macros]}% "
        f"| ARC-C P1..P4={[round(passes_eval[f'pass_{p}']['scores']['arc_challenge']*100.0, 1) for p in (1,2,3,4)]}% "
        f"| WikiPPL P1..P4={[round(v, 2) for v in p_wikis]} P6={pass6_wiki:.2f} "
        f"| tok/s P1/P2/P3={[int(round(toks_by_pass[str(p)])) for p in (1,2,3)]}",
        flush=True,
    )
    return entry


def make_refine_lora_plots(
    results: dict[str, Any],
    scattered_refs: dict[str, Any],
    v2_refs: dict[str, Any],
    lora_refs: dict[str, Any],
    out_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfe",
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    colors = {
        "converged_refine_lora_dense": "#1f77b4",
        "converged_refine_lora_mesh": "#d62728",
    }

    # --- Plot 1: Pareto Accuracy vs Compute Multiplier ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.2))
    panel_specs = [
        ("macro_avg", "6-Task Macro Avg (%)", axes[0]),
        ("arc_challenge", "ARC-Challenge Accuracy (%)", axes[1]),
    ]
    for metric_key, ylabel, ax in panel_specs:
        if "baseline_frozen" in scattered_refs:
            b = scattered_refs["baseline_frozen"]
            bv = (b["macro_avg"] if metric_key == "macro_avg" else b["scores"]["arc_challenge"]) * 100.0
            ax.axhline(bv, color="#666666", linestyle=":", linewidth=1.3, label=f"135M Frozen Base ({bv:.2f}%)")
        if "scattered_dense_mlp_500k" in scattered_refs:
            sd = scattered_refs["scattered_dense_mlp_500k"]
            sv = (sd["macro_avg"] if metric_key == "macro_avg" else sd["scores"]["arc_challenge"]) * 100.0
            ax.scatter([1.0], [sv], marker="D", s=65, color="#555555", zorder=5, label=f"30L Scattered Dense ({sv:.2f}%)")
        if "scattered_cross_layer_mesh_500k" in scattered_refs:
            sm = scattered_refs["scattered_cross_layer_mesh_500k"]
            sv = (sm["macro_avg"] if metric_key == "macro_avg" else sm["scores"]["arc_challenge"]) * 100.0
            ax.scatter([1.0], [sv], marker="s", s=65, color="#8c564b", zorder=5, label=f"30L Scattered Mesh ({sv:.2f}%)")
        if "inkling_v2_mesh_544k" in v2_refs:
            vm = v2_refs["inkling_v2_mesh_544k"]
            vx = [1.0 + (vm["loop_end"] - vm["loop_start"]) * (p - 1) / 30.0 for p in (1, 2, 3, 4)]
            vy = [
                (vm["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else vm["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in (1, 2, 3, 4)
            ]
            ax.plot(vx, vy, "--", color="#2ca02c", linewidth=1.6, marker="^", markersize=5, alpha=0.85, label="Prior v2 Mid-Core Mesh (no LoRA)")
        if "lora_only_mid_loop" in lora_refs:
            lo = lora_refs["lora_only_mid_loop"]
            lx = [1.0 + (lo["loop_end"] - lo["loop_start"]) * (p - 1) / 30.0 for p in (1, 2, 3, 4)]
            ly = [
                (lo["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else lo["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in (1, 2, 3, 4)
            ]
            ax.plot(lx, ly, "-.", color="#9467bd", linewidth=1.4, marker="v", markersize=5, alpha=0.8, label="Prior Cold Pass-1..3 LoRA (800st)")

        for cname, cond in results["conditions"].items():
            col = colors.get(cname, "#111111")
            frac = cond["looped_weight_fraction"]
            xs = [1.0 + frac * (p - 1) for p in (1, 2, 3, 4)]
            ys = [
                (cond["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else cond["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in (1, 2, 3, 4)
            ]
            ax.plot(xs, ys, "-o", color=col, linewidth=2.2, markersize=7, label=cond["label"], zorder=6)
            for p_num, xv, yv in zip((1, 2, 3, 4), xs, ys):
                if p_num == 1:
                    if metric_key == "macro_avg":
                        xyoff = (14, 6) if cname.endswith("mesh") else (14, -12)
                    else:
                        xyoff = (12, 6) if cname.endswith("mesh") else (14, -10)
                else:
                    xyoff = (0, 7 if cname.endswith("mesh") else -13)
                ax.annotate(f"P{p_num}", (xv, yv), textcoords="offset points", xytext=xyoff, ha="center", fontsize=8, color=col, fontweight="bold")

            sweep = cond.get("adaptive_early_exit", {}).get("route_to_pass_2", [])
            if sweep:
                sx = [pt["compute_mult"] for pt in sweep]
                sy = [(pt["macro_avg"] if metric_key == "macro_avg" else pt["arc_challenge"]) * 100.0 for pt in sweep]
                ax.plot(sx, sy, ":", color=col, linewidth=1.7, alpha=0.85, label=f"{cname.split('_')[-1].title()} Adaptive P1->P2")

        ax.set_xlabel("Relative Layer Compute Multiplier (1.00× = Single Pass)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs Compute Budget")
        ymin, ymax = ax.get_ylim()
        pad = 0.08 * (ymax - ymin)
        ax.set_ylim(ymin - 0.5 * pad, ymax + pad)
        ax.set_xlim(0.95, 1.86)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle("Converged Pass-Gated Refinement LoRA (Pass-2/3 Active): Accuracy vs Compute Pareto", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.17, 1, 0.94])
    fig.savefig(out_dir / "refine_lora_pareto_accuracy.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: Convergence Curves, Held-out WikiPPL Across Passes, Throughput ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))
    ax_conv, ax_ppl, ax_spd = axes

    conv_vals = []
    for cname, cond in results["conditions"].items():
        col = colors.get(cname, "#111111")
        short = "Dense" if cname.endswith("dense") else "Mesh"
        vc = cond["val_curve"]
        st = [pt["step"] for pt in vc]
        p1 = [pt["val_ppl_by_pass"][0] for pt in vc]
        p3 = [pt["val_ppl_by_pass"][-1] for pt in vc]
        conv_vals.extend(p1 + p3)
        ax_conv.plot(st, p1, "--", color=col, alpha=0.65, linewidth=1.4, label=f"{short} P1 (pure)")
        ax_conv.plot(st, p3, "-o", color=col, markersize=4, linewidth=2.0, label=f"{short} P3 (Refined)")
        bs = cond["best_step"]
        bp = cond["best_val_p3"]
        ax_conv.scatter([bs], [bp], s=90, color=col, edgecolor="black", zorder=7)
    ax_conv.set_xlabel("Training Step")
    ax_conv.set_ylabel("Validation Mix PPL (lower = better)")
    ax_conv.set_title("Convergence Curve (Step 0..Best)")
    ax_conv.set_ylim(min(conv_vals) - 0.06, max(conv_vals) + 0.14)
    ax_conv.legend(loc="upper right", framealpha=0.92)

    pass_labels = ["P1", "P2", "P3", "P4", "P6"]
    px = np.arange(len(pass_labels))
    all_ppls = []
    for cname, cond in results["conditions"].items():
        col = colors.get(cname, "#111111")
        short = "Dense" if cname.endswith("dense") else "Mesh"
        ppls = [cond["passes"][f"pass_{p}"]["wiki_test_ppl"] for p in (1, 2, 3, 4)] + [cond["pass_6_wiki_ppl"]]
        all_ppls.extend(ppls)
        ax_ppl.plot(px, ppls, "-o", color=col, linewidth=2.1, markersize=6, label=f"{short} Refine LoRA")
        for idx_p, (xi, yi) in enumerate(zip(px, ppls)):
            if short == "Mesh":
                dy = 8
            else:
                dy = -13 if idx_p == 0 else 8
            ax_ppl.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8, color=col, fontweight="bold")
    ax_ppl.set_xticks(px)
    ax_ppl.set_xticklabels(pass_labels)
    ax_ppl.set_ylim(min(all_ppls) - 0.14, max(all_ppls) + 0.16)
    ax_ppl.set_ylabel("WikiText-2 Test PPL (lower = better)")
    ax_ppl.set_title("Held-Out WikiPPL Stability (Passes 1..6)")
    ax_ppl.legend(loc="best", framealpha=0.92)

    bar_x = np.arange(3)
    width = 0.34
    cond_items = list(results["conditions"].items())
    for idx_c, (cname, cond) in enumerate(cond_items):
        col = colors.get(cname, "#111111")
        short = "Dense" if cname.endswith("dense") else "Mesh"
        spds = [cond["tok_per_sec_by_pass"][str(p)] for p in (1, 2, 3)]
        offset = (idx_c - 0.5) * width
        bars = ax_spd.bar(bar_x + offset, spds, width=width, color=col, alpha=0.88, label=f"{short} Refine LoRA")
        ax_spd.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
    ax_spd.set_xticks(bar_x)
    ax_spd.set_xticklabels(["Pass 1 (1.00×)", "Pass 2 (1.27×)", "Pass 3 (1.53×)"])
    ax_spd.set_ylabel("Throughput (tokens/sec)")
    ax_spd.set_ylim(0, max(max(c["tok_per_sec_by_pass"].values()) for c in results["conditions"].values()) * 1.20)
    ax_spd.set_title("RX 9060 XT Inference Speed by Pass")
    ax_spd.legend(loc="upper right", framealpha=0.92)

    fig.suptitle("Training Convergence, WikiPPL Generalization Across Loops & Inference Speed", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "refine_lora_ppl_and_speed.png", dpi=160)
    plt.close(fig)

    # --- Plot 3: 100-Loop Dynamics ---
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    metrics = [
        ("cos_to_p1", "Cosine Similarity to Pass 1", axes[0, 0]),
        ("effective_rank", "Effective Hidden Rank", axes[0, 1]),
        ("logit_entropy", "Next-Token Logit Entropy", axes[1, 0]),
        ("rel_step_delta", "Relative Step Delta ||h_k - h_{k-1}|| / ||h_k||", axes[1, 1]),
    ]
    traces = [
        ("converged_refine_lora_dense", "stability_100_stateless", "Dense Refine LoRA (stateless)", "#1f77b4", "-"),
        ("converged_refine_lora_mesh", "stability_100_stateless", "Mesh Refine LoRA (stateless)", "#d62728", "-"),
        ("converged_refine_lora_mesh", "stability_100_stateful", "Mesh Refine LoRA (stateful E/I)", "#2ca02c", "--"),
    ]
    for m_key, m_title, ax in metrics:
        for cname, stab_key, t_label, t_col, t_ls in traces:
            cond = results["conditions"].get(cname)
            if not cond or stab_key not in cond:
                continue
            vals = cond[stab_key]["curves"][m_key]
            xs = np.arange(1, len(vals) + 1)
            ax.plot(xs, vals, linestyle=t_ls, color=t_col, linewidth=1.8, label=t_label)
        ax.set_xscale("log")
        ax.set_xlabel("Loop Pass Index (1..100, log scale)")
        ax.set_title(m_title)
        ax.legend(loc="best", framealpha=0.92)

    fig.suptitle("100-Iteration Closed-Loop Stability of Converged Refinement LoRA", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "refine_lora_100loop_dynamics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Converged Pass-Gated Refinement LoRA benchmark")
    parser.add_argument("--ckpt-dir", default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", default="results_refine_lora")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--min-steps-before-stop", type=int, default=1200)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--train-loops", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = root / ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running Converged Pass-Gated Refinement LoRA on {device} ({gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, val_mix_chunks = prepare_training_data(tokenizer)
    train_batches = _prepare_fresh_batches(
        qa_chunks,
        wiki_chunks["train"],
        args.max_steps,
        seed=args.seed,
    )
    benchmarks = load_heldout_benchmarks()

    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "max_steps": int(args.max_steps),
        "min_steps_before_stop": int(args.min_steps_before_stop),
        "patience": int(args.patience),
        "train_loops": int(args.train_loops),
        "lora_rank": int(args.lora_rank),
        "lora_active_from_pass": 2,
        "tokens_per_step": int(BATCH_SIZE * GRAD_ACCUM * SEQ_LEN),
        "conditions": {},
    }

    for spec in REFINE_CONDITIONS:
        ckpt_data = _train_or_load_condition(
            spec,
            ckpt_dir,
            wiki_chunks,
            qa_chunks,
            val_mix_chunks,
            train_batches,
            args,
            device,
        )
        entry = _evaluate_condition(
            spec,
            ckpt_data,
            ckpt_dir,
            benchmarks,
            wiki_chunks,
            tokenizer,
            args,
            device,
        )
        results["conditions"][spec["name"]] = entry

    scattered_refs: dict[str, Any] = {}
    sc_path = root / "results_scattered" / "summary_scattered.json"
    if sc_path.exists():
        scattered_refs = json.loads(sc_path.read_text()).get("comparison_table", {})

    v2_refs: dict[str, Any] = {}
    v2_path = root / "results_middle_loop_v2" / "summary_middle_loop_v2.json"
    if v2_path.exists():
        v2_refs = json.loads(v2_path.read_text()).get("conditions", {})

    lora_refs: dict[str, Any] = {}
    lora_path = root / "results_lora_middle" / "summary_lora_middle.json"
    if lora_path.exists():
        lora_refs = json.loads(lora_path.read_text()).get("conditions", {})

    make_refine_lora_plots(results, scattered_refs, v2_refs, lora_refs, out_dir)
    summary_path = out_dir / "summary_refine_lora.json"
    summary_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Converged Refinement LoRA summary and plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
