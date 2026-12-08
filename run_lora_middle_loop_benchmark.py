"""From-scratch training & benchmark of LoRA Middle-Core Looping (L11..18) + Cross-Layer Pulse Mesh."""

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
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_middle_loop import FrozenScatteredBase, LoRAMiddleLoopWrapper
from middle_loop_pulse import MiddleLoopHybridLLM
from run_feedback_experiment import PROMPTS, prepare_training_data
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


LORA_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "lora_only_mid_loop",
        "label": "LoRA Only (L11..18)",
        "mode": "none",
        "bridge_type": "dense",
        "use_pulse_feedback": False,
        "color": "#4c566a",
    },
    {
        "name": "lora_dense_mid_loop",
        "label": "LoRA + 30L Dense",
        "mode": "scattered_dense_mlp",
        "bridge_type": "dense",
        "use_pulse_feedback": False,
        "color": "#7f8c8d",
    },
    {
        "name": "lora_mesh_mid_loop",
        "label": "LoRA + 30L Pulse Mesh",
        "mode": "scattered_cross_layer_mesh",
        "bridge_type": "pulse",
        "use_pulse_feedback": True,
        "color": "#9467bd",
    },
]


def _lr_lambda_lora(steps: int, warmup: int = 50):
    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = float(step - warmup) / float(max(steps - warmup, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return fn


def make_lora_plots(
    results: dict[str, Any],
    scattered_refs: dict[str, Any],
    v2_refs: dict[str, Any] | None,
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
    # Plot 1: Pass Progression (Macro Avg Pass 1..4 & WikiPPL Pass 1..6)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    passes_mc = [1, 2, 3, 4]
    passes_ppl = [1, 2, 3, 4, 6]

    for spec in LORA_CONDITIONS:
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

    axes[0].axhline(float(scattered_refs["baseline_frozen"]["macro_avg"]) * 100.0, color="#2e3440", linestyle=":", linewidth=1.3, label="Frozen Base (50.00%)")
    axes[0].set_xticks(passes_mc)
    axes[0].set_xticklabels([f"Pass {p}" for p in passes_mc])
    axes[0].set_ylabel("6-Benchmark Macro Avg (%)")
    axes[0].set_title("LoRA Middle-Loop Intelligence (Pass 1 → 4)", fontweight="bold")
    all_y0 = [float(conds[s["name"]]["passes"][f"pass_{p}"]["macro_avg"]) * 100.0 for s in LORA_CONDITIONS for p in passes_mc]
    axes[0].set_ylim(min(all_y0 + [50.0]) - 0.5, max(all_y0) + 1.2)
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.2, framealpha=0.94)

    axes[1].set_xticks(passes_ppl)
    axes[1].set_xticklabels([f"Pass {p}" for p in passes_ppl])
    axes[1].set_ylabel("WikiText-2 Test PPL (lower is better)")
    axes[1].set_title("Draft (Pass 1) → Refined (Pass 2–6) Perplexity", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.2, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(out_dir / "lora_pass_progression.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: 6-Benchmark Breakdown at Pass 3
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14.8, 5.5))
    bench_keys = ["sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada"]
    bench_names = ["SciQ", "ARC-Easy", "ARC-Chal", "OpenBookQA", "PIQA", "LAMBADA", "Macro Avg"]

    plot_items = [
        ("Frozen Base", scattered_refs["baseline_frozen"], "#2e3440"),
        ("1-Pass 30L Pulse", scattered_refs["scattered_random_nodes_500k"], "#8fbcbb"),
    ]
    if v2_refs and "inkling_v2_mesh_544k" in v2_refs:
        plot_items.append(("v2 Frozen-Base Mesh (P2)", v2_refs["inkling_v2_mesh_544k"]["passes"]["pass_2"], "#b48ead"))
    plot_items.extend(
        [
            ("LoRA Only (P3)", conds["lora_only_mid_loop"]["passes"]["pass_3"], "#4c566a"),
            ("LoRA + 30L Dense (P3)", conds["lora_dense_mid_loop"]["passes"]["pass_3"], "#7f8c8d"),
            ("LoRA + 30L Pulse Mesh (P3)", conds["lora_mesh_mid_loop"]["passes"]["pass_3"], "#9467bd"),
        ]
    )

    gx = np.arange(len(bench_names))
    bw = 0.13
    for idx, (lbl, rdata, col) in enumerate(plot_items):
        sc = rdata["scores"]
        vals = [float(sc[k]) * 100.0 for k in bench_keys] + [float(rdata["macro_avg"]) * 100.0]
        offset = (idx - (len(plot_items) - 1) / 2.0) * bw
        bars = ax.bar(gx + offset, vals, width=bw, color=col, edgecolor="#222", linewidth=0.45, label=lbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=5.9, rotation=90)

    ax.set_xticks(gx)
    ax.set_xticklabels(bench_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Frozen-Base vs. LoRA Middle-Core Loops (L11..18, Pass 3)", fontweight="bold")
    ax.set_ylim(0, 99)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_dir / "lora_benchmarks_breakdown.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: Active Loop Step Delta (100 Loops) & Merged Speed (1x2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    x_steps = np.arange(2, 101)
    for spec in LORA_CONDITIONS:
        cd = conds[spec["name"]]
        deltas = cd["stability_100_stateless"]["curves"]["rel_step_delta"][1:]
        axes[0].plot(x_steps, np.clip(deltas, 1e-6, 1.0), linewidth=2.0, color=spec["color"], label=spec["label"])
    if v2_refs and "inkling_v2_mesh_544k" in v2_refs:
        v2_deltas = v2_refs["inkling_v2_mesh_544k"]["stability_100_stateless"]["curves"]["rel_step_delta"][1:]
        axes[0].plot(x_steps, np.clip(v2_deltas, 1e-6, 1.0), linewidth=1.6, linestyle="--", color="#b48ead", label="v2 Frozen-Base Mesh (0.0005)")

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Middle-Core Loop (k = 2..100)")
    axes[0].set_ylabel("Relative Step Delta ||Δh||/||h|| [log]")
    axes[0].set_title("Does LoRA Unlock Larger Multi-Pass Rewrites?", fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.4, framealpha=0.94)

    px = np.arange(3)
    bw = 0.24
    for idx, spec in enumerate(LORA_CONDITIONS):
        cd = conds[spec["name"]]
        vals = [float(cd["tok_per_sec_by_pass"][str(p)]) for p in (1, 2, 3)]
        bars = axes[1].bar(px + (idx - 1) * bw, vals, width=bw, color=spec["color"], edgecolor="#222", label=spec["label"])
        for bar, v in zip(bars, vals):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 90, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    axes[1].set_xticks(px)
    axes[1].set_xticklabels(["Pass 1\n(30L)", "Pass 2\n(38L)", "Pass 3\n(46L)"])
    axes[1].set_ylabel("Merged Throughput (tok/s, batch=1)")
    axes[1].set_title("Inference Throughput After Merging LoRA Weights", fontweight="bold")
    axes[1].set_ylim(0, max(float(conds[s["name"]]["tok_per_sec_by_pass"]["1"]) for s in LORA_CONDITIONS) * 1.25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=7.2, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(out_dir / "lora_active_delta_and_speed.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark LoRA middle-core looping from scratch.")
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", type=str, default="results_lora_middle")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--train-loops", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=16)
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

    _, wiki_chunks, qa_chunks, val_mix_chunks = prepare_training_data(tokenizer)
    train_batches = _prepare_fresh_batches(qa_chunks, wiki_chunks["train"], steps=args.steps, seed=42)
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
        "lora_rank": int(args.lora_rank),
        "tokens_trained": int(args.steps * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN),
        "conditions": {},
    }

    for spec in LORA_CONDITIONS:
        cname = spec["name"]
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats(device)
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
        scattered: Any = (
            FrozenScatteredBase(base_model).to(device)
            if spec["mode"] == "none"
            else ScatteredHybridLLM(base_model, mode=spec["mode"], seed=42, gate_init=1.0).to(device)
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
        wrapper = LoRAMiddleLoopWrapper(mid, lora_rank=args.lora_rank, lora_alpha=float(2 * args.lora_rank)).to(device)

        trainable_params = wrapper.trainable_parameter_count()
        lora_params = wrapper.lora_parameter_count()
        ckpt_out_path = ckpt_dir / f"{cname}.pt"
        val_curve: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        if ckpt_out_path.exists():
            saved = torch.load(ckpt_out_path, map_location="cpu", weights_only=True)
            wrapper.load_state_dict_payload(saved["payload"], device=device)
            val_curve = saved.get("val_curve", [])
            train_time_sec = float(saved.get("train_time_sec", 0.0))
            print(f"[load] Loaded cached {ckpt_out_path.name} (trainable={trainable_params}, lora={lora_params})", flush=True)
        else:
            p0 = eval_mid_val_ppls(wrapper, val_mix_chunks, device, n_loops=args.train_loops)  # type: ignore[arg-type]
            val_curve.append({"step": 0, "val_ppl": p0})

            param_groups = wrapper.optimizer_param_groups(lora_lr=3e-4, bridge_lr=1.5e-3, adapter_lr=8e-4)
            all_params = [p for g in param_groups for p in g["params"]]
            optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda_lora(args.steps, warmup=50))

            for step in range(args.steps):
                wrapper.train()
                wrapper.set_collect_stats(False)
                optimizer.zero_grad(set_to_none=True)
                for micro in range(GRAD_ACCUM):
                    src_name, idx = train_batches[step * GRAD_ACCUM + micro]
                    pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
                    batch = pool[idx].to(device, non_blocking=True)
                    # Loop-focused BPTT: optimize Pass 2 & Pass 3 cleanly so Pass 1 acts as an internal draft
                    l_map = wrapper.forward_middle_loops(
                        batch,
                        n_loops=args.train_loops,
                        detach_between_loops=False,
                        carry_pulse_state=False,
                        readout_passes=(2, args.train_loops),
                    )
                    loss = (
                        0.15 * _compute_nll_loss(l_map[2], batch)  # type: ignore[index]
                        + 0.85 * _compute_nll_loss(l_map[args.train_loops], batch)  # type: ignore[index]
                    ) / GRAD_ACCUM
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss in {cname} at step {step}")
                    loss.backward()

                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optimizer.step()
                scheduler.step()

                if (step + 1) % 200 == 0 or (step + 1) == args.steps:
                    vp = eval_mid_val_ppls(wrapper, val_mix_chunks, device, n_loops=args.train_loops)  # type: ignore[arg-type]
                    val_curve.append({"step": step + 1, "val_ppl": vp})

            torch.cuda.synchronize()
            train_time_sec = time.perf_counter() - t0
            torch.save(
                {
                    "name": cname,
                    "mode": spec["mode"],
                    "bridge_type": spec["bridge_type"],
                    "trainable_params": trainable_params,
                    "lora_params": lora_params,
                    "val_curve": val_curve,
                    "train_time_sec": train_time_sec,
                    "payload": wrapper.state_dict_payload(),
                },
                ckpt_out_path,
            )
            print(
                f"[train] Saved {ckpt_out_path.name} ({train_time_sec:.1f}s, params={trainable_params}, lora={lora_params}) | "
                f"val_ppl P1..P3={[round(x, 2) for x in val_curve[-1]['val_ppl']]}",
                flush=True,
            )

        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2))

        # Merge LoRA into L11..18 base weights for zero-overhead inference evaluation
        wrapper.merge_lora()
        is_pulse_model = spec["mode"] == "scattered_cross_layer_mesh"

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

        pass6_ppl = eval_mid_wiki_ppl(wrapper, wiki_chunks["test"], device, n_loops=6)  # type: ignore[arg-type]
        toks_by_pass: dict[str, float] = {}
        for p_num in (1, 2, 3):
            wrapper.eval_loops = p_num
            wrapper.eval_carry_state = False
            toks_by_pass[str(p_num)] = benchmark_throughput(wrapper, wiki_chunks["test"], device)  # type: ignore[arg-type]

        stab_stateless = probe_100loop_middle_core(wrapper, tokenizer, sci_ids, carry_pulse_state=False, n_loops=100)  # type: ignore[arg-type]
        cond_entry: dict[str, Any] = {
            "name": cname,
            "label": spec["label"],
            "trainable_params": trainable_params,
            "lora_params": lora_params,
            "loop_start": mid.loop_start,
            "loop_end": mid.loop_end,
            "looped_weight_fraction": mid.looped_weight_fraction,
            "peak_vram_mb": peak_vram_mb,
            "train_time_sec": float(train_time_sec),
            "loop_gates_tanh": [float(torch.tanh(g).item()) for g in mid.loop_gates.detach()],
            "val_curve": val_curve,
            "passes": passes_eval,
            "pass_6_wiki_ppl": pass6_ppl,
            "tok_per_sec_by_pass": toks_by_pass,
            "stability_100_stateless": stab_stateless,
        }
        if is_pulse_model:
            cond_entry["stability_100_stateful"] = probe_100loop_middle_core(
                wrapper, tokenizer, sci_ids, carry_pulse_state=True, n_loops=100  # type: ignore[arg-type]
            )

        results["conditions"][cname] = cond_entry
        p1_m = passes_eval["pass_1"]["macro_avg"] * 100.0
        p2_m = passes_eval["pass_2"]["macro_avg"] * 100.0
        p3_m = passes_eval["pass_3"]["macro_avg"] * 100.0
        p4_m = passes_eval["pass_4"]["macro_avg"] * 100.0
        wp1 = passes_eval["pass_1"]["wiki_test_ppl"]
        wp3 = passes_eval["pass_3"]["wiki_test_ppl"]
        print(
            f"[{cname:<20}] P1={p1_m:.2f}% -> P2={p2_m:.2f}% -> P3={p3_m:.2f}% -> P4={p4_m:.2f}% | "
            f"WikiPPL P1={wp1:.2f} -> P3={wp3:.2f} P6={pass6_ppl:.2f} | "
            f"step_delta={stab_stateless['curves']['rel_step_delta'][1]:.4f} | VRAM={peak_vram_mb:.0f}MB",
            flush=True,
        )

        wrapper.remove_hooks()
        del wrapper, mid, scattered, base_model
        gc.collect()
        torch.cuda.empty_cache()

    scattered_refs = json.loads((root / "results_scattered" / "summary_scattered.json").read_text(encoding="utf-8"))["comparison_table"]
    v2_path = root / "results_middle_loop_v2" / "summary_middle_loop_v2.json"
    v2_refs = json.loads(v2_path.read_text(encoding="utf-8"))["conditions"] if v2_path.exists() else None

    make_lora_plots(results, scattered_refs, v2_refs, out_dir)
    with (out_dir / "summary_lora_middle.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved LoRA middle-loop results to {out_dir}")


if __name__ == "__main__":
    main()
