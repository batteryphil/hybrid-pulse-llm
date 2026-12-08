"""Train & benchmark Inkling-style Prelude -> Looped Middle Core (<= 1/3 weights) -> Coda."""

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
    compute_effective_rank,
    load_or_train_adapter,
    prepare_training_data,
)
from run_looped_bridge_benchmark import _prepare_fresh_batches
from run_smartness_benchmark import (
    BATCH_SIZE,
    GRAD_ACCUM,
    MODEL_ID,
    SEQ_LEN,
    _compute_nll_loss,
    benchmark_throughput,
    eval_lambada,
    eval_mc_acc_norm,
    eval_ppl_and_stats,
    load_heldout_benchmarks,
)
from scattered_pulse import ScatteredHybridLLM


MIDDLE_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "inkling_mid_dense_536k",
        "label": "Inkling Mid Dense (L11..18)",
        "base_ckpt": "scattered_dense_mlp_500k",
        "mode": "scattered_dense_mlp",
        "bridge_type": "dense",
        "color": "#7f8c8d",
    },
    {
        "name": "inkling_mid_pulse_537k",
        "label": "Inkling Mid Pulse (L11..18)",
        "base_ckpt": "scattered_random_nodes_500k",
        "mode": "scattered_random_nodes",
        "bridge_type": "pulse",
        "color": "#2ca02c",
    },
    {
        "name": "inkling_mid_mesh_539k",
        "label": "Inkling Mid Mesh (L11..18)",
        "base_ckpt": "scattered_cross_layer_mesh_500k",
        "mode": "scattered_cross_layer_mesh",
        "bridge_type": "pulse",
        "color": "#9467bd",
    },
]


def _lr_lambda_warmup(steps: int, warmup: int = 40):
    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = float(step - warmup) / float(max(steps - warmup, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return fn


@torch.no_grad()
def eval_mid_val_ppls(
    model: MiddleLoopHybridLLM,
    val_chunks: torch.Tensor,
    device: torch.device,
    n_loops: int = 3,
    batch_size: int = 8,
) -> list[float]:
    model.eval()
    model.set_collect_stats(False)
    req = tuple(range(1, n_loops + 1))
    nll_sums = {p: 0.0 for p in req}
    total_tok = 0
    for start in range(0, val_chunks.size(0), batch_size):
        batch = val_chunks[start : start + batch_size].to(device, non_blocking=True)
        logits_map = model.forward_middle_loops(
            batch,
            n_loops=n_loops,
            detach_between_loops=True,
            carry_pulse_state=False,
            readout_passes=req,
        )
        n_tok = int(batch.size(0) * (batch.size(1) - 1))
        for p_num, lg in logits_map.items():  # type: ignore[union-attr]
            nll_sums[p_num] += float(_compute_nll_loss(lg, batch).item()) * n_tok
        total_tok += n_tok
    return [math.exp(nll_sums[p] / max(total_tok, 1)) for p in req]


@torch.no_grad()
def evaluate_mid_pass_suite(
    model: MiddleLoopHybridLLM,
    benchmarks: dict[str, list[dict[str, object]]],
    wiki_test_chunks: torch.Tensor,
    tokenizer,
    device: torch.device,
    n_loops: int,
    carry_pulse_state: bool,
    collect_stats: bool,
) -> dict[str, Any]:
    model.eval()
    model.eval_loops = n_loops
    model.eval_carry_state = carry_pulse_state

    scores: dict[str, float] = {}
    for b_name in ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa"):
        scores[b_name] = eval_mc_acc_norm(model, tokenizer, benchmarks[b_name], device)  # type: ignore[arg-type]
    lam_acc, lam_ppl = eval_lambada(model, tokenizer, benchmarks["lambada"], device)  # type: ignore[arg-type]
    scores["lambada"] = lam_acc
    macro_avg = float(np.mean(list(scores.values())))
    wiki_ppl, pulse_stats = eval_ppl_and_stats(
        model, wiki_test_chunks, device, collect_stats=collect_stats  # type: ignore[arg-type]
    )
    return {
        "n_loops": n_loops,
        "carry_pulse_state": carry_pulse_state,
        "scores": scores,
        "macro_avg": macro_avg,
        "lambada_ppl": float(lam_ppl),
        "wiki_test_ppl": float(wiki_ppl),
        "pulse_stats": pulse_stats,
    }


@torch.no_grad()
def eval_mid_wiki_ppl(
    model: MiddleLoopHybridLLM,
    wiki_test_chunks: torch.Tensor,
    device: torch.device,
    n_loops: int,
) -> float:
    model.eval()
    model.eval_loops = n_loops
    model.eval_carry_state = False
    ppl, _ = eval_ppl_and_stats(model, wiki_test_chunks, device, collect_stats=False)  # type: ignore[arg-type]
    return float(ppl)


@torch.no_grad()
def probe_100loop_middle_core(
    model: MiddleLoopHybridLLM,
    tokenizer,
    prompt_ids: torch.Tensor,
    carry_pulse_state: bool,
    n_loops: int = 100,
) -> dict[str, Any]:
    """Run L11..18 middle core for 100 passes and check stability, rank, entropy, and retention."""
    model.eval()
    model.set_collect_stats(False)
    req = tuple(range(1, n_loops + 1))
    logits_map, core_hiddens = model.forward_middle_loops(  # type: ignore[misc]
        prompt_ids,
        n_loops=n_loops,
        detach_between_loops=True,
        carry_pulse_state=carry_pulse_state,
        readout_passes=req,
        return_core_hiddens=True,
    )

    h_core_1 = core_hiddens[0].float().reshape(1, -1)
    cos_to_p1: list[float] = []
    eff_rank: list[float] = []
    logit_entropy: list[float] = []
    rel_step_delta: list[float] = []
    thoughts: dict[str, str] = {}
    h_prev: torch.Tensor | None = None

    for k in range(1, n_loops + 1):
        h_k = core_hiddens[k - 1]
        lg_k = logits_map[k]
        cos1 = float(F.cosine_similarity(h_k.float().reshape(1, -1), h_core_1).item())
        rank = compute_effective_rank(h_k)
        lp = F.log_softmax(lg_k[0, -1].float(), dim=-1)
        ent = float(-(lp.exp() * lp).sum().item())
        if h_prev is None:
            delta = 0.0
        else:
            delta = float(((h_k.float() - h_prev.float()).norm() / (h_prev.float().norm() + 1e-8)).item())
        cos_to_p1.append(cos1)
        eff_rank.append(rank)
        logit_entropy.append(ent)
        rel_step_delta.append(delta)
        h_prev = h_k

        if k in (1, 2, 3, 5, 10, 25, 50, 100):
            tok_ids = lg_k[0].argmax(dim=-1).tolist()
            thoughts[str(k)] = tokenizer.decode(tok_ids, clean_up_tokenization_spaces=False)

    return {
        "carry_pulse_state": carry_pulse_state,
        "final_cos_to_p1": float(cos_to_p1[-1]),
        "final_eff_rank": float(eff_rank[-1]),
        "final_entropy": float(logit_entropy[-1]),
        "final_step_delta": float(rel_step_delta[-1]),
        "thoughts": thoughts,
        "curves": {
            "cos_to_p1": cos_to_p1,
            "effective_rank": eff_rank,
            "logit_entropy": logit_entropy,
            "rel_step_delta": rel_step_delta,
        },
    }


def make_middle_loop_plots(
    results: dict[str, Any],
    scattered_refs: dict[str, Any],
    full_loop_refs: dict[str, Any] | None,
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
    # Plot 1: Pass Progression, WikiPPL, and Throughput (1x3)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    passes_mc = [1, 2, 3, 4]
    passes_ppl = [1, 2, 3, 4, 6]

    for spec in MIDDLE_CONDITIONS:
        cname = spec["name"]
        cd = conds[cname]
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

    axes[0].axhline(float(scattered_refs["scattered_random_nodes_500k"]["macro_avg"]) * 100.0, color="#1f77b4", linestyle=":", linewidth=1.4, label="1-Pass Pulse Ref (55.17%)")
    axes[0].set_xticks(passes_mc)
    axes[0].set_xticklabels([f"Pass {p}" for p in passes_mc])
    axes[0].set_ylabel("6-Benchmark Macro Avg (%)")
    axes[0].set_title("Middle-Loop Macro Avg (Pass 1 → 4)", fontweight="bold")
    axes[0].set_ylim(54.25, 56.25)
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper center", ncol=2, fontsize=6.6, framealpha=0.94)

    axes[1].set_xticks(passes_ppl)
    axes[1].set_xticklabels([f"Pass {p}" for p in passes_ppl])
    axes[1].set_ylabel("WikiText-2 Test PPL")
    axes[1].set_title("Perplexity & Extrapolation (Pass 1 → 6)", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.2, framealpha=0.92)

    # Throughput comparison across Pass 1, 2, 3
    px = np.arange(3)
    bw = 0.24
    for idx, spec in enumerate(MIDDLE_CONDITIONS):
        cd = conds[spec["name"]]
        vals = [float(cd["tok_per_sec_by_pass"][str(p)]) for p in (1, 2, 3)]
        bars = axes[2].bar(px + (idx - 1) * bw, vals, width=bw, color=spec["color"], edgecolor="#222", label=spec["label"])
        for bar, v in zip(bars, vals):
            axes[2].text(bar.get_x() + bar.get_width() / 2, v + 90, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    axes[2].set_xticks(px)
    axes[2].set_xticklabels(["Pass 1\n(30L)", "Pass 2\n(38L)", "Pass 3\n(46L)"])
    axes[2].set_ylabel("Throughput (tok/s, batch=1)")
    axes[2].set_title("Compute Savings vs. Full-Model Loops", fontweight="bold")
    axes[2].set_ylim(0, max(float(conds[s["name"]]["tok_per_sec_by_pass"]["1"]) for s in MIDDLE_CONDITIONS) * 1.25)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "middle_loop_pass_and_speed.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: 6-Benchmark Breakdown vs 1-Pass & Full-Model 3-Pass
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14.8, 5.5))
    bench_keys = ["sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada"]
    bench_names = ["SciQ", "ARC-Easy", "ARC-Chal", "OpenBookQA", "PIQA", "LAMBADA", "Macro Avg"]

    def _best_pass(cd: dict[str, Any]) -> dict[str, Any]:
        cands = [cd["passes"][f"pass_{p}"] for p in (1, 2, 3, 4)]
        return max(cands, key=lambda r: float(r["macro_avg"]))

    plot_items = [
        ("Frozen Base", scattered_refs["baseline_frozen"], "#4c566a"),
        ("1-Pass 30L Pulse", scattered_refs["scattered_random_nodes_500k"], "#8fbcbb"),
        ("1-Pass 30L Mesh", scattered_refs["scattered_cross_layer_mesh_500k"], "#b48ead"),
    ]
    if full_loop_refs and "loop_pulse_bridge_537k" in full_loop_refs:
        plot_items.append(("Full-30L 3-Pass Pulse", full_loop_refs["loop_pulse_bridge_537k"]["passes"]["pass_3"], "#1f77b4"))
    plot_items.extend(
        [
            ("Inkling Mid Dense (Best)", _best_pass(conds["inkling_mid_dense_536k"]), "#7f8c8d"),
            ("Inkling Mid Pulse (Best)", _best_pass(conds["inkling_mid_pulse_537k"]), "#2ca02c"),
            ("Inkling Mid Mesh (Best)", _best_pass(conds["inkling_mid_mesh_539k"]), "#9467bd"),
        ]
    )

    gx = np.arange(len(bench_names))
    bw = 0.115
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
    ax.set_title("1-Pass Scattered vs. Full-Model 3-Pass vs. Inkling Middle-Core Loops (<= 1/3 Weights)", fontweight="bold")
    ax.set_ylim(0, 99)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_dir / "middle_loop_benchmarks_breakdown.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: 100-Loop Middle-Core Stability
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7))
    x100 = np.arange(1, 101)
    for spec in MIDDLE_CONDITIONS:
        cd = conds[spec["name"]]
        st = cd["stability_100_stateless"]["curves"]
        axes[0].plot(x100, st["cos_to_p1"], color=spec["color"], linewidth=2.0, label=f"{spec['label']}")
        axes[1].plot(x100, st["effective_rank"], color=spec["color"], linewidth=2.0, label=f"{spec['label']}")
        axes[2].plot(x100, st["logit_entropy"], color=spec["color"], linewidth=2.0, label=f"{spec['label']}")
        if "stability_100_stateful" in cd:
            stc = cd["stability_100_stateful"]["curves"]
            axes[0].plot(x100, stc["cos_to_p1"], color=spec["color"], linestyle="--", linewidth=1.6, label=f"{spec['label']} (Stateful)")
            axes[1].plot(x100, stc["effective_rank"], color=spec["color"], linestyle="--", linewidth=1.6, label=f"{spec['label']} (Stateful)")
            axes[2].plot(x100, stc["logit_entropy"], color=spec["color"], linestyle="--", linewidth=1.6, label=f"{spec['label']} (Stateful)")

    axes[0].set_title("100-Loop Middle Core cos(h_k, h_1)", fontweight="bold")
    axes[0].set_ylabel("Cosine to Pass 1 Core State")
    axes[1].set_title("100-Loop Middle Core Effective Rank", fontweight="bold")
    axes[1].set_ylabel("Effective SVD Rank (max 24)")
    axes[2].set_title("100-Loop Output Logit Entropy", fontweight="bold")
    axes[2].set_ylabel("Entropy (nats)")
    for ax in axes:
        ax.set_xlabel("Middle-Core Loop (1..100)")
        ax.grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "middle_loop_100iter_stability.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark Inkling-style Middle-Layer Loop.")
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", type=str, default="results_middle_loop")
    parser.add_argument("--steps", type=int, default=500)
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
    for spec in MIDDLE_CONDITIONS:
        load_or_train_adapter(spec["base_ckpt"], spec["mode"], ckpt_dir, tokenizer, device, train_cache)

    if "data" in train_cache:
        _, wiki_chunks, qa_chunks, val_mix_chunks = train_cache["data"]
    else:
        _, wiki_chunks, qa_chunks, val_mix_chunks = prepare_training_data(tokenizer)
    train_batches = _prepare_fresh_batches(qa_chunks, wiki_chunks["train"], steps=args.steps, seed=202)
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

    for spec in MIDDLE_CONDITIONS:
        cname = spec["name"]
        torch.cuda.reset_peak_memory_stats(device)
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
        scattered = ScatteredHybridLLM(base_model, mode=spec["mode"], seed=42, gate_init=1.0).to(device)
        warm_payload = torch.load(ckpt_dir / f"{spec['base_ckpt']}.pt", map_location=device, weights_only=True)
        scattered.modules_per_layer.load_state_dict(warm_payload["modules_state_dict"], strict=True)

        model = MiddleLoopHybridLLM(
            scattered=scattered,
            bridge_type=spec["bridge_type"],
            k_bridge=32,
            max_train_loops=args.train_loops,
            seed=777,
        ).to(device)
        trainable_params = model.trainable_parameter_count()

        ckpt_out_path = ckpt_dir / f"{cname}.pt"
        val_curve: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        if ckpt_out_path.exists():
            saved = torch.load(ckpt_out_path, map_location=device, weights_only=True)
            model.load_adapter_state_dict(saved["adapter_state"], device=device)
            val_curve = saved.get("val_curve", [])
            train_time_sec = float(saved.get("train_time_sec", 0.0))
            print(f"[load] Loaded cached {ckpt_out_path.name} (params={trainable_params})", flush=True)
        else:
            p0 = eval_mid_val_ppls(model, val_mix_chunks, device, n_loops=args.train_loops)
            val_curve.append({"step": 0, "val_ppl": p0})

            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda_warmup(args.steps, warmup=40))

            for step in range(args.steps):
                model.train()
                model.set_collect_stats(False)
                optimizer.zero_grad(set_to_none=True)
                for micro in range(GRAD_ACCUM):
                    src_name, idx = train_batches[step * GRAD_ACCUM + micro]
                    pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
                    batch = pool[idx].to(device, non_blocking=True)
                    # End-to-end BPTT across Prelude -> Middle Core (x3) -> Coda
                    l_map = model.forward_middle_loops(
                        batch,
                        n_loops=args.train_loops,
                        detach_between_loops=False,
                        carry_pulse_state=False,
                        readout_passes=(1, args.train_loops),
                    )
                    loss = (
                        0.2 * _compute_nll_loss(l_map[1], batch)  # type: ignore[index]
                        + 0.8 * _compute_nll_loss(l_map[args.train_loops], batch)  # type: ignore[index]
                    ) / GRAD_ACCUM
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss in {cname} at step {step}")
                    loss.backward()

                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()

                if (step + 1) in (100, 250) or (step + 1) == args.steps:
                    vp = eval_mid_val_ppls(model, val_mix_chunks, device, n_loops=args.train_loops)
                    val_curve.append({"step": step + 1, "val_ppl": vp})

            torch.cuda.synchronize()
            train_time_sec = time.perf_counter() - t0
            torch.save(
                {
                    "name": cname,
                    "mode": spec["mode"],
                    "bridge_type": spec["bridge_type"],
                    "loop_start": model.loop_start,
                    "loop_end": model.loop_end,
                    "looped_layer_fraction": model.looped_layer_fraction,
                    "looped_weight_fraction": model.looped_weight_fraction,
                    "trainable_params": trainable_params,
                    "val_curve": val_curve,
                    "train_time_sec": train_time_sec,
                    "adapter_state": model.adapter_state_dict(),
                },
                ckpt_out_path,
            )
            print(
                f"[train] Saved {ckpt_out_path.name} ({train_time_sec:.1f}s, core L{model.loop_start}..{model.loop_end-1}={model.looped_weight_fraction*100:.1f}% wts) | "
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

        stab_stateless = probe_100loop_middle_core(model, tokenizer, sci_ids, carry_pulse_state=False, n_loops=100)
        cond_entry: dict[str, Any] = {
            "name": cname,
            "label": spec["label"],
            "trainable_params": trainable_params,
            "loop_start": model.loop_start,
            "loop_end": model.loop_end,
            "looped_layer_fraction": model.looped_layer_fraction,
            "looped_weight_fraction": model.looped_weight_fraction,
            "peak_vram_mb": peak_vram_mb,
            "train_time_sec": float(train_time_sec),
            "loop_gates_tanh": [float(torch.tanh(g).item()) for g in model.loop_gates.detach()],
            "val_curve": val_curve,
            "passes": passes_eval,
            "pass_6_wiki_ppl": pass6_ppl,
            "tok_per_sec_by_pass": toks_by_pass,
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
        print(
            f"[{cname:<24}] L{model.loop_start}..{model.loop_end-1} ({model.looped_weight_fraction*100:.1f}% wts) | "
            f"P1={p1_m:.2f}% P2={p2_m:.2f}% P3={p3_m:.2f}% (st={st_m:.2f}%) P4={p4_m:.2f}% | "
            f"tok/s P1={toks_by_pass['1']:.0f} P2={toks_by_pass['2']:.0f} P3={toks_by_pass['3']:.0f} | VRAM={peak_vram_mb:.0f}MB",
            flush=True,
        )

        model.remove_hooks()
        del model, scattered, base_model
        gc.collect()
        torch.cuda.empty_cache()

    scattered_refs = json.loads((root / "results_scattered" / "summary_scattered.json").read_text(encoding="utf-8"))["comparison_table"]
    looped_path = root / "results_looped" / "summary_looped.json"
    full_loop_refs = json.loads(looped_path.read_text(encoding="utf-8"))["conditions"] if looped_path.exists() else None

    make_middle_loop_plots(results, scattered_refs, full_loop_refs, out_dir)
    with (out_dir / "summary_middle_loop.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved middle-loop results to {out_dir}")


if __name__ == "__main__":
    main()
