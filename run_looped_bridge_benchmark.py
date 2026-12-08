"""Train and benchmark a 3-pass learned Feedback Bridge (L29 -> Bridge -> L0 anchored to x_0)."""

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

from looped_pulse import LoopedHybridLLM
from run_feedback_experiment import (
    PROMPTS,
    compute_effective_rank,
    load_or_train_adapter,
    prepare_training_data,
)
from run_smartness_benchmark import (
    BATCH_SIZE,
    GRAD_ACCUM,
    MODEL_ID,
    SEQ_LEN,
    _compute_nll_loss,
    eval_lambada,
    eval_mc_acc_norm,
    eval_ppl_and_stats,
    load_heldout_benchmarks,
)
from scattered_pulse import ScatteredHybridLLM


LOOPED_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "loop_dense_bridge_536k",
        "label": "Looped Dense Bridge",
        "base_ckpt": "scattered_dense_mlp_500k",
        "mode": "scattered_dense_mlp",
        "bridge_type": "dense",
        "color": "#7f8c8d",
    },
    {
        "name": "loop_pulse_bridge_537k",
        "label": "Looped Pulse Bridge",
        "base_ckpt": "scattered_random_nodes_500k",
        "mode": "scattered_random_nodes",
        "bridge_type": "pulse",
        "color": "#2ca02c",
    },
    {
        "name": "loop_mesh_bridge_539k",
        "label": "Looped Mesh Bridge",
        "base_ckpt": "scattered_cross_layer_mesh_500k",
        "mode": "scattered_cross_layer_mesh",
        "bridge_type": "pulse",
        "color": "#9467bd",
    },
]


def _make_loop_lr_lambda(steps: int, warmup: int = 30):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = float(step - warmup) / float(max(steps - warmup, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_fn


def _prepare_fresh_batches(qa_chunks: torch.Tensor, wiki_train: torch.Tensor, steps: int, seed: int = 108) -> list[tuple[str, torch.Tensor]]:
    rng = torch.Generator().manual_seed(seed)
    batches: list[tuple[str, torch.Tensor]] = []
    for k in range(steps * GRAD_ACCUM):
        if k % 2 == 0:
            idx = torch.randint(0, qa_chunks.size(0), (BATCH_SIZE,), generator=rng)
            batches.append(("qa", idx))
        else:
            idx = torch.randint(0, wiki_train.size(0), (BATCH_SIZE,), generator=rng)
            batches.append(("wiki", idx))
    return batches


@torch.no_grad()
def eval_multipass_val_ppl(
    model: LoopedHybridLLM,
    val_chunks: torch.Tensor,
    device: torch.device,
    n_loops: int = 3,
    batch_size: int = 8,
) -> list[float]:
    model.eval()
    model.set_collect_stats(False)
    nll_sums = [0.0] * n_loops
    total_tok = 0
    for start in range(0, val_chunks.size(0), batch_size):
        batch = val_chunks[start : start + batch_size].to(device, non_blocking=True)
        logits_list = model.forward_loops(batch, n_loops=n_loops, detach_between_loops=True, carry_pulse_state=False)
        n_tok = int(batch.size(0) * (batch.size(1) - 1))
        for i, lg in enumerate(logits_list):
            nll_sums[i] += float(_compute_nll_loss(lg, batch).item()) * n_tok
        total_tok += n_tok
    return [math.exp(s / max(total_tok, 1)) for s in nll_sums]


@torch.no_grad()
def evaluate_pass_suite(
    model: LoopedHybridLLM,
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
def eval_wiki_ppl_pass(
    model: LoopedHybridLLM,
    wiki_test_chunks: torch.Tensor,
    device: torch.device,
    n_loops: int,
    carry_pulse_state: bool = False,
) -> float:
    model.eval()
    model.eval_loops = n_loops
    model.eval_carry_state = carry_pulse_state
    ppl, _ = eval_ppl_and_stats(model, wiki_test_chunks, device, collect_stats=False)  # type: ignore[arg-type]
    return float(ppl)


@torch.no_grad()
def probe_100loop_trained_stability(
    model: LoopedHybridLLM,
    tokenizer,
    prompt_ids: torch.Tensor,
    carry_pulse_state: bool,
    n_loops: int = 100,
) -> dict[str, Any]:
    """Run trained looped bridge for 100 anchored passes and record collapse/retention dynamics."""
    model.eval()
    model.set_collect_stats(False)
    x0 = model.scattered.base_model.model.embed_tokens(prompt_ids).detach()
    logits_list, hiddens_list = model.forward_loops(  # type: ignore[misc]
        prompt_ids,
        n_loops=n_loops,
        detach_between_loops=True,
        carry_pulse_state=carry_pulse_state,
        return_hiddens=True,
    )

    cos_to_init: list[float] = []
    eff_rank: list[float] = []
    logit_entropy: list[float] = []
    rel_step_delta: list[float] = []
    thoughts: dict[str, str] = {}
    h_prev: torch.Tensor | None = None

    for k in range(1, n_loops + 1):
        h_k = hiddens_list[k - 1]
        lg_k = logits_list[k - 1]
        cos0 = float(F.cosine_similarity(h_k.float().reshape(1, -1), x0.float().reshape(1, -1)).item())
        rank = compute_effective_rank(h_k)
        lp = F.log_softmax(lg_k[0, -1].float(), dim=-1)
        ent = float(-(lp.exp() * lp).sum().item())
        if h_prev is None:
            delta = float(((h_k.float() - x0.float()).norm() / (x0.float().norm() + 1e-8)).item())
        else:
            delta = float(((h_k.float() - h_prev.float()).norm() / (h_prev.float().norm() + 1e-8)).item())

        cos_to_init.append(cos0)
        eff_rank.append(rank)
        logit_entropy.append(ent)
        rel_step_delta.append(delta)
        h_prev = h_k

        if k in (1, 2, 3, 5, 10, 25, 50, 100):
            tok_ids = lg_k[0].argmax(dim=-1).tolist()
            thoughts[str(k)] = tokenizer.decode(tok_ids, clean_up_tokenization_spaces=False)

    return {
        "carry_pulse_state": carry_pulse_state,
        "final_cos_to_init": float(cos_to_init[-1]),
        "final_eff_rank": float(eff_rank[-1]),
        "final_entropy": float(logit_entropy[-1]),
        "final_step_delta": float(rel_step_delta[-1]),
        "thoughts": thoughts,
        "curves": {
            "cos_to_init": cos_to_init,
            "effective_rank": eff_rank,
            "logit_entropy": logit_entropy,
            "rel_step_delta": rel_step_delta,
        },
    }


def make_looped_plots(
    results: dict[str, Any],
    scattered_refs: dict[str, Any],
    untrained_raw_refs: dict[str, Any] | None,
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
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    passes_mc = [1, 2, 3, 4]
    passes_ppl = [1, 2, 3, 4, 6]

    for spec in LOOPED_CONDITIONS:
        cname = spec["name"]
        cdata = conds[cname]
        macros = [float(cdata["passes"][f"pass_{p}"]["macro_avg"]) * 100.0 for p in passes_mc]
        ppls = [float(cdata["passes"][f"pass_{p}"]["wiki_test_ppl"]) if f"pass_{p}" in cdata["passes"] else float(cdata["pass_6_wiki_ppl"]) for p in passes_ppl]

        axes[0].plot(passes_mc, macros, marker="o", linewidth=2.2, color=spec["color"], label=spec["label"])
        axes[1].plot(passes_ppl, ppls, marker="o", linewidth=2.2, color=spec["color"], label=spec["label"])

        # Plot Stateful Pass 3 point if available
        if "pass_3_stateful" in cdata["passes"]:
            st3 = cdata["passes"]["pass_3_stateful"]
            axes[0].scatter([3.08], [float(st3["macro_avg"]) * 100.0], marker="D", s=60, color=spec["color"], edgecolor="#111", zorder=5, label=f"{spec['label']} (Stateful P3)")
            axes[1].scatter([3.08], [float(st3["wiki_test_ppl"])], marker="D", s=60, color=spec["color"], edgecolor="#111", zorder=5)

    axes[0].axhline(float(scattered_refs["baseline_frozen"]["macro_avg"]) * 100.0, color="#4c566a", linestyle=":", linewidth=1.3, label="Frozen Base (50.00%)")
    axes[0].set_xticks(passes_mc)
    axes[0].set_xticklabels([f"Pass {p}" for p in passes_mc])
    axes[0].set_ylabel("6-Benchmark Macro Avg (%)")
    axes[0].set_title("Intelligence vs. Thinking Passes (Pass 1 → 4)", fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.6, framealpha=0.92)

    axes[1].set_xticks(passes_ppl)
    axes[1].set_xticklabels([f"Pass {p}" for p in passes_ppl])
    axes[1].set_ylabel("WikiText-2 Test PPL (lower is better)")
    axes[1].set_title("Perplexity Across Passes & Extrapolation (Pass 1 → 6)", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "looped_pass_progression.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: 6-Benchmark Breakdown (1-Pass Scattered vs 3-Pass Looped)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14.8, 5.5))
    bench_keys = ["sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "lambada"]
    bench_names = ["SciQ", "ARC-Easy", "ARC-Chal", "OpenBookQA", "PIQA", "LAMBADA", "Macro Avg"]
    plot_items = [
        ("Frozen Base", scattered_refs["baseline_frozen"], "#4c566a"),
        ("1-Pass 30L Dense", scattered_refs["scattered_dense_mlp_500k"], "#95a5a6"),
        ("1-Pass 30L Pulse", scattered_refs["scattered_random_nodes_500k"], "#8fbcbb"),
        ("1-Pass 30L Mesh", scattered_refs["scattered_cross_layer_mesh_500k"], "#b48ead"),
        ("3-Pass Dense Bridge", conds["loop_dense_bridge_536k"]["passes"]["pass_3"], "#5e6c77"),
        ("3-Pass Pulse Bridge", conds["loop_pulse_bridge_537k"]["passes"]["pass_3"], "#2ca02c"),
        ("3-Pass Mesh Bridge", conds["loop_mesh_bridge_539k"]["passes"]["pass_3"], "#9467bd"),
    ]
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
    ax.set_title("1-Pass Scattered Adapters vs. 3-Pass Learned Feedback Bridges", fontweight="bold")
    ax.set_ylim(0, 99)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_dir / "looped_benchmarks_breakdown.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: 100-Loop Trained Bridge Stability vs Untrained Raw Loop
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7))
    x100 = np.arange(1, 101)
    for spec in LOOPED_CONDITIONS:
        cname = spec["name"]
        st = conds[cname]["stability_100_stateless"]["curves"]
        axes[0].plot(x100, st["cos_to_init"], color=spec["color"], linewidth=2.0, label=f"{spec['label']} (Trained)")
        axes[1].plot(x100, st["effective_rank"], color=spec["color"], linewidth=2.0, label=f"{spec['label']} (Trained)")
        axes[2].plot(x100, st["logit_entropy"], color=spec["color"], linewidth=2.0, label=f"{spec['label']} (Trained)")

        if "stability_100_stateful" in conds[cname]:
            st_c = conds[cname]["stability_100_stateful"]["curves"]
            axes[0].plot(x100, st_c["cos_to_init"], color=spec["color"], linestyle="--", linewidth=1.6, label=f"{spec['label']} (Stateful)")
            axes[1].plot(x100, st_c["effective_rank"], color=spec["color"], linestyle="--", linewidth=1.6, label=f"{spec['label']} (Stateful)")
            axes[2].plot(x100, st_c["logit_entropy"], color=spec["color"], linestyle="--", linewidth=1.6, label=f"{spec['label']} (Stateful)")

    if untrained_raw_refs is not None:
        raw_p = untrained_raw_refs["scattered_pulse_stateless"]["science"]["curves"]
        axes[0].plot(x100, raw_p["cos_to_init"], color="#d62728", linestyle=":", linewidth=1.6, label="Untrained Raw Loop (No Bridge)")
        axes[1].plot(x100, raw_p["effective_rank"], color="#d62728", linestyle=":", linewidth=1.6, label="Untrained Raw Loop (No Bridge)")
        axes[2].plot(x100, raw_p["logit_entropy"], color="#d62728", linestyle=":", linewidth=1.6, label="Untrained Raw Loop (No Bridge)")

    axes[0].set_title("100-Loop Memory Retention cos(h_k, x_0)", fontweight="bold")
    axes[0].set_ylabel("Cosine to Input Embedding x_0")
    axes[1].set_title("100-Loop Effective SVD Rank (max 24)", fontweight="bold")
    axes[1].set_ylabel("Effective Rank")
    axes[2].set_title("100-Loop Next-Token Logit Entropy", fontweight="bold")
    axes[2].set_ylabel("Entropy (nats)")

    for ax in axes:
        ax.set_xlabel("Feedback Iteration (1..100)")
        ax.grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "trained_bridge_100loop_stability.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark 3-pass learned Feedback Bridge.")
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", type=str, default="results_looped")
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
    for spec in LOOPED_CONDITIONS:
        load_or_train_adapter(spec["base_ckpt"], spec["mode"], ckpt_dir, tokenizer, device, train_cache)

    if "data" in train_cache:
        _, wiki_chunks, qa_chunks, val_mix_chunks = train_cache["data"]
    else:
        _, wiki_chunks, qa_chunks, val_mix_chunks = prepare_training_data(tokenizer)
    train_batches = _prepare_fresh_batches(qa_chunks, wiki_chunks["train"], steps=args.steps, seed=108)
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

    for spec in LOOPED_CONDITIONS:
        cname = spec["name"]
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
        scattered = ScatteredHybridLLM(base_model, mode=spec["mode"], seed=42, gate_init=1.0).to(device)
        warm_path = ckpt_dir / f"{spec['base_ckpt']}.pt"
        warm_payload = torch.load(warm_path, map_location=device, weights_only=True)
        scattered.modules_per_layer.load_state_dict(warm_payload["modules_state_dict"], strict=True)

        model = LoopedHybridLLM(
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
            p0 = eval_multipass_val_ppl(model, val_mix_chunks, device, n_loops=args.train_loops)
            val_curve.append({"step": 0, "val_ppl": p0})

            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _make_loop_lr_lambda(args.steps, warmup=30))
            weights = (0.2, 0.3, 0.5) if args.train_loops == 3 else tuple([1.0 / args.train_loops] * args.train_loops)

            for step in range(args.steps):
                model.train()
                model.set_collect_stats(False)
                optimizer.zero_grad(set_to_none=True)
                for micro in range(GRAD_ACCUM):
                    src_name, idx = train_batches[step * GRAD_ACCUM + micro]
                    pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
                    batch = pool[idx].to(device, non_blocking=True)
                    logits_list = model.forward_loops(
                        batch,
                        n_loops=args.train_loops,
                        detach_between_loops=True,
                        carry_pulse_state=False,
                    )
                    loss = sum(
                        w * _compute_nll_loss(lg, batch) for w, lg in zip(weights, logits_list)
                    ) / GRAD_ACCUM
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss in {cname} at step {step}")
                    loss.backward()  # type: ignore[union-attr]

                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()

                if (step + 1) % 100 == 0 or (step + 1) == args.steps:
                    vp = eval_multipass_val_ppl(model, val_mix_chunks, device, n_loops=args.train_loops)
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
                f"[train] Saved {ckpt_out_path.name} ({train_time_sec:.1f}s) | val_ppl P1..P3={[round(x, 2) for x in val_curve[-1]['val_ppl']]}",
                flush=True,
            )

        # Evaluate Pass 1, Pass 2, Pass 3, Pass 4 on all 6 held-out benchmarks + WikiText PPL
        is_pulse_model = spec["mode"] != "scattered_dense_mlp"
        passes_eval: dict[str, Any] = {}
        for p_num in (1, 2, 3, 4):
            passes_eval[f"pass_{p_num}"] = evaluate_pass_suite(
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
            passes_eval["pass_3_stateful"] = evaluate_pass_suite(
                model,
                benchmarks,
                wiki_chunks["test"],
                tokenizer,
                device,
                n_loops=3,
                carry_pulse_state=True,
                collect_stats=True,
            )

        pass6_ppl = eval_wiki_ppl_pass(model, wiki_chunks["test"], device, n_loops=6, carry_pulse_state=False)

        # 100-loop stability probe on trained bridge
        stab_stateless = probe_100loop_trained_stability(model, tokenizer, sci_ids, carry_pulse_state=False, n_loops=100)
        cond_entry: dict[str, Any] = {
            "name": cname,
            "label": spec["label"],
            "trainable_params": trainable_params,
            "train_time_sec": float(train_time_sec),
            "loop_gates_tanh": [float(torch.tanh(g).item()) for g in model.loop_gates.detach()],
            "val_curve": val_curve,
            "passes": passes_eval,
            "pass_6_wiki_ppl": pass6_ppl,
            "stability_100_stateless": stab_stateless,
        }
        if is_pulse_model:
            cond_entry["stability_100_stateful"] = probe_100loop_trained_stability(
                model, tokenizer, sci_ids, carry_pulse_state=True, n_loops=100
            )

        results["conditions"][cname] = cond_entry
        p1_m = passes_eval["pass_1"]["macro_avg"] * 100.0
        p2_m = passes_eval["pass_2"]["macro_avg"] * 100.0
        p3_m = passes_eval["pass_3"]["macro_avg"] * 100.0
        p4_m = passes_eval["pass_4"]["macro_avg"] * 100.0
        print(
            f"[{cname:<24}] params={trainable_params} | P1={p1_m:.2f}% -> P2={p2_m:.2f}% -> P3={p3_m:.2f}% -> P4={p4_m:.2f}% | "
            f"WikiPPL P1={passes_eval['pass_1']['wiki_test_ppl']:.2f} P3={passes_eval['pass_3']['wiki_test_ppl']:.2f} P6={pass6_ppl:.2f} | "
            f"100-loop cos0={stab_stateless['final_cos_to_init']:.3f} rank={stab_stateless['final_eff_rank']:.2f}",
            flush=True,
        )

        model.remove_hooks()
        del model, scattered, base_model
        gc.collect()
        torch.cuda.empty_cache()

    scattered_summary_path = root / "results_scattered" / "summary_scattered.json"
    scattered_refs = json.loads(scattered_summary_path.read_text(encoding="utf-8"))["comparison_table"]
    feedback_summary_path = root / "results_feedback" / "summary_feedback.json"
    untrained_raw_refs = (
        json.loads(feedback_summary_path.read_text(encoding="utf-8"))["raw_latent"]
        if feedback_summary_path.exists()
        else None
    )

    make_looped_plots(results, scattered_refs, untrained_raw_refs, out_dir)
    with (out_dir / "summary_looped.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved looped benchmark results to {out_dir}")


if __name__ == "__main__":
    main()
