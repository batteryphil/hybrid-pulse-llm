"""Combined 30L All-to-All Connectome + L11..L18 Pass-Gated Refinement LoRA benchmark.

Warm-starts from `./checkpoints/connectome_all2all_bidir.pt`
(`58.22%` Macro Avg, `36.0%` ARC-C at Pass 1, respecting its emergent `L10` boundary)
and attaches Pass-2/3 gated `r=16` Refinement LoRA inside `L11..L18` + `PulseFeedbackBridge`
+ selective intra-core top-down gating (`core_td_gates` init 0.0), trained with
contrastive MC self-correction + GSM8K CoT + WikiText-2 anchor.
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

from connectome_refine_lora import ConnectomeMidLoopLoRALLM
from global_connectome_pulse import GlobalConnectomePulseLLM
from reasoning_loop_trainer import (
    build_cot_batch,
    compute_cot_sft_loss,
    compute_reasoning_mc_loss,
    encode_mc_item,
    eval_reasoning_val_and_flips,
    load_ood_reasoning_benchmarks,
    load_reasoning_train_pools,
    load_reasoning_val_items,
)
from run_feedback_experiment import PROMPTS, prepare_training_data
from run_middle_loop_benchmark import (
    eval_mid_wiki_ppl,
    evaluate_mid_pass_suite,
    probe_100loop_middle_core,
)
from run_middle_loop_v2_benchmark import compute_adaptive_pareto_sweep
from run_reasoning_loop_benchmark import _anchor_wiki_loss, _build_step_schedule
from run_smartness_benchmark import (
    MODEL_ID,
    benchmark_throughput,
    load_heldout_benchmarks,
)


COMBINED_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "combined_locked_p1",
        "label": "Combined Locked-P1 Connectome + Pass-2/3 LoRA",
        "freeze_connectome": True,
        "lora_lr": 3e-4,
        "bridge_lr": 8e-4,
        "connectome_lr": 0.0,
    },
    {
        "name": "combined_coadapt",
        "label": "Combined Co-Adapted Connectome + Pass-2/3 LoRA",
        "freeze_connectome": False,
        "lora_lr": 2.5e-4,
        "bridge_lr": 6e-4,
        "connectome_lr": 5e-5,
    },
]


def _cosine_warmup_lambda(max_steps: int, warmup: int = 40, min_lr_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, max_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_fn


def _build_combined_model(
    spec: dict[str, Any],
    ckpt_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> ConnectomeMidLoopLoRALLM:
    warm_path = ckpt_dir / "connectome_all2all_bidir.pt"
    if not warm_path.exists():
        raise FileNotFoundError(
            f"Missing warm-start checkpoint: {warm_path}. "
            "Run run_global_connectome_benchmark.py first."
        )
    warm = torch.load(warm_path, map_location="cpu", weights_only=True)

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    conn = GlobalConnectomePulseLLM(
        base_model=base_model,
        nodes_per_layer=int(warm.get("nodes_per_layer", 10)),
        sparsity_p=float(warm.get("sparsity_p", 1.0)),
        excitatory_ratio=0.8,
        inhib_gain=1.2,
        n_delays=4,
        max_train_passes=args.train_loops,
        seed=42,
        gate_init=1.0,
        use_triton=True,
    ).to(device)
    conn.load_adapter_state_dict(warm["adapter_state"], device=device)

    model = ConnectomeMidLoopLoRALLM(
        connectome=conn,
        k_bridge=32,
        max_train_loops=args.train_loops,
        lora_rank=args.lora_rank,
        lora_alpha=float(2 * args.lora_rank),
        lora_active_from_pass=2,
        freeze_connectome=bool(spec["freeze_connectome"]),
        seed=777,
    ).to(device)
    return model


def _train_or_load_combined(
    spec: dict[str, Any],
    ckpt_dir: Path,
    train_schedule: list[dict[str, Any]],
    wiki_train: torch.Tensor,
    val_items: list[dict[str, object]],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    ckpt_path = ckpt_dir / f"{cname}.pt"
    if ckpt_path.exists() and not args.force_retrain:
        print(f"Loading cached combined checkpoint {ckpt_path}...", flush=True)
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)

    torch.manual_seed(args.seed)
    model = _build_combined_model(spec, ckpt_dir, args, device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    trainable_params = model.trainable_parameter_count()
    lora_params = model.lora_parameter_count()

    v0 = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=args.train_loops)
    best_p3 = float(v0["acc_by_pass"][str(args.train_loops)])
    best_step = 0
    best_payload = copy.deepcopy(model.state_dict_payload())
    val_curve: list[dict[str, Any]] = [{"step": 0, **v0}]

    groups = model.optimizer_param_groups(
        lora_lr=float(spec["lora_lr"]),
        bridge_lr=float(spec["bridge_lr"]),
        connectome_lr=float(spec["connectome_lr"]),
    )
    all_params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _cosine_warmup_lambda(args.steps, warmup=40, min_lr_ratio=0.10)
    )

    print(
        f"\n=== Training {cname} ({spec['label']}) | trainable={trainable_params:,} (LoRA={lora_params:,}) "
        f"| initial val P1/P2/P3={[round(v0['acc_by_pass'][str(p)] * 100.0, 2) for p in (1, 2, args.train_loops)]}% ===",
        flush=True,
    )

    t0 = time.time()
    norm_denom = 1.75

    def _save_best(elapsed_s: float, peak_mb: float) -> None:
        torch.save(
            {
                "name": cname,
                "label": spec["label"],
                "freeze_connectome": bool(spec["freeze_connectome"]),
                "trainable_params": trainable_params,
                "lora_params": lora_params,
                "best_step": best_step,
                "best_val_p3": best_p3,
                "steps_run": args.steps,
                "val_curve": val_curve,
                "train_time_sec": elapsed_s,
                "peak_vram_mb": peak_mb,
                "payload": best_payload,
            },
            ckpt_path,
        )

    for step_idx in range(args.steps):
        model.train()
        optimizer.zero_grad()
        pack = train_schedule[step_idx]
        total_loss_val = 0.0

        for mc_item in pack["mc"]:
            inp, p_len, c_lens = encode_mc_item(tokenizer, mc_item, max_len=144)
            inp = inp.to(device)
            mc_loss, _ = compute_reasoning_mc_loss(
                model,
                inp,
                p_len,
                c_lens,
                gold=int(mc_item["gold"]),
                train_loops=args.train_loops,
            )
            sc = (0.50 / norm_denom) * mc_loss
            if not torch.isfinite(sc):
                raise FloatingPointError(f"Non-finite MC loss at step {step_idx + 1}")
            sc.backward()
            total_loss_val += float(sc.detach().item())

        cot_ids, cot_attn, cot_mask = build_cot_batch(tokenizer, pack["gsm"], max_len=224)
        cot_loss = compute_cot_sft_loss(
            model,
            cot_ids.to(device),
            cot_mask.to(device),
            train_loops=args.train_loops,
            attention_mask=cot_attn.to(device),
        )
        sc_cot = (0.50 / norm_denom) * cot_loss
        if not torch.isfinite(sc_cot):
            raise FloatingPointError(f"Non-finite CoT loss at step {step_idx + 1}")
        sc_cot.backward()
        total_loss_val += float(sc_cot.detach().item())

        wiki_batch = wiki_train[pack["wiki_idx"], :192].to(device)
        w_loss = _anchor_wiki_loss(model, wiki_batch, args.train_loops)
        sc_w = (0.25 / norm_denom) * w_loss
        if not torch.isfinite(sc_w):
            raise FloatingPointError(f"Non-finite Wiki loss at step {step_idx + 1}")
        sc_w.backward()
        total_loss_val += float(sc_w.detach().item())

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        scheduler.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.steps:
            vs = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=args.train_loops)
            val_curve.append({"step": done, **vs})
            p3_acc = float(vs["acc_by_pass"][str(args.train_loops)])
            elapsed_now = time.time() - t0
            peak_now = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if torch.cuda.is_available()
                else 0.0
            )
            tag = "kept"
            if p3_acc >= best_p3:
                best_p3 = p3_acc
                best_step = done
                best_payload = copy.deepcopy(model.state_dict_payload())
                _save_best(elapsed_now, peak_now)
                tag = "*NEW BEST*"
            f3 = vs["flips"]["p1_to_p3"]
            td_g = [round(float(x), 3) for x in torch.tanh(model.core_td_gates.detach().cpu()).tolist()]
            print(
                f"  [{cname}] step {done:4d}/{args.steps} | loss={total_loss_val:.4f} "
                f"| val P1/P2/P3={[round(vs['acc_by_pass'][str(p)]*100, 1) for p in (1,2,args.train_loops)]}% "
                f"| flips 1->3: +{f3['wrong_to_right']}/-{f3['right_to_wrong']} (net {f3['net_gain']:+d}) "
                f"| core_td={td_g} | best={best_p3*100:.2f}%@{best_step} ({tag}) | {elapsed_now:.1f}s",
                flush=True,
            )

    elapsed_total = time.time() - t0
    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if torch.cuda.is_available()
        else 0.0
    )
    _save_best(elapsed_total, peak_vram)

    del optimizer, scheduler, all_params, groups, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return torch.load(ckpt_path, map_location="cpu", weights_only=True)


def _evaluate_combined(
    spec: dict[str, Any],
    ckpt_data: dict[str, Any],
    ckpt_dir: Path,
    core_benchmarks: dict[str, list[dict[str, object]]],
    ood_benchmarks: dict[str, list[dict[str, object]]],
    wiki_chunks: dict[str, torch.Tensor],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    model = _build_combined_model(spec, ckpt_dir, args, device)
    model.load_state_dict_payload(ckpt_data["payload"], device=device)
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    passes_eval: dict[str, Any] = {}
    for p_num in (1, 2, 3, 4):
        passes_eval[f"pass_{p_num}"] = evaluate_mid_pass_suite(
            model,  # type: ignore[arg-type]
            core_benchmarks,
            wiki_chunks["test"],
            tokenizer,
            device,
            n_loops=p_num,
            carry_pulse_state=False,
            collect_stats=True,
        )
    passes_eval["pass_3_stateful"] = evaluate_mid_pass_suite(
        model,  # type: ignore[arg-type]
        core_benchmarks,
        wiki_chunks["test"],
        tokenizer,
        device,
        n_loops=3,
        carry_pulse_state=True,
        collect_stats=True,
    )

    model.eval_carry_state = False
    model.eval_disable_core_td = False
    pass6_wiki = eval_mid_wiki_ppl(model, wiki_chunks["test"], device, n_loops=6)  # type: ignore[arg-type]

    core_flips: dict[str, Any] = {}
    for k in ("arc_challenge", "openbookqa"):
        core_flips[k] = eval_reasoning_val_and_flips(
            model, core_benchmarks[k], tokenizer, device, n_loops=4, carry_pulse_state=False
        )
    ood_passes: dict[str, Any] = {}
    for ok, o_items in ood_benchmarks.items():
        ood_passes[ok] = eval_reasoning_val_and_flips(
            model, o_items, tokenizer, device, n_loops=4, carry_pulse_state=False
        )
        ood_passes[f"{ok}_stateful_p3"] = eval_reasoning_val_and_flips(
            model, o_items, tokenizer, device, n_loops=3, carry_pulse_state=True
        )

    # Core Top-Down Lesion test (Pass 2 & 3)
    model.eval_disable_core_td = True
    core_td_lesion: dict[str, Any] = {}
    for p_num in (2, 3):
        core_td_lesion[f"pass_{p_num}"] = evaluate_mid_pass_suite(
            model,  # type: ignore[arg-type]
            core_benchmarks,
            wiki_chunks["test"],
            tokenizer,
            device,
            n_loops=p_num,
            carry_pulse_state=False,
            collect_stats=False,
        )
    model.eval_disable_core_td = False

    toks_by_pass: dict[str, float] = {}
    for p_num in (1, 2, 3):
        model.eval_loops = p_num
        model.eval_carry_state = False
        toks_by_pass[str(p_num)] = float(benchmark_throughput(model, wiki_chunks["test"], device))

    model.eval_loops = 3
    model.eval_carry_state = False
    adaptive_sweep = compute_adaptive_pareto_sweep(model, core_benchmarks, tokenizer, device)  # type: ignore[arg-type]

    prompt_ids = torch.tensor(
        tokenizer.encode(PROMPTS["science"], add_special_tokens=False)[:24],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    stab_stateless = probe_100loop_middle_core(
        model, tokenizer, prompt_ids, carry_pulse_state=False, n_loops=100  # type: ignore[arg-type]
    )
    stab_stateful = probe_100loop_middle_core(
        model, tokenizer, prompt_ids, carry_pulse_state=True, n_loops=100  # type: ignore[arg-type]
    )

    peak_vram = max(
        float(ckpt_data.get("peak_vram_mb", 0.0)),
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() else 0.0,
    )
    entry: dict[str, Any] = {
        "name": cname,
        "label": spec["label"],
        "freeze_connectome": bool(spec["freeze_connectome"]),
        "trainable_params": int(ckpt_data.get("trainable_params", 0)),
        "lora_params": int(ckpt_data.get("lora_params", 0)),
        "loop_start": int(model.loop_start),
        "loop_end": int(model.loop_end),
        "looped_weight_fraction": float(model.looped_weight_fraction),
        "best_step": int(ckpt_data.get("best_step", 0)),
        "best_val_p3": float(ckpt_data.get("best_val_p3", 0.0)),
        "train_time_sec": float(ckpt_data.get("train_time_sec", 0.0)),
        "peak_vram_mb": peak_vram,
        "loop_gates_tanh": [float(x) for x in torch.tanh(model.loop_gates.detach().cpu()).tolist()],
        "core_td_gates_tanh": [float(x) for x in torch.tanh(model.core_td_gates.detach().cpu()).tolist()],
        "val_curve": ckpt_data.get("val_curve", []),
        "passes": passes_eval,
        "pass_6_wiki_ppl": float(pass6_wiki),
        "core_flips": core_flips,
        "ood_passes": ood_passes,
        "core_td_lesion": core_td_lesion,
        "tok_per_sec_by_pass": toks_by_pass,
        "adaptive_early_exit": adaptive_sweep,
        "stability_100_stateless": stab_stateless,
        "stability_100_stateful": stab_stateful,
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    p_macros = [passes_eval[f"pass_{p}"]["macro_avg"] * 100.0 for p in (1, 2, 3, 4)]
    p_arcc = [passes_eval[f"pass_{p}"]["scores"]["arc_challenge"] * 100.0 for p in (1, 2, 3, 4)]
    les_p3 = core_td_lesion["pass_3"]["macro_avg"] * 100.0
    print(
        f"-> {cname}: best@{entry['best_step']} | Macro P1..P4={[round(v, 2) for v in p_macros]}% "
        f"| Stateful P3={passes_eval['pass_3_stateful']['macro_avg']*100:.2f}% "
        f"| ARC-C P1..P4={[round(v, 1) for v in p_arcc]}% "
        f"| Core-TD Lesion P3={les_p3:.2f}% (delta={p_macros[2]-les_p3:+.2f}%) "
        f"| WikiPPL P1/P3/P6={passes_eval['pass_1']['wiki_test_ppl']:.2f}/"
        f"{passes_eval['pass_3']['wiki_test_ppl']:.2f}/{pass6_wiki:.2f} "
        f"| tok/s={int(toks_by_pass['1'])}/{int(toks_by_pass['2'])}/{int(toks_by_pass['3'])}",
        flush=True,
    )
    return entry


def make_combined_plots(
    results: dict[str, Any],
    connectome_refs: dict[str, Any],
    reasoning_refs: dict[str, Any],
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
    cols = {
        "combined_locked_p1": "#d62728",
        "combined_coadapt": "#1f77b4",
    }

    locked = results["conditions"].get("combined_locked_p1")
    coad = results["conditions"].get("combined_coadapt")

    # --- Plot 1: Accuracy Progression & Adaptive Compute Pareto ---
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2))
    for metric_key, ylabel, ax in [
        ("macro_avg", "6-Task Core Macro Avg (%)", axes[0]),
        ("arc_challenge", "ARC-Challenge Accuracy (%)", axes[1]),
    ]:
        y_vals = []
        if "connectome_all2all_bidir" in connectome_refs:
            ca = connectome_refs["connectome_all2all_bidir"]
            cx = [1.0 + (p - 1) * 1.0 for p in (1, 2, 3, 4)]
            cy = [
                (ca["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else ca["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in (1, 2, 3, 4)
            ]
            y_vals.extend(cy)
            ax.plot(cx[:2], cy[:2], "--s", color="#7f7f7f", linewidth=1.5, markersize=5.5, label="Warm-Start: 30L All-to-All Connectome")

        if "reasoning_refine_lora_mesh" in reasoning_refs:
            rl = reasoning_refs["reasoning_refine_lora_mesh"]
            rx = [1.0 + rl["looped_weight_fraction"] * (p - 1) for p in (1, 2, 3, 4)]
            ry = [
                (rl["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else rl["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in (1, 2, 3, 4)
            ]
            y_vals.extend(ry)
            ax.plot(rx, ry, "-.^", color="#2ca02c", linewidth=1.6, markersize=5.5, label="Prior: Scattered Refine LoRA + Mesh")

        by_c: dict[str, tuple[list[float], list[float]]] = {}
        for cname, cond in results["conditions"].items():
            col = cols[cname]
            frac = cond["looped_weight_fraction"]
            xs = [1.0 + frac * (p - 1) for p in (1, 2, 3, 4)]
            ys = [
                (cond["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else cond["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in (1, 2, 3, 4)
            ]
            by_c[cname] = (xs, ys)
            y_vals.extend(ys)
            short = "Combined Locked-P1" if cname == "combined_locked_p1" else "Combined Co-Adapt"
            ax.plot(xs, ys, "-o", color=col, linewidth=2.3, markersize=6.8, label=short, zorder=6)

            sw2 = cond.get("adaptive_early_exit", {}).get("route_to_pass_2", [])
            if sw2:
                sx = [pt["compute_mult"] for pt in sw2]
                sy = [(pt["macro_avg"] if metric_key == "macro_avg" else pt["arc_challenge"]) * 100.0 for pt in sw2]
                y_vals.extend(sy)
                ax.plot(sx, sy, ":", color=col, linewidth=1.6, alpha=0.85, label=f"{short} Adaptive P1->P2")

        if locked and coad:
            xs_l, ys_l = by_c["combined_locked_p1"]
            xs_c, ys_c = by_c["combined_coadapt"]
            for idx_p, (xi, yl, yc) in enumerate(zip(xs_l, ys_l, ys_c)):
                dyl, dyc = (9, -14) if yl >= yc else (-14, 9)
                ax.annotate(f"P{idx_p+1}:{yl:.1f}", (xi, yl), textcoords="offset points", xytext=(0, dyl), ha="center", fontsize=8, color=cols["combined_locked_p1"], fontweight="bold")
                ax.annotate(f"P{idx_p+1}:{yc:.1f}", (xi, yc), textcoords="offset points", xytext=(0, dyc), ha="center", fontsize=8, color=cols["combined_coadapt"], fontweight="bold")

        ax.set_xlabel("Relative Compute Multiplier (1.00× = Single Pass)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs Compute Budget")
        if y_vals:
            yr = max(y_vals) - min(y_vals)
            pad = max(0.8, 0.18 * yr)
            ax.set_ylim(min(y_vals) - pad, max(y_vals) + pad)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, framealpha=0.95, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Combined 30L All-to-All Connectome + L11–L18 Pass-2/3 LoRA: Core Accuracy & Pareto", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    fig.savefig(out_dir / "combined_accuracy_and_pareto.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: Unseen OOD & Self-Correction Flips ---
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.4))
    ax_ood, ax_flip = axes

    ood_cats = ["BoolQ P1", "BoolQ P3", "Winogrande P1", "Winogrande P3"]
    bx = np.arange(len(ood_cats))
    ca_ood = connectome_refs.get("connectome_all2all_bidir", {}).get("ood_passes", {})
    series = []
    if ca_ood:
        series.append((
            "Warm-Start Connectome",
            [
                ca_ood["boolq"]["acc_by_pass"]["1"] * 100.0,
                ca_ood["boolq"]["acc_by_pass"]["3"] * 100.0,
                ca_ood["winogrande"]["acc_by_pass"]["1"] * 100.0,
                ca_ood["winogrande"]["acc_by_pass"]["3"] * 100.0,
            ],
            "#7f7f7f",
        ))
    for cname in ("combined_locked_p1", "combined_coadapt"):
        cond = results["conditions"].get(cname)
        if not cond:
            continue
        op = cond["ood_passes"]
        short = "Combined Locked-P1" if cname == "combined_locked_p1" else "Combined Co-Adapt"
        series.append((
            short,
            [
                op["boolq"]["acc_by_pass"]["1"] * 100.0,
                op["boolq"]["acc_by_pass"]["3"] * 100.0,
                op["winogrande"]["acc_by_pass"]["1"] * 100.0,
                op["winogrande"]["acc_by_pass"]["3"] * 100.0,
            ],
            cols[cname],
        ))

    w = 0.24
    all_ood = []
    for idx_s, (lbl, vec, col) in enumerate(series):
        all_ood.extend(vec)
        bars = ax_ood.bar(bx + (idx_s - (len(series) - 1) / 2.0) * w, vec, width=w, color=col, alpha=0.88, label=lbl)
        ax_ood.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, rotation=35)
    ax_ood.set_xticks(bx)
    ax_ood.set_xticklabels(ood_cats)
    ax_ood.set_ylabel("Zero-Shot Accuracy (%)")
    ax_ood.set_title("Strictly Unseen OOD (BoolQ & Winogrande)")
    if all_ood:
        ax_ood.set_ylim(max(0.0, min(all_ood) - 4.0), max(all_ood) + 9.0)
    ax_ood.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, framealpha=0.95, fontsize=8)

    flip_ds = ["ARC-C", "OBQA", "BoolQ", "Winogrande"]
    fx = np.arange(len(flip_ds))
    w_f = 0.34
    for idx_c, cname in enumerate(("combined_locked_p1", "combined_coadapt")):
        cond = results["conditions"].get(cname)
        if not cond:
            continue
        col = cols[cname]
        short = "Locked-P1" if cname == "combined_locked_p1" else "Co-Adapt"
        f_dicts = [
            cond["core_flips"]["arc_challenge"]["flips"]["p1_to_p3"],
            cond["core_flips"]["openbookqa"]["flips"]["p1_to_p3"],
            cond["ood_passes"]["boolq"]["flips"]["p1_to_p3"],
            cond["ood_passes"]["winogrande"]["flips"]["p1_to_p3"],
        ]
        w2r = [d["wrong_to_right"] for d in f_dicts]
        neg_r2w = [-d["right_to_wrong"] for d in f_dicts]
        off = (idx_c - 0.5) * w_f
        b_up = ax_flip.bar(fx + off, w2r, width=w_f, color=col, alpha=0.9, label=f"{short}: Wrong->Right (+)")
        b_dn = ax_flip.bar(fx + off, neg_r2w, width=w_f, color=col, alpha=0.38, hatch="//", label=f"{short}: Right->Wrong (-)")
        ax_flip.bar_label(b_up, padding=2, fontsize=8)
        ax_flip.bar_label(b_dn, padding=2, fontsize=8)
    ax_flip.axhline(0.0, color="black", linewidth=1.0)
    ax_flip.set_xticks(fx)
    ax_flip.set_xticklabels(flip_ds)
    ax_flip.set_ylabel("Answer Flips (Pass 1 -> Pass 3)")
    ax_flip.set_title("Pass-1 -> Pass-3 Self-Correction vs Regression Flips")
    y_lo, y_hi = ax_flip.get_ylim()
    ax_flip.set_ylim(min(y_lo - 5, -10), max(y_hi + 8, 16))
    ax_flip.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, framealpha=0.95, fontsize=8)

    fig.suptitle("Combined Architecture: OOD Generalization & Loop Self-Correction Flips", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_dir / "combined_ood_and_flips.png", dpi=160)
    plt.close(fig)

    # --- Plot 3: Validation Convergence, WikiPPL P1..P6, and 100-Loop Stability ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    ax_val, ax_ppl, ax_dyn = axes

    val_vals = []
    for cname, cond in results["conditions"].items():
        col = cols[cname]
        short = "Locked-P1" if cname == "combined_locked_p1" else "Co-Adapt"
        vc = cond["val_curve"]
        st = [pt["step"] for pt in vc]
        p1 = [pt["acc_by_pass"]["1"] * 100.0 for pt in vc]
        p3 = [pt["acc_by_pass"][str(results["train_loops"])] * 100.0 for pt in vc]
        val_vals.extend(p1 + p3)
        ax_val.plot(st, p1, "--", color=col, alpha=0.65, linewidth=1.4, label=f"{short} P1")
        ax_val.plot(st, p3, "-o", color=col, markersize=4.5, linewidth=2.0, label=f"{short} P3")
        ax_val.scatter([cond["best_step"]], [cond["best_val_p3"] * 100.0], s=85, color=col, edgecolor="black", zorder=7)
    ax_val.set_xlabel("Reasoning Step")
    ax_val.set_ylabel("Validation Mix Accuracy (%)")
    ax_val.set_title("Validation Accuracy (150 Unseen Val Items)")
    if val_vals:
        ax_val.set_ylim(min(val_vals) - 2.0, max(val_vals) + 3.2)
    ax_val.legend(loc="best", framealpha=0.92)

    px = np.arange(5)
    p_lbls = ["P1", "P2", "P3", "P4", "P6"]
    ppl_vals = []
    for cname, cond in results["conditions"].items():
        col = cols[cname]
        short = "Locked-P1" if cname == "combined_locked_p1" else "Co-Adapt"
        ppls = [cond["passes"][f"pass_{p}"]["wiki_test_ppl"] for p in (1, 2, 3, 4)] + [cond["pass_6_wiki_ppl"]]
        ppl_vals.extend(ppls)
        ax_ppl.plot(px, ppls, "-o", color=col, linewidth=2.1, markersize=6, label=short)
        for xi, yi in zip(px, ppls):
            dy = 9 if short == "Locked-P1" else -14
            ax_ppl.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8, color=col, fontweight="bold")
    ax_ppl.set_xticks(px)
    ax_ppl.set_xticklabels(p_lbls)
    ax_ppl.set_ylabel("WikiText-2 Test PPL (lower = better)")
    ax_ppl.set_title("WikiPPL Retention Across Passes 1..6")
    if ppl_vals:
        ax_ppl.set_ylim(min(ppl_vals) - 0.35, max(ppl_vals) + 0.35)
    ax_ppl.legend(loc="best", framealpha=0.92)

    for cname, cond in results["conditions"].items():
        col = cols[cname]
        short = "Locked-P1" if cname == "combined_locked_p1" else "Co-Adapt"
        d_sl = cond["stability_100_stateless"]["curves"]["rel_step_delta"]
        d_sf = cond["stability_100_stateful"]["curves"]["rel_step_delta"]
        lx = np.arange(1, len(d_sl) + 1)
        ax_dyn.plot(lx, d_sl, "-", color=col, linewidth=1.8, label=f"{short} (stateless)")
        ax_dyn.plot(lx, d_sf, "--", color=col, linewidth=1.4, alpha=0.75, label=f"{short} (stateful)")
    ax_dyn.set_xscale("log")
    ax_dyn.set_xlabel("Loop Pass Index (1..100, log scale)")
    ax_dyn.set_ylabel("Relative Step Delta")
    ax_dyn.set_title("100-Loop Middle-Core Stability")
    ax_dyn.legend(loc="upper right", framealpha=0.92)

    fig.suptitle("Combined Architecture: Convergence, WikiPPL & 100-Loop Stability", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "combined_convergence_ppl_and_100loop.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined 30L Connectome + Pass-2/3 LoRA benchmark")
    parser.add_argument("--ckpt-dir", default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", default="results_combined")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--train-loops", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=707)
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
    print(f"Running Combined Connectome + Pass-2/3 LoRA Benchmark on {device} ({gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, _, _ = prepare_training_data(tokenizer)
    train_pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=50)
    core_benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)

    train_schedule = _build_step_schedule(
        train_pools["mc_pools"],
        train_pools["gsm8k_train"],
        wiki_chunks["train"],
        steps=args.steps,
        seed=args.seed,
    )

    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "steps": int(args.steps),
        "train_loops": int(args.train_loops),
        "lora_rank": int(args.lora_rank),
        "lora_active_from_pass": 2,
        "seed": int(args.seed),
        "conditions": {},
    }

    for spec in COMBINED_CONDITIONS:
        ckpt_data = _train_or_load_combined(
            spec,
            ckpt_dir,
            train_schedule,
            wiki_chunks["train"],
            val_items,
            tokenizer,
            args,
            device,
        )
        results["conditions"][spec["name"]] = _evaluate_combined(
            spec,
            ckpt_data,
            ckpt_dir,
            core_benchmarks,
            ood_benchmarks,
            wiki_chunks,
            tokenizer,
            args,
            device,
        )

    connectome_refs: dict[str, Any] = {}
    c_path = root / "results_connectome" / "summary_connectome.json"
    if c_path.exists():
        connectome_refs = json.loads(c_path.read_text()).get("conditions", {})

    reasoning_refs: dict[str, Any] = {}
    r_path = root / "results_reasoning_loop" / "summary_reasoning_loop.json"
    if r_path.exists():
        reasoning_refs = json.loads(r_path.read_text()).get("conditions", {})

    make_combined_plots(results, connectome_refs, reasoning_refs, out_dir)
    (out_dir / "summary_combined.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved Combined Connectome + LoRA summary and 3 plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
