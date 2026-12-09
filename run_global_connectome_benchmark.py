"""Global 30-layer all-to-all vs 15%-sparse bidirectional biological connectome benchmark.

Stage 1 (600 steps, 2 passes): Warm up all-to-all bottom-up, lateral, and top-down
  (`L29..0 -> L0..28`) communication on a 50/50 QA + WikiText-2 mix.
Stage 2 (500 steps, 3 passes): Contrastive multiple-choice self-correction + GSM8K CoT
  reasoning + WikiText-2 anchor with strict train/validation/test separation.
Evaluation: 6 held-out core benchmarks (P1..P4, Stateful P3, P6 WikiPPL), unseen OOD
  (BoolQ, Winogrande), self-correction flips, causal top-down lesion (`disable_top_down=True`),
  30x30 learned wiring topology, token-layer rasters, cross-layer synchrony, and 100-loop dynamics.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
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
from run_looped_bridge_benchmark import _prepare_fresh_batches
from run_middle_loop_benchmark import eval_mid_val_ppls, eval_mid_wiki_ppl, evaluate_mid_pass_suite
from run_reasoning_loop_benchmark import _anchor_wiki_loss, _build_step_schedule
from run_smartness_benchmark import (
    BATCH_SIZE,
    GRAD_ACCUM,
    MODEL_ID,
    _compute_nll_loss,
    benchmark_throughput,
    load_heldout_benchmarks,
)


CONNECTOME_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "connectome_all2all_bidir",
        "label": "30L All-to-All Bidirectional Connectome (100%)",
        "sparsity_p": 1.0,
    },
    {
        "name": "connectome_sparse15_bidir",
        "label": "30L Sparse-15% Bidirectional Connectome (15%)",
        "sparsity_p": 0.15,
    },
]


def _cosine_warmup_lambda(max_steps: int, warmup: int, min_lr_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, max_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_fn


def _build_connectome(
    sparsity_p: float,
    nodes_per_layer: int,
    device: torch.device,
) -> GlobalConnectomePulseLLM:
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    conn = GlobalConnectomePulseLLM(
        base_model=base_model,
        nodes_per_layer=nodes_per_layer,
        sparsity_p=sparsity_p,
        excitatory_ratio=0.8,
        inhib_gain=1.2,
        n_delays=4,
        max_train_passes=3,
        seed=42,
        gate_init=1.0,
        use_triton=True,
    ).to(device)
    return conn


def _train_or_load_connectome(
    spec: dict[str, Any],
    ckpt_dir: Path,
    wiki_chunks: dict[str, torch.Tensor],
    qa_chunks: torch.Tensor,
    val_mix_chunks: torch.Tensor,
    stage1_batches: list[tuple[str, torch.Tensor]],
    stage2_schedule: list[dict[str, Any]],
    val_items: list[dict[str, object]],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    ckpt_path = ckpt_dir / f"{cname}.pt"
    if ckpt_path.exists() and not args.force_retrain:
        print(f"Loading cached connectome checkpoint {ckpt_path}...", flush=True)
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)

    torch.manual_seed(args.seed)
    conn = _build_connectome(spec["sparsity_p"], args.nodes_per_layer, device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    trainable_params = conn.trainable_parameter_count()
    active_synapses = conn.active_synapse_count()
    params = [p for p in conn.parameters() if p.requires_grad]

    # --- Stage 1: General Bi-Directional Pretraining (2 global passes) ---
    p0_s1 = eval_mid_val_ppls(conn, val_mix_chunks[:, :192], device, n_loops=2)  # type: ignore[arg-type]
    stage1_curve: list[dict[str, Any]] = [
        {"step": 0, "val_ppl_by_pass": [float(x) for x in p0_s1]}
    ]
    opt1 = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.01)
    sched1 = torch.optim.lr_scheduler.LambdaLR(
        opt1, _cosine_warmup_lambda(args.stage1_steps, warmup=40, min_lr_ratio=0.10)
    )

    print(
        f"\n=== [{cname}] Stage 1 ({args.stage1_steps}st, 2 passes) | nodes={conn.total_nodes} "
        f"| active_synapses={active_synapses:,} | trainable={trainable_params:,} "
        f"| init P1/P2 val_ppl={[round(x, 2) for x in p0_s1]} ===",
        flush=True,
    )
    t0 = time.time()
    for step_idx in range(args.stage1_steps):
        conn.train()
        opt1.zero_grad()
        loss_val = 0.0
        for micro in range(GRAD_ACCUM):
            src_name, idx = stage1_batches[step_idx * GRAD_ACCUM + micro]
            pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
            batch = pool[idx, :192].to(device)
            l_map = conn.forward_passes(
                batch,
                n_loops=2,
                detach_between_loops=False,
                carry_pulse_state=False,
                readout_passes=(1, 2),
            )
            loss = (
                0.25 * _compute_nll_loss(l_map[1], batch)
                + 0.75 * _compute_nll_loss(l_map[2], batch)
            ) / float(GRAD_ACCUM)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite Stage 1 loss in {cname} step {step_idx + 1}")
            loss.backward()
            loss_val += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt1.step()
        sched1.step()

        done = step_idx + 1
        if done % 200 == 0 or done == args.stage1_steps:
            vp = eval_mid_val_ppls(conn, val_mix_chunks[:, :192], device, n_loops=2)  # type: ignore[arg-type]
            stage1_curve.append({"step": done, "val_ppl_by_pass": [float(x) for x in vp]})
            print(
                f"  [{cname} S1] step {done:4d}/{args.stage1_steps} | loss={loss_val:.4f} "
                f"| val_ppl P1/P2={[round(x, 2) for x in vp]} | {time.time() - t0:.1f}s",
                flush=True,
            )

    del opt1, sched1

    # --- Stage 2: Contrastive MC Self-Correction + GSM8K CoT (3 global passes) ---
    v0_s2 = eval_reasoning_val_and_flips(conn, val_items, tokenizer, device, n_loops=3)
    best_p3 = float(v0_s2["acc_by_pass"]["3"])
    best_step = 0
    best_adapter_state = copy.deepcopy(conn.adapter_state_dict())
    stage2_curve: list[dict[str, Any]] = [{"step": 0, **v0_s2}]

    opt2 = torch.optim.AdamW(params, lr=8e-4, weight_decay=0.01)
    sched2 = torch.optim.lr_scheduler.LambdaLR(
        opt2, _cosine_warmup_lambda(args.stage2_steps, warmup=30, min_lr_ratio=0.10)
    )
    norm_denom = 1.75

    print(
        f"\n=== [{cname}] Stage 2 ({args.stage2_steps}st, 3 passes reasoning) | "
        f"init val P1/P2/P3={[round(v0_s2['acc_by_pass'][str(p)]*100, 1) for p in (1,2,3)]}% ===",
        flush=True,
    )

    def _save_ckpt(elapsed_s: float, peak_mb: float) -> None:
        torch.save(
            {
                "name": cname,
                "label": spec["label"],
                "sparsity_p": float(spec["sparsity_p"]),
                "nodes_per_layer": int(args.nodes_per_layer),
                "total_nodes": int(conn.total_nodes),
                "active_synapses": int(active_synapses),
                "trainable_params": int(trainable_params),
                "best_step": int(best_step),
                "best_val_p3": float(best_p3),
                "stage1_curve": stage1_curve,
                "stage2_curve": stage2_curve,
                "train_time_sec": float(elapsed_s),
                "peak_vram_mb": float(peak_mb),
                "adapter_state": best_adapter_state,
            },
            ckpt_path,
        )

    t1 = time.time()
    for step_idx in range(args.stage2_steps):
        conn.train()
        opt2.zero_grad()
        pack = stage2_schedule[step_idx]
        total_loss_val = 0.0

        for mc_item in pack["mc"]:
            inp, p_len, c_lens = encode_mc_item(tokenizer, mc_item, max_len=144)
            inp = inp.to(device)
            mc_loss, _ = compute_reasoning_mc_loss(
                conn, inp, p_len, c_lens, gold=int(mc_item["gold"]), train_loops=3
            )
            sc = (0.50 / norm_denom) * mc_loss
            if not torch.isfinite(sc):
                raise FloatingPointError(f"Non-finite MC loss in {cname} S2 step {step_idx + 1}")
            sc.backward()
            total_loss_val += float(sc.detach().item())

        cot_ids, cot_attn, cot_mask = build_cot_batch(tokenizer, pack["gsm"], max_len=192)
        cot_loss = compute_cot_sft_loss(
            conn,
            cot_ids.to(device),
            cot_mask.to(device),
            train_loops=3,
            attention_mask=cot_attn.to(device),
        )
        sc_cot = (0.50 / norm_denom) * cot_loss
        if not torch.isfinite(sc_cot):
            raise FloatingPointError(f"Non-finite CoT loss in {cname} S2 step {step_idx + 1}")
        sc_cot.backward()
        total_loss_val += float(sc_cot.detach().item())

        wiki_batch = wiki_chunks["train"][pack["wiki_idx"], :192].to(device)
        w_loss = _anchor_wiki_loss(conn, wiki_batch, train_loops=3)
        sc_w = (0.25 / norm_denom) * w_loss
        if not torch.isfinite(sc_w):
            raise FloatingPointError(f"Non-finite Wiki loss in {cname} S2 step {step_idx + 1}")
        sc_w.backward()
        total_loss_val += float(sc_w.detach().item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt2.step()
        sched2.step()

        done = step_idx + 1
        if done % 100 == 0 or done == args.stage2_steps:
            vs = eval_reasoning_val_and_flips(conn, val_items, tokenizer, device, n_loops=3)
            stage2_curve.append({"step": done, **vs})
            p3_acc = float(vs["acc_by_pass"]["3"])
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
                best_adapter_state = copy.deepcopy(conn.adapter_state_dict())
                _save_ckpt(elapsed_now, peak_now)
                tag = "*NEW BEST*"
            f3 = vs["flips"]["p1_to_p3"]
            print(
                f"  [{cname} S2] step {done:4d}/{args.stage2_steps} | loss={total_loss_val:.4f} "
                f"| val P1/P2/P3={[round(vs['acc_by_pass'][str(p)]*100, 1) for p in (1,2,3)]}% "
                f"| flips 1->3: +{f3['wrong_to_right']}/-{f3['right_to_wrong']} (net {f3['net_gain']:+d}) "
                f"| best={best_p3*100:.2f}%@{best_step} ({tag}) | {time.time() - t1:.1f}s",
                flush=True,
            )

    elapsed_total = time.time() - t0
    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if torch.cuda.is_available()
        else 0.0
    )
    _save_ckpt(elapsed_total, peak_vram)

    del opt2, sched2, params, conn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return torch.load(ckpt_path, map_location="cpu", weights_only=True)


def _evaluate_connectome(
    spec: dict[str, Any],
    ckpt_data: dict[str, Any],
    core_benchmarks: dict[str, list[dict[str, object]]],
    ood_benchmarks: dict[str, list[dict[str, object]]],
    wiki_chunks: dict[str, torch.Tensor],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    conn = _build_connectome(spec["sparsity_p"], args.nodes_per_layer, device)
    conn.load_adapter_state_dict(ckpt_data["adapter_state"], device=device)
    conn.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Core 6 benchmarks (Passes 1..4 + Stateful P3 + P6 WikiPPL)
    passes_eval: dict[str, Any] = {}
    for p_num in (1, 2, 3, 4):
        passes_eval[f"pass_{p_num}"] = evaluate_mid_pass_suite(
            conn,  # type: ignore[arg-type]
            core_benchmarks,
            wiki_chunks["test"],
            tokenizer,
            device,
            n_loops=p_num,
            carry_pulse_state=False,
            collect_stats=True,
        )
    passes_eval["pass_3_stateful"] = evaluate_mid_pass_suite(
        conn,  # type: ignore[arg-type]
        core_benchmarks,
        wiki_chunks["test"],
        tokenizer,
        device,
        n_loops=3,
        carry_pulse_state=True,
        collect_stats=True,
    )
    conn.eval_carry_state = False
    conn.eval_disable_top_down = False
    pass6_wiki = eval_mid_wiki_ppl(conn, wiki_chunks["test"], device, n_loops=6)  # type: ignore[arg-type]

    # 2. Flips & OOD
    core_flips: dict[str, Any] = {}
    for k in ("arc_challenge", "openbookqa"):
        core_flips[k] = eval_reasoning_val_and_flips(
            conn, core_benchmarks[k], tokenizer, device, n_loops=4, carry_pulse_state=False
        )
    ood_passes: dict[str, Any] = {}
    for ok, o_items in ood_benchmarks.items():
        ood_passes[ok] = eval_reasoning_val_and_flips(
            conn, o_items, tokenizer, device, n_loops=4, carry_pulse_state=False
        )
        ood_passes[f"{ok}_stateful_p3"] = eval_reasoning_val_and_flips(
            conn, o_items, tokenizer, device, n_loops=3, carry_pulse_state=True
        )

    # 3. Causal Top-Down Lesion Test (disable L_high -> L_low top-down fibers on P2 & P3)
    conn.eval_disable_top_down = True
    top_down_lesion: dict[str, Any] = {"core": {}, "ood": {}}
    for p_num in (2, 3):
        top_down_lesion["core"][f"pass_{p_num}"] = evaluate_mid_pass_suite(
            conn,  # type: ignore[arg-type]
            core_benchmarks,
            wiki_chunks["test"],
            tokenizer,
            device,
            n_loops=p_num,
            carry_pulse_state=False,
            collect_stats=False,
        )
    for ok, o_items in ood_benchmarks.items():
        top_down_lesion["ood"][ok] = eval_reasoning_val_and_flips(
            conn, o_items, tokenizer, device, n_loops=3, carry_pulse_state=False
        )
    conn.eval_disable_top_down = False

    # 4. Throughput across passes
    toks_by_pass: dict[str, float] = {}
    for p_num in (1, 2, 3):
        conn.eval_loops = p_num
        conn.eval_carry_state = False
        conn.eval_disable_top_down = False
        toks_by_pass[str(p_num)] = float(benchmark_throughput(conn, wiki_chunks["test"], device))

    # 5. Connectome topology + 100-loop global dynamics & rasters
    topology = conn.analyze_connectome()
    prompt_ids = torch.tensor(
        tokenizer.encode(PROMPTS["science"], add_special_tokens=False)[:24],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    dyn_stateless = conn.probe_connectome_dynamics(
        tokenizer, prompt_ids, n_passes=100, carry_pulse_state=False
    )
    dyn_stateful = conn.probe_connectome_dynamics(
        tokenizer, prompt_ids, n_passes=100, carry_pulse_state=True
    )

    peak_vram = max(
        float(ckpt_data.get("peak_vram_mb", 0.0)),
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() else 0.0,
    )

    entry: dict[str, Any] = {
        "name": cname,
        "label": spec["label"],
        "sparsity_p": float(spec["sparsity_p"]),
        "total_nodes": int(ckpt_data.get("total_nodes", conn.total_nodes)),
        "active_synapses": int(ckpt_data.get("active_synapses", conn.active_synapse_count())),
        "trainable_params": int(ckpt_data.get("trainable_params", conn.trainable_parameter_count())),
        "best_step": int(ckpt_data.get("best_step", 0)),
        "best_val_p3": float(ckpt_data.get("best_val_p3", 0.0)),
        "train_time_sec": float(ckpt_data.get("train_time_sec", 0.0)),
        "peak_vram_mb": peak_vram,
        "stage1_curve": ckpt_data.get("stage1_curve", []),
        "stage2_curve": ckpt_data.get("stage2_curve", []),
        "passes": passes_eval,
        "pass_6_wiki_ppl": float(pass6_wiki),
        "core_flips": core_flips,
        "ood_passes": ood_passes,
        "top_down_lesion": top_down_lesion,
        "tok_per_sec_by_pass": toks_by_pass,
        "topology": topology,
        "dynamics_100_stateless": dyn_stateless,
        "dynamics_100_stateful": dyn_stateful,
    }

    del conn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    p_macros = [passes_eval[f"pass_{p}"]["macro_avg"] * 100.0 for p in (1, 2, 3, 4)]
    les_p3 = top_down_lesion["core"]["pass_3"]["macro_avg"] * 100.0
    print(
        f"-> {cname}: best@{entry['best_step']} | Macro P1..P4={[round(v, 2) for v in p_macros]}% "
        f"| Stateful P3={passes_eval['pass_3_stateful']['macro_avg']*100:.2f}% "
        f"| TD-Lesion P3={les_p3:.2f}% (delta={p_macros[2]-les_p3:+.2f}%) "
        f"| BU/Lat/TD={topology['bu_share']*100:.1f}/{topology['lat_share']*100:.1f}/{topology['td_share']*100:.1f}% "
        f"| tok/s={int(toks_by_pass['1'])}/{int(toks_by_pass['2'])}/{int(toks_by_pass['3'])}",
        flush=True,
    )
    return entry


def make_connectome_plots(
    results: dict[str, Any],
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
        "connectome_all2all_bidir": "#d62728",
        "connectome_sparse15_bidir": "#1f77b4",
    }

    all_c = results["conditions"].get("connectome_all2all_bidir")
    sp_c = results["conditions"].get("connectome_sparse15_bidir")

    # --- Plot 1: 30x30 Learned Connectome Wiring Map & Directional Profile ---
    if all_c and sp_c:
        fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))
        mat_all = np.asarray(all_c["topology"]["layer_abs_matrix"], dtype=np.float64) * 1e3
        mat_sgn = np.asarray(all_c["topology"]["layer_signed_matrix"], dtype=np.float64) * 1e3
        vmax_abs = float(np.max(mat_all)) if mat_all.size else 1.0
        vmax_sgn = float(np.max(np.abs(mat_sgn))) if mat_sgn.size else 1.0

        im0 = axes[0].imshow(mat_all, cmap="magma", origin="lower", vmin=0.0, vmax=vmax_abs)
        axes[0].plot([0, 29], [0, 29], "--", color="cyan", linewidth=1.1, alpha=0.8)
        axes[0].set_xlabel("Source Layer (0..29)")
        axes[0].set_ylabel("Destination Layer (0..29)")
        axes[0].set_title("All-to-All |W| Coupling (×1e-3)\n(Upper Tri = Top-Down, Lower = Bottom-Up)")
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(mat_sgn, cmap="RdBu_r", origin="lower", vmin=-vmax_sgn, vmax=vmax_sgn)
        axes[1].plot([0, 29], [0, 29], "--", color="black", linewidth=1.0, alpha=0.6)
        axes[1].set_xlabel("Source Layer (0..29)")
        axes[1].set_ylabel("Destination Layer (0..29)")
        axes[1].set_title("Signed E/I Balance (×1e-3)\n(+Red Net Excitatory / -Blue Inhibitory)")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        layers_x = np.arange(len(all_c["topology"]["per_layer_in_td"]))
        axes[2].plot(layers_x, np.asarray(all_c["topology"]["per_layer_in_td"]) * 1e3, "-o", markersize=3.5, color=cols["connectome_all2all_bidir"], label="All-to-All In-TopDown")
        axes[2].plot(layers_x, np.asarray(all_c["topology"]["per_layer_in_bu"]) * 1e3, "--", color=cols["connectome_all2all_bidir"], alpha=0.75, label="All-to-All In-BottomUp")
        axes[2].plot(layers_x, np.asarray(sp_c["topology"]["per_layer_in_td"]) * 1e3, "-s", markersize=3.5, color=cols["connectome_sparse15_bidir"], label="Sparse-15% In-TopDown")
        axes[2].plot(layers_x, np.asarray(sp_c["topology"]["per_layer_in_bu"]) * 1e3, "--", color=cols["connectome_sparse15_bidir"], alpha=0.75, label="Sparse-15% In-BottomUp")
        axes[2].set_xlabel("Destination Layer Index (L0..L29)")
        axes[2].set_ylabel("Summed Coupling (×1e-3)")
        axes[2].set_title("Per-Layer Bottom-Up vs Top-Down Drive")
        axes[2].legend(loc="best", fontsize=8, framealpha=0.92)

        fig.suptitle("Learned 30×30 Inter-Layer Biological Connectome Topology", fontsize=12.5, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_dir / "connectome_30x30_wiring_map.png", dpi=160)
        plt.close(fig)

    # --- Plot 2: Accuracy Progression + Causal Top-Down Lesion ---
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.2))
    xs = [1, 2, 3, 4]
    for metric_key, ylabel, ax in [
        ("macro_avg", "6-Task Core Macro Avg (%)", axes[0]),
        ("arc_challenge", "ARC-Challenge Accuracy (%)", axes[1]),
    ]:
        y_vals = []
        if "reasoning_v2_mesh" in reasoning_refs:
            rv = reasoning_refs["reasoning_v2_mesh"]
            ry = [
                (rv["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else rv["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in xs
            ]
            y_vals.extend(ry)
            ax.plot(xs, ry, ":", color="#2ca02c", linewidth=1.6, marker="^", markersize=5, label="Prior Reasoning v2 Mesh (Mid-Core only)")

        by_c: dict[str, list[float]] = {}
        for cname, cond in results["conditions"].items():
            col = cols[cname]
            short = "All-to-All (100%)" if "all2all" in cname else "Sparse (15%)"
            cy = [
                (cond["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else cond["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in xs
            ]
            by_c[cname] = cy
            y_vals.extend(cy)
            ax.plot(xs, cy, "-o", color=col, linewidth=2.2, markersize=6.5, label=f"{short} Full Bidir", zorder=6)

            les = cond["top_down_lesion"]["core"]
            lx = [1, 2, 3]
            ly = [cy[0]] + [
                (les[f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else les[f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in (2, 3)
            ]
            y_vals.extend(ly)
            ax.plot(lx, ly, "--x", color=col, linewidth=1.5, markersize=6, alpha=0.8, label=f"{short} Top-Down Lesioned")

        if all_c and sp_c:
            a_vals = by_c["connectome_all2all_bidir"]
            s_vals = by_c["connectome_sparse15_bidir"]
            for idx_p, xi in enumerate(xs):
                ya, ys = a_vals[idx_p], s_vals[idx_p]
                if metric_key == "arc_challenge" and idx_p == 3:
                    dya, dys = 9, 9
                else:
                    dya, dys = (9, -14) if ya >= ys else (-14, 9)
                ax.annotate(f"{ya:.1f}", (xi, ya), textcoords="offset points", xytext=(0, dya), ha="center", fontsize=8.5, color=cols["connectome_all2all_bidir"], fontweight="bold")
                ax.annotate(f"{ys:.1f}", (xi, ys), textcoords="offset points", xytext=(0, dys), ha="center", fontsize=8.5, color=cols["connectome_sparse15_bidir"], fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels(["Pass 1", "Pass 2", "Pass 3", "Pass 4"])
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}: Full Bidirectional vs Top-Down Lesion")
        if y_vals:
            yr = max(y_vals) - min(y_vals)
            pad = max(0.8, 0.18 * yr)
            ax.set_ylim(min(y_vals) - pad, max(y_vals) + pad)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, framealpha=0.95, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("30-Layer Connectome Performance & Causal Top-Down Lesion Test", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    fig.savefig(out_dir / "connectome_accuracy_and_lesion.png", dpi=160)
    plt.close(fig)

    # --- Plot 3: Layer Rasters & Pass-3 Cross-Layer Synchrony ---
    if all_c and sp_c:
        fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
        r_p1 = np.asarray(all_c["dynamics_100_stateless"]["layer_rasters"]["1"]["abs_mean"], dtype=np.float64)
        r_p3 = np.asarray(all_c["dynamics_100_stateless"]["layer_rasters"]["3"]["abs_mean"], dtype=np.float64)
        vmax_r = max(float(np.max(r_p1)), float(np.max(r_p3)), 1e-6)

        im_r1 = axes[0, 0].imshow(r_p1, cmap="viridis", origin="lower", aspect="auto", vmin=0.0, vmax=vmax_r)
        axes[0, 0].set_title("All-to-All Pass 1 Activity Raster (L0..29 × Token)")
        axes[0, 0].set_xlabel("Token Index")
        axes[0, 0].set_ylabel("Layer Index")
        fig.colorbar(im_r1, ax=axes[0, 0], fraction=0.046, pad=0.04)

        im_r3 = axes[0, 1].imshow(r_p3, cmap="viridis", origin="lower", aspect="auto", vmin=0.0, vmax=vmax_r)
        axes[0, 1].set_title("All-to-All Pass 3 Raster (with Top-Down Modulation)")
        axes[0, 1].set_xlabel("Token Index")
        axes[0, 1].set_ylabel("Layer Index")
        fig.colorbar(im_r3, ax=axes[0, 1], fraction=0.046, pad=0.04)

        c_all = np.asarray(all_c["dynamics_100_stateless"]["layer_corr_p3"], dtype=np.float64)
        c_sp = np.asarray(sp_c["dynamics_100_stateless"]["layer_corr_p3"], dtype=np.float64)
        im_c1 = axes[1, 0].imshow(c_all, cmap="coolwarm", origin="lower", vmin=-1.0, vmax=1.0)
        axes[1, 0].set_title("All-to-All Pass-3 Cross-Layer Pulse Synchrony")
        axes[1, 0].set_xlabel("Layer Index")
        axes[1, 0].set_ylabel("Layer Index")
        fig.colorbar(im_c1, ax=axes[1, 0], fraction=0.046, pad=0.04)

        im_c2 = axes[1, 1].imshow(c_sp, cmap="coolwarm", origin="lower", vmin=-1.0, vmax=1.0)
        axes[1, 1].set_title("Sparse-15% Pass-3 Cross-Layer Pulse Synchrony")
        axes[1, 1].set_xlabel("Layer Index")
        axes[1, 1].set_ylabel("Layer Index")
        fig.colorbar(im_c2, ax=axes[1, 1], fraction=0.046, pad=0.04)

        fig.suptitle("Layer-by-Token Neural Firing Rasters & Cross-Layer Synchrony", fontsize=12.5, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_dir / "connectome_rasters_and_synchrony.png", dpi=160)
        plt.close(fig)

    # --- Plot 4: 100-Pass Global Dynamics ---
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    metrics = [
        ("cos_to_p1", "Cosine Similarity to Pass 1", axes[0, 0]),
        ("effective_rank", "Effective Hidden Rank", axes[0, 1]),
        ("global_sparsity", "Global Biological Pulse Silence Rate", axes[1, 0]),
        ("rel_step_delta", "Relative Step Delta ||h_k - h_{k-1}|| / ||h_k||", axes[1, 1]),
    ]
    traces = [
        ("connectome_all2all_bidir", "dynamics_100_stateless", "All-to-All (stateless)", "#d62728", "-"),
        ("connectome_all2all_bidir", "dynamics_100_stateful", "All-to-All (stateful)", "#ff7f0e", "--"),
        ("connectome_sparse15_bidir", "dynamics_100_stateless", "Sparse-15% (stateless)", "#1f77b4", "-"),
        ("connectome_sparse15_bidir", "dynamics_100_stateful", "Sparse-15% (stateful)", "#2ca02c", "--"),
    ]
    for m_key, m_title, ax in metrics:
        for cname, dyn_k, lbl, col, ls in traces:
            cond = results["conditions"].get(cname)
            if not cond or dyn_k not in cond:
                continue
            vals = cond[dyn_k]["curves"][m_key]
            lx = np.arange(1, len(vals) + 1)
            ax.plot(lx, vals, linestyle=ls, color=col, linewidth=1.7, label=lbl)
        ax.set_xscale("log")
        ax.set_xlabel("Global 30-Layer Pass (1..100, log scale)")
        ax.set_title(m_title)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, framealpha=0.95, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("100-Pass Closed-Loop Stability of Full 30-Layer Connectomes", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_dir / "connectome_100loop_dynamics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Global 30-layer all-to-all biological connectome benchmark")
    parser.add_argument("--ckpt-dir", default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", default="results_connectome")
    parser.add_argument("--stage1-steps", type=int, default=600)
    parser.add_argument("--stage2-steps", type=int, default=500)
    parser.add_argument("--nodes-per-layer", type=int, default=10)
    parser.add_argument("--seed", type=int, default=606)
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
    print(f"Running Global 30L Connectome Benchmark on {device} ({gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, val_mix_chunks = prepare_training_data(tokenizer)
    stage1_batches = _prepare_fresh_batches(
        qa_chunks, wiki_chunks["train"], args.stage1_steps, seed=args.seed
    )
    train_pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=50)
    stage2_schedule = _build_step_schedule(
        train_pools["mc_pools"],
        train_pools["gsm8k_train"],
        wiki_chunks["train"],
        steps=args.stage2_steps,
        seed=args.seed + 11,
    )
    core_benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)

    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "stage1_steps": int(args.stage1_steps),
        "stage2_steps": int(args.stage2_steps),
        "nodes_per_layer": int(args.nodes_per_layer),
        "total_nodes": int(30 * args.nodes_per_layer),
        "seed": int(args.seed),
        "conditions": {},
    }

    for spec in CONNECTOME_CONDITIONS:
        ckpt_data = _train_or_load_connectome(
            spec,
            ckpt_dir,
            wiki_chunks,
            qa_chunks,
            val_mix_chunks,
            stage1_batches,
            stage2_schedule,
            val_items,
            tokenizer,
            args,
            device,
        )
        results["conditions"][spec["name"]] = _evaluate_connectome(
            spec,
            ckpt_data,
            core_benchmarks,
            ood_benchmarks,
            wiki_chunks,
            tokenizer,
            args,
            device,
        )

    reasoning_refs: dict[str, Any] = {}
    r_path = root / "results_reasoning_loop" / "summary_reasoning_loop.json"
    if r_path.exists():
        reasoning_refs = json.loads(r_path.read_text()).get("conditions", {})

    make_connectome_plots(results, reasoning_refs, out_dir)
    (out_dir / "summary_connectome.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved Global Connectome summary and 4 plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
