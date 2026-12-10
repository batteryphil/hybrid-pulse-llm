"""Step 5: Iso-width +30% Bio+Random+Connectome Expansion (Pruned 15% vs Intact 0%) + KL Healing."""

from __future__ import annotations

import os

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import argparse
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

from neuron_surgery import EvalCompatWrapper, load_pruned_model_from_checkpoint
from reasoning_loop_trainer import (
    build_cot_batch,
    build_mc_attention_mask,
    encode_mc_item,
    eval_reasoning_val_and_flips,
    load_ood_reasoning_benchmarks,
    load_reasoning_train_pools,
    load_reasoning_val_items,
    score_mc_choices_from_logits,
)
from run_feedback_experiment import prepare_training_data
from run_smartness_benchmark import MODEL_ID, eval_ppl_and_stats, load_heldout_benchmarks
from run_step1_lazy_pruning import CORE_6, OOD_2, evaluate_pruned_variant
from run_step4_midloop import (
    MC_ALL_7,
    _collect_layer_and_bridge_stats,
    _cosine_warmup,
    eval_all_passes,
    eval_core_td_lesion,
    eval_multipass_flips_and_pareto,
)
from surgery_step5_expand import SurgicalExpandedMidLoopLLM


CONDITIONS = [
    {
        "name": "step5_pruned15_plus30",
        "label": "Step 5 Pruned 15% + Expansion (2000 SwiGLU + 256 Bio)",
        "ckpt_stem": "smollm2_step5_pruned15_plus30",
        "use_pruned_base": True,
        "k_bio": 256,
        "bio_group_size": 128,
        "k_rand": 694,
        "c_bus": 64,
    },
    {
        "name": "step5_intact0_plus30",
        "label": "Step 5 Intact 0% +30% Expansion (2000 SwiGLU + 256 Bio)",
        "ckpt_stem": "smollm2_step5_intact0_plus30",
        "use_pruned_base": False,
        "k_bio": 256,
        "bio_group_size": 128,
        "k_rand": 464,
        "c_bus": 64,
    },
]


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


def run_condition(
    spec: dict[str, Any],
    teacher_model: torch.nn.Module,
    pruned_ckpt: Path,
    ckpt_dir: Path,
    wiki_chunks: dict[str, torch.Tensor],
    qa_chunks: torch.Tensor,
    pools: dict[str, Any],
    val_items: list[dict[str, Any]],
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = str(spec["name"])
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if spec["use_pruned_base"]:
        base_model, _ = load_pruned_model_from_checkpoint(
            pruned_ckpt, device=device, dtype=torch.bfloat16
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, local_files_only=True
        ).to(device)
    base_params_before = sum(p.numel() for p in base_model.parameters())

    model = SurgicalExpandedMidLoopLLM(
        base_model,
        k_bio=int(spec["k_bio"]),
        bio_group_size=int(spec["bio_group_size"]),
        k_rand=int(spec["k_rand"]),
        c_bus=int(spec["c_bus"]),
        loop_start=11,
        loop_end=19,
        k_bridge=32,
        max_train_loops=3,
        gate_init=0.25,
        use_triton=True,
        seed=args.seed,
        gradient_checkpointing=bool(args.grad_ckpt),
    ).to(device)

    trainable_params = model.trainable_parameter_count()
    total_params = sum(p.numel() for p in model.parameters())
    active_synapses = model.active_synapse_count()
    compat = EvalCompatWrapper(model)
    val_wiki = wiki_chunks["validation"][:16]

    print(
        f"\n=== {cname} ({spec['label']}) ===\n"
        f"    base={base_params_before:,} | new_trainable={trainable_params:,} ({trainable_params/134515008*100:.1f}% of intact) "
        f"| total={total_params:,} | synapses={active_synapses:,} | core_depth={model.core_layer_fraction*100:.1f}%",
        flush=True,
    )

    wiki_tr = wiki_chunks["train"]
    grad_accum = max(1, int(args.grad_accum))
    all_trainable = [p for p in model.parameters() if p.requires_grad]
    t_start = time.time()

    # ---------------- Stage A: Intact-Teacher KL Distillation + LM Healing ----------------
    opt_a = torch.optim.AdamW(
        model.optimizer_param_groups(bridge_lr=6e-4, bio_bus_lr=6e-4, rand_lr=3e-4),
        weight_decay=0.01,
    )
    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _cosine_warmup(args.stage_a_steps, warmup=50))
    stage_a_curve: list[dict[str, float]] = []

    for step_idx in range(args.stage_a_steps):
        model.train()
        opt_a.zero_grad()
        loss_sum = 0.0
        for micro in range(grad_accum):
            if (step_idx * grad_accum + micro) % 2 == 0:
                idx = torch.randint(0, wiki_tr.size(0), (4,))
                batch = wiki_tr[idx].to(device)
            else:
                idx = torch.randint(0, qa_chunks.size(0), (4,))
                batch = qa_chunks[idx].to(device)
            with torch.no_grad():
                t_lg = teacher_model(batch).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_lg = model.forward_middle_loops(batch, n_loops=1, readout_passes=(1,))[1]
                ce = F.cross_entropy(
                    s_lg[:, :-1, :].reshape(-1, s_lg.shape[-1]).float(),
                    batch[:, 1:].reshape(-1),
                )
                kl = _kl_distill_loss(s_lg, t_lg, temp=1.5)
                loss = (0.50 * ce + 0.50 * kl) / float(grad_accum)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{cname} Stage-A non-finite loss at step {step_idx + 1}")
            loss.backward()
            loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt_a.step()
        sched_a.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.stage_a_steps:
            model.eval_loops = 1
            vp, _ = eval_ppl_and_stats(compat, val_wiki, device, batch_size=8, collect_stats=False)
            va = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=1)
            p1_v = float(va["acc_by_pass"]["1"])
            stage_a_curve.append({"step": done, "p1": p1_v, "val_wiki_ppl": float(vp)})
            print(
                f"  [{cname}-StageA] step {done:4d}/{args.stage_a_steps} | loss={loss_sum:.4f} "
                f"| P1_val={p1_v*100:.2f}% | WikiValPPL={vp:.2f} | {time.time()-t_start:.1f}s",
                flush=True,
            )

    model.eval_loops = 1
    stage_a_metrics = evaluate_pruned_variant(
        model, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device
    )
    print(
        f"  -> [{cname} Stage A Done] Core6={stage_a_metrics['macro_6_avg']*100:.2f}% "
        f"OOD={stage_a_metrics['ood_avg']*100:.2f}% (BoolQ={stage_a_metrics['scores']['boolq']*100:.1f}%, "
        f"Wino={stage_a_metrics['scores']['winogrande']*100:.1f}%) LAMB={stage_a_metrics['scores']['lambada']*100:.1f}% "
        f"WikiPPL={stage_a_metrics['wiki_ppl']:.2f}",
        flush=True,
    )
    del opt_a, sched_a

    # ---------------- Stage B: Multi-Pass L11..L18 Reasoning + KL Anchor ----------------
    opt_b = torch.optim.AdamW(
        model.optimizer_param_groups(bridge_lr=8e-4, bio_bus_lr=3e-4, rand_lr=1.5e-4),
        weight_decay=0.01,
    )
    sched_b = torch.optim.lr_scheduler.LambdaLR(opt_b, _cosine_warmup(args.stage_b_steps, warmup=50))

    v_init = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=3)
    model.eval_loops = 3
    vp_init, _ = eval_ppl_and_stats(compat, val_wiki, device, batch_size=8, collect_stats=False)
    best_score = float(v_init["acc_by_pass"]["3"])
    best_ppl = float(vp_init)
    best_step = 0
    best_state = model.expanded_state_dict()
    stage_b_curve: list[dict[str, Any]] = [
        {
            "step": 0,
            "p1": float(v_init["acc_by_pass"]["1"]),
            "p2": float(v_init["acc_by_pass"]["2"]),
            "p3": float(v_init["acc_by_pass"]["3"]),
            "net_p1_to_p3": int(v_init["flips"]["p1_to_p3"]["net_gain"]),
            "val_wiki_ppl_p3": best_ppl,
        }
    ]

    mc_pools = pools["mc_pools"]
    mc_keys = [k for k in mc_pools if mc_pools[k]]
    gsm_pool = pools["gsm8k_train"]
    t_b = time.time()

    for step_idx in range(args.stage_b_steps):
        model.train()
        opt_b.zero_grad()
        loss_sum = 0.0
        for micro in range(grad_accum):
            r = rng.random()
            if r < 0.50:
                tk = rng.choice(mc_keys)
                item = rng.choice(mc_pools[tk])
                inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, item, max_len=144)
                attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
                inp = inp_cpu.to(device)
                gold = int(item["gold"])
                gold_t = torch.tensor([gold], dtype=torch.long, device=device)
                with torch.no_grad():
                    t_lg = teacher_model(inp, attention_mask=attn).logits
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = model.forward_middle_loops(
                        inp,
                        attention_mask=attn,
                        n_loops=3,
                        detach_between_loops=False,
                        readout_passes=(1, 2, 3),
                    )
                    sc1 = score_mc_choices_from_logits(lg_map[1], inp, p_len, c_lens)
                    sc2 = score_mc_choices_from_logits(lg_map[2], inp, p_len, c_lens)
                    sc3 = score_mc_choices_from_logits(lg_map[3], inp, p_len, c_lens)
                    other1 = torch.cat([sc1[:gold], sc1[gold + 1 :]])
                    other3 = torch.cat([sc3[:gold], sc3[gold + 1 :]])
                    m1 = sc1[gold] - (other1.max() if other1.numel() > 0 else sc1[gold])
                    m3 = sc3[gold] - (other3.max() if other3.numel() > 0 else sc3[gold])
                    ce1 = F.cross_entropy((2.0 * sc1).unsqueeze(0), gold_t) + 0.05 * (-sc1[gold])
                    ce2 = F.cross_entropy((2.0 * sc2).unsqueeze(0), gold_t) + 0.05 * (-sc2[gold])
                    ce3 = F.cross_entropy((2.0 * sc3).unsqueeze(0), gold_t) + 0.05 * (-sc3[gold])
                    margin_push = 0.12 * F.relu((m1.detach() + 0.05) - m3)
                    kl_anc = _kl_distill_loss(lg_map[1], t_lg, token_mask=attn, temp=1.5)
                    loss = (0.15 * ce1 + 0.25 * ce2 + 0.60 * ce3 + margin_push + 0.15 * kl_anc) / float(grad_accum)
            elif r < 0.65 and gsm_pool:
                cot_ex = [rng.choice(gsm_pool)]
                b_ids, b_attn, b_msk = build_cot_batch(tokenizer, cot_ex, max_len=168)
                b_ids, b_attn = b_ids.to(device), b_attn.to(device)
                s_msk = b_msk[:, 1:].to(device) > 0.5
                s_tg = b_ids[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = model.forward_middle_loops(
                        b_ids,
                        attention_mask=b_attn,
                        n_loops=3,
                        detach_between_loops=False,
                        readout_passes=(1, 2, 3),
                    )
                    loss_p = 0.0
                    for pk, wt in ((1, 0.15), (2, 0.25), (3, 0.60)):
                        lg = lg_map[pk]
                        ce = (
                            F.cross_entropy(lg[:, :-1, :][s_msk].float(), s_tg[s_msk])
                            if s_msk.any()
                            else (lg[:, :1, :1].float() * 0.0).sum()
                        )
                        loss_p = loss_p + wt * ce
                    loss = loss_p / float(grad_accum)
            else:
                if rng.random() < 0.5:
                    idx = torch.randint(0, wiki_tr.size(0), (2,))
                    batch = wiki_tr[idx].to(device)
                else:
                    idx = torch.randint(0, qa_chunks.size(0), (2,))
                    batch = qa_chunks[idx].to(device)
                with torch.no_grad():
                    t_lg = teacher_model(batch).logits
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = model.forward_middle_loops(
                        batch,
                        n_loops=3,
                        detach_between_loops=False,
                        readout_passes=(1, 2, 3),
                    )
                    loss_p = 0.0
                    for pk, wt in ((1, 0.15), (2, 0.25), (3, 0.60)):
                        lg = lg_map[pk]
                        ce = F.cross_entropy(
                            lg[:, :-1, :].reshape(-1, lg.shape[-1]).float(),
                            batch[:, 1:].reshape(-1),
                        )
                        kl = _kl_distill_loss(lg, t_lg, temp=1.5)
                        loss_p = loss_p + wt * (0.50 * ce + 0.50 * kl)
                    loss = loss_p / float(grad_accum)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"{cname} Stage-B non-finite loss at step {step_idx + 1}")
            loss.backward()
            loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt_b.step()
        sched_b.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.stage_b_steps:
            vres = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=3)
            model.eval_loops = 3
            vp, _ = eval_ppl_and_stats(compat, val_wiki, device, batch_size=8, collect_stats=False)
            p1a = float(vres["acc_by_pass"]["1"])
            p2a = float(vres["acc_by_pass"]["2"])
            p3a = float(vres["acc_by_pass"]["3"])
            net3 = int(vres["flips"]["p1_to_p3"]["net_gain"])
            stage_b_curve.append(
                {
                    "step": done,
                    "p1": p1a,
                    "p2": p2a,
                    "p3": p3a,
                    "net_p1_to_p3": net3,
                    "val_wiki_ppl_p3": float(vp),
                }
            )
            fluent_ok = float(vp) <= 20.0
            cand = (p3a, -float(vp))
            best = (best_score, -best_ppl)
            tag = "kept"
            if (fluent_ok and cand >= best) or (best_step == 0 and done == args.eval_every and fluent_ok):
                best_score = p3a
                best_ppl = float(vp)
                best_step = done
                best_state = model.expanded_state_dict()
                tag = "*NEW BEST*"
            print(
                f"  [{cname}-StageB] step {done:4d}/{args.stage_b_steps} | loss={loss_sum:.4f} "
                f"| P1/2/3=[{p1a*100:.1f}, {p2a*100:.1f}, {p3a*100:.1f}]% (netP3={net3:+d}) "
                f"| WikiPPL={vp:.2f} | best={best_score*100:.2f}%@{best_step} ({tag}) | {time.time()-t_b:.1f}s",
                flush=True,
            )

    train_time_sec = time.time() - t_start
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    ckpt_path = ckpt_dir / f"{spec['ckpt_stem']}.pt"
    torch.save(
        {
            "expanded_state": best_state,
            "best_step": best_step,
            "use_pruned_base": bool(spec["use_pruned_base"]),
            "k_bio": int(spec["k_bio"]),
            "k_rand": int(spec["k_rand"]),
            "c_bus": int(spec["c_bus"]),
        },
        ckpt_path,
    )

    model.load_expanded_state_dict(best_state, device=device)
    passes = eval_all_passes(
        model, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device, pass_nums=(1, 2, 3)
    )
    flips_and_pareto = eval_multipass_flips_and_pareto(
        model, benchmarks, ood_benchmarks, tokenizer, device, batch_size=32
    )
    core_td_lesion = eval_core_td_lesion(
        model, benchmarks, ood_benchmarks, wiki_chunks["test"], tokenizer, device
    )

    wiki_ppl_by_pass: dict[str, float] = {}
    for lp in (1, 2, 3, 6):
        model.eval_loops = lp
        wp, _ = eval_ppl_and_stats(compat, wiki_chunks["test"], device, batch_size=8, collect_stats=False)
        wiki_ppl_by_pass[f"pass_{lp}"] = float(wp)
    model.eval_loops = 3

    per_layer_eval_stats, global_eval_stats, bridge_stats = _collect_layer_and_bridge_stats(
        model, wiki_chunks["test"], device, pass_num=3
    )
    conn_diag = model.analyze_connectome()
    p_ids = torch.tensor(
        tokenizer.encode("When ice melts in warm water, it", add_special_tokens=False)[:20],
        device=device,
    ).unsqueeze(0)
    stab_100 = model.probe_midloop_stability(p_ids, n_passes=100)

    gates_summary = {
        "loop_gates_tanh": [float(x) for x in torch.tanh(model.loop_gates.detach().cpu()).tolist()],
        "core_td_gates_tanh": [float(x) for x in torch.tanh(model.core_td_gates.detach().cpu()).tolist()],
        "bridge_gate": float(model.bridge.group.gate.detach().cpu().item()),
    }

    p1m, p2m, p3m = passes["pass_1"], passes["pass_2"], passes["pass_3"]
    print(
        f"-> {cname} FINAL: P1={p1m['macro_6_avg']*100:.2f}% OOD={p1m['ood_avg']*100:.2f}% | "
        f"P2={p2m['macro_6_avg']*100:.2f}% OOD={p2m['ood_avg']*100:.2f}% | "
        f"P3={p3m['macro_6_avg']*100:.2f}% OOD={p3m['ood_avg']*100:.2f}% "
        f"(BoolQ={p3m['scores']['boolq']*100:.1f}% Wino={p3m['scores']['winogrande']*100:.1f}% "
        f"LAMB={p3m['scores']['lambada']*100:.1f}%) | "
        f"Flips P1->P3 net={flips_and_pareto['overall_p1_to_p3']['net_gain']:+d} | "
        f"WikiPPL P1/2/3/6={[round(wiki_ppl_by_pass[f'pass_{p}'], 2) for p in (1,2,3,6)]} | "
        f"100L cos99_100={stab_100['cos_99_100']:.6f}",
        flush=True,
    )

    del opt_b, sched_b, model, base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": spec["label"],
        "use_pruned_base": bool(spec["use_pruned_base"]),
        "k_bio": int(spec["k_bio"]),
        "k_rand": int(spec["k_rand"]),
        "c_bus": int(spec["c_bus"]),
        "base_params": base_params_before,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "active_synapses": active_synapses,
        "best_step": best_step,
        "ckpt_filename": ckpt_path.name,
        "train_time_sec": train_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "stage_a_curve": stage_a_curve,
        "stage_a_metrics": stage_a_metrics,
        "stage_b_curve": stage_b_curve,
        "passes": passes,
        "flips_and_pareto": flips_and_pareto,
        "core_td_lesion": core_td_lesion,
        "wiki_ppl_by_pass": wiki_ppl_by_pass,
        "per_layer_eval_stats": per_layer_eval_stats,
        "global_eval_stats": global_eval_stats,
        "bridge_stats": bridge_stats,
        "connectome_diagnostics": conn_diag,
        "gates": gates_summary,
        "stability_100": stab_100,
    }


def make_step5_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = summary["conditions"]
    p_base = conds["intact_0pct"]
    p_s1 = conds["step1_pruned_uniform15"]
    p_s4 = conds["step4_coadapt_p3"]
    p_pr_a = conds["step5_pruned15_plus30"]["stage_a_metrics"]
    p_pr_p3 = conds["step5_pruned15_plus30"]["passes"]["pass_3"]
    p_in_a = conds["step5_intact0_plus30"]["stage_a_metrics"]
    p_in_p3 = conds["step5_intact0_plus30"]["passes"]["pass_3"]

    # Plot 1: Pruned vs Intact 8-task bars + Step 1->5 Trajectory
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 6.4))
    tasks = list(CORE_6) + list(OOD_2)
    t_labels = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMB", "BoolQ\n(OOD)", "Wino\n(OOD)"]
    series = [
        ("Intact Base", p_base, "#64748b"),
        ("Step 4 CoAdapt P3", p_s4, "#94a3b8"),
        ("Pruned+30% StgA", p_pr_a, "#f59e0b"),
        ("Pruned+30% StgB P3", p_pr_p3, "#2563eb"),
        ("Intact+30% StgA", p_in_a, "#ec4899"),
        ("Intact+30% StgB P3", p_in_p3, "#10b981"),
    ]
    x = np.arange(len(tasks)) * 1.48
    w = 0.20
    for idx, (lab, met, col) in enumerate(series):
        vals = [met["scores"][t] * 100.0 for t in tasks]
        ax1.bar(x + (idx - 2.5) * w, vals, w, label=lab, color=col, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=9)
    ax1.set_ylim(20, 94)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("8-Task Comparison: Pruned 15% +30% vs Intact 0% +30%", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.95)

    stages = ["Intact\nBase", "Step 1\nPrune", "Step 4\nCoAdapt", "Pruned\nStgA", "Pruned\nStgB P3", "Intact\nStgA", "Intact\nStgB P3"]
    s_mets = [p_base, p_s1, p_s4, p_pr_a, p_pr_p3, p_in_a, p_in_p3]
    sx = np.arange(len(stages))
    m6 = [m["macro_6_avg"] * 100.0 for m in s_mets]
    od = [m["ood_avg"] * 100.0 for m in s_mets]
    all8 = [m["overall_8_avg"] * 100.0 for m in s_mets]
    ppl = [m["wiki_ppl"] for m in s_mets]
    l1 = ax2.plot(sx, m6, marker="o", linewidth=2.2, color="#2563eb", label="Core-6 Macro (%)")
    l2 = ax2.plot(sx, od, marker="s", linewidth=2.2, color="#16a34a", label="OOD-2 Avg (%)")
    l3 = ax2.plot(sx, all8, marker="D", linewidth=1.8, color="#9333ea", label="All-8 Avg (%)")
    for xi, (y1, y2, y3) in enumerate(zip(m6, od, all8)):
        if y1 >= y2:
            o1, o2 = (0, 8), (0, -14)
        else:
            o1, o2 = ((-20, -13) if abs(y1 - y3) < 0.8 else (0, -14)), (0, 8)
        ax2.annotate(f"{y1:.1f}%", (xi, y1), textcoords="offset points", xytext=o1, ha="center", fontsize=7.5, color="#1d4ed8")
        ax2.annotate(f"{y2:.1f}%", (xi, y2), textcoords="offset points", xytext=o2, ha="center", fontsize=7.5, color="#15803d")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(stages, fontsize=8.0)
    ax2.set_ylim(42, 66)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ax2.grid(alpha=0.25)

    ax2r = ax2.twinx()
    l4 = ax2r.plot(sx, ppl, marker="^", linestyle="--", linewidth=2.0, color="#dc2626", label="WikiText-2 PPL (lower better)")
    ax2r.set_ylabel("WikiText-2 Perplexity", fontsize=10, color="#dc2626")
    ax2r.tick_params(axis="y", labelcolor="#dc2626")
    ax2r.set_ylim(10, 48)
    lines = l1 + l2 + l3 + l4
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.8, framealpha=0.95)
    ax2.set_title("Steps 1 -> 5 Trajectory & Stage-A KL Healing Impact", fontweight="bold")
    fig.suptitle("SmolLM2-135M Step 5: Iso-Width +30% Expansion (Pruned 15% vs Intact 0%)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step5_pruned_vs_intact_benchmarks.png", dpi=180)
    plt.close(fig)

    # Plot 2: Flips + Core-TD Lesion + Pareto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    task_names = list(MC_ALL_7)
    short_t = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "BoolQ", "Wino"]
    tx = np.arange(len(task_names))
    pr_fp = conds["step5_pruned15_plus30"]["flips_and_pareto"]["per_task"]
    in_fp = conds["step5_intact0_plus30"]["flips_and_pareto"]["per_task"]
    pr_net = [pr_fp[t]["p1_to_p3"]["net_gain"] for t in task_names]
    in_net = [in_fp[t]["p1_to_p3"]["net_gain"] for t in task_names]
    ax1.bar(tx - 0.19, pr_net, 0.36, color="#2563eb", label=f"Pruned+30% P1->P3 (net {sum(pr_net):+d})")
    ax1.bar(tx + 0.19, in_net, 0.36, color="#10b981", label=f"Intact+30% P1->P3 (net {sum(in_net):+d})")
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    for xi, v1, v2 in zip(tx, pr_net, in_net):
        ax1.text(xi - 0.19, v1 + (0.25 if v1 >= 0 else -0.25), f"{v1:+d}", ha="center", va=("bottom" if v1 >= 0 else "top"), fontsize=8)
        ax1.text(xi + 0.19, v2 + (0.25 if v2 >= 0 else -0.25), f"{v2:+d}", ha="center", va=("bottom" if v2 >= 0 else "top"), fontsize=8)
    ax1.set_xticks(tx)
    ax1.set_xticklabels(short_t, fontsize=9)
    all_flips = pr_net + in_net
    ax1.set_ylim(min(all_flips + [-1]) - 1.2, max(all_flips + [1]) + 1.4)
    ax1.set_ylabel("Net Item Flips (W->R minus R->W)", fontsize=10)
    ax1.set_title("Step 5 Self-Correction Flips (Pass 1 -> Pass 3)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    all_py: list[float] = []
    for key, col, mark, lab in (
        ("step5_pruned15_plus30", "#2563eb", "o", "Pruned+30% Pareto"),
        ("step5_intact0_plus30", "#10b981", "s", "Intact+30% Pareto"),
    ):
        par = conds[key]["flips_and_pareto"]["pareto"]
        cx = [pt["compute_ratio"] for pt in par]
        cy = [pt["macro_mc_acc"] * 100.0 for pt in par]
        all_py.extend(cy)
        ax2.plot(cx, cy, marker=mark, linewidth=2.1, color=col, label=lab)
        best_pt = max(par, key=lambda r: r["macro_mc_acc"])
        ax2.annotate(
            f"Peak {best_pt['macro_mc_acc']*100:.2f}%\n@{best_pt['compute_ratio']:.2f}x",
            (best_pt["compute_ratio"], best_pt["macro_mc_acc"] * 100.0),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=col,
        )
    ax2.set_ylim(min(all_py) - 0.15, max(all_py) + 0.35)
    ax2.set_xlabel("Relative Compute Ratio (1.00x = P1 -> 1.53x = P3)", fontsize=10)
    ax2.set_ylabel("Macro-7 MC Accuracy (%)", fontsize=10)
    ax2.set_title("Adaptive Margin Early-Exit Frontier", fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Step 5 Multi-Pass Self-Correction & Adaptive Early-Exit Pareto", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step5_flips_pareto_and_lesion.png", dpi=180)
    plt.close(fig)

    # Plot 3: 30x30 Connectome Anatomy Side-by-Side + 100-loop stability
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))
    m_pr = np.array(conds["step5_pruned15_plus30"]["connectome_diagnostics"]["layer_abs_matrix"], dtype=np.float64)
    m_in = np.array(conds["step5_intact0_plus30"]["connectome_diagnostics"]["layer_abs_matrix"], dtype=np.float64)
    comb = np.concatenate([m_pr.ravel(), m_in.ravel()])
    vmin = float(np.percentile(comb, 2.0))
    vmax = float(np.percentile(comb, 99.5))
    for ax, mat, title in (
        (axes[0], m_pr, "Pruned+30% 64-Axon Connectome (30x30)"),
        (axes[1], m_in, "Intact+30% 64-Axon Connectome (30x30)"),
    ):
        im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xlabel("Source Layer")
        ax.set_ylabel("Target Layer")
        ax.set_title(title, fontweight="bold", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for key, col, lab in (
        ("step5_pruned15_plus30", "#2563eb", "Pruned+30% Step Delta"),
        ("step5_intact0_plus30", "#10b981", "Intact+30% Step Delta"),
    ):
        sd = conds[key]["stability_100"]["step_deltas"]
        axes[2].plot(np.arange(1, len(sd) + 1), sd, color=col, linewidth=2.0, label=lab)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Middle-Core Pass Index (1..100, log)")
    axes[2].set_ylabel("Relative Core Hidden Step Delta")
    axes[2].set_title("100-Loop Middle-Core Stability", fontweight="bold", fontsize=10)
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Step 5 Emergent 64-Axon Connectome Anatomy & 100-Loop Stability", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step5_connectome_anatomy_and_100loop.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: Iso-Width +30% Expansion (Pruned 15% vs Intact 0%)")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_surgery_step5")
    parser.add_argument("--stage-a-steps", type=int, default=800)
    parser.add_argument("--stage-b-steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_step5_expand.json"

    if args.plot_only:
        with open(summary_path) as f:
            summary = json.load(f)
        make_step5_plots(summary, out_dir)
        print(f"Re-plotted Step 5 figures -> {out_dir}", flush=True)
        return

    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else root / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pruned_ckpt = ckpt_dir / "smollm2_step1_pruned_uniform15.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Step 5 Iso-Width +30% Expansion Study on {MODEL_ID} ({device}, {gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)
    pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=60)

    teacher_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    with open(root / "results_surgery_step4" / "summary_step4_midloop.json") as f:
        s4 = json.load(f)["conditions"]

    conds: dict[str, Any] = {
        "intact_0pct": s4["intact_0pct"],
        "step1_pruned_uniform15": s4["step1_pruned_uniform15"],
        "step4_coadapt_p3": s4["step4_midloop_coadapt"]["passes"]["pass_3"],
    }

    for spec in CONDITIONS:
        conds[spec["name"]] = run_condition(
            spec,
            teacher_model,
            pruned_ckpt,
            ckpt_dir,
            wiki_chunks,
            qa_chunks,
            pools,
            val_items,
            benchmarks,
            ood_benchmarks,
            tokenizer,
            args,
            device,
        )

    del teacher_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "pruned_base_ckpt_filename": pruned_ckpt.name,
        "stage_a_steps": int(args.stage_a_steps),
        "stage_b_steps": int(args.stage_b_steps),
        "grad_accum": int(args.grad_accum),
        "conditions": conds,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    make_step5_plots(summary, out_dir)
    print(f"\nSaved Step 5 summary & plots -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()