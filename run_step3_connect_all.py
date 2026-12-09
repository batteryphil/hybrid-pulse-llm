import os
os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import argparse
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
from transformers import AutoTokenizer

from neuron_surgery import load_pruned_model_from_checkpoint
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
from run_smartness_benchmark import (
    MODEL_ID,
    eval_lambada,
    eval_mc_acc_norm,
    eval_ppl_and_stats,
    benchmark_throughput,
    load_heldout_benchmarks,
)
from run_step1_lazy_pruning import CORE_6, OOD_2, evaluate_pruned_variant
from surgery_step3_connectome import SurgicalConnectomeLLM


CONDITIONS = [
    {"name": "step3_bio_all2all", "label": "Step 3 Bio All2All (128n, 32-bus)", "k_bio": 128, "k_rand": 0},
    {"name": "step3_bio_plus_random_all2all", "label": "Step 3 Bio+Rand All2All (115+115, 32-bus)", "k_bio": 115, "k_rand": 115},
]


def _cosine_warmup(max_steps: int, warmup: int = 50, min_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = min(1.0, float(step - warmup) / float(max(max_steps - warmup, 1)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_fn


@torch.no_grad()
def _collect_layer_stats(model: SurgicalConnectomeLLM, wiki_test: torch.Tensor, device: torch.device, pass_num: int = 2) -> tuple[list[dict[str, float]], dict[str, float]]:
    model.eval()
    model.eval_loops = pass_num
    model.set_collect_stats(True)
    n_layers = int(model.num_layers)
    per_layer_accum: list[dict[str, list[float]]] = [{} for _ in range(n_layers)]
    sub = wiki_test[:16]
    for start in range(0, sub.size(0), 8):
        batch = sub[start : start + 8].to(device)
        _ = model(batch)
        for l_idx, d in enumerate(model.get_last_stats()):
            for k, v in d.items():
                per_layer_accum[l_idx].setdefault(k, []).append(float(v))
    model.set_collect_stats(False)
    model.eval_loops = 1
    per_layer_mean: list[dict[str, float]] = []
    global_accum: dict[str, list[float]] = {}
    for l_idx in range(n_layers):
        row = {k: float(np.mean(vs)) for k, vs in per_layer_accum[l_idx].items()}
        per_layer_mean.append(row)
        for k, val in row.items():
            global_accum.setdefault(k, []).append(val)
    return per_layer_mean, {k: float(np.mean(vs)) for k, vs in global_accum.items()}


@torch.no_grad()
def eval_all_tasks(
    model: SurgicalConnectomeLLM,
    tokenizer,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    wiki_test: torch.Tensor,
    device: torch.device,
    pass_nums: tuple[int, ...] = (1, 2),
) -> dict[str, Any]:
    passes: dict[str, Any] = {}
    for p in pass_nums:
        model.eval_loops = p
        passes[f"pass_{p}"] = evaluate_pruned_variant(model, tokenizer, benchmarks, ood_benchmarks, wiki_test, device)
    model.eval_loops = 1
    return passes


def make_step3_plots(summary: dict[str, Any], step2_summary: dict[str, Any] | None, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = summary["conditions"]
    s2_bio_rand = step2_summary["conditions"]["step2_bio_plus_random"]["metrics"] if step2_summary else conds["step2_bio_plus_random_ref"]
    p_intact = conds["intact_0pct"]["metrics"]
    p_pruned = conds["pruned_uniform15pct"]["metrics"]
    p_s3_bio = conds["step3_bio_all2all"]["passes"]["pass_2"]
    p_s3_mix = conds["step3_bio_plus_random_all2all"]["passes"]["pass_2"]

    # 1. Progression & 8-Task Bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2))
    tasks = list(CORE_6) + list(OOD_2)
    t_labels = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMBADA", "BoolQ\n(OOD)", "Wino\n(OOD)"]
    series = [
        ("Intact 0%", p_intact, "#64748b"),
        ("Step 1 Pruned 15%", p_pruned, "#94a3b8"),
        ("Step 2 Bio+Rand (Iso)", s2_bio_rand, "#ea580c"),
        ("Step 3 Bio All2All (P2)", p_s3_bio, "#16a34a"),
        ("Step 3 Bio+Rand All2All (P2)", p_s3_mix, "#2563eb"),
    ]
    x = np.arange(len(tasks)) * 1.35
    w = 0.20
    for idx, (lab, md, col) in enumerate(series):
        vals = [md["scores"][t] * 100.0 for t in tasks]
        bars = ax1.bar(x + (idx - 2.0) * w, vals, width=w, color=col, label=lab, alpha=0.92)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=9)
    ax1.set_ylim(20, 95)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("Per-Task Zero-Shot Scores (Step 1 → Step 2 → Step 3 All-to-All)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

    stages = ["Intact\n(0%)", "Step 1\nPruned 15%", "Step 2\nBio+Rand Iso", "Step 3\nBio All2All P2", "Step 3 Bio+Rand\nAll2All P2"]
    stage_dicts = [p_intact, p_pruned, s2_bio_rand, p_s3_bio, p_s3_mix]
    xs = np.arange(len(stages))
    all_ys: list[float] = []
    for ak, col, mk, lab in (
        ("macro_6_avg", "#2563eb", "o-", "Macro-6 Avg"),
        ("ood_avg", "#7c3aed", "^--", "Unseen OOD-2"),
        ("overall_8_avg", "#16a34a", "s-", "Overall-8 Avg"),
    ):
        ys = [d[ak] * 100.0 for d in stage_dicts]
        all_ys.extend(ys)
        ax2.plot(xs, ys, mk, color=col, linewidth=2.2, label=lab)
        for xi, yi in zip(xs, ys):
            if ak == "ood_avg":
                off = 0.50
            elif ak == "macro_6_avg":
                m_val, o_val = stage_dicts[xi]["macro_6_avg"] * 100.0, stage_dicts[xi]["overall_8_avg"] * 100.0
                off = 0.50 if m_val >= o_val else -0.65
            else:
                m_val, o_val = stage_dicts[xi]["macro_6_avg"] * 100.0, stage_dicts[xi]["overall_8_avg"] * 100.0
                off = 0.50 if o_val > m_val else -0.65
            ax2.text(xi, yi + off, f"{yi:.1f}%", ha="center", va="bottom" if off > 0 else "top", fontsize=7.5, color=col, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=8.5)
    ax2.set_ylim(min(all_ys) - 2.2, max(all_ys) + 2.5)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ppl_txt = "WikiPPL: " + " → ".join(f"{d['wiki_ppl']:.1f}" for d in stage_dicts)
    ax2.set_title(f"Step 1 → Step 2 → Step 3 Trajectory\n({ppl_txt})", fontsize=10.0, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    fig.suptitle("SmolLM2-135M Step 3: Bidirectional All-to-All Connectome Over Replaced Slots", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step3_progression_and_benchmarks.png", dpi=180)
    plt.close(fig)

    # 2. 30x30 Connectome Matrix & Per-Layer Sparsity/Deltas
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    mix = conds["step3_bio_plus_random_all2all"]
    mat = np.array(mix["connectome_diagnostics"]["layer_abs_matrix"], dtype=float)
    im = ax1.imshow(mat * 1e3, cmap="magma", origin="lower", aspect="auto")
    ax1.set_xlabel("Source Layer (0..29)")
    ax1.set_ylabel("Destination Layer (0..29)")
    ax1.set_title(f"30×30 Learned Connectome |W| (×1e-3)\n(960 Axons, {mix['active_synapses']:,} E/I Synapses)", fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ly = np.arange(30)
    pl_mix = mix["per_layer_eval_stats"]
    ax2.plot(ly, [d.get("sparsity", 0.0) * 100.0 for d in pl_mix], "o-", color="#dc2626", linewidth=2.0, label="Bio Silence (%)")
    ax2.set_xlabel("Transformer Layer (0..29)")
    ax2.set_ylabel("Biological Silence (%)", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.grid(alpha=0.25)
    ax2b = ax2.twinx()
    ax2b.plot(ly, [d.get("bio_rel_delta_norm", 0.0) for d in pl_mix], "^--", color="#2563eb", linewidth=1.8, label="Bio rel_delta")
    ax2b.plot(ly, [d.get("rand_rel_delta_norm", 0.0) for d in pl_mix], "s:", color="#ea580c", linewidth=1.8, label="Rand rel_delta")
    ax2b.set_ylabel("Residual Contribution (||delta|| / ||x||)")
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2b.legend(loc="upper right", fontsize=8.0)
    ax2.set_title("Per-Layer Bio Silence vs. Residual Contributions", fontweight="bold")
    fig.suptitle("Step 3 Bio+Random All-to-All Anatomy", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step3_connectome_anatomy_30x30.png", dpi=180)
    plt.close(fig)

    # 3. Convergence, Top-Down Causal Lesion & 100-Pass Stability
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))
    for ck, col, lab in (
        ("step3_bio_all2all", "#16a34a", "Bio All2All (P2)"),
        ("step3_bio_plus_random_all2all", "#2563eb", "Bio+Rand All2All (P2)"),
    ):
        vc = conds[ck]["val_curve"]
        ax1.plot([r["step"] for r in vc], [r["p2"] * 100.0 for r in vc], "o-", color=col, linewidth=2.0, label=lab)
    ax1.axvline(summary["phase_a_steps"], color="gray", linestyle=":", label="Phase A→B")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Val P2 Reasoning Acc (%)")
    ax1.set_title("Validation P2 Reasoning Curve", fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0)

    les_intact = mix["passes"]["pass_2"]
    les_notd = mix["top_down_lesion"]
    ltasks = ["Macro-6", "ARC-C", "BoolQ", "Wino", "OOD-2"]
    v_in = [
        les_intact["macro_6_avg"] * 100.0,
        les_intact["scores"]["arc_challenge"] * 100.0,
        les_intact["scores"]["boolq"] * 100.0,
        les_intact["scores"]["winogrande"] * 100.0,
        les_intact["ood_avg"] * 100.0,
    ]
    v_nt = [
        les_notd["macro_6_avg"] * 100.0,
        les_notd["scores"]["arc_challenge"] * 100.0,
        les_notd["scores"]["boolq"] * 100.0,
        les_notd["scores"]["winogrande"] * 100.0,
        les_notd["ood_avg"] * 100.0,
    ]
    xl = np.arange(len(ltasks))
    ax2.bar(xl - 0.18, v_in, width=0.35, color="#2563eb", label="P2 Intact")
    ax2.bar(xl + 0.18, v_nt, width=0.35, color="#ef4444", hatch="//", label="P2 No-TD Lesion")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(ltasks, fontsize=9)
    ax2.set_ylim(min(v_in + v_nt) - 4.0, max(v_in + v_nt) + 4.0)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Top-Down Causal Lesion (Bio+Rand)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="best", fontsize=8.0)

    for ck, col, lab in (
        ("step3_bio_all2all", "#16a34a", "Bio All2All"),
        ("step3_bio_plus_random_all2all", "#2563eb", "Bio+Rand All2All"),
    ):
        curve = conds[ck]["stability_100"]["curves"]["rel_step_delta"]
        ax3.plot(np.arange(1, len(curve) + 1), curve, color=col, linewidth=1.8, label=lab)
    ax3.set_xscale("log")
    ax3.set_xlabel("Pass Index (1..100, log)")
    ax3.set_ylabel("Relative Step Delta")
    ax3.set_title("100-Pass Global Connectome Stability", fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.0)
    fig.suptitle("Step 3 Validation, Top-Down Causal Lesion & 100-Pass Dynamics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step3_convergence_lesion_and_100pass.png", dpi=180)
    plt.close(fig)


def run_condition(
    spec: dict[str, Any],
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

    pruned_base, _ = load_pruned_model_from_checkpoint(pruned_ckpt, device=device, dtype=torch.bfloat16)
    model = SurgicalConnectomeLLM(
        pruned_base,
        k_bio=int(spec["k_bio"]),
        k_rand=int(spec["k_rand"]),
        c_bus=32,
        gate_init=0.25,
        use_triton=True,
        seed=args.seed,
    ).to(device)

    trainable_params = model.trainable_parameter_count()
    total_params = sum(p.numel() for p in model.parameters())
    active_synapses = model.active_synapse_count()

    rand_params = [p for n, p in model.named_parameters() if p.requires_grad and ("rx_rand" in n or "rand_branch" in n)]
    bio_params = [p for n, p in model.named_parameters() if p.requires_grad and ("rx_rand" not in n and "rand_branch" not in n)]
    param_groups = [{"params": bio_params, "lr": args.lr_bio}]
    if rand_params:
        param_groups.append({"params": rand_params, "lr": args.lr_rand})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_warmup(args.steps, warmup=50))

    val_wiki = wiki_chunks["validation"][:16]
    v0 = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=2)
    vp0, _ = eval_ppl_and_stats(model, val_wiki, device, batch_size=8, collect_stats=False)
    best_score = max(v0["acc_by_pass"]["1"], v0["acc_by_pass"]["2"])
    best_ppl = float(vp0)
    best_step = 0
    best_state = model.adapter_state_dict()
    val_curve: list[dict[str, Any]] = [{"step": 0, "p1": v0["acc_by_pass"]["1"], "p2": v0["acc_by_pass"]["2"], "val_wiki_ppl": best_ppl}]
    print(
        f"\n=== {cname} ({spec['label']}) | trainable={trainable_params:,} ({total_params:,} total, synapses={active_synapses:,}) "
        f"| init P1/P2=[{v0['acc_by_pass']['1']*100:.2f}, {v0['acc_by_pass']['2']*100:.2f}]% WikiValPPL={best_ppl:.2f} ===",
        flush=True,
    )

    wiki_tr = wiki_chunks["train"]
    mc_pools = pools["mc_pools"]
    mc_keys = [k for k in mc_pools if mc_pools[k]]
    gsm_pool = pools["gsm8k_train"]
    grad_accum = max(1, int(args.grad_accum))
    all_trainable = [p for p in model.parameters() if p.requires_grad]
    t0 = time.time()

    for step_idx in range(args.steps):
        model.train()
        optimizer.zero_grad()
        loss_sum = 0.0
        for micro in range(grad_accum):
            if step_idx < args.phase_a_steps:
                if (step_idx * grad_accum + micro) % 2 == 0:
                    idx = torch.randint(0, wiki_tr.size(0), (4,))
                    batch = wiki_tr[idx].to(device)
                else:
                    idx = torch.randint(0, qa_chunks.size(0), (4,))
                    batch = qa_chunks[idx].to(device)
                n_loops = 2 if (step_idx % 4 == 3 and micro == 0) else 1
                readout = (1, 2) if n_loops == 2 else (1,)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = model.forward_passes(batch, n_loops=n_loops, detach_between_loops=False, readout_passes=readout)
                    loss_p = 0.0
                    for pk in readout:
                        ce = F.cross_entropy(lg_map[pk][:, :-1, :].reshape(-1, lg_map[pk].shape[-1]).float(), batch[:, 1:].reshape(-1))
                        loss_p = loss_p + (ce if len(readout) == 1 else (0.4 * ce if pk == 1 else 0.6 * ce))
                    loss = loss_p / float(grad_accum)
            else:
                r = rng.random()
                if r < 0.55:
                    tk = rng.choice(mc_keys)
                    item = rng.choice(mc_pools[tk])
                    inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, item, max_len=144)
                    attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
                    inp = inp_cpu.to(device)
                    gold = int(item["gold"])
                    gold_t = torch.tensor([gold], dtype=torch.long, device=device)
                    n_loops = 2 if (step_idx % 3 == 2 and micro == 0) else 1
                    readout = (1, 2) if n_loops == 2 else (1,)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg_map = model.forward_passes(inp, attention_mask=attn, n_loops=n_loops, detach_between_loops=False, readout_passes=readout)
                        loss_p = 0.0
                        for pk in readout:
                            sc = score_mc_choices_from_logits(lg_map[pk], inp, p_len, c_lens)
                            ce = F.cross_entropy((2.0 * sc).unsqueeze(0), gold_t) + 0.05 * (-sc[gold])
                            loss_p = loss_p + (ce if len(readout) == 1 else (0.4 * ce if pk == 1 else 0.6 * ce))
                        loss = loss_p / float(grad_accum)
                elif r < 0.70 and gsm_pool:
                    cot_ex = [rng.choice(gsm_pool)]
                    b_ids, b_attn, b_msk = build_cot_batch(tokenizer, cot_ex, max_len=176)
                    b_ids, b_attn = b_ids.to(device), b_attn.to(device)
                    s_msk = b_msk[:, 1:].to(device) > 0.5
                    s_tg = b_ids[:, 1:]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg = model.forward_passes(b_ids, attention_mask=b_attn, n_loops=1, readout_passes=(1,))[1]
                        ce = F.cross_entropy(lg[:, :-1, :][s_msk].float(), s_tg[s_msk]) if s_msk.any() else (lg[:, :1, :1].float() * 0.0).sum()
                        loss = ce / float(grad_accum)
                else:
                    if rng.random() < 0.5:
                        idx = torch.randint(0, wiki_tr.size(0), (2,))
                        batch = wiki_tr[idx].to(device)
                    else:
                        idx = torch.randint(0, qa_chunks.size(0), (2,))
                        batch = qa_chunks[idx].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg = model.forward_passes(batch, n_loops=1, readout_passes=(1,))[1]
                        loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]).float(), batch[:, 1:].reshape(-1)) / float(grad_accum)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"{cname} non-finite loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        scheduler.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.steps:
            vres = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=2)
            vp, _ = eval_ppl_and_stats(model, val_wiki, device, batch_size=8, collect_stats=False)
            p1a, p2a = float(vres["acc_by_pass"]["1"]), float(vres["acc_by_pass"]["2"])
            val_curve.append({"step": done, "p1": p1a, "p2": p2a, "val_wiki_ppl": float(vp)})
            sc_cand = max(p1a, p2a)
            fluent_ok = float(vp) <= 26.0
            better = (sc_cand, -float(vp)) >= (best_score, -best_ppl)
            tag = "kept"
            if (fluent_ok and better) or (best_step == 0 and done == args.eval_every):
                best_score = sc_cand
                best_ppl = float(vp)
                best_step = done
                best_state = model.adapter_state_dict()
                tag = "*NEW BEST*"
            phase = "PhaseA" if done <= args.phase_a_steps else "PhaseB"
            print(
                f"  [{cname}-{phase}] step {done:4d}/{args.steps} | loss={loss_sum:.4f} | P1/P2=[{p1a*100:.1f}, {p2a*100:.1f}]% "
                f"| WikiPPL={vp:.2f} | best={best_score*100:.2f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    train_time_sec = time.time() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    ckpt_path = ckpt_dir / f"smollm2_{cname}.pt"
    torch.save({"adapter_state": best_state, "k_bio": spec["k_bio"], "k_rand": spec["k_rand"], "c_bus": 32, "best_step": best_step}, ckpt_path)

    model.load_adapter_state_dict(best_state, device=device)
    passes = eval_all_tasks(model, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device, pass_nums=(1, 2))

    model.eval_loops = 2
    model.eval_disable_top_down = True
    td_lesion = evaluate_pruned_variant(model, tokenizer, benchmarks, ood_benchmarks, wiki_chunks["test"], device)
    model.eval_disable_top_down = False
    model.eval_loops = 1

    wiki_ppl_by_pass: dict[str, float] = {}
    for lp in (1, 2, 3, 6):
        model.eval_loops = lp
        wp, _ = eval_ppl_and_stats(model, wiki_chunks["test"], device, batch_size=8, collect_stats=False)
        wiki_ppl_by_pass[f"pass_{lp}"] = float(wp)
    model.eval_loops = 1

    per_layer_eval_stats, global_eval_stats = _collect_layer_stats(model, wiki_chunks["test"], device, pass_num=2)
    conn_diag = model.analyze_connectome()
    p_ids = torch.tensor(tokenizer.encode("When ice melts in warm water, it", add_special_tokens=False)[:20], device=device).unsqueeze(0)
    stab_100 = model.probe_connectome_dynamics(p_ids, n_passes=100)

    p1m, p2m = passes["pass_1"], passes["pass_2"]
    print(
        f"-> {cname}: P1 Macro6={p1m['macro_6_avg']*100:.2f}% OOD={p1m['ood_avg']*100:.2f}% | "
        f"P2 Macro6={p2m['macro_6_avg']*100:.2f}% OOD={p2m['ood_avg']*100:.2f}% | "
        f"NoTD Macro6={td_lesion['macro_6_avg']*100:.2f}% OOD={td_lesion['ood_avg']*100:.2f}% | "
        f"WikiPPL P1/2/3/6={[round(wiki_ppl_by_pass[f'pass_{p}'], 2) for p in (1,2,3,6)]}",
        flush=True,
    )

    del optimizer, scheduler, model, pruned_base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": spec["label"],
        "k_bio": int(spec["k_bio"]),
        "k_rand": int(spec["k_rand"]),
        "c_bus": 32,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "active_synapses": active_synapses,
        "best_step": best_step,
        "ckpt_filename": ckpt_path.name,
        "train_time_sec": train_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "val_curve": val_curve,
        "passes": passes,
        "top_down_lesion": td_lesion,
        "wiki_ppl_by_pass": wiki_ppl_by_pass,
        "per_layer_eval_stats": per_layer_eval_stats,
        "global_eval_stats": global_eval_stats,
        "connectome_diagnostics": conn_diag,
        "stability_100": stab_100,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Connect all replaced neurons all-to-all across 30 layers")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_surgery_step3")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--phase-a-steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-bio", type=float, default=8e-4)
    parser.add_argument("--lr-rand", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else root / args.ckpt_dir
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pruned_ckpt = ckpt_dir / "smollm2_step1_pruned_uniform15.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Step 3 All-to-All Surgical Connectome on {MODEL_ID} ({device}, {gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)
    pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=60)

    step2_path = root / "results_surgery_step2" / "summary_step2_replace.json"
    with open(step2_path) as f:
        step2_summary = json.load(f)

    cond_results: dict[str, Any] = {
        "intact_0pct": step2_summary["conditions"]["intact_0pct"],
        "pruned_uniform15pct": step2_summary["conditions"]["pruned_uniform15pct"],
        "step2_bio_plus_random_ref": step2_summary["conditions"]["step2_bio_plus_random"]["metrics"],
    }
    for spec in CONDITIONS:
        cond_results[spec["name"]] = run_condition(
            spec,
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

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "pruned_base_ckpt_filename": pruned_ckpt.name,
        "steps": int(args.steps),
        "phase_a_steps": int(args.phase_a_steps),
        "lr_bio": float(args.lr_bio),
        "lr_rand": float(args.lr_rand),
        "conditions": cond_results,
    }
    with open(out_dir / "summary_step3_connectome.json", "w") as f:
        json.dump(summary, f, indent=2)
    make_step3_plots(summary, step2_summary, out_dir)
    print(f"\nSaved Step 3 summary & plots -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
