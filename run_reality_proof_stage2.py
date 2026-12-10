"""Phase B: 3-Way Stage-2 Showdown on HuggingFaceTB/SmolLM2-135M (~3.41M–3.66M total params).

Tests the core hybrid thesis under identical base, seed, KL-anchored objective, and 10 benchmarks (3,000 items):
B1. ctrl_iso_lora_large: All-30L Iso-LoRA r=12 (3,663,360 params), trained 1,700 combined steps (100 S1A + 1,600 S1B).
B2. ctrl_nonbio_lora_loop: 2-Stage Locked-P1 L11..18 Non-Bio Loop (3,457,762 total params):
    Stage 1 = Iso-LoRA r=8 (2.44M, 1,100 steps) -> Stage 2 = Stacked Pass-Gated LoRA r=12 + Dense Bridge (1.02M, 600 steps).
B3. bio_hybrid_stateful_loop: 2-Stage Locked-P1 L11..18 Stateful Bio-Hybrid (3,409,667 total params):
    Stage 1 = Local Bio-LIF 64n (2.39M, 1,100 steps) -> Stage 2 = AwakenedMidLoopLoRALLM r=12 + Bio LIF Bridge (1.02M, 600 steps, carry_pulse_state=True).

Plus exact within-model causal tests on B3 (P3 Stateful vs P3 Stateless vs P1 Locked vs No-Bridge vs No-LoRA),
9-task Adaptive Margin Early-Exit Frontier, and exact two-sided McNemar paired significance tests.
"""

from __future__ import annotations

import os

os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
except Exception:
    pass

from awakened_connectome import (
    AwakenedConnectomePulseLLM,
    AwakenedMidLoopLoRALLM,
    IsoLoRALM,
    LoRAMidLoopControlLM,
)
from neuron_surgery import EvalCompatWrapper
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
from run_reasoning_loop_benchmark import _build_step_schedule
from run_reality_proof_stage1 import (
    ALL_10,
    CORE_6,
    OOD_4,
    UNSEEN_2,
    _compute_mcnemar_suite,
    _cosine_warmup,
    _kl_distill_loss,
    _load_unseen_benchmarks,
    _strip_hits,
    eval_10_benchmarks,
    mcnemar_exact,
    train_stage1_model,
)
from run_smartness_benchmark import MODEL_ID, SEQ_LEN, eval_ppl_and_stats, load_heldout_benchmarks

MC_9 = ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "boolq", "winogrande", "mmlu_300", "hellaswag_300")


def _eval_with_mode(
    model: Any,
    tokenizer,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    extra_ood: dict[str, Any],
    wiki_test: torch.Tensor,
    device: torch.device,
    n_loops: int,
    carry_state: bool = False,
    collect_gen: bool = False,
) -> dict[str, Any]:
    if hasattr(model, "eval_carry_state"):
        model.eval_carry_state = bool(carry_state)
    res = eval_10_benchmarks(
        model,
        tokenizer,
        benchmarks,
        ood_benchmarks,
        extra_ood,
        wiki_test,
        device,
        n_loops=int(n_loops),
        collect_gen=collect_gen,
    )
    if hasattr(model, "eval_carry_state"):
        model.eval_carry_state = False
    return res


def train_stage2_loop_model(
    model_name: str,
    build_fn: Callable[[], Any],
    tokenizer,
    wiki_chunks: dict[str, torch.Tensor],
    val_items: list[dict[str, Any]],
    pools: dict[str, Any],
    device: torch.device,
    ckpt_path: Path,
    s2_steps: int,
    eval_every: int,
    seed: int,
    resume: bool,
    carry_pulse_state: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], int, float, float, float]:
    """Train Stage-2 Locked-P1 L11..18 refinement (shared across B2 & B3 for zero confound)."""
    if resume and ckpt_path.exists():
        print(f"  [Resume {model_name}] Loading cached {ckpt_path.name}...", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return (
            ck["adapter_state"],
            list(ck.get("curve", [])),
            int(ck.get("best_step", 0)),
            float(ck.get("init_p1_diff", 0.0)),
            float(ck.get("train_time_sec", 0.0)),
            float(ck.get("peak_vram_mb", 0.0)),
        )

    torch.manual_seed(seed + 500)
    random.seed(seed + 500)
    model = build_fn().to(device)

    val_wiki = wiki_chunks["validation"][:16]
    wiki_tr = wiki_chunks["train"]
    probe_seq = wiki_chunks["validation"][:2, :32].to(device)
    model.eval()
    with torch.no_grad():
        s1_ref = model.connectome if hasattr(model, "connectome") else model.stage1_lora
        ref_lg = s1_ref.forward_passes(probe_seq, n_loops=1, readout_passes=(1,))[1].float()
        mid_lg = model.forward_passes(probe_seq, n_loops=1, carry_pulse_state=False, readout_passes=(1,))[1].float()
        init_p1_diff = float((ref_lg - mid_lg).abs().max().item())
    if init_p1_diff > 1e-5:
        raise RuntimeError(f"{model_name} failed Locked-P1 check: init_p1_diff={init_p1_diff:.3e}")

    lora_params = [p for _, m in model.lora_modules for p in (m.lora_A, m.lora_B) if p.requires_grad]
    bridge_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    all_params = lora_params + bridge_params
    n_trainable = sum(p.numel() for p in all_params)
    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"\n=== STAGE 2 {model_name} | s2_trainable={n_trainable:,} (LoRA={n_lora:,}) "
        f"| carry_state={carry_pulse_state} | init_P1_diff={init_p1_diff:.2e} ===",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    norm_denom = 1.85

    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": 2.5e-4}, {"params": bridge_params, "lr": 8.0e-4}],
        weight_decay=0.01,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_warmup(s2_steps, warmup=min(40, max(1, s2_steps // 10))))
    schedule = _build_step_schedule(pools["mc_pools"], pools["gsm8k_train"], wiki_tr, steps=s2_steps, seed=seed + 2000)

    v0 = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=3, carry_pulse_state=carry_pulse_state)
    model.eval_loops = 3
    if hasattr(model, "eval_carry_state"):
        model.eval_carry_state = bool(carry_pulse_state)
    vp0, _ = eval_ppl_and_stats(EvalCompatWrapper(model), val_wiki, device, batch_size=8, collect_stats=False)
    if hasattr(model, "eval_carry_state"):
        model.eval_carry_state = False

    best_acc = max(float(v0["acc_by_pass"]["2"]), float(v0["acc_by_pass"]["3"]))
    best_net3 = int(v0["flips"]["p1_to_p3"]["net_gain"])
    best_ppl = float(vp0)
    best_step = 0
    best_state = copy.deepcopy(model.adapter_state_dict())
    curve: list[dict[str, Any]] = [{"step": 0, **v0, "val_wiki_ppl_p3": best_ppl}]

    for step_idx in range(s2_steps):
        model.train()
        opt.zero_grad()
        pack = schedule[step_idx]
        loss_val = 0.0

        # 1. MC items with KL-anchored multi-pass self-correction
        for mc_item in pack["mc"]:
            inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, mc_item, max_len=144)
            attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
            inp = inp_cpu.to(device)
            gold = int(mc_item["gold"])
            gold_t = torch.tensor([gold], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg_map = model.forward_passes(
                    inp,
                    attention_mask=attn,
                    n_loops=3,
                    detach_between_loops=False,
                    carry_pulse_state=carry_pulse_state,
                    readout_passes=(1, 2, 3),
                )
                p1_det = lg_map[1].detach()
                sc2 = score_mc_choices_from_logits(lg_map[2], inp, p_len, c_lens)
                sc3 = score_mc_choices_from_logits(lg_map[3], inp, p_len, c_lens)
                ce2 = F.cross_entropy((2.0 * sc2).unsqueeze(0), gold_t) + 0.05 * (-sc2[gold])
                ce3 = F.cross_entropy((2.0 * sc3).unsqueeze(0), gold_t) + 0.05 * (-sc3[gold])
                kl2 = _kl_distill_loss(lg_map[2], p1_det, token_mask=attn, temp=1.5)
                kl3 = _kl_distill_loss(lg_map[3], p1_det, token_mask=attn, temp=1.5)
                sc_mc = (0.50 / norm_denom) * (0.35 * ce2 + 0.65 * ce3 + 0.12 * (0.4 * kl2 + 0.6 * kl3))
            if not torch.isfinite(sc_mc):
                raise FloatingPointError(f"{model_name} non-finite MC loss at step {step_idx+1}")
            sc_mc.backward()
            loss_val += float(sc_mc.detach().item())

        # 2. GSM8K CoT batch on Pass 2
        cot_ids, cot_attn, cot_mask = build_cot_batch(tokenizer, pack["gsm"], max_len=208)
        cot_ids, cot_attn = cot_ids.to(device), cot_attn.to(device)
        s_msk = cot_mask[:, 1:].to(device) > 0.5
        s_tg = cot_ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg_cot = model.forward_passes(
                cot_ids,
                attention_mask=cot_attn,
                n_loops=2,
                detach_between_loops=False,
                carry_pulse_state=carry_pulse_state,
                readout_passes=(2,),
            )[2]
            ce_cot = (
                F.cross_entropy(lg_cot[:, :-1, :][s_msk].float(), s_tg[s_msk])
                if s_msk.any()
                else (lg_cot[:, :1, :1].float() * 0.0).sum()
            )
            sc_cot = (0.45 / norm_denom) * ce_cot
        sc_cot.backward()
        loss_val += float(sc_cot.detach().item())

        # 3. WikiText general-language + strong Pass-1 KL anchor (keeps OOD & WikiPPL intact)
        wb = wiki_tr[pack["wiki_idx"], :192].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg_w = model.forward_passes(
                wb,
                n_loops=3,
                detach_between_loops=False,
                carry_pulse_state=carry_pulse_state,
                readout_passes=(1, 2, 3),
            )
            w_p1_det = lg_w[1].detach()
            v_dim = lg_w[2].shape[-1]
            ce_w2 = F.cross_entropy(lg_w[2][:, :-1, :].reshape(-1, v_dim).float(), wb[:, 1:].reshape(-1))
            ce_w3 = F.cross_entropy(lg_w[3][:, :-1, :].reshape(-1, v_dim).float(), wb[:, 1:].reshape(-1))
            kl_w2 = _kl_distill_loss(lg_w[2], w_p1_det, temp=1.5)
            kl_w3 = _kl_distill_loss(lg_w[3], w_p1_det, temp=1.5)
            sc_w = (0.40 / norm_denom) * (0.45 * (0.4 * ce_w2 + 0.6 * ce_w3) + 0.55 * (0.4 * kl_w2 + 0.6 * kl_w3))
        sc_w.backward()
        loss_val += float(sc_w.detach().item())

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        done = step_idx + 1
        if done % eval_every == 0 or done == s2_steps:
            vs = eval_reasoning_val_and_flips(
                model, val_items, tokenizer, device, n_loops=3, carry_pulse_state=carry_pulse_state
            )
            model.eval_loops = 3
            if hasattr(model, "eval_carry_state"):
                model.eval_carry_state = bool(carry_pulse_state)
            vp, _ = eval_ppl_and_stats(EvalCompatWrapper(model), val_wiki, device, batch_size=8, collect_stats=False)
            if hasattr(model, "eval_carry_state"):
                model.eval_carry_state = False

            p1v = float(vs["acc_by_pass"]["1"])
            p2v = float(vs["acc_by_pass"]["2"])
            p3v = float(vs["acc_by_pass"]["3"])
            net3 = int(vs["flips"]["p1_to_p3"]["net_gain"])
            curve.append({"step": done, **vs, "val_wiki_ppl_p3": float(vp)})
            tag = "kept"
            if (float(vp) <= 17.5 and (max(p2v, p3v), net3, -float(vp)) >= (best_acc, best_net3, -best_ppl)) or (
                best_step == 0 and done == eval_every
            ):
                best_acc = max(p2v, p3v)
                best_net3 = net3
                best_ppl = float(vp)
                best_step = done
                best_state = copy.deepcopy(model.adapter_state_dict())
                tag = "*NEW BEST*"
            print(
                f"  [{model_name}] step {done:4d}/{s2_steps} | loss={loss_val:.4f} "
                f"| P1/2/3=[{p1v*100:.1f}, {p2v*100:.1f}, {p3v*100:.1f}]% (netP3={net3:+d}) "
                f"| WikiValPPL={vp:.2f} | best={best_acc*100:.2f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    train_time = time.time() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "adapter_state": best_state,
            "best_step": best_step,
            "init_p1_diff": init_p1_diff,
            "train_time_sec": train_time,
            "peak_vram_mb": peak_vram,
            "curve": curve,
            "s2_trainable_params": n_trainable,
            "s2_lora_params": n_lora,
        },
        ckpt_path,
    )
    del opt, sched, all_params, lora_params, bridge_params, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, curve, best_step, init_p1_diff, train_time, peak_vram


@torch.no_grad()
def eval_adaptive_9mc_frontier(
    model: AwakenedMidLoopLoRALLM,
    tokenizer,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    extra_ood: dict[str, Any],
    device: torch.device,
    carry_state: bool = True,
) -> dict[str, Any]:
    """Compute P1->P2/P3 item flips & Adaptive Margin Early-Exit Frontier across all 2,700 MC items."""
    model.eval()
    model.set_collect_stats(False)
    pad_id = tokenizer.pad_token_id
    all_sources = {**benchmarks, **ood_benchmarks, **extra_ood}

    all_recs: list[dict[str, Any]] = []
    per_task: dict[str, Any] = {}
    for task_name in MC_9:
        items = all_sources[task_name]
        flat_seqs: list[list[int]] = []
        meta: list[tuple[int, int, int, int]] = []
        for q_idx, it in enumerate(items):
            p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
            for c_idx, ch in enumerate(it["choices"]):
                c_ids = tokenizer.encode(" " + str(ch).strip(), add_special_tokens=False)
                if not c_ids:
                    c_ids = [pad_id]
                full = p_ids + c_ids
                if len(full) > SEQ_LEN:
                    full = full[-SEQ_LEN:]
                c_len = min(len(c_ids), len(full) - 1)
                flat_seqs.append(full)
                meta.append((q_idx, c_idx, len(full) - c_len, c_len))

        scores_p: dict[int, list[dict[int, float]]] = {pk: [{} for _ in range(len(items))] for pk in (1, 2, 3)}
        for b_start in range(0, len(flat_seqs), 8):
            sub_seqs = flat_seqs[b_start : b_start + 8]
            sub_meta = meta[b_start : b_start + 8]
            max_len = max(len(s) for s in sub_seqs)
            inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
            for row_i, s in enumerate(sub_seqs):
                inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[row_i, : len(s)] = 1

            lg_map = model.forward_passes(
                inp,
                attention_mask=attn,
                n_loops=3,
                detach_between_loops=True,
                carry_pulse_state=bool(carry_state),
                readout_passes=(1, 2, 3),
            )
            for pk in (1, 2, 3):
                lp = F.log_softmax(lg_map[pk].float(), dim=-1)
                for row_i, (q_idx, c_idx, start_pos, c_len) in enumerate(sub_meta):
                    if c_len <= 0:
                        scores_p[pk][q_idx][c_idx] = -1e9
                    else:
                        tok_ids = inp[row_i, start_pos : start_pos + c_len]
                        tok_lp = lp[row_i, start_pos - 1 : start_pos - 1 + c_len, :].gather(1, tok_ids.unsqueeze(1)).squeeze(1)
                        scores_p[pk][q_idx][c_idx] = float(tok_lp.mean().item())

        t_recs: list[dict[str, Any]] = []
        for q_idx, it in enumerate(items):
            gold = int(it["gold"])
            s1, s2, s3 = scores_p[1][q_idx], scores_p[2][q_idx], scores_p[3][q_idx]
            p1 = max(s1.keys(), key=lambda k: s1[k])
            p2 = max(s2.keys(), key=lambda k: s2[k])
            p3 = max(s3.keys(), key=lambda k: s3[k])
            v1 = sorted(s1.values(), reverse=True)
            rec = {
                "is_ood": task_name in OOD_4,
                "p1_margin": float(v1[0] - v1[1]) if len(v1) >= 2 else 0.0,
                "p1_ok": int(p1 == gold),
                "p2_ok": int(p2 == gold),
                "p3_ok": int(p3 == gold),
            }
            t_recs.append(rec)
            all_recs.append(rec)

        per_task[task_name] = {
            "acc_p1": float(np.mean([r["p1_ok"] for r in t_recs])),
            "acc_p2": float(np.mean([r["p2_ok"] for r in t_recs])),
            "acc_p3": float(np.mean([r["p3_ok"] for r in t_recs])),
            "p1_to_p3_net": int(sum(r["p3_ok"] - r["p1_ok"] for r in t_recs)),
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()

    extra_per_loop = float(model.loop_end - model.loop_start) / float(model.num_layers)
    margins = np.array([r["p1_margin"] for r in all_recs], dtype=np.float64)
    p1_ok = np.array([r["p1_ok"] for r in all_recs], dtype=np.float64)
    p2_ok = np.array([r["p2_ok"] for r in all_recs], dtype=np.float64)
    p3_ok = np.array([r["p3_ok"] for r in all_recs], dtype=np.float64)

    def _sweep(tgt: np.ndarray, mult: float) -> list[dict[str, float]]:
        pts: list[dict[str, float]] = []
        for q in np.linspace(0.0, 1.0, 11):
            if q == 0.0:
                tau, ex = float("-inf"), np.ones_like(margins, dtype=bool)
            elif q == 1.0:
                tau, ex = float("inf"), np.zeros_like(margins, dtype=bool)
            else:
                tau = float(np.quantile(margins, q))
                ex = margins >= tau
            ex_f = float(ex.mean())
            comb = np.where(ex, p1_ok, tgt)
            pts.append(
                {
                    "quantile": float(q),
                    "compute_ratio": 1.0 + (1.0 - ex_f) * (mult * extra_per_loop),
                    "mc9_acc": float(comb.mean()),
                    "exit_p1_frac": ex_f,
                }
            )
        return pts

    return {
        "per_task": per_task,
        "overall_p1_to_p3_net": int(sum(r["p3_ok"] - r["p1_ok"] for r in all_recs)),
        "pareto_p1_to_p2": _sweep(p2_ok, 1.0),
        "pareto_p1_to_p3": _sweep(p3_ok, 2.0),
    }


def make_stage2_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = summary["references"]
    b1 = summary["b1_iso_lora_large"]
    b2 = summary["b2_nonbio_lora_loop"]
    b3 = summary["b3_bio_hybrid_stateful"]

    task_labels = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMB", "BoolQ\n(OOD)", "Wino\n(OOD)", "MMLU\n(Unseen)", "Hella\n(Unseen)"]
    bars_spec = [
        ("Intact Base (0p)", refs["intact_base"], "#64748b"),
        ("B1: Iso-LoRA Large r=12 (3.66M)", b1["eval"], "#dc2626"),
        ("B2: Non-Bio LoRA Loop P3 (3.46M)", b2["passes"]["pass_3"], "#f59e0b"),
        ("B3: Bio-Hybrid P1 Locked (2.39M)", b3["passes"]["pass_1"], "#0ea5e9"),
        ("B3: Bio-Hybrid P3 Stateful (3.41M)", b3["passes"]["pass_3_stateful"], "#16a34a"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    x = np.arange(len(ALL_10))
    w = 0.16
    for i, (lab, src, col) in enumerate(bars_spec):
        vals = [src["scores"][t] * 100.0 for t in ALL_10]
        ax.bar(x + (i - 2) * w, vals, width=w, color=col, alpha=0.92, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=8.5)
    ax.set_ylabel("Zero-Shot Accuracy (%)")
    ax.set_ylim(20, 92)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.8, ncol=2)
    ax.set_title("10-Task Breakdown: Equal-Compute & Stage-2 Showdown")

    ax = axes[1]
    aggs = ["Core-6\n(1,800)", "Unseen-2\n(600)", "OOD-4\n(1,200)", "All-10\n(3,000)"]
    xa = np.arange(len(aggs))
    for i, (lab, src, col) in enumerate(bars_spec):
        ys = [
            src["macro_6_avg"] * 100.0,
            src["unseen2_avg"] * 100.0,
            src["ood4_avg"] * 100.0,
            src["overall_10_avg"] * 100.0,
        ]
        bs = ax.bar(xa + (i - 2) * w, ys, width=w, color=col, alpha=0.92, label=f"{lab} | PPL {src['wiki_ppl']:.1f}")
        for b, v in zip(bs, ys):
            if i in (1, 2, 4):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(aggs, fontsize=9.0)
    ax.set_ylabel("Macro Average (%)")
    ax.set_ylim(34, 67)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.3)
    mcn = summary["mcnemar"]
    p_b1 = mcn["bio_p3s_vs_iso_lora_large"]["all10"]["p_value"]
    p_b2 = mcn["bio_p3s_vs_nonbio_loop_p3"]["all10"]["p_value"]
    p_p1 = mcn["bio_p3s_vs_bio_p1"]["all10"]["p_value"]
    ax.set_title(f"Aggregate Stage-2 Verdict (3,000 items)\nBio P3s vs B1 p={p_b1:.2e} | vs B2 p={p_b2:.2e} | vs P1 p={p_p1:.2e}", fontsize=9.8)
    fig.suptitle("SmolLM2-135M Phase B: Iso-Total-Param Stage-2 Showdown (1,700 Combined Steps)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "reality_proof_stage2_showdown.png", dpi=180)
    plt.close(fig)

    # Plot 2: Causal Mechanism Dissection & 9-MC Adaptive Frontier
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    ax = axes[0]
    mech_specs = [
        ("P1 (Locked)", b3["passes"]["pass_1"], "#64748b"),
        ("P2 Stateful", b3["passes"]["pass_2_stateful"], "#0284c7"),
        ("P3 Stateful", b3["passes"]["pass_3_stateful"], "#16a34a"),
        ("P3 Stateless\n(No Membrane)", b3["passes"]["pass_3_stateless"], "#f59e0b"),
        ("P3 Stfl\nNo Bridge", b3["ablations"]["no_bridge"], "#ef4444"),
        ("P3 Stfl\nNo LoRA", b3["ablations"]["no_lora"], "#7c3aed"),
    ]
    cats = ["Core-6", "OOD-4", "All-10"]
    xc = np.arange(len(cats))
    wm = 0.13
    for i, (mlab, src, col) in enumerate(mech_specs):
        vals = [src["macro_6_avg"] * 100.0, src["ood4_avg"] * 100.0, src["overall_10_avg"] * 100.0]
        ax.bar(xc + (i - 2.5) * wm, vals, width=wm, color=col, alpha=0.92, label=mlab.replace("\n", " "))
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(43, 66)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize=7.6)
    p_mem = mcn["bio_p3s_vs_stateless"]["all10"]["p_value"]
    p_br = mcn["bio_p3s_vs_no_bridge"]["all10"]["p_value"]
    ax.set_title(f"Bio-Hybrid Causal Ablations\nMembrane McNemar p={p_mem:.2e} | Bridge p={p_br:.2e}")

    ax = axes[1]
    ad = b3["adaptive_9mc"]
    pts2 = ad["pareto_p1_to_p2"]
    pts3 = ad["pareto_p1_to_p3"]
    ax.plot([p["compute_ratio"] for p in pts2], [p["mc9_acc"] * 100.0 for p in pts2], marker="o", color="#2563eb", linewidth=2.0, label="Adaptive P1 -> P2 Stateful")
    ax.plot([p["compute_ratio"] for p in pts3], [p["mc9_acc"] * 100.0 for p in pts3], marker="s", color="#16a34a", linewidth=2.0, label="Adaptive P1 -> P3 Stateful")
    best_p = max(pts3, key=lambda p: p["mc9_acc"])
    ax.annotate(
        f"Peak {best_p['mc9_acc']*100:.2f}%\n@{best_p['compute_ratio']:.2f}x",
        xy=(best_p["compute_ratio"], best_p["mc9_acc"] * 100.0),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=8.2,
        color="#16a34a",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#16a34a", "lw": 1.0},
    )
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.14)
    ax.set_xlabel("Relative Compute Ratio (1.00x = P1, 1.53x = Full P3)")
    ax.set_ylabel("9-Task MC Macro Accuracy (%, 2,700 items)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title(f"Adaptive Margin Frontier (Net P1->P3 flips={ad['overall_p1_to_p3_net']:+d})")

    fig.suptitle("Phase B Mechanism Proof: Stateful Biological Membranes & Early-Exit Scaling", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "reality_proof_stage2_mechanisms.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_reality_proof")
    parser.add_argument("--s1a-steps", type=int, default=100)
    parser.add_argument("--s1b-steps", type=int, default=1000)
    parser.add_argument("--s2-steps", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_stage2_showdown.json"

    if args.plot_only:
        with open(summary_path) as f:
            summary = json.load(f)
        make_stage2_plots(summary, out_dir)
        print(f"Replotted Stage 2 -> {out_dir}", flush=True)
        return

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Phase B Stage-2 Showdown on {MODEL_ID} ({device}, {gpu_name}) | seed={args.seed}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)
    extra_ood = _load_unseen_benchmarks()
    pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=60)
    wiki_test = wiki_chunks["test"]

    def _fresh_base() -> Any:
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)

    teacher = _fresh_base().to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    intact_base_res = eval_10_benchmarks(
        teacher, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1
    )

    # ---------------- B1: Iso-LoRA Large (r=12, 3.66M params, full combined 1,700 steps) ----------------
    b1_steps = args.s1b_steps + args.s2_steps
    b1_ckpt = ckpt_dir / f"ctrl_iso_lora_large_r12_s{args.seed}.pt"
    b1_state, b1_curve, b1_bstep, b1_tsec, b1_vram = train_stage1_model(
        model_name="ctrl_iso_lora_large_r12",
        build_fn=lambda: IsoLoRALM(_fresh_base(), rank=12, alpha=24.0),
        tokenizer=tokenizer,
        wiki_chunks=wiki_chunks,
        qa_chunks=qa_chunks,
        val_items=val_items,
        pools=pools,
        teacher=teacher,
        device=device,
        ckpt_path=b1_ckpt,
        s1a_steps=args.s1a_steps,
        s1b_steps=b1_steps,
        lr_1a=4e-4,
        lr_1b=3e-4,
        eval_every=200,
        seed=args.seed,
        resume=args.resume,
        multi_pass_mc=False,
    )
    m_b1 = IsoLoRALM(_fresh_base(), rank=12, alpha=24.0).to(device)
    m_b1.load_adapter_state_dict(b1_state, device=device)
    b1_res = eval_10_benchmarks(m_b1, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1, collect_gen=True)
    b1_params = m_b1.trainable_parameter_count()
    print(f"[B1 iso_lora_large r12] Core6={b1_res['macro_6_avg']*100:.2f}% OOD4={b1_res['ood4_avg']*100:.2f}% Unseen2={b1_res['unseen2_avg']*100:.2f}% All10={b1_res['overall_10_avg']*100:.2f}% WikiPPL={b1_res['wiki_ppl']:.2f} | params={b1_params:,}", flush=True)
    del m_b1
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- B2: Non-Bio 2-Stage LoRA Loop Control (r=8 S1 + r=12 L11..18 S2 = 3.46M) ----------------
    b2_s1_ckpt = ckpt_dir / f"ctrl_lora_r8_s{args.seed}.pt"
    b2_s1_state, b2_s1_curve, b2_s1_step, b2_s1_sec, b2_s1_vram = train_stage1_model(
        model_name="ctrl_lora_r8_s1",
        build_fn=lambda: IsoLoRALM(_fresh_base(), rank=8, alpha=16.0),
        tokenizer=tokenizer,
        wiki_chunks=wiki_chunks,
        qa_chunks=qa_chunks,
        val_items=val_items,
        pools=pools,
        teacher=teacher,
        device=device,
        ckpt_path=b2_s1_ckpt,
        s1a_steps=args.s1a_steps,
        s1b_steps=args.s1b_steps,
        lr_1a=4e-4,
        lr_1b=3e-4,
        eval_every=200,
        seed=args.seed,
        resume=args.resume,
        multi_pass_mc=False,
    )

    def _build_b2() -> LoRAMidLoopControlLM:
        s1 = IsoLoRALM(_fresh_base(), rank=8, alpha=16.0)
        s1.load_adapter_state_dict(b2_s1_state)
        return LoRAMidLoopControlLM(
            stage1_lora=s1,
            loop_start=11,
            loop_end=19,
            k_bridge=32,
            max_train_loops=3,
            lora_rank=12,
            lora_alpha=24.0,
            lora_active_from_pass=2,
        )

    b2_s2_ckpt = ckpt_dir / f"ctrl_nonbio_lora_loop_s{args.seed}.pt"
    b2_s2_state, b2_s2_curve, b2_s2_step, b2_p1_diff, b2_s2_sec, b2_s2_vram = train_stage2_loop_model(
        model_name="ctrl_nonbio_lora_loop",
        build_fn=_build_b2,
        tokenizer=tokenizer,
        wiki_chunks=wiki_chunks,
        val_items=val_items,
        pools=pools,
        device=device,
        ckpt_path=b2_s2_ckpt,
        s2_steps=args.s2_steps,
        eval_every=args.eval_every,
        seed=args.seed,
        resume=args.resume,
        carry_pulse_state=False,
    )
    m_b2 = _build_b2().to(device)
    m_b2.load_adapter_state_dict(b2_s2_state, device=device)
    m_b2.eval()
    b2_s1_params = sum(p.numel() for p in m_b2.stage1_lora.parameters() if p.numel() > 0 and any(p is q for _, m in m_b2.stage1_lora.lora_modules for q in (m.lora_A, m.lora_B)))
    b2_s2_params = m_b2.trainable_parameter_count()
    b2_passes = {
        "pass_1": _eval_with_mode(m_b2, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1),
        "pass_2": _eval_with_mode(m_b2, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=2),
        "pass_3": _eval_with_mode(m_b2, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=3, collect_gen=True),
    }
    saved_lg2 = m_b2.loop_gates.data.clone()
    m_b2.loop_gates.data.zero_()
    b2_no_bridge = _eval_with_mode(m_b2, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=3)
    m_b2.loop_gates.data.copy_(saved_lg2)
    print(f"[B2 nonbio_lora_loop P3 ] Core6={b2_passes['pass_3']['macro_6_avg']*100:.2f}% OOD4={b2_passes['pass_3']['ood4_avg']*100:.2f}% Unseen2={b2_passes['pass_3']['unseen2_avg']*100:.2f}% All10={b2_passes['pass_3']['overall_10_avg']*100:.2f}% WikiPPL={b2_passes['pass_3']['wiki_ppl']:.2f} | total_params={b2_s1_params+b2_s2_params:,}", flush=True)
    del m_b2
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- B3: Bio-Hybrid Stateful Mid-Loop (bio_local_lif S1 + Stateful AwakenedMidLoopLoRA S2 = 3.41M) ----------------
    b3_s1_ckpt = ckpt_dir / f"bio_local_lif_s{args.seed}.pt"
    b3_s1_state, b3_s1_curve, b3_s1_step, b3_s1_sec, b3_s1_vram = train_stage1_model(
        model_name="bio_local_lif",
        build_fn=lambda: AwakenedConnectomePulseLLM(
            _fresh_base(), nodes_per_layer=64, r_bus=128, use_axonal_bus=False, seed=args.seed, use_triton=True
        ),
        tokenizer=tokenizer,
        wiki_chunks=wiki_chunks,
        qa_chunks=qa_chunks,
        val_items=val_items,
        pools=pools,
        teacher=teacher,
        device=device,
        ckpt_path=b3_s1_ckpt,
        s1a_steps=args.s1a_steps,
        s1b_steps=args.s1b_steps,
        lr_1a=8e-4,
        lr_1b=6e-4,
        eval_every=200,
        seed=args.seed,
        resume=args.resume,
        multi_pass_mc=False,
    )

    def _build_b3() -> AwakenedMidLoopLoRALLM:
        conn = AwakenedConnectomePulseLLM(
            _fresh_base(), nodes_per_layer=64, r_bus=128, use_axonal_bus=False, seed=args.seed, use_triton=True
        )
        conn.load_adapter_state_dict(b3_s1_state)
        return AwakenedMidLoopLoRALLM(
            connectome=conn,
            loop_start=11,
            loop_end=19,
            k_bridge=32,
            max_train_loops=3,
            lora_rank=12,
            lora_alpha=24.0,
            lora_active_from_pass=2,
            freeze_connectome=True,
            seed=777,
        )

    b3_s2_ckpt = ckpt_dir / f"bio_hybrid_stateful_loop_s{args.seed}.pt"
    b3_s2_state, b3_s2_curve, b3_s2_step, b3_p1_diff, b3_s2_sec, b3_s2_vram = train_stage2_loop_model(
        model_name="bio_hybrid_stateful_loop",
        build_fn=_build_b3,
        tokenizer=tokenizer,
        wiki_chunks=wiki_chunks,
        val_items=val_items,
        pools=pools,
        device=device,
        ckpt_path=b3_s2_ckpt,
        s2_steps=args.s2_steps,
        eval_every=args.eval_every,
        seed=args.seed,
        resume=args.resume,
        carry_pulse_state=True,
    )
    m_b3 = _build_b3().to(device)
    m_b3.load_adapter_state_dict(b3_s2_state, device=device)
    m_b3.eval()
    b3_s1_params = sum(p.numel() for n, p in m_b3.connectome.named_parameters() if "lora_" not in n and ("layer_nodes." in n or "w_rec_raw" in n))
    b3_s2_params = m_b3.trainable_parameter_count()

    b3_passes = {
        "pass_1": _eval_with_mode(m_b3, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1, carry_state=False),
        "pass_2_stateful": _eval_with_mode(m_b3, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=2, carry_state=True),
        "pass_3_stateful": _eval_with_mode(m_b3, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=3, carry_state=True, collect_gen=True),
        "pass_3_stateless": _eval_with_mode(m_b3, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=3, carry_state=False),
    }

    saved_lg3 = m_b3.loop_gates.data.clone()
    m_b3.loop_gates.data.zero_()
    b3_no_bridge = _eval_with_mode(m_b3, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=3, carry_state=True)
    m_b3.loop_gates.data.copy_(saved_lg3)

    saved_lora_b = {}
    for n, p in m_b3.named_parameters():
        if "lora_B" in n:
            saved_lora_b[n] = p.data.clone()
            p.data.zero_()
    b3_no_lora = _eval_with_mode(m_b3, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=3, carry_state=True)
    for n, p in m_b3.named_parameters():
        if n in saved_lora_b:
            p.data.copy_(saved_lora_b[n])

    b3_adaptive = eval_adaptive_9mc_frontier(
        m_b3, tokenizer, benchmarks, ood_benchmarks, extra_ood, device, carry_state=True
    )
    print(
        f"[B3 bio_hybrid P3 Stfl  ] Core6={b3_passes['pass_3_stateful']['macro_6_avg']*100:.2f}% "
        f"OOD4={b3_passes['pass_3_stateful']['ood4_avg']*100:.2f}% Unseen2={b3_passes['pass_3_stateful']['unseen2_avg']*100:.2f}% "
        f"All10={b3_passes['pass_3_stateful']['overall_10_avg']*100:.2f}% WikiPPL={b3_passes['pass_3_stateful']['wiki_ppl']:.2f} "
        f"| Stls All10={b3_passes['pass_3_stateless']['overall_10_avg']*100:.2f}% NoBr={b3_no_bridge['overall_10_avg']*100:.2f}% "
        f"| total_params={b3_s1_params+b3_s2_params:,}",
        flush=True,
    )

    mcnemar_summary = {
        "bio_p3s_vs_iso_lora_large": _compute_mcnemar_suite(b1_res, b3_passes["pass_3_stateful"]),
        "bio_p3s_vs_nonbio_loop_p3": _compute_mcnemar_suite(b2_passes["pass_3"], b3_passes["pass_3_stateful"]),
        "bio_p3s_vs_bio_p1": _compute_mcnemar_suite(b3_passes["pass_1"], b3_passes["pass_3_stateful"]),
        "bio_p3s_vs_stateless": _compute_mcnemar_suite(b3_passes["pass_3_stateless"], b3_passes["pass_3_stateful"]),
        "bio_p3s_vs_no_bridge": _compute_mcnemar_suite(b3_no_bridge, b3_passes["pass_3_stateful"]),
        "nonbio_loop_p3_vs_p1": _compute_mcnemar_suite(b2_passes["pass_1"], b2_passes["pass_3"]),
        "nonbio_loop_p3_vs_iso_lora_large": _compute_mcnemar_suite(b1_res, b2_passes["pass_3"]),
    }

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seed": args.seed,
        "s1a_steps": args.s1a_steps,
        "s1b_steps": args.s1b_steps,
        "s2_steps": args.s2_steps,
        "references": {"intact_base": _strip_hits(intact_base_res)},
        "b1_iso_lora_large": {
            "trainable_params": b1_params,
            "best_step": b1_bstep,
            "train_time_sec": b1_tsec,
            "peak_vram_mb": b1_vram,
            "ckpt_filename": b1_ckpt.name,
            "curve": b1_curve,
            "eval": _strip_hits(b1_res),
        },
        "b2_nonbio_lora_loop": {
            "s1_params": b2_s1_params,
            "s2_params": b2_s2_params,
            "total_trainable_params": b2_s1_params + b2_s2_params,
            "best_step_s1": b2_s1_step,
            "best_step_s2": b2_s2_step,
            "init_p1_diff": b2_p1_diff,
            "train_time_sec_s2": b2_s2_sec,
            "peak_vram_mb_s2": b2_s2_vram,
            "ckpt_filename": b2_s2_ckpt.name,
            "curve_s2": b2_s2_curve,
            "passes": {k: _strip_hits(v) for k, v in b2_passes.items()},
            "ablations": {"no_bridge": _strip_hits(b2_no_bridge)},
        },
        "b3_bio_hybrid_stateful": {
            "s1_params": b3_s1_params,
            "s2_params": b3_s2_params,
            "total_trainable_params": b3_s1_params + b3_s2_params,
            "best_step_s1": b3_s1_step,
            "best_step_s2": b3_s2_step,
            "init_p1_diff": b3_p1_diff,
            "train_time_sec_s2": b3_s2_sec,
            "peak_vram_mb_s2": b3_s2_vram,
            "ckpt_filename": b3_s2_ckpt.name,
            "curve_s2": b3_s2_curve,
            "passes": {k: _strip_hits(v) for k, v in b3_passes.items()},
            "ablations": {"no_bridge": _strip_hits(b3_no_bridge), "no_lora": _strip_hits(b3_no_lora)},
            "adaptive_9mc": b3_adaptive,
        },
        "mcnemar": mcnemar_summary,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    make_stage2_plots(summary, out_dir)
    print(f"\nSaved Phase B Stage-2 Showdown -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
