"""Track 1: Algorithmic State Tracking & Length Extrapolation (TC0 / NC1 Wall).

Trains on short sequences N in [4, 12] ONLY and evaluates zero-shot length extrapolation up to N=64 (5.3x)
across 3 canonical state-tracking tasks:
1. Running Parity (Z_2): XOR count mod 2 (chance 50.0%)
2. Mod-5 Counter (Z_5): cyclic +/-/0 accumulator mod 5 (chance 20.0%)
3. 3-Cup Shell Game (S_3): non-Abelian permutation tracking (chance 33.3%)

Compares strictly parameter-matched adapters on frozen HuggingFaceTB/SmolLM2-135M (Bio-LIF strictly SMALLEST):
- intact_base (0 params)
- ctrl_iso_lora (`ChunkedKVLoRALM r=10`, 3,052,800 params — stateless all-30L LoRA)
- ctrl_iso_diag_ssm (`IsoDiagSSMLM k=48`, 2,509,950 params — Mamba/RG-LRU-style positive-decay SSM)
- ctrl_iso_dense_gru (`IsoDenseGRULM k=56`, 2,528,910 params — dense continuous GRU)
- bio_local_lif (`StreamingBioLIFLM 64n`, 2,392,350 params — sparse 1.58-bit Bipolar E/I LIF)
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

from neuron_surgery import EvalCompatWrapper
from run_feedback_experiment import prepare_training_data
from run_reality_proof_stage1 import _cosine_warmup, _kl_distill_loss, mcnemar_exact
from run_smartness_benchmark import MODEL_ID, benchmark_throughput, eval_ppl_and_stats
from streaming_state_models import (
    ChunkedKVLoRALM,
    IsoDenseGRULM,
    IsoDiagSSMLM,
    StreamingBioLIFLM,
)

TASKS = ("parity", "mod5", "s3_cups")
EVAL_LENGTHS = (8, 12, 20, 32, 48, 64)
EXTRAP_LENGTHS = (20, 32, 48, 64)
TASK_CHOICES: dict[str, tuple[str, ...]] = {
    "parity": ("0", "1"),
    "mod5": ("0", "1", "2", "3", "4"),
    "s3_cups": ("A", "B", "C"),
}


def generate_item(task: str, length: int, rng: random.Random) -> dict[str, Any]:
    if task == "parity":
        ops = [rng.choice(("0", "1")) for _ in range(length)]
        state = sum(1 for op in ops if op == "1") & 1
        prompt = f"Parity: {' '.join(ops)}->"
        ans = str(state)
    elif task == "mod5":
        ops = [rng.choice(("+", "-", "0")) for _ in range(length)]
        state = 0
        for op in ops:
            if op == "+":
                state = (state + 1) % 5
            elif op == "-":
                state = (state - 1) % 5
        prompt = f"Mod5: {' '.join(ops)}->"
        ans = str(state)
    elif task == "s3_cups":
        ops = [rng.choice(("AB", "BC", "AC")) for _ in range(length)]
        pos = "A"
        for sw in ops:
            if pos == sw[0]:
                pos = sw[1]
            elif pos == sw[1]:
                pos = sw[0]
        prompt = f"Cups(A): {' '.join(ops)}->"
        ans = pos
    else:
        raise ValueError(f"Unknown task: {task}")
    return {"task": task, "length": length, "prompt": prompt, "answer": ans}


def verify_single_token_labels(tokenizer) -> dict[str, list[int]]:
    label_ids: dict[str, list[int]] = {}
    for t, cands in TASK_CHOICES.items():
        ids: list[int] = []
        for c in cands:
            enc = tokenizer.encode(c, add_special_tokens=False)
            if len(enc) != 1:
                raise RuntimeError(f"Expected single token for {t} choice {c!r}, got {enc}")
            ids.append(int(enc[0]))
        label_ids[t] = ids
    return label_ids


def encode_prompt_batch(
    items: list[dict[str, Any]],
    tokenizer,
    label_ids: dict[str, list[int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad prompt batch cleanly and return (inp, attn, last_pos, full_target_id, candidate_idx)."""
    pad_id = tokenizer.pad_token_id
    seqs = [tokenizer.encode(it["prompt"], add_special_tokens=False) for it in items]
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((bsz, max_len), dtype=torch.long)
    last_pos = torch.zeros(bsz, dtype=torch.long)
    full_tgt = torch.zeros(bsz, dtype=torch.long)
    cand_idx = torch.zeros(bsz, dtype=torch.long)
    for i, (s, it) in enumerate(zip(seqs, items)):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn[i, : len(s)] = 1
        last_pos[i] = len(s) - 1
        cands = TASK_CHOICES[it["task"]]
        ci = cands.index(it["answer"])
        cand_idx[i] = ci
        full_tgt[i] = label_ids[it["task"]][ci]
    return (
        inp.to(device),
        attn.to(device),
        last_pos.to(device),
        full_tgt.to(device),
        cand_idx.to(device),
    )


@torch.no_grad()
def eval_state_tracking_split(
    model: Any,
    tokenizer,
    label_ids: dict[str, list[int]],
    dataset: dict[tuple[str, int], list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 32,
    lengths: tuple[int, ...] = EVAL_LENGTHS,
) -> tuple[dict[str, dict[int, float]], dict[str, list[int]]]:
    model.eval()
    compat = EvalCompatWrapper(model)
    compat.set_collect_stats(False)

    acc_table: dict[str, dict[int, float]] = {t: {} for t in TASKS}
    hits_by_task_extrap: dict[str, list[int]] = {t: [] for t in TASKS}
    all_extrap_hits: list[int] = []
    n64_hits: list[int] = []

    for task in TASKS:
        c_ids = torch.tensor(label_ids[task], dtype=torch.long, device=device)
        for L in lengths:
            items = dataset[(task, L)]
            hits: list[int] = []
            for b0 in range(0, len(items), batch_size):
                sub = items[b0 : b0 + batch_size]
                inp, attn, last_pos, _, cand_idx = encode_prompt_batch(sub, tokenizer, label_ids, device)
                lg = compat(inp, attention_mask=attn).logits.float()
                row_idx = torch.arange(len(sub), device=device)
                final_lg = lg[row_idx, last_pos, :]  # (B, V)
                cand_lg = final_lg.index_select(dim=1, index=c_ids)  # (B, C)
                pred = cand_lg.argmax(dim=-1)
                h = (pred == cand_idx).long().tolist()
                hits.extend(h)
            acc_table[task][L] = float(sum(hits) / max(len(hits), 1))
            if L in EXTRAP_LENGTHS:
                hits_by_task_extrap[task].extend(hits)
                all_extrap_hits.extend(hits)
            if L == 64:
                n64_hits.extend(hits)

    hits_by_task_extrap["extrap_all"] = all_extrap_hits
    hits_by_task_extrap["n64_all"] = n64_hits
    return acc_table, hits_by_task_extrap


def _build_train_steps(steps: int, seed: int) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    out: list[list[dict[str, Any]]] = []
    for _ in range(steps):
        batch: list[dict[str, Any]] = []
        for task in TASKS:
            for _ in range(4):
                L = rng.randint(4, 12)
                batch.append(generate_item(task, L, rng))
        out.append(batch)
    return out


def train_and_eval_model(
    model_name: str,
    build_fn: Callable[[], Any],
    tokenizer,
    label_ids: dict[str, list[int]],
    wiki_chunks: dict[str, torch.Tensor],
    val_set: dict[tuple[str, int], list[dict[str, Any]]],
    test_set: dict[tuple[str, int], list[dict[str, Any]]],
    teacher: Any,
    device: torch.device,
    ckpt_path: Path,
    steps: int,
    lr: float,
    eval_every: int,
    seed: int,
    resume: bool,
) -> tuple[dict[str, Any], dict[str, list[int]], dict[str, Any]]:
    if resume and ckpt_path.exists():
        print(f"  [Resume {model_name}] Loading cached {ckpt_path.name}...", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        best_state = ck["adapter_state"]
        best_step = int(ck.get("best_step", 0))
        train_time = float(ck.get("train_time_sec", 0.0))
        peak_vram = float(ck.get("peak_vram_mb", 0.0))
        curve = list(ck.get("curve", []))
    else:
        torch.manual_seed(seed)
        random.seed(seed)
        model = build_fn().to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable)
        print(f"\n=== TRAINING {model_name} | params={n_train:,} | lr={lr:.1e} | steps={steps} ===", flush=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_warmup(steps, warmup=min(60, max(1, steps // 10))))
        step_batches = _build_train_steps(steps, seed=seed + 700)
        wiki_tr = wiki_chunks["train"]
        val_wiki = wiki_chunks["validation"][:16]

        v0_acc, _ = eval_state_tracking_split(model, tokenizer, label_ids, val_set, device, batch_size=32, lengths=(12,))
        v0_n12 = float(np.mean([v0_acc[t][12] for t in TASKS]))
        vp0, _ = eval_ppl_and_stats(EvalCompatWrapper(model), val_wiki, device, batch_size=8, collect_stats=False)
        best_val = v0_n12
        best_ppl = float(vp0)
        best_step = 0
        best_state = copy.deepcopy(model.adapter_state_dict())
        curve: list[dict[str, Any]] = [{"step": 0, "val_n12": v0_n12, "val_wiki_ppl": best_ppl}]

        for step_idx in range(steps):
            model.train()
            opt.zero_grad()
            items = step_batches[step_idx]
            inp, attn, last_pos, full_tgt, _ = encode_prompt_batch(items, tokenizer, label_ids, device)
            row_idx = torch.arange(len(items), device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(inp, attention_mask=attn).logits
                last_lg = logits[row_idx, last_pos, :].float()
                loss_task = F.cross_entropy(last_lg, full_tgt)
                loss = loss_task

                if step_idx % 4 == 3:
                    wi = torch.randint(0, wiki_tr.size(0), (4,))
                    wb = wiki_tr[wi, :192].to(device)
                    with torch.no_grad():
                        t_wlg = teacher(wb).logits
                    s_wlg = model(wb).logits
                    v_dim = s_wlg.shape[-1]
                    ce_w = F.cross_entropy(s_wlg[:, :-1, :].reshape(-1, v_dim).float(), wb[:, 1:].reshape(-1))
                    kl_w = _kl_distill_loss(s_wlg, t_wlg, temp=1.5)
                    loss = loss + 0.25 * (0.50 * ce_w + 0.50 * kl_w)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"{model_name} non-finite loss at step {step_idx+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()

            done = step_idx + 1
            if done % eval_every == 0 or done == steps:
                vacc, _ = eval_state_tracking_split(model, tokenizer, label_ids, val_set, device, batch_size=32, lengths=(12,))
                vn12 = float(np.mean([vacc[t][12] for t in TASKS]))
                vp, _ = eval_ppl_and_stats(EvalCompatWrapper(model), val_wiki, device, batch_size=8, collect_stats=False)
                curve.append(
                    {
                        "step": done,
                        "val_n12": vn12,
                        "per_task_n12": {t: float(vacc[t][12]) for t in TASKS},
                        "val_wiki_ppl": float(vp),
                    }
                )
                tag = "kept"
                if (float(vp) <= 26.0 and (vn12, -float(vp)) >= (best_val, -best_ppl)) or (best_step == 0 and done == eval_every):
                    best_val = vn12
                    best_ppl = float(vp)
                    best_step = done
                    best_state = copy.deepcopy(model.adapter_state_dict())
                    tag = "*NEW BEST*"
                print(
                    f"  [{model_name}] step {done:4d}/{steps} | loss={float(loss.detach()):.4f} "
                    f"| val_N12=[P:{vacc['parity'][12]*100:.0f} M:{vacc['mod5'][12]*100:.0f} S3:{vacc['s3_cups'][12]*100:.0f}] "
                    f"avg={vn12*100:.1f}% | WikiValPPL={vp:.2f} | best={best_val*100:.1f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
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
                "train_time_sec": train_time,
                "peak_vram_mb": peak_vram,
                "curve": curve,
            },
            ckpt_path,
        )
        del opt, sched, trainable, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    model = build_fn().to(device)
    model.load_adapter_state_dict(best_state, device=device)
    model.eval()
    n_train = model.trainable_parameter_count()
    acc_table, extrap_hits = eval_state_tracking_split(model, tokenizer, label_ids, test_set, device, batch_size=32)
    wiki_ppl, _ = eval_ppl_and_stats(EvalCompatWrapper(model), wiki_chunks["test"], device, batch_size=8, collect_stats=False)
    tok_per_sec = benchmark_throughput(EvalCompatWrapper(model), wiki_chunks["test"], device) if device.type == "cuda" else 0.0

    model.set_collect_stats(True)
    _, pstats = eval_ppl_and_stats(model, wiki_chunks["test"][:16], device, batch_size=8, collect_stats=True)
    model.set_collect_stats(False)

    in_dist_avg = float(np.mean([acc_table[t][L] for t in TASKS for L in (8, 12)]))
    extrap_avg = float(np.mean([acc_table[t][L] for t in TASKS for L in EXTRAP_LENGTHS]))
    n64_avg = float(np.mean([acc_table[t][64] for t in TASKS]))
    res = {
        "trainable_params": int(n_train),
        "best_step": int(best_step),
        "train_time_sec": float(train_time),
        "peak_vram_mb": float(peak_vram),
        "acc_table": {t: {str(L): float(acc_table[t][L]) for L in EVAL_LENGTHS} for t in TASKS},
        "in_dist_avg": in_dist_avg,
        "extrap_avg": extrap_avg,
        "n64_avg": n64_avg,
        "wiki_ppl": float(wiki_ppl),
        "tok_per_sec": float(tok_per_sec),
        "pulse_stats": {k: float(v) for k, v in (pstats or {}).items()},
        "curve": curve,
    }
    print(
        f"-> [{model_name:18s}] params={n_train:,} | InDist(8,12)={in_dist_avg*100:.1f}% | "
        f"Extrap(20..64)={extrap_avg*100:.1f}% | N=64={n64_avg*100:.1f}% "
        f"[P:{acc_table['parity'][64]*100:.1f} M:{acc_table['mod5'][64]*100:.1f} S3:{acc_table['s3_cups'][64]*100:.1f}] "
        f"| WikiPPL={wiki_ppl:.2f}",
        flush=True,
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res, extrap_hits, best_state


def make_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    models = summary["models"]
    specs = [
        ("intact_base", "Intact Base (0p)", "#64748b", "--", "o"),
        ("ctrl_iso_lora", "Iso-LoRA r=10 (3.05M)", "#dc2626", "-", "s"),
        ("ctrl_iso_diag_ssm", "Diag-SSM (2.51M)", "#f59e0b", "-", "^"),
        ("ctrl_iso_dense_gru", "Dense GRU (2.53M)", "#7c3aed", "-", "D"),
        ("bio_local_lif", "Bio-LIF 64n (2.39M)", "#16a34a", "-", "P"),
    ]
    chance = {"parity": 50.0, "mod5": 20.0, "s3_cups": 33.33}
    titles = {"parity": "Running Parity (Z2)", "mod5": "Mod-5 Counter (Z5)", "s3_cups": "3-Cup Shell Game (S3)"}

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), sharey=False)
    for ax, task in zip(axes, TASKS):
        ax.axvspan(8, 12.5, color="#e2e8f0", alpha=0.65, label="Train Window (N<=12)")
        ax.axhline(chance[task], color="#94a3b8", linestyle=":", linewidth=1.3, label=f"Chance ({chance[task]:.1f}%)")
        for mkey, mlab, col, ls, mk in specs:
            ys = [models[mkey]["acc_table"][task][str(L)] * 100.0 for L in EVAL_LENGTHS]
            ax.plot(EVAL_LENGTHS, ys, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=6, label=mlab)
        ax.set_title(titles[task], fontsize=11, fontweight="bold")
        ax.set_xlabel("Operation Sequence Length N (Train <= 12, Extrapolate 20..64)")
        ax.set_xticks(list(EVAL_LENGTHS))
        ax.set_ylim(10, 105)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Exact Sequence-End Accuracy (%)")
    axes[2].legend(loc="upper right", fontsize=7.6)
    fig.suptitle("Track 1: Algorithmic State Tracking & Zero-Shot Length Extrapolation (SmolLM2-135M)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "state_tracking_extrapolation_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.6))
    ax = axes[0]
    cats = ["In-Dist (N=8,12)", "Extrap (N=20..64)", "Hardest N=64"]
    xc = np.arange(len(cats))
    w = 0.16
    for i, (mkey, mlab, col, _, _) in enumerate(specs):
        m = models[mkey]
        ys = [m["in_dist_avg"] * 100.0, m["extrap_avg"] * 100.0, m["n64_avg"] * 100.0]
        bs = ax.bar(xc + (i - 2) * w, ys, width=w, color=col, alpha=0.92, label=mlab)
        for b, v in zip(bs, ys):
            if mkey in ("ctrl_iso_lora", "ctrl_iso_dense_gru", "bio_local_lif"):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Macro Accuracy (%)")
    ax.set_ylim(20, 108)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    mcn = summary["mcnemar_extrap"]
    ax.set_title(
        f"Extrapolation Summary (3,600 Extrap Items)\n"
        f"Bio vs LoRA p={mcn['bio_vs_lora']['extrap_all']['p_value']:.2e} | "
        f"vs DiagSSM p={mcn['bio_vs_ssm']['extrap_all']['p_value']:.2e} | "
        f"vs GRU p={mcn['bio_vs_gru']['extrap_all']['p_value']:.2e}",
        fontsize=9.8,
    )

    ax = axes[1]
    order_t = [s for s in specs if s[0] != "intact_base"]
    xn = np.arange(len(order_t))
    ppls = [models[s[0]]["wiki_ppl"] for s in order_t]
    sps = [models[s[0]]["pulse_stats"].get("sparsity", 0.0) * 100.0 for s in order_t]
    b1 = ax.bar(xn - 0.18, ppls, width=0.34, color="#2563eb", label="WikiText-2 Test PPL (lower better)")
    for b, v in zip(b1, ppls):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xn)
    ax.set_xticklabels([s[1].replace(" ", "\n") for s in order_t], fontsize=8.5)
    ax.set_ylabel("WikiText-2 PPL", color="#2563eb")
    ax.set_ylim(0, max(ppls) * 1.28)
    ax.grid(True, axis="y", alpha=0.3)
    ax2 = ax.twinx()
    b2 = ax2.bar(xn + 0.18, sps, width=0.34, color="#16a34a", alpha=0.82, label="Pulse Sparsity (% Silent)")
    for b, v in zip(b2, sps):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylabel("Spike Sparsity (%)", color="#16a34a")
    ax2.set_ylim(0, 105)
    ax2.grid(False)
    ax.set_title("Language Retention (WikiPPL) & Biological Sparsity")

    fig.suptitle("Track 1 Verdict: State-Tracking Extrapolation vs Fluency & Sparsity", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "state_tracking_summary_and_efficiency.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_state_tracking")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_state_tracking.json"
    if args.plot_only:
        with open(summary_path) as f:
            summary = json.load(f)
        make_plots(summary, out_dir)
        print(f"Replotted Track 1 -> {out_dir}", flush=True)
        return

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Track 1 State Tracking on {MODEL_ID} ({device}, {gpu_name}) | seed={args.seed}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    label_ids = verify_single_token_labels(tokenizer)
    _, wiki_chunks, _, _ = prepare_training_data(tokenizer)

    rng_val = random.Random(args.seed + 1000)
    val_set = {(t, 12): [generate_item(t, 12, rng_val) for _ in range(100)] for t in TASKS}
    rng_test = random.Random(args.seed + 9000)
    test_set = {(t, L): [generate_item(t, L, rng_test) for _ in range(300)] for t in TASKS for L in EVAL_LENGTHS}

    def _fresh_base() -> Any:
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)

    teacher = _fresh_base().to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    models_out: dict[str, Any] = {}
    hits_out: dict[str, dict[str, list[int]]] = {}

    # 0. Intact Base
    b_acc, b_hits = eval_state_tracking_split(teacher, tokenizer, label_ids, test_set, device, batch_size=32)
    b_ppl, _ = eval_ppl_and_stats(EvalCompatWrapper(teacher), wiki_chunks["test"], device, batch_size=8, collect_stats=False)
    models_out["intact_base"] = {
        "trainable_params": 0,
        "best_step": 0,
        "acc_table": {t: {str(L): float(b_acc[t][L]) for L in EVAL_LENGTHS} for t in TASKS},
        "in_dist_avg": float(np.mean([b_acc[t][L] for t in TASKS for L in (8, 12)])),
        "extrap_avg": float(np.mean([b_acc[t][L] for t in TASKS for L in EXTRAP_LENGTHS])),
        "n64_avg": float(np.mean([b_acc[t][64] for t in TASKS])),
        "wiki_ppl": float(b_ppl),
        "pulse_stats": {},
    }
    hits_out["intact_base"] = b_hits
    print(f"-> [intact_base       ] InDist={models_out['intact_base']['in_dist_avg']*100:.1f}% Extrap={models_out['intact_base']['extrap_avg']*100:.1f}% N=64={models_out['intact_base']['n64_avg']*100:.1f}%", flush=True)

    specs: list[tuple[str, Callable[[], Any], float]] = [
        ("ctrl_iso_lora", lambda: ChunkedKVLoRALM(_fresh_base(), rank=10, alpha=20.0), 4e-4),
        ("ctrl_iso_diag_ssm", lambda: IsoDiagSSMLM(_fresh_base(), k_ssm=48), 8e-4),
        ("ctrl_iso_dense_gru", lambda: IsoDenseGRULM(_fresh_base(), k_gru=56), 8e-4),
        ("bio_local_lif", lambda: StreamingBioLIFLM(_fresh_base(), nodes_per_layer=64, seed=args.seed, use_triton=True), 8e-4),
    ]

    for mname, build_fn, lr in specs:
        res, hits, _ = train_and_eval_model(
            model_name=mname,
            build_fn=build_fn,
            tokenizer=tokenizer,
            label_ids=label_ids,
            wiki_chunks=wiki_chunks,
            val_set=val_set,
            test_set=test_set,
            teacher=teacher,
            device=device,
            ckpt_path=ckpt_dir / f"track1_{mname}_s{args.seed}.pt",
            steps=args.steps,
            lr=lr,
            eval_every=args.eval_every,
            seed=args.seed,
            resume=args.resume,
        )
        models_out[mname] = res
        hits_out[mname] = hits

    def _pair_mcn(a_key: str, b_key: str) -> dict[str, Any]:
        return {
            split: mcnemar_exact(hits_out[a_key][split], hits_out[b_key][split])
            for split in ("parity", "mod5", "s3_cups", "extrap_all", "n64_all")
        }

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seed": args.seed,
        "steps": args.steps,
        "eval_lengths": list(EVAL_LENGTHS),
        "extrap_lengths": list(EXTRAP_LENGTHS),
        "models": models_out,
        "mcnemar_extrap": {
            "bio_vs_lora": _pair_mcn("ctrl_iso_lora", "bio_local_lif"),
            "bio_vs_ssm": _pair_mcn("ctrl_iso_diag_ssm", "bio_local_lif"),
            "bio_vs_gru": _pair_mcn("ctrl_iso_dense_gru", "bio_local_lif"),
            "gru_vs_lora": _pair_mcn("ctrl_iso_lora", "ctrl_iso_dense_gru"),
            "ssm_vs_lora": _pair_mcn("ctrl_iso_lora", "ctrl_iso_diag_ssm"),
        },
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    make_plots(summary, out_dir)
    print(f"\nSaved Track 1 State Tracking -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
