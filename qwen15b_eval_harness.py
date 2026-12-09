"""Qwen15B evaluation harness: full benchmark suite, OOD flips, plots, probes."""

from __future__ import annotations

import gc
import math
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from run_feedback_experiment import compute_effective_rank


CORE_TASKS = ("arc_challenge", "openbookqa", "sciq", "piqa")
OOD_TASKS = ("boolq", "winogrande", "mmlu")


def _prepare_wikitext2(tokenizer, seq_len: int = 192, max_train_chunks: int = 1200, max_test_chunks: int = 64) -> dict[str, torch.Tensor]:
    """Tokenize Salesforce/wikitext train/test into exact (N, seq_len) long tensors."""
    out: dict[str, torch.Tensor] = {}
    for split, cap in (("train", max_train_chunks), ("test", max_test_chunks)):
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        text = "\n".join(line for line in ds["text"] if str(line).strip())
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        n_chunks = min(cap, len(ids) // seq_len)
        chunks = [torch.tensor(ids[i * seq_len:(i + 1) * seq_len], dtype=torch.long) for i in range(n_chunks)]
        out[split] = torch.stack(chunks, dim=0) if chunks else torch.zeros((0, seq_len), dtype=torch.long)
    return out


def load_full_qwen15b_suite(max_boolq: int = 1000, max_mmlu: int = 1000, smoke_limit: int | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load strictly held-out test suites: 4 core MC tasks + 3 OOD benchmarks."""
    suite: dict[str, list[dict[str, Any]]] = {}

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items: list[dict[str, Any]] = []
    for row in arc_ds:
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:
            continue
        arc_items.append({
            "prompt": f"Question: {str(row['question']).strip()}\nAnswer:",
            "choices": [str(t).strip() for t in ch["text"]],
            "gold": ch["label"].index(ak),
            "norm_mode": "bytes",
        })
    suite["arc_challenge"] = arc_items

    obqa_ds = load_dataset("allenai/openbookqa", "main", split="test")
    obqa_items: list[dict[str, Any]] = []
    for row in obqa_ds:
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:
            continue
        obqa_items.append({
            "prompt": str(row["question_stem"]).strip(),
            "choices": [str(t).strip() for t in ch["text"]],
            "gold": ch["label"].index(ak),
            "norm_mode": "bytes",
        })
    suite["openbookqa"] = obqa_items

    sciq_ds = load_dataset("allenai/sciq", split="test")
    rng = random.Random(42)
    sciq_items: list[dict[str, Any]] = []
    for row in sciq_ds:
        ans = str(row["correct_answer"]).strip()
        choices = [ans, str(row["distractor1"]).strip(), str(row["distractor2"]).strip(), str(row["distractor3"]).strip()]
        rng.shuffle(choices)
        support = str(row.get("support", "")).strip()
        q = str(row["question"]).strip()
        prompt = f"{support[:450]}\nQuestion: {q}\nAnswer:" if support else f"Question: {q}\nAnswer:"
        sciq_items.append({"prompt": prompt, "choices": choices, "gold": choices.index(ans), "norm_mode": "sum"})
    suite["sciq"] = sciq_items

    piqa_ds = load_dataset("baber/piqa", split="validation")
    suite["piqa"] = [
        {
            "prompt": f"Question: {str(row['goal']).strip()}\nAnswer:",
            "choices": [str(row["sol1"]).strip(), str(row["sol2"]).strip()],
            "gold": int(row["label"]),
            "norm_mode": "bytes",
        }
        for row in piqa_ds
    ]

    boolq_ds = load_dataset("google/boolq", split="validation")
    boolq_items: list[dict[str, Any]] = []
    for row in boolq_ds:
        if len(boolq_items) >= max_boolq:
            break
        passage = str(row["passage"])[:800].strip()
        question = str(row["question"]).strip().rstrip("?")
        ans_raw = row["answer"]
        ans_bool = ans_raw if isinstance(ans_raw, bool) else str(ans_raw).strip().lower() == "true"
        boolq_items.append({
            "prompt": f"{passage}\nQuestion: {question}?\nAnswer:",
            "choices": ["no", "yes"],
            "gold": 1 if ans_bool else 0,
            "norm_mode": "sum",
        })
    suite["boolq"] = boolq_items

    wino_ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    wino_items: list[dict[str, Any]] = []
    for row in wino_ds:
        sent = str(row["sentence"])
        if "_" not in sent:
            continue
        prefix, suffix = sent.split("_", 1)
        ans = str(row["answer"]).strip()
        if ans not in ("1", "2"):
            continue
        opt1 = str(row["option1"]).strip()
        opt2 = str(row["option2"]).strip()
        wino_items.append({
            "prompt": prefix.rstrip(),
            "choices": [f"{opt1}{suffix}", f"{opt2}{suffix}"],
            "gold": int(ans) - 1,
            "norm_mode": "sum",
        })
    suite["winogrande"] = wino_items

    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    n_rows = min(max_mmlu, len(mmlu_ds))
    idx = np.linspace(0, len(mmlu_ds) - 1, n_rows, dtype=int)
    mmlu_items: list[dict[str, Any]] = []
    for r in idx:
        row = mmlu_ds[int(r)]
        subj = str(row["subject"]).replace("_", " ")
        ch = row["choices"]
        prompt = f"The following are multiple choice questions (with answers) about {subj}.\n\n{str(row['question']).strip()}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
        mmlu_items.append({"prompt": prompt, "choices": ["A", "B", "C", "D"], "gold": int(row["answer"]), "norm_mode": "sum"})
    suite["mmlu"] = mmlu_items

    if smoke_limit is not None:
        suite = {k: v[:smoke_limit] for k, v in suite.items()}
    return suite


def _pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    return 0


def _forward_logits_map(model, inp, attn, pass_nums, carry_pulse_state, collect_stats):
    """Return {pass_num: logits} via middle-loop or plain HF forward."""
    model.eval()
    if hasattr(model, "set_collect_stats"):
        model.set_collect_stats(bool(collect_stats))
    if hasattr(model, "forward_middle_loops"):
        return model.forward_middle_loops(
            inp, attention_mask=attn, n_loops=max(pass_nums), detach_between_loops=True,
            carry_pulse_state=carry_pulse_state, readout_passes=tuple(pass_nums),
        )
    if hasattr(model, "forward_passes"):
        return model.forward_passes(
            inp, attention_mask=attn, n_loops=max(pass_nums), detach_between_loops=True,
            carry_pulse_state=carry_pulse_state, readout_passes=tuple(pass_nums),
        )
    return {1: model(inp, attention_mask=attn, use_cache=False).logits}


def eval_suite_qwen(
    model,
    tokenizer,
    suite: dict[str, list[dict[str, Any]]],
    device: torch.device,
    pass_nums: tuple[int, ...] = (1,),
    batch_seqs: int = 8,
    carry_pulse_state: bool = False,
    collect_stats: bool = False,
    max_seq_len: int = 320,
    compute_mult_step: float = 0.0,
) -> dict[str, Any]:
    """Full 7-task MC eval with memory-safe fp32 slices, flips, and adaptive early exit."""
    pad_id = _pad_id(tokenizer)
    bos_id = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else pad_id
    flat: list[dict[str, Any]] = []
    for task, items in suite.items():
        for q_idx, it in enumerate(items):
            p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
            if not p_ids:
                p_ids = [bos_id]
            for c_idx, ch in enumerate(it["choices"]):
                c_txt = " " + str(ch).strip()
                c_ids = tokenizer.encode(c_txt, add_special_tokens=False) or [pad_id]
                full = (p_ids + c_ids)[-max_seq_len:]
                c_len = min(len(c_ids), max(0, len(full) - 1))
                start_pos = len(full) - c_len
                denom = float(max(1, len(c_txt.encode("utf-8")))) if it["norm_mode"] == "bytes" else 1.0
                flat.append({
                    "task": task,
                    "q_idx": q_idx,
                    "c_idx": c_idx,
                    "full": full,
                    "start_pos": start_pos,
                    "c_len": c_len,
                    "denom": denom,
                })
    flat.sort(key=lambda x: len(x["full"]))

    scores: dict[int, dict[str, dict[int, dict[int, float]]]] = {
        p: {t: {} for t in suite} for p in pass_nums
    }
    stats_accum: list[dict[str, float]] = []

    idx_pos = 0
    n_flat = len(flat)
    batch_counter = 0
    while idx_pos < n_flat:
        cur_len = len(flat[idx_pos]["full"])
        dyn_bs = batch_seqs if cur_len <= 128 else (min(batch_seqs, 4) if cur_len <= 192 else 2)
        chunk = flat[idx_pos : idx_pos + dyn_bs]
        idx_pos += len(chunk)
        raw_max_len = max(len(x["full"]) for x in chunk)
        max_len = min(max_seq_len, ((raw_max_len + 31) // 32) * 32)
        bsz = len(chunk)
        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, x in enumerate(chunk):
            seq_l = min(len(x["full"]), max_len)
            inp[i, :seq_l] = torch.tensor(x["full"][:seq_l], dtype=torch.long, device=device)
            attn[i, :seq_l] = 1

        is_last = idx_pos >= n_flat
        want_stats = bool(collect_stats and is_last)
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits_map = _forward_logits_map(model, inp, attn, tuple(pass_nums), carry_pulse_state, want_stats)
                for p_num in pass_nums:
                    lg_p = logits_map[p_num]
                    for row_i, x in enumerate(chunk):
                        if x["c_len"] <= 0 or x["start_pos"] <= 0:
                            sc_val = -1e9
                        else:
                            lg = lg_p[row_i, x["start_pos"] - 1 : x["start_pos"] - 1 + x["c_len"], :].float()
                            tok_ids = inp[row_i, x["start_pos"] : x["start_pos"] + x["c_len"]]
                            sc_val = -float(F.cross_entropy(lg, tok_ids, reduction="sum").item()) / x["denom"]
                        scores[p_num][x["task"]].setdefault(x["q_idx"], {})[x["c_idx"]] = sc_val
        if want_stats and hasattr(model, "get_last_stats"):
            stats_accum = list(model.get_last_stats())
        del logits_map
        batch_counter += 1
        if device.type == "cuda" and (batch_counter % 200 == 0 or is_last):
            torch.cuda.empty_cache()

    preds_by_pass: dict[int, dict[str, list[int]]] = {p: {} for p in pass_nums}
    margins_p1: dict[str, list[float]] = {}
    acc_by_pass: dict[int, dict[str, float]] = {p: {} for p in pass_nums}

    for p_num in pass_nums:
        for task, items in suite.items():
            preds: list[int] = []
            corr = 0
            for q_idx, it in enumerate(items):
                c_map = scores[p_num][task].get(q_idx, {})
                n_c = len(it["choices"])
                vals = [c_map.get(c_i, -1e9) for c_i in range(n_c)]
                pred = int(max(range(n_c), key=lambda k: vals[k]))
                preds.append(pred)
                if pred == int(it["gold"]):
                    corr += 1
                if p_num == pass_nums[0]:
                    sv = sorted(vals, reverse=True)
                    margins_p1.setdefault(task, []).append(float(sv[0] - sv[1]) if len(sv) >= 2 else 0.0)
            preds_by_pass[p_num][task] = preds
            acc_by_pass[p_num][task] = float(corr / max(1, len(items)))

    def _agg_dict(acc_d: dict[str, float]) -> dict[str, Any]:
        c_keys = [k for k in CORE_TASKS if k in acc_d]
        o_keys = [k for k in OOD_TASKS if k in acc_d]
        all_keys = list(acc_d.keys())
        return {
            "scores": acc_d,
            "core_avg": float(sum(acc_d[k] for k in c_keys) / max(1, len(c_keys))),
            "ood_avg": float(sum(acc_d[k] for k in o_keys) / max(1, len(o_keys))),
            "overall_7_avg": float(sum(acc_d[k] for k in all_keys) / max(1, len(all_keys))),
        }

    passes_summary = {f"pass_{p}": _agg_dict(acc_by_pass[p]) for p in pass_nums}

    flips: dict[str, dict[str, dict[str, int]]] = {}
    if 1 in pass_nums:
        for task, items in suite.items():
            golds = [int(it["gold"]) for it in items]
            p1_preds = preds_by_pass[1][task]
            flips[task] = {}
            for tgt_p in pass_nums:
                if tgt_p == 1:
                    continue
                pk_preds = preds_by_pass[tgt_p][task]
                w2r = sum(1 for g, a, b in zip(golds, p1_preds, pk_preds) if a != g and b == g)
                r2w = sum(1 for g, a, b in zip(golds, p1_preds, pk_preds) if a == g and b != g)
                flips[task][f"p1_to_p{tgt_p}"] = {
                    "wrong_to_right": int(w2r),
                    "right_to_wrong": int(r2w),
                    "net_gain": int(w2r - r2w),
                }

    adaptive: dict[str, list[dict[str, Any]]] = {}
    if 1 in pass_nums and compute_mult_step > 0.0:
        all_items_flat: list[tuple[str, int, float]] = []
        for task in suite:
            for q_idx, mg in enumerate(margins_p1.get(task, [])):
                all_items_flat.append((task, q_idx, mg))
        all_items_flat.sort(key=lambda t: t[2])
        n_total_q = len(all_items_flat)
        for tgt_p in (2, 3):
            if tgt_p not in pass_nums:
                continue
            curve_pts: list[dict[str, Any]] = []
            for frac in (0.0, 0.2, 0.35, 0.5, 0.75, 1.0):
                k_route = int(round(frac * n_total_q))
                routed = set((t, q) for t, q, _ in all_items_flat[:k_route])
                task_acc: dict[str, float] = {}
                for task, items in suite.items():
                    corr = 0
                    for q_idx, it in enumerate(items):
                        use_p = tgt_p if (task, q_idx) in routed else 1
                        if preds_by_pass[use_p][task][q_idx] == int(it["gold"]):
                            corr += 1
                    task_acc[task] = float(corr / max(1, len(items)))
                agg = _agg_dict(task_acc)
                curve_pts.append({
                    "fraction": float(frac),
                    "compute_mult": float(1.0 + frac * compute_mult_step * float(tgt_p - 1)),
                    "core_avg": agg["core_avg"],
                    "ood_avg": agg["ood_avg"],
                    "overall_7_avg": agg["overall_7_avg"],
                    "scores": task_acc,
                })
            adaptive[f"route_to_pass_{tgt_p}"] = curve_pts

    pulse_summary: dict[str, Any] | None = None
    if stats_accum:
        layer_only = [s for s in stats_accum if "fire_rate" in s]
        if layer_only:
            pulse_summary = {
                "fire_rate": float(np.mean([s["fire_rate"] for s in layer_only])),
                "sparsity": float(np.mean([s["sparsity"] for s in layer_only])),
                "e_fire_rate": float(np.mean([s.get("e_fire_rate", 0.0) for s in layer_only])),
                "i_fire_rate": float(np.mean([s.get("i_fire_rate", 0.0) for s in layer_only])),
                "per_layer_stats": layer_only,
            }

    return {
        "passes": passes_summary,
        "flips": flips,
        "adaptive_early_exit": adaptive,
        "pulse_stats": pulse_summary,
    }


@torch.inference_mode()
def eval_wiki_ppl_qwen(
    model,
    test_chunks: torch.Tensor,
    device: torch.device,
    n_loops: int = 1,
    carry_pulse_state: bool = False,
    batch_size: int = 2,
) -> float:
    """Memory-safe WikiText-2 test PPL across fixed sequences."""
    if test_chunks.numel() == 0:
        return 0.0
    model.eval()
    if hasattr(model, "set_collect_stats"):
        model.set_collect_stats(False)
    total_nll = 0.0
    total_toks = 0
    for i in range(0, test_chunks.shape[0], batch_size):
        batch = test_chunks[i : i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg = _forward_logits_map(
                model, batch, None, (n_loops,), carry_pulse_state, False
            )[n_loops]
        sl = lg[:, :-1, :].reshape(-1, lg.shape[-1]).float()
        tg = batch[:, 1:].reshape(-1)
        total_nll += float(F.cross_entropy(sl, tg, reduction="sum").item())
        total_toks += int(tg.numel())
        del lg, sl
    return float(math.exp(min(20.0, total_nll / max(1, total_toks))))


@torch.inference_mode()
def benchmark_throughput_qwen(
    model,
    sample_chunks: torch.Tensor,
    device: torch.device,
    n_loops: int = 1,
) -> float:
    """Measure steady-state inference throughput (tok/s)."""
    model.eval()
    if hasattr(model, "set_collect_stats"):
        model.set_collect_stats(False)
    batch = sample_chunks[:2].to(device)
    bsz, seq_l = int(batch.shape[0]), int(batch.shape[1])
    for _ in range(2):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = _forward_logits_map(model, batch, None, (n_loops,), False, False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    n_iters = 6
    for _ in range(n_iters):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = _forward_logits_map(model, batch, None, (n_loops,), False, False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.time() - t0)
    return float((bsz * seq_l * n_iters) / dt)


@torch.inference_mode()
def probe_100loop_qwen(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    n_loops: int = 100,
    carry_pulse_state: bool = False,
) -> dict[str, Any]:
    """Memory-safe 100-loop stability probe storing logits only at 8 milestones."""
    model.eval()
    if hasattr(model, "set_collect_stats"):
        model.set_collect_stats(False)
    milestones = tuple(m for m in (1, 2, 3, 5, 10, 25, 50, 100) if m <= n_loops)
    logits_map, core_hiddens = model.forward_middle_loops(
        prompt_ids,
        n_loops=n_loops,
        detach_between_loops=True,
        carry_pulse_state=carry_pulse_state,
        readout_passes=milestones,
        return_core_hiddens=True,
    )
    h1 = core_hiddens[0].float().reshape(1, -1)
    cos_to_p1: list[float] = []
    eff_rank: list[float] = []
    rel_delta: list[float] = []
    ent_ms: dict[str, float] = {}
    thoughts: dict[str, str] = {}
    h_prev: torch.Tensor | None = None
    for k in range(1, n_loops + 1):
        hk = core_hiddens[k - 1]
        cos_to_p1.append(float(F.cosine_similarity(hk.float().reshape(1, -1), h1).item()))
        eff_rank.append(float(compute_effective_rank(hk)))
        if h_prev is None:
            rel_delta.append(0.0)
        else:
            rel_delta.append(float(((hk.float() - h_prev.float()).norm() / (h_prev.float().norm() + 1e-8)).item()))
        h_prev = hk
    for m in milestones:
        lg = logits_map[m][0]
        lp = F.log_softmax(lg[-1].float(), dim=-1)
        ent_ms[str(m)] = float(-(lp.exp() * lp).sum().item())
        thoughts[str(m)] = tokenizer.decode(lg.argmax(dim=-1).tolist(), clean_up_tokenization_spaces=False)
    return {
        "carry_pulse_state": carry_pulse_state,
        "final_cos_to_p1": float(cos_to_p1[-1]),
        "final_eff_rank": float(eff_rank[-1]),
        "final_step_delta": float(rel_delta[-1]),
        "final_entropy": float(ent_ms[str(milestones[-1])]),
        "thoughts": thoughts,
        "curves": {
            "cos_to_p1": cos_to_p1,
            "effective_rank": eff_rank,
            "rel_step_delta": rel_delta,
            "milestone_entropy": ent_ms,
        },
    }


def make_qwen15b_plots(results: dict[str, Any], out_dir: Path) -> None:
    """Generate 4 clean publication-grade PNG figures in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = results["frozen_base"]["passes"]["pass_1"]
    s1 = results["stage1_connectome"]
    s2 = results["stage2_combined_locked_p1"]

    # 1. Full 7-Task Benchmarks + Adaptive Pareto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2))
    tasks = list(CORE_TASKS) + list(OOD_TASKS)
    labels = ["ARC-C\n(1172)", "OBQA\n(500)", "SciQ\n(1000)", "PIQA\n(1838)", "BoolQ\n(OOD)", "Wino\n(OOD)", "MMLU\n(OOD)"]
    x = np.arange(len(tasks)) * 1.25
    w = 0.31
    v_fr = [frozen["scores"][t] * 100.0 for t in tasks]
    v_s1 = [s1["passes"]["pass_1"]["scores"][t] * 100.0 for t in tasks]
    v_s2 = [s2["passes"]["pass_3"]["scores"][t] * 100.0 for t in tasks]
    for off, vals, col, lab in (
        (-w, v_fr, "#64748b", "Frozen Qwen2.5-1.5B"),
        (0.0, v_s1, "#2563eb", "Stage-1 Connectome (P1)"),
        (w, v_s2, "#dc2626", "Stage-2 Combined Locked-P1 (P3)"),
    ):
        bars = ax1.bar(x + off, vals, width=w, color=col, label=lab, alpha=0.92)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(25, 108)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("Full Official Benchmarks (Core + Strictly Unseen OOD)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    p1_m = s2["passes"]["pass_1"]["core_avg"] * 100.0
    p2_m = s2["passes"]["pass_2"]["core_avg"] * 100.0
    p3_m = s2["passes"]["pass_3"]["core_avg"] * 100.0
    fr_m = frozen["core_avg"] * 100.0
    ax2.axhline(fr_m, color="#64748b", linestyle="--", linewidth=1.6, label=f"Frozen 1.5B Base ({fr_m:.2f}%)")
    step_f = s2["compute_mult_step"]
    ax2.plot([1.0, 1.0 + step_f, 1.0 + 2.0 * step_f], [p1_m, p2_m, p3_m], "o-", color="#dc2626", linewidth=2.2, label="Stage-2 Uniform P1→P2→P3")
    ad2 = s2["adaptive_early_exit"].get("route_to_pass_2", [])
    if ad2:
        ax2.plot([pt["compute_mult"] for pt in ad2], [pt["core_avg"] * 100.0 for pt in ad2], "s--", color="#059669", linewidth=2.0, label="Adaptive Margin Routing (P1→P2)")
    ax2.set_xlabel("Relative Compute Multiplier (1.00× = Single Pass)", fontsize=10)
    ax2.set_ylabel("4-Task Core Avg (%)", fontsize=10)
    ax2.set_title("Stage-2 Core Reasoning Pareto vs. Compute", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Qwen2.5-1.5B-Instruct: Two-Stage Biological Connectome + Refinement LoRA", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "qwen15b_full_benchmarks_and_pareto.png", dpi=180)
    plt.close(fig)

    # 2. OOD Progression & P1->P3 Flips
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6))
    ood_lbls = ["BoolQ (1000)", "Winogrande (1267)", "MMLU (1000)"]
    xo = np.arange(len(OOD_TASKS))
    b1 = [frozen["scores"][t] * 100.0 for t in OOD_TASKS]
    b2 = [s2["passes"]["pass_1"]["scores"][t] * 100.0 for t in OOD_TASKS]
    b3 = [s2["passes"]["pass_3"]["scores"][t] * 100.0 for t in OOD_TASKS]
    for off, vals, col, lab in ((-0.26, b1, "#64748b", "Frozen 1.5B"), (0.0, b2, "#2563eb", "Combined P1"), (0.26, b3, "#dc2626", "Combined P3")):
        bars = ax1.bar(xo + off, vals, width=0.26, color=col, label=lab, alpha=0.92)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(xo)
    ax1.set_xticklabels(ood_lbls, fontsize=9.5)
    ax1.set_ylim(45, 92)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("Strictly Unseen OOD Generalization", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5)

    flip_tasks = ["arc_challenge", "openbookqa", "boolq", "winogrande", "mmlu"]
    xf = np.arange(len(flip_tasks))
    w2r = [s2["flips"][t].get("p1_to_p3", {}).get("wrong_to_right", 0) for t in flip_tasks]
    r2w = [-s2["flips"][t].get("p1_to_p3", {}).get("right_to_wrong", 0) for t in flip_tasks]
    ax2.bar(xf, w2r, width=0.5, color="#16a34a", label="Wrong → Right (+)")
    ax2.bar(xf, r2w, width=0.5, color="#ef4444", hatch="//", label="Right → Wrong (-)")
    ax2.axhline(0, color="black", linewidth=1.0)
    for i, (wp, rp) in enumerate(zip(w2r, r2w)):
        ax2.text(i, wp + 1.5, f"+{wp}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#15803d")
        ax2.text(i, rp - 1.5, f"{rp}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#b91c1c")
    ax2.set_xticks(xf)
    ax2.set_xticklabels(["ARC-C", "OBQA", "BoolQ", "Wino", "MMLU"], fontsize=9.5)
    lim_y = max([abs(v) for v in w2r + r2w] + [20]) * 1.25
    ax2.set_ylim(-lim_y, lim_y)
    ax2.set_ylabel("Item Flips (Pass 1 → Pass 3)", fontsize=10)
    ax2.set_title("Pass-1 → Pass-3 Self-Correction vs. Regression", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Qwen2.5-1.5B Stage-2: Unseen OOD & Multi-Pass Answer Flips", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "qwen15b_ood_and_flips.png", dpi=180)
    plt.close(fig)

    # 3. Emergent 28x28 Connectome Wiring Map & Per-Layer Firing/Silence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    w_mat = np.array(s1["connectome_diagnostics"]["layer_abs_matrix"], dtype=float)
    im = ax1.imshow(w_mat * 1e3, cmap="magma", origin="lower", aspect="auto")
    ax1.axhline(8.5, color="#38bdf8", linestyle="--", linewidth=1.2)
    ax1.axhline(17.5, color="#38bdf8", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Source Layer (0..27)", fontsize=10)
    ax1.set_ylabel("Destination Layer (0..27)", fontsize=10)
    ax1.set_title("Learned 28×28 Connectome |W| (×1e-3)\n(Dashed: L9..L17 Refined Core)", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    pstats = (s1.get("pulse_stats") or {}).get("per_layer_stats", [])
    if pstats:
        ly = np.arange(len(pstats))
        sil = [d["sparsity"] * 100.0 for d in pstats]
        ef = [d.get("e_fire_rate", 0.0) * 100.0 for d in pstats]
        inf = [d.get("i_fire_rate", 0.0) * 100.0 for d in pstats]
        ax2.plot(ly, sil, "o-", color="#dc2626", linewidth=2.0, label="Neuronal Silence (%)")
        ax2.plot(ly, ef, "^--", color="#2563eb", linewidth=1.6, label="Excitatory Fire (%)")
        ax2.plot(ly, inf, "v:", color="#7c3aed", linewidth=1.6, label="Inhibitory Fire (%)")
        ax2.axvspan(9, 17, color="#38bdf8", alpha=0.12, label="Stage-2 Core (L9..L17)")
    ax2.set_xlabel("Transformer Layer (0..27)", fontsize=10)
    ax2.set_ylabel("Percentage (%)", fontsize=10)
    ax2.set_title("Per-Layer Biological Silence & E/I Firing", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8.5)
    fig.suptitle("Emergent 28-Layer Biological Connectome Anatomy on Qwen2.5-1.5B", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "qwen15b_28x28_connectome_map.png", dpi=180)
    plt.close(fig)

    # 4. Convergence, WikiPPL, Core-TD Lesion & 100-Loop Stability
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))
    vc1 = s1.get("val_curve", [])
    vc2 = s2.get("val_curve", [])
    if vc1:
        ax1.plot([r["step"] for r in vc1], [r["p1"] * 100.0 for r in vc1], "o--", color="#2563eb", label="Stage-1 Val P1")
    if vc2:
        ax1.plot([r["step"] for r in vc2], [r["p3"] * 100.0 for r in vc2], "s-", color="#dc2626", label="Stage-2 Val P3")
    ax1.set_xlabel("Reasoning Step", fontsize=9.5)
    ax1.set_ylabel("Unseen Val Split Accuracy (%)", fontsize=9.5)
    ax1.set_title("Reasoning Validation Curve", fontsize=10.5, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=8)

    w_labels = ["Frozen", "S1 P1", "S1 P2", "S2 P1", "S2 P2", "S2 P3", "S2 P6"]
    w_vals = [
        results["frozen_base"]["wiki_test_ppl"],
        s1["wiki_ppl"]["pass_1"],
        s1["wiki_ppl"]["pass_2"],
        s2["wiki_ppl"]["pass_1"],
        s2["wiki_ppl"]["pass_2"],
        s2["wiki_ppl"]["pass_3"],
        s2["wiki_ppl"]["pass_6"],
    ]
    bars = ax2.bar(np.arange(len(w_labels)), w_vals, color=["#64748b", "#2563eb", "#60a5fa", "#dc2626", "#ef4444", "#b91c1c", "#7f1d1d"])
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.15, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(np.arange(len(w_labels)))
    ax2.set_xticklabels(w_labels, fontsize=8.5)
    ax2.set_ylim(0, max(w_vals) * 1.2)
    ax2.set_ylabel("WikiText-2 Test PPL (lower = better)", fontsize=9.5)
    ax2.set_title("WikiText-2 Fluency Retention", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    st_curve = s2["stability_100_stateless"]["curves"]["rel_step_delta"]
    sf_curve = s2["stability_100_stateful"]["curves"]["rel_step_delta"]
    ax3.plot(np.arange(1, len(st_curve) + 1), st_curve, color="#dc2626", linewidth=1.8, label="Stage-2 Stateless")
    ax3.plot(np.arange(1, len(sf_curve) + 1), sf_curve, "--", color="#2563eb", linewidth=1.8, label="Stage-2 Stateful")
    ax3.set_xscale("log")
    ax3.set_xlabel("Loop Pass Index (1..100, log)", fontsize=9.5)
    ax3.set_ylabel("Relative Step Delta", fontsize=9.5)
    ax3.set_title("100-Loop Middle-Core Stability", fontsize=10.5, fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8)
    fig.suptitle("Qwen2.5-1.5B Convergence, Fluency & 100-Loop Dynamics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "qwen15b_convergence_ppl_and_100loop.png", dpi=180)
    plt.close(fig)


def make_qwen15b_stage1_scaling_plots(
    results: dict[str, Any],
    out_dir: Path,
    compare_1x: dict[str, Any] | None = None,
) -> None:
    """Generate 3 clean PNG figures comparing Stage-1-only biological connectome node scaling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = results["frozen_base"]["passes"]["pass_1"]
    s1 = results["stage1_connectome"]
    total_nodes = int(results.get("total_nodes", s1.get("connectome_diagnostics", {}).get("total_nodes", 1344)))
    npl = int(results.get("nodes_per_layer", max(1, total_nodes // 28)))
    s1_1x = compare_1x["stage1_connectome"] if compare_1x and "stage1_connectome" in compare_1x else None

    # 1. Per-Task Benchmarks + Aggregate Scaling Curve (0 -> 448 -> 1344 nodes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2))
    tasks = list(CORE_TASKS) + list(OOD_TASKS)
    labels = ["ARC-C\n(1172)", "OBQA\n(500)", "SciQ\n(1000)", "PIQA\n(1838)", "BoolQ\n(OOD)", "Wino\n(OOD)", "MMLU\n(OOD)"]
    x = np.arange(len(tasks)) * 1.4
    series = [
        ("Frozen 1.5B", frozen["scores"], "#64748b"),
    ]
    if s1_1x is not None:
        series.append(("1× Connectome (448n P2)", s1_1x["passes"]["pass_2"]["scores"], "#0284c7"))
    series.append((f"{npl}/L ({total_nodes}n P1)", s1["passes"]["pass_1"]["scores"], "#2563eb"))
    series.append((f"{npl}/L ({total_nodes}n P2)", s1["passes"]["pass_2"]["scores"], "#16a34a"))

    w = 0.24 if len(series) == 4 else 0.31
    offsets = np.linspace(-(len(series) - 1) * w / 2.0, (len(series) - 1) * w / 2.0, len(series))
    for off, (lab, sc_dict, col) in zip(offsets, series):
        vals = [sc_dict[t] * 100.0 for t in tasks]
        bars = ax1.bar(x + off, vals, width=w, color=col, label=lab, alpha=0.92)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(25, 110)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("Official 7,777-Item Benchmarks (Stage-1 Connectome Scaling, No LoRA)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    pts: list[tuple[int, str, dict[str, Any]]] = [(0, "0\n(Frozen)", frozen)]
    if s1_1x is not None:
        pts.append((448, "448\n(1× P2)", s1_1x["passes"]["pass_2"]))
    pts.append((total_nodes, f"{total_nodes}\n(P1)", s1["passes"]["pass_1"]))
    xs_scale = np.arange(len(pts) + 1)
    pt_labels = [p[1] for p in pts] + [f"{total_nodes}\n(P2)"]
    pt_dicts = [p[2] for p in pts] + [s1["passes"]["pass_2"]]
    all_ys: list[float] = []
    for key, col, mk, lab in (
        ("core_avg", "#2563eb", "o-", "Core-4 Avg (4,510)"),
        ("overall_7_avg", "#16a34a", "s-", "All-7 Avg (7,777)"),
        ("ood_avg", "#7c3aed", "^--", "Unseen OOD-3 Avg (3,267)"),
    ):
        ys = [d[key] * 100.0 for d in pt_dicts]
        all_ys.extend(ys)
        ax2.plot(xs_scale, ys, mk, color=col, linewidth=2.2, label=lab)
        for xi, yi in zip(xs_scale, ys):
            if xi == 0:
                if key == "core_avg":
                    ax2.text(xi, yi + 0.28, f"{yi:.2f}%", ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold")
                elif key == "overall_7_avg":
                    ax2.text(xi + 0.14, yi, f"{yi:.2f}%", ha="left", va="center", fontsize=7.5, color=col, fontweight="bold")
                else:
                    ax2.text(xi, yi - 0.28, f"{yi:.2f}%", ha="center", va="top", fontsize=7.5, color=col, fontweight="bold")
            else:
                ax2.text(xi, yi + 0.25, f"{yi:.2f}%", ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold")
    ax2.set_xticks(xs_scale)
    ax2.set_xticklabels(pt_labels, fontsize=9)
    ax2.set_xlim(-0.35, float(xs_scale[-1]) + 0.35)
    ax2.set_ylim(min(all_ys) - 0.9, max(all_ys) + 0.95)
    ax2.set_ylabel("Macro Accuracy (%)", fontsize=10)
    ax2.set_title("Biological Connectome Node Scaling (0 → 448 → 1,344 Nodes)", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    fig.suptitle(f"Qwen2.5-1.5B-Instruct: {total_nodes}-Node Stage-1 Connectome Scaling (No LoRA)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "qwen15b_3x_scaling_benchmarks.png", dpi=180)
    plt.close(fig)

    # 2. 28x28 Connectome Wiring Map & Per-Layer Biological Silence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    w_mat = np.array(s1["connectome_diagnostics"]["layer_abs_matrix"], dtype=float)
    im = ax1.imshow(w_mat * 1e3, cmap="magma", origin="lower", aspect="auto")
    ax1.set_xlabel("Source Layer (0..27)", fontsize=10)
    ax1.set_ylabel("Destination Layer (0..27)", fontsize=10)
    ax1.set_title(f"Learned 28×28 Connectome |W| (×1e-3)\n({total_nodes} Nodes, {s1['active_synapses']:,} Synapses)", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    pstats = (s1.get("pulse_stats") or {}).get("per_layer_stats", [])
    if pstats:
        ly = np.arange(len(pstats))
        sil = [d["sparsity"] * 100.0 for d in pstats]
        ef = [d.get("e_fire_rate", 0.0) * 100.0 for d in pstats]
        inf = [d.get("i_fire_rate", 0.0) * 100.0 for d in pstats]
        ax2.plot(ly, sil, "o-", color="#dc2626", linewidth=2.0, label="Neuronal Silence (%)")
        ax2.plot(ly, ef, "^--", color="#2563eb", linewidth=1.6, label="Excitatory Fire (%)")
        ax2.plot(ly, inf, "v:", color="#7c3aed", linewidth=1.6, label="Inhibitory Fire (%)")
    ax2.set_xlabel("Transformer Layer (0..27)", fontsize=10)
    ax2.set_ylabel("Percentage (%)", fontsize=10)
    ax2.set_title("Per-Layer Biological Silence & E/I Firing", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8.5)
    fig.suptitle(f"Emergent 28-Layer Connectome Anatomy ({total_nodes} Nodes on Qwen2.5-1.5B)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "qwen15b_3x_connectome_anatomy.png", dpi=180)
    plt.close(fig)

    # 3. Convergence, WikiText-2 PPL (+ Lesion Note) & 100-Pass Stability
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))
    vc_3x = s1.get("val_curve", [])
    if s1_1x and s1_1x.get("val_curve"):
        vc_1x = s1_1x["val_curve"]
        ax1.plot([r["step"] for r in vc_1x], [r["p1"] * 100.0 for r in vc_1x], "o--", color="#0284c7", label="1× 448n Val P1 (500st)")
    if vc_3x:
        ax1.plot([r["step"] for r in vc_3x], [r["p1"] * 100.0 for r in vc_3x], "s-", color="#16a34a", label=f"3× {total_nodes}n Val P1")
    ax1.set_xlabel("Training Step", fontsize=9.5)
    ax1.set_ylabel("Unseen Val Split Accuracy (%)", fontsize=9.5)
    ax1.set_title("Stage-1 Validation Curve", fontsize=10.5, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    w_labels = ["Frozen"]
    w_vals = [results["frozen_base"]["wiki_test_ppl"]]
    w_cols = ["#64748b"]
    if s1_1x is not None:
        w_labels.append("1× P1")
        w_vals.append(s1_1x["wiki_ppl"]["pass_1"])
        w_cols.append("#0284c7")
    for p_k in sorted(s1["wiki_ppl"].keys(), key=lambda z: int(z.split("_")[1])):
        w_labels.append(f"3× P{p_k.split('_')[1]}")
        w_vals.append(s1["wiki_ppl"][p_k])
        w_cols.append("#16a34a" if p_k == "pass_1" else "#22c55e")
    bars = ax2.bar(np.arange(len(w_labels)), w_vals, color=w_cols)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.15, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(np.arange(len(w_labels)))
    ax2.set_xticklabels(w_labels, fontsize=8.5)
    ax2.set_ylim(0, max(w_vals) * 1.2)
    ax2.set_ylabel("WikiText-2 Test PPL (lower = better)", fontsize=9.5)
    ax2.set_title("WikiText-2 Fluency Retention", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    st_curve = s1["stability_100"]["curves"]["rel_step_delta"]
    ax3.plot(np.arange(1, len(st_curve) + 1), st_curve, color="#16a34a", linewidth=2.0, label=f"{total_nodes}n Stateless")
    ax3.set_xscale("log")
    ax3.set_xlabel("Connectome Pass Index (1..100, log)", fontsize=9.5)
    ax3.set_ylabel("Relative Step Delta", fontsize=9.5)
    ax3.set_title("100-Pass Global Connectome Stability", fontsize=10.5, fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Qwen2.5-1.5B ({total_nodes} Nodes): Convergence, Fluency & 100-Pass Dynamics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "qwen15b_3x_convergence_lesion_and_100loop.png", dpi=180)
    plt.close(fig)

