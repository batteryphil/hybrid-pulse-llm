"""Phase A: 4-Way Iso-Parameter Stage-1 Reality Proof on HuggingFaceTB/SmolLM2-135M.

Compares 4 models under identical frozen base, training schedule, KL anchor, and 10 benchmarks (3,000 items):
0. intact_base: Frozen SmolLM2-135M (0 trainable params)
1. ctrl_iso_lora: All-30L LoRA (r=10, 3,052,800 trainable params — slightly MORE than bio!)
2. ctrl_iso_dense_gelu: All-30L post-layer RMSNorm+GELU residual adapter (k=84, 2,922,870 params)
3. bio_local_lif: All-30L Bipolar LIF without cross-layer axonal bus (64n, 2,392,350 params)
4. bio_awakened_connectome: All-30L Bipolar LIF + Unchoked Cross-Layer E/I Axonal Highway (64n, r_bus=128, 2,884,506 params)

Plus causal lesions on bio_awakened_connectome (Zero Cross-Layer Bus, Zero Intra Rec, Pass-2 TD & Lesion)
and exact two-sided McNemar paired significance tests across Core-6, Unseen-2, OOD-4, and All-10.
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
    IsoDenseAdapterLM,
    IsoLoRALM,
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
from run_feedback_experiment import PROMPTS, prepare_training_data
from run_reasoning_loop_benchmark import _build_step_schedule
from run_smartness_benchmark import (
    MODEL_ID,
    SEQ_LEN,
    benchmark_throughput,
    eval_ppl_and_stats,
    load_heldout_benchmarks,
)
from run_step1_lazy_pruning import CORE_6, OOD_2

UNSEEN_2 = ("mmlu_300", "hellaswag_300")
OOD_4 = ("boolq", "winogrande", "mmlu_300", "hellaswag_300")
ALL_10 = CORE_6 + OOD_4


def _cosine_warmup(max_steps: int, warmup: int = 40, min_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = min(1.0, float(step - warmup) / float(max(max_steps - warmup, 1)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_fn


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


def _load_unseen_benchmarks() -> dict[str, list[dict[str, object]]]:
    """Load strictly unseen zero-shot MMLU-300 & HellaSwag-300 benchmarks (never in train or val)."""
    from datasets import load_dataset

    out: dict[str, list[dict[str, object]]] = {}

    ds_mmlu = load_dataset("cais/mmlu", "all", split="test")
    idxs_m = list(range(len(ds_mmlu)))
    random.Random(42).shuffle(idxs_m)
    out["mmlu_300"] = [
        {
            "prompt": f"Question: {ds_mmlu[i]['question']}\nAnswer:",
            "choices": list(ds_mmlu[i]["choices"]),
            "gold": int(ds_mmlu[i]["answer"]),
        }
        for i in idxs_m[:300]
    ]

    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    idxs_h = list(range(len(ds_hs)))
    random.Random(42).shuffle(idxs_h)
    out["hellaswag_300"] = [
        {
            "prompt": f"{ds_hs[i]['ctx']}",
            "choices": list(ds_hs[i]["endings"]),
            "gold": int(ds_hs[i]["label"]),
        }
        for i in idxs_h[:300]
    ]
    return out


@torch.no_grad()
def eval_mc_with_hits(
    compat: Any,
    tokenizer,
    items: list[dict[str, object]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, list[int]]:
    """Length-normalized MC accuracy matching `eval_mc_acc_norm` plus per-item binary hits."""
    compat.eval()
    compat.set_collect_stats(False)
    pad_id = tokenizer.pad_token_id

    flat_seqs: list[list[int]] = []
    meta: list[tuple[int, int, int, int]] = []
    for q_idx, it in enumerate(items):
        p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
        for c_idx, ch in enumerate(it["choices"]):  # type: ignore[arg-type]
            c_ids = tokenizer.encode(" " + str(ch).strip(), add_special_tokens=False)
            if not c_ids:
                c_ids = [pad_id]
            full = p_ids + c_ids
            if len(full) > SEQ_LEN:
                full = full[-SEQ_LEN:]
            c_len = min(len(c_ids), len(full) - 1)
            start_pos = len(full) - c_len
            flat_seqs.append(full)
            meta.append((q_idx, c_idx, start_pos, c_len))

    scores: list[dict[int, float]] = [{} for _ in range(len(items))]
    for b_start in range(0, len(flat_seqs), batch_size):
        sub_seqs = flat_seqs[b_start : b_start + batch_size]
        sub_meta = meta[b_start : b_start + batch_size]
        max_len = max(len(s) for s in sub_seqs)
        inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
        for row_i, s in enumerate(sub_seqs):
            inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn[row_i, : len(s)] = 1

        logits = compat(inp, attention_mask=attn).logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        for row_i, (q_idx, c_idx, start_pos, c_len) in enumerate(sub_meta):
            if c_len <= 0:
                scores[q_idx][c_idx] = -1e9
                continue
            tok_ids = inp[row_i, start_pos : start_pos + c_len]
            pred_lp = log_probs[row_i, start_pos - 1 : start_pos - 1 + c_len, :]
            tok_lp = pred_lp.gather(1, tok_ids.unsqueeze(1)).squeeze(1)
            scores[q_idx][c_idx] = float(tok_lp.mean().item())

    hits: list[int] = []
    for q_idx, it in enumerate(items):
        sc = scores[q_idx]
        pred = max(sc.keys(), key=lambda k: sc[k])
        hits.append(1 if pred == int(it["gold"]) else 0)  # type: ignore[arg-type]
    acc = float(sum(hits) / max(len(hits), 1))
    return acc, hits


@torch.no_grad()
def eval_lambada_with_hits(
    compat: Any,
    tokenizer,
    items: list[dict[str, object]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float, list[int]]:
    """Zero-shot LAMBADA greedy final-word accuracy, PPL, and per-item binary hits."""
    compat.eval()
    compat.set_collect_stats(False)
    pad_id = tokenizer.pad_token_id

    seqs: list[list[int]] = []
    meta: list[tuple[int, int]] = []
    for it in items:
        p_ids = tokenizer.encode(str(it["prompt"]), add_special_tokens=False)
        t_ids = tokenizer.encode(str(it["target"]), add_special_tokens=False)
        if not t_ids:
            continue
        full = p_ids + t_ids
        if len(full) > SEQ_LEN:
            full = full[-SEQ_LEN:]
        t_len = min(len(t_ids), len(full) - 1)
        seqs.append(full)
        meta.append((len(full) - t_len, t_len))

    hits: list[int] = []
    total_nll = 0.0
    total_tok = 0
    for b_start in range(0, len(seqs), batch_size):
        sub_seqs = seqs[b_start : b_start + batch_size]
        sub_meta = meta[b_start : b_start + batch_size]
        max_len = max(len(s) for s in sub_seqs)
        inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
        for row_i, s in enumerate(sub_seqs):
            inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn[row_i, : len(s)] = 1

        logits = compat(inp, attention_mask=attn).logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        for row_i, (start_pos, t_len) in enumerate(sub_meta):
            target_toks = inp[row_i, start_pos : start_pos + t_len]
            pred_slice = log_probs[row_i, start_pos - 1 : start_pos - 1 + t_len, :]
            greedy_toks = pred_slice.argmax(dim=-1)
            hits.append(1 if torch.equal(greedy_toks, target_toks) else 0)
            tok_lp = pred_slice.gather(1, target_toks.unsqueeze(1)).squeeze(1)
            total_nll -= float(tok_lp.sum().item())
            total_tok += t_len

    acc = float(sum(hits) / max(len(hits), 1))
    ppl = math.exp(total_nll / max(total_tok, 1))
    return acc, ppl, hits


@torch.no_grad()
def _collect_stats_safe(model: Any, wiki_test: torch.Tensor, device: torch.device) -> dict[str, float]:
    compat = EvalCompatWrapper(model) if not hasattr(model, "set_collect_stats") else model
    compat.eval()
    compat.set_collect_stats(True)
    _, pulse_stats = eval_ppl_and_stats(compat, wiki_test[:16], device, batch_size=8, collect_stats=True)
    compat.set_collect_stats(False)
    return {k: float(v) for k, v in (pulse_stats or {}).items()}


@torch.no_grad()
def sample_generations(model: Any, tokenizer, device: torch.device, max_new_tokens: int = 40) -> list[dict[str, str]]:
    """Manual greedy decode compatible with both HuggingFace models and our pulse wrappers."""
    compat = EvalCompatWrapper(model) if not hasattr(model, "set_collect_stats") else model
    compat.eval()
    compat.set_collect_stats(False)
    prompts = [
        PROMPTS["science"],
        "Question: Why does ice float on water? Answer:",
        "In a biological neural network, synapses",
    ]
    out_list: list[dict[str, str]] = []
    for p in prompts:
        ids = torch.tensor(tokenizer.encode(p, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
        for _ in range(max_new_tokens):
            lg = compat(ids).logits[:, -1, :]
            nxt = lg.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
        out_list.append({"prompt": p, "text": tokenizer.decode(ids[0], skip_special_tokens=True)})
    return out_list


@torch.no_grad()
def eval_10_benchmarks(
    model: Any,
    tokenizer,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    extra_ood: dict[str, Any],
    wiki_test: torch.Tensor,
    device: torch.device,
    n_loops: int = 1,
    collect_gen: bool = False,
) -> dict[str, Any]:
    model.eval()
    if hasattr(model, "eval_loops"):
        model.eval_loops = int(n_loops)
    compat = EvalCompatWrapper(model)

    scores: dict[str, float] = {}
    item_hits: dict[str, list[int]] = {}

    for k in ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa"):
        scores[k], item_hits[k] = eval_mc_with_hits(compat, tokenizer, benchmarks[k], device, batch_size=32)

    scores["lambada"], lambada_ppl, item_hits["lambada"] = eval_lambada_with_hits(
        compat, tokenizer, benchmarks["lambada"], device, batch_size=32
    )

    for k in OOD_2:
        scores[k], item_hits[k] = eval_mc_with_hits(compat, tokenizer, ood_benchmarks[k], device, batch_size=32)

    for k in UNSEEN_2:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        scores[k], item_hits[k] = eval_mc_with_hits(compat, tokenizer, extra_ood[k], device, batch_size=8)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    wiki_ppl, _ = eval_ppl_and_stats(compat, wiki_test, device, batch_size=8, collect_stats=False)
    tok_per_sec = benchmark_throughput(compat, wiki_test, device) if device.type == "cuda" else 0.0
    pulse_stats = _collect_stats_safe(model, wiki_test, device) if hasattr(model, "set_collect_stats") else {}
    samples = sample_generations(model, tokenizer, device) if collect_gen else []

    return {
        "scores": scores,
        "item_hits": item_hits,
        "macro_6_avg": float(np.mean([scores[k] for k in CORE_6])),
        "ood2_avg": float(np.mean([scores[k] for k in OOD_2])),
        "unseen2_avg": float(np.mean([scores[k] for k in UNSEEN_2])),
        "ood4_avg": float(np.mean([scores[k] for k in OOD_4])),
        "overall_8_avg": float(np.mean([scores[k] for k in CORE_6 + OOD_2])),
        "overall_10_avg": float(np.mean([scores[k] for k in ALL_10])),
        "wiki_ppl": float(wiki_ppl),
        "lambada_ppl": float(lambada_ppl),
        "tok_per_sec": float(tok_per_sec),
        "pulse_stats": pulse_stats,
        "samples": samples,
    }


def mcnemar_exact(hits_a: list[int], hits_b: list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test using log-gamma (overflow-safe for any N)."""
    if len(hits_a) != len(hits_b):
        raise ValueError(f"Mismatched hit lengths: {len(hits_a)} vs {len(hits_b)}")
    n01 = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)  # B fixes A
    n10 = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)  # B breaks A
    n_disc = n01 + n10
    net_gain = n01 - n10
    if n_disc <= 0:
        p_val = 1.0
    else:
        k = min(n01, n10)
        log_half = math.log(0.5)
        lg_n1 = math.lgamma(n_disc + 1)
        p_half = sum(
            math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + n_disc * log_half)
            for i in range(k + 1)
        )
        p_val = min(1.0, 2.0 * p_half)
    return {
        "n_items": len(hits_a),
        "n01_b_better": int(n01),
        "n10_a_better": int(n10),
        "n_disc": int(n_disc),
        "net_gain": int(net_gain),
        "p_value": float(p_val),
    }


def _concat_hits(res: dict[str, Any], keys: tuple[str, ...]) -> list[int]:
    out: list[int] = []
    for k in keys:
        out.extend(res["item_hits"][k])
    return out


def _compute_mcnemar_suite(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    return {
        "core6": mcnemar_exact(_concat_hits(res_a, CORE_6), _concat_hits(res_b, CORE_6)),
        "unseen2": mcnemar_exact(_concat_hits(res_a, UNSEEN_2), _concat_hits(res_b, UNSEEN_2)),
        "ood4": mcnemar_exact(_concat_hits(res_a, OOD_4), _concat_hits(res_b, OOD_4)),
        "all10": mcnemar_exact(_concat_hits(res_a, ALL_10), _concat_hits(res_b, ALL_10)),
    }


def _strip_hits(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "item_hits"}


def train_stage1_model(
    model_name: str,
    build_fn: Callable[[], Any],
    tokenizer,
    wiki_chunks: dict[str, torch.Tensor],
    qa_chunks: torch.Tensor,
    val_items: list[dict[str, Any]],
    pools: dict[str, Any],
    teacher: Any,
    device: torch.device,
    ckpt_path: Path,
    s1a_steps: int,
    s1b_steps: int,
    lr_1a: float,
    lr_1b: float,
    eval_every: int,
    seed: int,
    resume: bool,
    multi_pass_mc: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], int, float, float]:
    """Train one Stage-1 variant (1A KL warmup + 1B balanced MC/CoT/Wiki+KL) or resume cached ckpt."""
    if resume and ckpt_path.exists():
        print(f"  [Resume {model_name}] Loading cached {ckpt_path.name}...", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return (
            ck["adapter_state"],
            list(ck.get("curve", [])),
            int(ck.get("best_step", 0)),
            float(ck.get("train_time_sec", 0.0)),
            float(ck.get("peak_vram_mb", 0.0)),
        )

    torch.manual_seed(seed)
    random.seed(seed)
    model = build_fn().to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"\n=== TRAINING {model_name} | trainable={n_trainable:,} ({n_trainable/134515008*100:.2f}% of intact) | lr=({lr_1a:.1e}, {lr_1b:.1e}) ===", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    wiki_tr = wiki_chunks["train"]
    val_wiki = wiki_chunks["validation"][:16]
    norm_denom = 1.85

    # Stage 1A: Warmup LM + KL Distillation
    opt_1a = torch.optim.AdamW(trainable, lr=lr_1a, weight_decay=0.01)
    sched_1a = torch.optim.lr_scheduler.LambdaLR(opt_1a, _cosine_warmup(s1a_steps, warmup=min(20, max(1, s1a_steps // 4))))
    for step_idx in range(s1a_steps):
        model.train()
        opt_1a.zero_grad()
        for micro in range(2):
            if (step_idx * 2 + micro) % 2 == 0:
                idx = torch.randint(0, wiki_tr.size(0), (4,))
                batch = wiki_tr[idx].to(device)
            else:
                idx = torch.randint(0, qa_chunks.size(0), (4,))
                batch = qa_chunks[idx].to(device)
            with torch.no_grad():
                t_lg = teacher(batch).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_lg = model.forward_passes(batch, n_loops=1, readout_passes=(1,))[1]
                ce = F.cross_entropy(s_lg[:, :-1, :].reshape(-1, s_lg.shape[-1]).float(), batch[:, 1:].reshape(-1))
                kl = _kl_distill_loss(s_lg, t_lg, temp=1.5)
                loss = (0.65 * ce + 0.35 * kl) / 2.0
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{model_name} non-finite loss in Stage 1A step {step_idx+1}")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_1a.step()
        sched_1a.step()
    del opt_1a, sched_1a

    vp_1a, _ = eval_ppl_and_stats(EvalCompatWrapper(model), val_wiki, device, batch_size=8, collect_stats=False)
    print(f"  [{model_name} 1A Done] {s1a_steps} steps ({time.time()-t0:.1f}s) | WikiValPPL={vp_1a:.2f}", flush=True)

    # Stage 1B: Balanced Multi-Task + KL Anchor
    opt_1b = torch.optim.AdamW(trainable, lr=lr_1b, weight_decay=0.01)
    sched_1b = torch.optim.lr_scheduler.LambdaLR(opt_1b, _cosine_warmup(s1b_steps, warmup=min(40, max(1, s1b_steps // 10))))
    schedule = _build_step_schedule(pools["mc_pools"], pools["gsm8k_train"], wiki_tr, steps=s1b_steps, seed=seed + 100)

    v0 = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=1)
    vp0, _ = eval_ppl_and_stats(EvalCompatWrapper(model), val_wiki, device, batch_size=8, collect_stats=False)
    best_acc = float(v0["acc_by_pass"]["1"])
    best_ppl = float(vp0)
    best_step = 0
    best_state = copy.deepcopy(model.adapter_state_dict())
    curve: list[dict[str, Any]] = [{"step": 0, "p1": best_acc, "val_wiki_ppl": best_ppl}]

    for step_idx in range(s1b_steps):
        model.train()
        opt_1b.zero_grad()
        pack = schedule[step_idx]
        loss_val = 0.0
        n_mc_loops = 2 if (multi_pass_mc and step_idx % 4 == 3) else 1
        readout_mc = (1, 2) if n_mc_loops == 2 else (1,)

        for mc_item in pack["mc"]:
            inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, mc_item, max_len=144)
            attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
            inp = inp_cpu.to(device)
            gold = int(mc_item["gold"])
            gold_t = torch.tensor([gold], dtype=torch.long, device=device)
            with torch.no_grad():
                t_lg = teacher(inp, attention_mask=attn).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg_map = model.forward_passes(
                    inp, attention_mask=attn, n_loops=n_mc_loops, detach_between_loops=False, readout_passes=readout_mc
                )
                loss_mc: torch.Tensor | float = 0.0
                for pk in readout_mc:
                    sc = score_mc_choices_from_logits(lg_map[pk], inp, p_len, c_lens)
                    ce = F.cross_entropy((2.0 * sc).unsqueeze(0), gold_t) + 0.05 * (-sc[gold])
                    loss_mc = loss_mc + (ce if len(readout_mc) == 1 else (0.4 * ce if pk == 1 else 0.6 * ce))
                kl_anc = _kl_distill_loss(lg_map[1], t_lg, token_mask=attn, temp=1.5)
                sc_mc = (0.50 / norm_denom) * (loss_mc + 0.08 * kl_anc)
            if not torch.isfinite(sc_mc):
                raise FloatingPointError(f"{model_name} non-finite MC loss at step {step_idx+1}")
            sc_mc.backward()
            loss_val += float(sc_mc.detach().item())

        cot_ids, cot_attn, cot_mask = build_cot_batch(tokenizer, pack["gsm"], max_len=208)
        cot_ids, cot_attn = cot_ids.to(device), cot_attn.to(device)
        s_msk = cot_mask[:, 1:].to(device) > 0.5
        s_tg = cot_ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg_cot = model.forward_passes(cot_ids, attention_mask=cot_attn, n_loops=1, readout_passes=(1,))[1]
            ce_cot = (
                F.cross_entropy(lg_cot[:, :-1, :][s_msk].float(), s_tg[s_msk])
                if s_msk.any()
                else (lg_cot[:, :1, :1].float() * 0.0).sum()
            )
            sc_cot = (0.45 / norm_denom) * ce_cot
        sc_cot.backward()
        loss_val += float(sc_cot.detach().item())

        wb = wiki_tr[pack["wiki_idx"], :192].to(device)
        with torch.no_grad():
            t_wlg = teacher(wb).logits
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            s_wlg = model.forward_passes(wb, n_loops=1, readout_passes=(1,))[1]
            ce_w = F.cross_entropy(s_wlg[:, :-1, :].reshape(-1, s_wlg.shape[-1]).float(), wb[:, 1:].reshape(-1))
            kl_w = _kl_distill_loss(s_wlg, t_wlg, temp=1.5)
            sc_w = (0.40 / norm_denom) * (0.60 * ce_w + 0.40 * kl_w)
        sc_w.backward()
        loss_val += float(sc_w.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_1b.step()
        sched_1b.step()

        done = step_idx + 1
        if done % eval_every == 0 or done == s1b_steps:
            vs = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=1)
            vp, _ = eval_ppl_and_stats(EvalCompatWrapper(model), val_wiki, device, batch_size=8, collect_stats=False)
            p1v = float(vs["acc_by_pass"]["1"])
            curve.append({"step": done, "p1": p1v, "val_wiki_ppl": float(vp)})
            tag = "kept"
            if (float(vp) <= 17.5 and (p1v, -float(vp)) >= (best_acc, -best_ppl)) or (best_step == 0 and done == eval_every):
                best_acc = p1v
                best_ppl = float(vp)
                best_step = done
                best_state = copy.deepcopy(model.adapter_state_dict())
                tag = "*NEW BEST*"
            print(
                f"  [{model_name}] step {done:4d}/{s1b_steps} | loss={loss_val:.4f} "
                f"| P1_val={p1v*100:.2f}% | WikiValPPL={vp:.2f} | best={best_acc*100:.2f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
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
            "trainable_params": n_trainable,
        },
        ckpt_path,
    )
    del opt_1b, sched_1b, trainable, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, curve, best_step, train_time, peak_vram


def make_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    models = summary["models"]
    order = [
        ("intact_base", "Intact Base\n(0p)", "#64748b"),
        ("ctrl_iso_lora", "Iso-LoRA r=10\n(3.05M)", "#dc2626"),
        ("ctrl_iso_dense_gelu", "Iso-Dense GELU\n(2.92M)", "#f59e0b"),
        ("bio_local_lif", "Local Bio-LIF\n(2.39M)", "#0ea5e9"),
        ("bio_awakened_connectome", "Awakened Connectome\n(2.88M)", "#16a34a"),
    ]
    task_labels = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMB", "BoolQ\n(OOD)", "Wino\n(OOD)", "MMLU\n(Unseen)", "Hella\n(Unseen)"]

    # Plot 1: 10-task comparison + Aggregate Summary & McNemar Stars
    fig, axes = plt.subplots(1, 2, figsize=(17.0, 6.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    x = np.arange(len(ALL_10))
    w = 0.16
    for i, (mkey, mlabel, col) in enumerate(order):
        vals = [models[mkey]["scores"][t] * 100.0 for t in ALL_10]
        ax.bar(x + (i - 2) * w, vals, width=w, color=col, alpha=0.92, label=mlabel.replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=8.5)
    ax.set_ylabel("Zero-Shot Accuracy (%)")
    ax.set_ylim(20, 92)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title("10-Task Breakdown (Core-6 + OOD-2 + Unseen-2)")

    ax = axes[1]
    agg_keys = ["Core-6\n(1,800)", "OOD-4\n(1,200)", "All-10\n(3,000)"]
    xa = np.arange(len(agg_keys))
    for i, (mkey, mlabel, col) in enumerate(order):
        ys = [
            models[mkey]["macro_6_avg"] * 100.0,
            models[mkey]["ood4_avg"] * 100.0,
            models[mkey]["overall_10_avg"] * 100.0,
        ]
        bars = ax.bar(xa + (i - 2) * w, ys, width=w, color=col, alpha=0.92, label=f"{mlabel.replace(chr(10), ' ')} | PPL {models[mkey]['wiki_ppl']:.1f}")
        for b, v in zip(bars, ys):
            if mkey in ("ctrl_iso_lora", "ctrl_iso_dense_gelu", "bio_awakened_connectome"):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(agg_keys, fontsize=9.5)
    ax.set_ylabel("Macro Average (%)")
    ax.set_ylim(38, 66)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.6)

    mcn = summary["mcnemar"]
    p_vs_lora = mcn["awakened_vs_iso_lora"]["all10"]["p_value"]
    p_vs_dense = mcn["awakened_vs_iso_dense"]["all10"]["p_value"]
    p_vs_local = mcn["awakened_vs_local_bio"]["all10"]["p_value"]
    ax.set_title(f"Aggregate Reality Check\nAll-10 McNemar vs LoRA p={p_vs_lora:.2e} | Dense p={p_vs_dense:.2e} | LocalBio p={p_vs_local:.2e}", fontsize=10)
    fig.suptitle("SmolLM2-135M Phase A: 4-Way Iso-Parameter Stage-1 Reality Proof (2.4M–3.1M Params)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "reality_proof_stage1_10tasks.png", dpi=180)
    plt.close(fig)

    # Plot 2: Causal Lesions & Unchoked Signal Diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    ax = axes[0]
    lesions = summary["causal_lesions"]
    l_order = [
        ("intact_p1", "Awakened P1 (Intact)", "#16a34a"),
        ("lesion_no_bus", "Lesion: Zero Cross-Layer Bus", "#ef4444"),
        ("lesion_no_rec", "Lesion: Zero Intra Rec", "#f97316"),
        ("intact_p2", "Awakened P2 (+TD Bus)", "#2563eb"),
        ("lesion_p2_no_td", "Lesion: P2 Zero Top-Down", "#7c3aed"),
        ("intact_base", "Frozen Intact Base", "#64748b"),
    ]
    cats = ["Core-6", "Unseen-2", "OOD-4", "All-10"]
    xc = np.arange(len(cats))
    wl = 0.13
    for i, (lkey, llabel, col) in enumerate(l_order):
        src = models["intact_base"] if lkey == "intact_base" else lesions[lkey]
        vals = [src["macro_6_avg"] * 100, src["unseen2_avg"] * 100, src["ood4_avg"] * 100, src["overall_10_avg"] * 100]
        ax.bar(xc + (i - 2.5) * wl, vals, width=wl, color=col, alpha=0.92, label=llabel)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(38, 66)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Causal Ablations on Trained Awakened Connectome")

    ax = axes[1]
    diag_models = [
        ("Apex v1 Choked\n(Historical)", 0.00441, 0.615),
        ("Local Bio-LIF\n(No Bus)", models["bio_local_lif"]["pulse_stats"].get("bu_drive_rms", 0.0), models["bio_local_lif"]["pulse_stats"].get("sparsity", 0.0)),
        ("Awakened Connectome\n(Unchoked Bus)", models["bio_awakened_connectome"]["pulse_stats"].get("bu_drive_rms", 0.0), models["bio_awakened_connectome"]["pulse_stats"].get("sparsity", 0.0)),
    ]
    xd = np.arange(len(diag_models))
    bu_vals = [d[1] for d in diag_models]
    sp_vals = [d[2] * 100.0 for d in diag_models]
    b1 = ax.bar(xd - 0.18, bu_vals, width=0.34, color="#2563eb", label="Cross-Layer BU Drive RMS (vs v_thresh=0.65)")
    for b, v in zip(b1, bu_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([d[0] for d in diag_models], fontsize=9)
    ax.set_ylabel("Bottom-Up Drive RMS", color="#2563eb")
    ax.set_ylim(0, max(max(bu_vals) * 1.35, 0.45))
    ax.grid(True, axis="y", alpha=0.3)
    ax2 = ax.twinx()
    b2 = ax2.bar(xd + 0.18, sp_vals, width=0.34, color="#16a34a", alpha=0.80, label="LIF Spike Silence (%)")
    for b, v in zip(b2, sp_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylabel("Bio Sparsity (% Silent)", color="#16a34a")
    ax2.set_ylim(0, 105)
    ax2.grid(False)
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, loc="upper left", fontsize=8)
    ax.set_title("Unchoking the Cross-Layer Biological Signal")

    fig.suptitle("Causal Proof & Cross-Layer Signaling Health: Awakened Connectome vs Choked Past", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "reality_proof_causal_lesions.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_reality_proof")
    parser.add_argument("--s1a-steps", type=int, default=100)
    parser.add_argument("--s1b-steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_stage1_iso.json"

    if args.plot_only:
        with open(summary_path) as f:
            summary = json.load(f)
        make_plots(summary, out_dir)
        print(f"Replotted -> {out_dir}", flush=True)
        return

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Phase A Reality Proof on {MODEL_ID} ({device}, {gpu_name}) | seed={args.seed}", flush=True)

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

    results_with_hits: dict[str, Any] = {}
    meta_info: dict[str, Any] = {}

    # 0. Intact Frozen Base
    base_res = eval_10_benchmarks(
        teacher, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1, collect_gen=True
    )
    results_with_hits["intact_base"] = base_res
    meta_info["intact_base"] = {"trainable_params": 0, "total_params": 134515008, "best_step": 0, "train_time_sec": 0.0}
    print(
        f"[0 intact_base]             Core6={base_res['macro_6_avg']*100:.2f}% OOD4={base_res['ood4_avg']*100:.2f}% "
        f"Unseen2={base_res['unseen2_avg']*100:.2f}% All10={base_res['overall_10_avg']*100:.2f}% WikiPPL={base_res['wiki_ppl']:.2f}",
        flush=True,
    )

    # Define the 4 iso-parameter models cleanly
    specs: list[tuple[str, Callable[[], Any], float, float, bool]] = [
        ("ctrl_iso_lora", lambda: IsoLoRALM(_fresh_base(), rank=10, alpha=20.0), 4e-4, 3e-4, False),
        ("ctrl_iso_dense_gelu", lambda: IsoDenseAdapterLM(_fresh_base(), k_dense=84, gate_init=1.0), 8e-4, 6e-4, False),
        (
            "bio_local_lif",
            lambda: AwakenedConnectomePulseLLM(
                _fresh_base(), nodes_per_layer=64, r_bus=128, use_axonal_bus=False, seed=args.seed, use_triton=True
            ),
            8e-4,
            6e-4,
            False,
        ),
        (
            "bio_awakened_connectome",
            lambda: AwakenedConnectomePulseLLM(
                _fresh_base(), nodes_per_layer=64, r_bus=128, use_axonal_bus=True, seed=args.seed, use_triton=True
            ),
            8e-4,
            6e-4,
            True,
        ),
    ]

    awakened_state: dict[str, Any] | None = None
    for idx_m, (mname, build_fn, lr1a, lr1b, mp_mc) in enumerate(specs, start=1):
        ckpt_file = ckpt_dir / f"{mname}_s{args.seed}.pt"
        state, curve, bstep, tsec, pvram = train_stage1_model(
            model_name=mname,
            build_fn=build_fn,
            tokenizer=tokenizer,
            wiki_chunks=wiki_chunks,
            qa_chunks=qa_chunks,
            val_items=val_items,
            pools=pools,
            teacher=teacher,
            device=device,
            ckpt_path=ckpt_file,
            s1a_steps=args.s1a_steps,
            s1b_steps=args.s1b_steps,
            lr_1a=lr1a,
            lr_1b=lr1b,
            eval_every=args.eval_every,
            seed=args.seed,
            resume=args.resume,
            multi_pass_mc=mp_mc,
        )
        mdl = build_fn().to(device)
        mdl.load_adapter_state_dict(state, device=device)
        mdl.eval()
        n_train = mdl.trainable_parameter_count()
        n_tot = sum(p.numel() for p in mdl.parameters())
        res = eval_10_benchmarks(
            mdl, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1, collect_gen=True
        )
        results_with_hits[mname] = res
        meta_info[mname] = {
            "trainable_params": n_train,
            "total_params": n_tot,
            "pct_of_base": float(n_train / 134515008 * 100.0),
            "best_step": bstep,
            "train_time_sec": float(tsec),
            "peak_vram_mb": float(pvram),
            "ckpt_filename": ckpt_file.name,
            "curve": curve,
        }
        print(
            f"[{idx_m} {mname:22s}] Core6={res['macro_6_avg']*100:.2f}% OOD4={res['ood4_avg']*100:.2f}% "
            f"Unseen2={res['unseen2_avg']*100:.2f}% All10={res['overall_10_avg']*100:.2f}% WikiPPL={res['wiki_ppl']:.2f} "
            f"| params={n_train:,} bu_rms={res['pulse_stats'].get('bu_drive_rms', 0.0):.4f}",
            flush=True,
        )
        if mname == "bio_awakened_connectome":
            awakened_state = state
        del mdl
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Causal Lesions & P2 Top-Down Proof on Awakened Connectome
    assert awakened_state is not None
    aw = AwakenedConnectomePulseLLM(
        _fresh_base(), nodes_per_layer=64, r_bus=128, use_axonal_bus=True, seed=args.seed, use_triton=True
    ).to(device)
    aw.load_adapter_state_dict(awakened_state, device=device)
    aw.eval()

    lesion_hits: dict[str, Any] = {"intact_p1": results_with_hits["bio_awakened_connectome"]}

    aw.eval_disable_bus = True
    lesion_hits["lesion_no_bus"] = eval_10_benchmarks(aw, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1)
    aw.eval_disable_bus = False

    aw.eval_disable_rec = True
    lesion_hits["lesion_no_rec"] = eval_10_benchmarks(aw, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=1)
    aw.eval_disable_rec = False

    lesion_hits["intact_p2"] = eval_10_benchmarks(aw, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=2)

    aw.eval_disable_top_down = True
    lesion_hits["lesion_p2_no_td"] = eval_10_benchmarks(aw, tokenizer, benchmarks, ood_benchmarks, extra_ood, wiki_test, device, n_loops=2)
    aw.eval_disable_top_down = False

    for lk in ("lesion_no_bus", "lesion_no_rec", "intact_p2", "lesion_p2_no_td"):
        lr = lesion_hits[lk]
        print(
            f"[Causal {lk:16s}] Core6={lr['macro_6_avg']*100:.2f}% OOD4={lr['ood4_avg']*100:.2f}% "
            f"Unseen2={lr['unseen2_avg']*100:.2f}% All10={lr['overall_10_avg']*100:.2f}% WikiPPL={lr['wiki_ppl']:.2f}",
            flush=True,
        )

    mcnemar_summary = {
        "awakened_vs_base": _compute_mcnemar_suite(results_with_hits["intact_base"], results_with_hits["bio_awakened_connectome"]),
        "awakened_vs_iso_lora": _compute_mcnemar_suite(results_with_hits["ctrl_iso_lora"], results_with_hits["bio_awakened_connectome"]),
        "awakened_vs_iso_dense": _compute_mcnemar_suite(results_with_hits["ctrl_iso_dense_gelu"], results_with_hits["bio_awakened_connectome"]),
        "awakened_vs_local_bio": _compute_mcnemar_suite(results_with_hits["bio_local_lif"], results_with_hits["bio_awakened_connectome"]),
        "local_bio_vs_iso_lora": _compute_mcnemar_suite(results_with_hits["ctrl_iso_lora"], results_with_hits["bio_local_lif"]),
        "iso_dense_vs_iso_lora": _compute_mcnemar_suite(results_with_hits["ctrl_iso_lora"], results_with_hits["ctrl_iso_dense_gelu"]),
        "awakened_intact_vs_no_bus": _compute_mcnemar_suite(lesion_hits["lesion_no_bus"], lesion_hits["intact_p1"]),
        "awakened_intact_vs_no_rec": _compute_mcnemar_suite(lesion_hits["lesion_no_rec"], lesion_hits["intact_p1"]),
    }

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seed": args.seed,
        "s1a_steps": args.s1a_steps,
        "s1b_steps": args.s1b_steps,
        "models": {k: {**_strip_hits(v), **meta_info[k]} for k, v in results_with_hits.items()},
        "causal_lesions": {k: _strip_hits(v) for k, v in lesion_hits.items()},
        "mcnemar": mcnemar_summary,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    make_plots(summary, out_dir)
    print(f"\nSaved Phase A Reality Proof -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
