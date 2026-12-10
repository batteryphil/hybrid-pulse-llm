"""Step 4 middle-core looping (L11..L18) on top of Step 3 all-to-all surgical connectome."""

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
from transformers import AutoTokenizer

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
from run_smartness_benchmark import (
    MODEL_ID,
    SEQ_LEN,
    benchmark_throughput,
    eval_mc_acc_norm,
    eval_ppl_and_stats,
    load_heldout_benchmarks,
)
from run_step1_lazy_pruning import CORE_6, OOD_2, evaluate_pruned_variant
from surgery_step3_connectome import SurgicalConnectomeLLM
from surgery_step4_midloop import SurgicalMidLoopLLM


CONDITIONS = [
    {
        "name": "step4_midloop_locked_p1",
        "label": "Step 4 MidLoop Locked-P1",
        "ckpt_stem": "smollm2_step4_locked_p1",
        "freeze_connectome": True,
        "bridge_lr": 8e-4,
        "core_lr": 0.0,
    },
    {
        "name": "step4_midloop_coadapt",
        "label": "Step 4 MidLoop Co-Adapt",
        "ckpt_stem": "smollm2_step4_coadapt",
        "freeze_connectome": False,
        "bridge_lr": 6e-4,
        "core_lr": 2e-4,
    },
]

MC_ALL_7 = ("sciq", "arc_easy", "arc_challenge", "openbookqa", "piqa", "boolq", "winogrande")
LESION_4 = ("arc_challenge", "openbookqa", "boolq", "winogrande")


def _cosine_warmup(max_steps: int, warmup: int = 40, min_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = min(1.0, float(step - warmup) / float(max(max_steps - warmup, 1)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_fn


@torch.no_grad()
def _collect_layer_and_bridge_stats(
    model: SurgicalMidLoopLLM,
    wiki_test: torch.Tensor,
    device: torch.device,
    pass_num: int = 3,
) -> tuple[list[dict[str, float]], dict[str, float], dict[str, float] | None]:
    model.eval()
    model.eval_loops = pass_num
    model.set_collect_stats(True)
    n_layers = int(model.num_layers)
    per_layer_accum: list[dict[str, list[float]]] = [{} for _ in range(n_layers)]
    bridge_accum: dict[str, list[float]] = {}
    sub = wiki_test[:16]
    for start in range(0, sub.size(0), 8):
        batch = sub[start : start + 8].to(device)
        _ = model(batch)
        for l_idx, d in enumerate(model.get_last_stats()):
            if l_idx < n_layers:
                for k, v in d.items():
                    per_layer_accum[l_idx].setdefault(k, []).append(float(v))
        bst = model.get_last_bridge_stats()
        if bst is not None:
            for k, v in bst.items():
                bridge_accum.setdefault(k, []).append(float(v))
    model.set_collect_stats(False)
    model.eval_loops = 3

    per_layer_mean: list[dict[str, float]] = []
    global_accum: dict[str, list[float]] = {}
    for l_idx in range(n_layers):
        row = {k: float(np.mean(vs)) for k, vs in per_layer_accum[l_idx].items()}
        per_layer_mean.append(row)
        for k, val in row.items():
            global_accum.setdefault(k, []).append(val)
    global_mean = {k: float(np.mean(vs)) for k, vs in global_accum.items()}
    bridge_mean = (
        {k: float(np.mean(vs)) for k, vs in bridge_accum.items()} if bridge_accum else None
    )
    return per_layer_mean, global_mean, bridge_mean


@torch.no_grad()
def eval_all_passes(
    model: SurgicalMidLoopLLM,
    tokenizer,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    wiki_test: torch.Tensor,
    device: torch.device,
    pass_nums: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    passes: dict[str, Any] = {}
    for p in pass_nums:
        model.eval_loops = p
        passes[f"pass_{p}"] = evaluate_pruned_variant(
            model, tokenizer, benchmarks, ood_benchmarks, wiki_test, device
        )
    model.eval_loops = 3
    return passes


@torch.no_grad()
def eval_multipass_flips_and_pareto(
    model: SurgicalMidLoopLLM,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    tokenizer,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compute batched P1/P2/P3 item-level correctness, flips, and adaptive exit Pareto curve."""
    model.eval()
    model.set_collect_stats(False)
    pad_id = tokenizer.pad_token_id

    all_items_records: list[dict[str, Any]] = []
    per_task: dict[str, Any] = {}

    for task_name in MC_ALL_7:
        items = benchmarks[task_name] if task_name in benchmarks else ood_benchmarks[task_name]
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
                start_pos = len(full) - c_len
                flat_seqs.append(full)
                meta.append((q_idx, c_idx, start_pos, c_len))

        scores_by_pass: dict[int, list[dict[int, float]]] = {
            p: [{} for _ in range(len(items))] for p in (1, 2, 3)
        }
        for b_start in range(0, len(flat_seqs), batch_size):
            sub_seqs = flat_seqs[b_start : b_start + batch_size]
            sub_meta = meta[b_start : b_start + batch_size]
            max_len = max(len(s) for s in sub_seqs)
            inp = torch.full((len(sub_seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(sub_seqs), max_len), dtype=torch.long, device=device)
            for row_i, s in enumerate(sub_seqs):
                inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[row_i, : len(s)] = 1

            logits_map = model.forward_middle_loops(
                inp,
                attention_mask=attn,
                n_loops=3,
                detach_between_loops=True,
                readout_passes=(1, 2, 3),
            )
            for p_num in (1, 2, 3):
                log_probs = F.log_softmax(logits_map[p_num].float(), dim=-1)
                for row_i, (q_idx, c_idx, start_pos, c_len) in enumerate(sub_meta):
                    if c_len <= 0:
                        scores_by_pass[p_num][q_idx][c_idx] = -1e9
                        continue
                    tok_ids = inp[row_i, start_pos : start_pos + c_len]
                    pred_lp = log_probs[row_i, start_pos - 1 : start_pos - 1 + c_len, :]
                    tok_lp = pred_lp.gather(1, tok_ids.unsqueeze(1)).squeeze(1)
                    scores_by_pass[p_num][q_idx][c_idx] = float(tok_lp.mean().item())

        t_recs: list[dict[str, Any]] = []
        for q_idx, it in enumerate(items):
            gold = int(it["gold"])
            s1 = scores_by_pass[1][q_idx]
            s2 = scores_by_pass[2][q_idx]
            s3 = scores_by_pass[3][q_idx]
            pred1 = max(s1.keys(), key=lambda k: s1[k])
            pred2 = max(s2.keys(), key=lambda k: s2[k])
            pred3 = max(s3.keys(), key=lambda k: s3[k])
            vals1 = sorted(s1.values(), reverse=True)
            p1_margin = float(vals1[0] - vals1[1]) if len(vals1) >= 2 else 0.0
            rec = {
                "task": task_name,
                "is_ood": task_name in OOD_2,
                "p1_margin": p1_margin,
                "p1_ok": int(pred1 == gold),
                "p2_ok": int(pred2 == gold),
                "p3_ok": int(pred3 == gold),
            }
            t_recs.append(rec)
            all_items_records.append(rec)

        def _flip_summary(recs: list[dict[str, Any]], tgt_key: str) -> dict[str, int]:
            w2r = sum(1 for r in recs if r["p1_ok"] == 0 and r[tgt_key] == 1)
            r2w = sum(1 for r in recs if r["p1_ok"] == 1 and r[tgt_key] == 0)
            return {
                "wrong_to_right": w2r,
                "right_to_wrong": r2w,
                "net_gain": w2r - r2w,
            }

        per_task[task_name] = {
            "n_items": len(t_recs),
            "acc_p1": float(np.mean([r["p1_ok"] for r in t_recs])),
            "acc_p2": float(np.mean([r["p2_ok"] for r in t_recs])),
            "acc_p3": float(np.mean([r["p3_ok"] for r in t_recs])),
            "p1_to_p2": _flip_summary(t_recs, "p2_ok"),
            "p1_to_p3": _flip_summary(t_recs, "p3_ok"),
        }

    overall_p1_to_p2 = {
        "wrong_to_right": sum(per_task[t]["p1_to_p2"]["wrong_to_right"] for t in MC_ALL_7),
        "right_to_wrong": sum(per_task[t]["p1_to_p2"]["right_to_wrong"] for t in MC_ALL_7),
        "net_gain": sum(per_task[t]["p1_to_p2"]["net_gain"] for t in MC_ALL_7),
    }
    overall_p1_to_p3 = {
        "wrong_to_right": sum(per_task[t]["p1_to_p3"]["wrong_to_right"] for t in MC_ALL_7),
        "right_to_wrong": sum(per_task[t]["p1_to_p3"]["right_to_wrong"] for t in MC_ALL_7),
        "net_gain": sum(per_task[t]["p1_to_p3"]["net_gain"] for t in MC_ALL_7),
    }

    # Adaptive margin early-exit Pareto frontier (exit at P1 if p1_margin >= tau else run to P3)
    # 8 looped middle layers out of 30 => each extra pass adds 8/30 = 0.2667 compute.
    extra_per_loop = float(model.loop_end - model.loop_start) / float(model.num_layers)
    margins = np.array([r["p1_margin"] for r in all_items_records], dtype=np.float64)
    p1_ok_arr = np.array([r["p1_ok"] for r in all_items_records], dtype=np.float64)
    p3_ok_arr = np.array([r["p3_ok"] for r in all_items_records], dtype=np.float64)
    is_ood_arr = np.array([r["is_ood"] for r in all_items_records], dtype=bool)

    pareto: list[dict[str, float]] = []
    for q in np.linspace(0.0, 1.0, 11):
        if q == 0.0:
            tau = float("-inf")
            exit_mask = np.ones_like(margins, dtype=bool)
        elif q == 1.0:
            tau = float("inf")
            exit_mask = np.zeros_like(margins, dtype=bool)
        else:
            tau = float(np.quantile(margins, q))
            exit_mask = margins >= tau
        exit_frac = float(exit_mask.mean())
        compute_ratio = 1.0 + (1.0 - exit_frac) * (2.0 * extra_per_loop)
        comb = np.where(exit_mask, p1_ok_arr, p3_ok_arr)
        pareto.append(
            {
                "quantile": float(q),
                "threshold": tau if math.isfinite(tau) else (999.0 if tau > 0 else -999.0),
                "exit_p1_frac": exit_frac,
                "compute_ratio": compute_ratio,
                "macro_mc_acc": float(comb.mean()),
                "core5_mc_acc": float(comb[~is_ood_arr].mean()),
                "ood2_mc_acc": float(comb[is_ood_arr].mean()),
            }
        )

    return {
        "per_task": per_task,
        "overall_p1_to_p2": overall_p1_to_p2,
        "overall_p1_to_p3": overall_p1_to_p3,
        "macro_mc_p1": float(p1_ok_arr.mean()),
        "macro_mc_p2": float(np.mean([r["p2_ok"] for r in all_items_records])),
        "macro_mc_p3": float(p3_ok_arr.mean()),
        "pareto": pareto,
    }


@torch.no_grad()
def eval_core_td_lesion(
    model: SurgicalMidLoopLLM,
    benchmarks: dict[str, Any],
    ood_benchmarks: dict[str, Any],
    wiki_test: torch.Tensor,
    tokenizer,
    device: torch.device,
) -> dict[str, Any]:
    compat = EvalCompatWrapper(model)
    out: dict[str, Any] = {}
    try:
        for p in (2, 3):
            model.eval_loops = p
            p_res: dict[str, Any] = {}
            for dis_flag, tag in ((False, "intact"), (True, "no_core_td")):
                model.eval_disable_core_td = dis_flag
                sc: dict[str, float] = {}
                for k in LESION_4:
                    ds = benchmarks[k] if k in benchmarks else ood_benchmarks[k]
                    sc[k] = float(eval_mc_acc_norm(compat, tokenizer, ds, device, batch_size=32))
                wp, _ = eval_ppl_and_stats(compat, wiki_test, device, batch_size=8, collect_stats=False)
                p_res[tag] = {
                    "scores": sc,
                    "avg_4": float(np.mean(list(sc.values()))),
                    "wiki_ppl": float(wp),
                }
            out[f"pass_{p}"] = p_res
    finally:
        model.eval_disable_core_td = False
        model.eval_loops = 3
    return out


def run_condition(
    spec: dict[str, Any],
    pruned_ckpt: Path,
    step3_ckpt: Path,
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
    freeze_conn = bool(spec["freeze_connectome"])
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pruned_base, _ = load_pruned_model_from_checkpoint(
        pruned_ckpt, device=device, dtype=torch.bfloat16
    )
    connectome = SurgicalConnectomeLLM(
        pruned_base,
        k_bio=115,
        k_rand=115,
        c_bus=32,
        gate_init=0.25,
        use_triton=True,
        seed=args.seed,
    ).to(device)
    s3_payload = torch.load(step3_ckpt, map_location="cpu", weights_only=False)
    connectome.load_adapter_state_dict(s3_payload["adapter_state"], device=device)

    # Check initial Pass-1 match before wrapping
    probe_ids = wiki_chunks["validation"][:2, :32].to(device)
    with torch.no_grad():
        s3_p1 = connectome.forward_passes(probe_ids, n_loops=1, readout_passes=(1,))[1].float()

    model = SurgicalMidLoopLLM(
        connectome,
        k_bridge=32,
        max_train_loops=3,
        loop_start=11,
        loop_end=19,
        freeze_connectome=freeze_conn,
        seed=args.seed + 700,
    ).to(device)

    with torch.no_grad():
        m4_p1 = model.forward_middle_loops(probe_ids, n_loops=1, readout_passes=(1,))[1].float()
        init_p1_diff = float((s3_p1 - m4_p1).abs().max().item())

    trainable_params = model.trainable_parameter_count()
    new_mid_params = model.new_midloop_parameter_count()
    total_params = sum(p.numel() for p in model.parameters())

    param_groups = model.optimizer_param_groups(
        bridge_lr=float(spec["bridge_lr"]),
        core_lr=float(spec["core_lr"]),
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_warmup(args.steps, warmup=40))

    val_wiki = wiki_chunks["validation"][:16]
    compat = EvalCompatWrapper(model)
    v0 = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=3)
    model.eval_loops = 3
    vp0, _ = eval_ppl_and_stats(compat, val_wiki, device, batch_size=8, collect_stats=False)
    best_score = float(v0["acc_by_pass"]["3"])
    best_net = int(v0["flips"]["p1_to_p3"]["net_gain"])
    best_ppl = float(vp0)
    best_step = 0
    best_state = model.midloop_state_dict()
    val_curve: list[dict[str, Any]] = [
        {
            "step": 0,
            "p1": float(v0["acc_by_pass"]["1"]),
            "p2": float(v0["acc_by_pass"]["2"]),
            "p3": float(v0["acc_by_pass"]["3"]),
            "net_p1_to_p3": best_net,
            "val_wiki_ppl_p3": best_ppl,
        }
    ]
    print(
        f"\n=== {cname} | trainable={trainable_params:,} (new_mid={new_mid_params:,}, total={total_params:,}) "
        f"| core_depth={model.core_layer_fraction*100:.1f}% core_wt={model.core_weight_fraction*100:.1f}% "
        f"| init_P1_diff={init_p1_diff:.2e} "
        f"| init P1/P2/P3=[{v0['acc_by_pass']['1']*100:.1f}, {v0['acc_by_pass']['2']*100:.1f}, {v0['acc_by_pass']['3']*100:.1f}]% "
        f"WikiValPPL={best_ppl:.2f} ===",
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
            r = rng.random()
            if r < 0.55:
                tk = rng.choice(mc_keys)
                item = rng.choice(mc_pools[tk])
                inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, item, max_len=144)
                attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
                inp = inp_cpu.to(device)
                gold = int(item["gold"])
                gold_t = torch.tensor([gold], dtype=torch.long, device=device)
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
                    ce2 = F.cross_entropy((2.0 * sc2).unsqueeze(0), gold_t) + 0.05 * (-sc2[gold])
                    ce3 = F.cross_entropy((2.0 * sc3).unsqueeze(0), gold_t) + 0.05 * (-sc3[gold])
                    margin_push = 0.12 * F.relu((m1.detach() + 0.05) - m3)
                    if freeze_conn:
                        loss_p = 0.25 * ce2 + 0.75 * ce3 + margin_push
                    else:
                        ce1 = F.cross_entropy((2.0 * sc1).unsqueeze(0), gold_t) + 0.05 * (-sc1[gold])
                        loss_p = 0.15 * ce1 + 0.25 * ce2 + 0.60 * ce3 + margin_push
                    loss = loss_p / float(grad_accum)
            elif r < 0.75 and gsm_pool:
                cot_ex = [rng.choice(gsm_pool)]
                b_ids, b_attn, b_msk = build_cot_batch(tokenizer, cot_ex, max_len=168)
                b_ids, b_attn = b_ids.to(device), b_attn.to(device)
                s_msk = b_msk[:, 1:].to(device) > 0.5
                s_tg = b_ids[:, 1:]
                readout = (2, 3) if freeze_conn else (1, 2, 3)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = model.forward_middle_loops(
                        b_ids,
                        attention_mask=b_attn,
                        n_loops=3,
                        detach_between_loops=False,
                        readout_passes=readout,
                    )
                    loss_p = 0.0
                    weights = {2: 0.25, 3: 0.75} if freeze_conn else {1: 0.15, 2: 0.25, 3: 0.60}
                    for pk, wt in weights.items():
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
                readout = (2, 3) if freeze_conn else (1, 2, 3)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = model.forward_middle_loops(
                        batch,
                        n_loops=3,
                        detach_between_loops=False,
                        readout_passes=readout,
                    )
                    loss_p = 0.0
                    weights = {2: 0.25, 3: 0.75} if freeze_conn else {1: 0.15, 2: 0.25, 3: 0.60}
                    for pk, wt in weights.items():
                        lg = lg_map[pk]
                        ce = F.cross_entropy(
                            lg[:, :-1, :].reshape(-1, lg.shape[-1]).float(),
                            batch[:, 1:].reshape(-1),
                        )
                        loss_p = loss_p + wt * ce
                    loss = loss_p / float(grad_accum)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"{cname} non-finite loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        scheduler.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.steps:
            vres = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=3)
            model.eval_loops = 3
            vp, _ = eval_ppl_and_stats(compat, val_wiki, device, batch_size=8, collect_stats=False)
            p1a = float(vres["acc_by_pass"]["1"])
            p2a = float(vres["acc_by_pass"]["2"])
            p3a = float(vres["acc_by_pass"]["3"])
            net3 = int(vres["flips"]["p1_to_p3"]["net_gain"])
            val_curve.append(
                {
                    "step": done,
                    "p1": p1a,
                    "p2": p2a,
                    "p3": p3a,
                    "net_p1_to_p3": net3,
                    "val_wiki_ppl_p3": float(vp),
                }
            )
            fluent_ok = float(vp) <= 26.0
            cand_key = (p3a, net3, -float(vp))
            best_key = (best_score, best_net, -best_ppl)
            tag = "kept"
            if (fluent_ok and cand_key >= best_key) or (best_step == 0 and done == args.eval_every and fluent_ok):
                best_score = p3a
                best_net = net3
                best_ppl = float(vp)
                best_step = done
                best_state = model.midloop_state_dict()
                tag = "*NEW BEST*"
            print(
                f"  [{cname}] step {done:4d}/{args.steps} | loss={loss_sum:.4f} "
                f"| P1/2/3=[{p1a*100:.1f}, {p2a*100:.1f}, {p3a*100:.1f}]% (netP3={net3:+d}) "
                f"| WikiPPL={vp:.2f} | best={best_score*100:.2f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    train_time_sec = time.time() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    ckpt_path = ckpt_dir / f"{spec['ckpt_stem']}.pt"
    torch.save({"midloop_state": best_state, "best_step": best_step}, ckpt_path)

    model.load_midloop_state_dict(best_state, device=device)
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
        f"-> {cname}: P1={p1m['macro_6_avg']*100:.2f}% OOD={p1m['ood_avg']*100:.2f}% | "
        f"P2={p2m['macro_6_avg']*100:.2f}% OOD={p2m['ood_avg']*100:.2f}% | "
        f"P3={p3m['macro_6_avg']*100:.2f}% OOD={p3m['ood_avg']*100:.2f}% | "
        f"Flips P1->P3 net={flips_and_pareto['overall_p1_to_p3']['net_gain']:+d} | "
        f"WikiPPL P1/2/3/6={[round(wiki_ppl_by_pass[f'pass_{p}'], 2) for p in (1,2,3,6)]} | "
        f"100L maxNorm={stab_100['max_norm']:.2f} cos99_100={stab_100['cos_99_100']:.6f}",
        flush=True,
    )

    del optimizer, scheduler, model, connectome, pruned_base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": spec["label"],
        "freeze_connectome": freeze_conn,
        "loop_start": 11,
        "loop_end": 19,
        "k_bridge": 32,
        "trainable_params": trainable_params,
        "new_midloop_params": new_mid_params,
        "total_params": total_params,
        "init_p1_diff": init_p1_diff,
        "best_step": best_step,
        "ckpt_filename": ckpt_path.name,
        "train_time_sec": train_time_sec,
        "peak_vram_mb": peak_vram_mb,
        "val_curve": val_curve,
        "passes": passes,
        "flips_and_pareto": flips_and_pareto,
        "core_td_lesion": core_td_lesion,
        "wiki_ppl_by_pass": wiki_ppl_by_pass,
        "per_layer_eval_stats": per_layer_eval_stats,
        "global_eval_stats": global_eval_stats,
        "bridge_stats": bridge_stats,
        "gates": gates_summary,
        "stability_100": stab_100,
    }


def make_step4_plots(summary: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = summary["conditions"]
    p_intact = conds["intact_0pct"]
    p_s1 = conds["step1_pruned_uniform15"]
    p_s2 = conds["step2_bio_plus_random"]
    p_s3 = conds["step3_bio_plus_random_p2"]
    p_lck = conds["step4_midloop_locked_p1"]["passes"]["pass_3"]
    p_coa = conds["step4_midloop_coadapt"]["passes"]["pass_3"]

    # 1. Step 4 progression & 8-task breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2))
    tasks = list(CORE_6) + list(OOD_2)
    t_labels = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "LAMB", "BoolQ\n(OOD)", "Wino\n(OOD)"]
    series = [
        ("Intact 0%", p_intact, "#64748b"),
        ("Step 1 Pruned", p_s1, "#94a3b8"),
        ("Step 2 Bio+Rand", p_s2, "#f59e0b"),
        ("Step 3 All2All P2", p_s3, "#10b981"),
        ("Step 4 Locked P3", p_lck, "#2563eb"),
        ("Step 4 CoAdapt P3", p_coa, "#9333ea"),
    ]
    x = np.arange(len(tasks)) * 1.45
    w = 0.20
    for idx, (lab, met, col) in enumerate(series):
        vals = [met["scores"][t] * 100.0 for t in tasks]
        ax1.bar(x + (idx - 2.5) * w, vals, w, label=lab, color=col, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=9)
    ax1.set_ylim(20, 90)
    ax1.set_ylabel("Zero-Shot Accuracy (%)", fontsize=10)
    ax1.set_title("8-Task Accuracy Across Staged Neurosurgery (Steps 1 -> 4)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.95)

    stages = ["Intact", "Step 1\nPrune", "Step 2\nBio+Rand", "Step 3\nAll2All P2", "Step 4\nLocked P3", "Step 4\nCoAdapt P3"]
    stage_mets = [p_intact, p_s1, p_s2, p_s3, p_lck, p_coa]
    sx = np.arange(len(stages))
    m6 = [m["macro_6_avg"] * 100.0 for m in stage_mets]
    od = [m["ood_avg"] * 100.0 for m in stage_mets]
    ppl = [m["wiki_ppl"] for m in stage_mets]
    l1 = ax2.plot(sx, m6, marker="o", linewidth=2.2, color="#2563eb", label="Core-6 Macro (%)")
    l2 = ax2.plot(sx, od, marker="s", linewidth=2.2, color="#16a34a", label="OOD-2 Avg (%)")
    for xi, y1, y2 in zip(sx, m6, od):
        ax2.annotate(f"{y1:.1f}%", (xi, y1), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#1d4ed8")
        y2_off = (0, 8) if y2 < 50.0 else (0, -14)
        ax2.annotate(f"{y2:.1f}%", (xi, y2), textcoords="offset points", xytext=y2_off, ha="center", fontsize=8, color="#15803d")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(stages, fontsize=8.5)
    ax2.set_ylim(42, 65)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ax2.grid(alpha=0.25)

    ax2r = ax2.twinx()
    l3 = ax2r.plot(sx, ppl, marker="^", linestyle="--", linewidth=2.0, color="#dc2626", label="WikiText-2 PPL (lower better)")
    ax2r.set_ylabel("WikiText-2 Perplexity", fontsize=10, color="#dc2626")
    ax2r.tick_params(axis="y", labelcolor="#dc2626")
    ax2r.set_ylim(15, 48)
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.0, framealpha=0.95)
    ax2.set_title("Step 1 -> Step 4 Trajectory: Core-6, OOD-2 & WikiPPL", fontweight="bold")
    fig.suptitle("SmolLM2-135M Neurosurgery Step 4: Middle-Core Looping (L11..L18, 0 LoRA)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step4_midloop_progression_and_tasks.png", dpi=180)
    plt.close(fig)

    # 2. Multi-pass flips & Adaptive Early-Exit Pareto curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    task_names = list(MC_ALL_7)
    short_t = ["SciQ", "ARC-E", "ARC-C", "OBQA", "PIQA", "BoolQ", "Wino"]
    tx = np.arange(len(task_names))
    lck_fp = conds["step4_midloop_locked_p1"]["flips_and_pareto"]["per_task"]
    coa_fp = conds["step4_midloop_coadapt"]["flips_and_pareto"]["per_task"]
    lck_net = [lck_fp[t]["p1_to_p3"]["net_gain"] for t in task_names]
    coa_net = [coa_fp[t]["p1_to_p3"]["net_gain"] for t in task_names]
    ax1.bar(tx - 0.19, lck_net, 0.36, color="#2563eb", label=f"Locked-P1 P1->P3 (net {sum(lck_net):+d})")
    ax1.bar(tx + 0.19, coa_net, 0.36, color="#9333ea", label=f"Co-Adapt P1->P3 (net {sum(coa_net):+d})")
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    for xi, v1, v2 in zip(tx, lck_net, coa_net):
        ax1.text(xi - 0.19, v1 + (0.25 if v1 >= 0 else -0.25), f"{v1:+d}", ha="center", va=("bottom" if v1 >= 0 else "top"), fontsize=8)
        ax1.text(xi + 0.19, v2 + (0.25 if v2 >= 0 else -0.25), f"{v2:+d}", ha="center", va=("bottom" if v2 >= 0 else "top"), fontsize=8)
    ax1.set_xticks(tx)
    ax1.set_xticklabels(short_t, fontsize=9)
    all_flips = lck_net + coa_net
    ax1.set_ylim(min(all_flips) - 1.1, max(all_flips) + 1.3)
    ax1.set_ylabel("Net Item Flips (W->R minus R->W)", fontsize=10)
    ax1.set_title("Item-Level Self-Correction Flips (Pass 1 -> Pass 3)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    all_pareto_y: list[float] = []
    for key, col, mark, lab in (
        ("step4_midloop_locked_p1", "#2563eb", "o", "Locked-P1 Pareto"),
        ("step4_midloop_coadapt", "#9333ea", "s", "Co-Adapt Pareto"),
    ):
        par = conds[key]["flips_and_pareto"]["pareto"]
        cx = [pt["compute_ratio"] for pt in par]
        cy = [pt["macro_mc_acc"] * 100.0 for pt in par]
        all_pareto_y.extend(cy)
        ax2.plot(cx, cy, marker=mark, linewidth=2.1, color=col, label=lab)
        best_pt = max(par, key=lambda r: r["macro_mc_acc"])
        ax2.annotate(
            f"Peak {best_pt['macro_mc_acc']*100:.2f}%\n@{best_pt['compute_ratio']:.2f}x",
            (best_pt["compute_ratio"], best_pt["macro_mc_acc"] * 100.0),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            color=col,
        )
    ax2.set_ylim(min(all_pareto_y) - 0.08, max(all_pareto_y) + 0.14)
    ax2.set_xlabel("Relative Compute Ratio (1.00x = P1 -> 1.53x = P3)", fontsize=10)
    ax2.set_ylabel("Macro-7 MC Accuracy (%)", fontsize=10)
    ax2.set_title("Adaptive Margin Early-Exit Compute-Accuracy Frontier", fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Step 4 Multi-Pass Self-Correction & Adaptive Early-Exit Pareto", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step4_multipass_flips_and_pareto.png", dpi=180)
    plt.close(fig)

    # 3. Core-TD lesion & 100-loop stability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    groups = ["Locked P2", "Locked P3", "CoAdapt P2", "CoAdapt P3"]
    gx = np.arange(len(groups))
    intact_4 = [
        conds["step4_midloop_locked_p1"]["core_td_lesion"]["pass_2"]["intact"]["avg_4"] * 100.0,
        conds["step4_midloop_locked_p1"]["core_td_lesion"]["pass_3"]["intact"]["avg_4"] * 100.0,
        conds["step4_midloop_coadapt"]["core_td_lesion"]["pass_2"]["intact"]["avg_4"] * 100.0,
        conds["step4_midloop_coadapt"]["core_td_lesion"]["pass_3"]["intact"]["avg_4"] * 100.0,
    ]
    lesion_4 = [
        conds["step4_midloop_locked_p1"]["core_td_lesion"]["pass_2"]["no_core_td"]["avg_4"] * 100.0,
        conds["step4_midloop_locked_p1"]["core_td_lesion"]["pass_3"]["no_core_td"]["avg_4"] * 100.0,
        conds["step4_midloop_coadapt"]["core_td_lesion"]["pass_2"]["no_core_td"]["avg_4"] * 100.0,
        conds["step4_midloop_coadapt"]["core_td_lesion"]["pass_3"]["no_core_td"]["avg_4"] * 100.0,
    ]
    ax1.bar(gx - 0.18, intact_4, 0.34, color="#16a34a", label="Intact Core Top-Down")
    ax1.bar(gx + 0.18, lesion_4, 0.34, color="#ef4444", label="No Core Top-Down (Lesion)")
    for xi, a, b in zip(gx, intact_4, lesion_4):
        ax1.text(xi - 0.18, a + 0.4, f"{a:.2f}", ha="center", fontsize=8)
        ax1.text(xi + 0.18, b + 0.4, f"{b:.2f}", ha="center", fontsize=8)
    ax1.set_xticks(gx)
    ax1.set_xticklabels(groups, fontsize=9)
    y_min = max(0.0, min(intact_4 + lesion_4) - 5.0)
    y_max = min(100.0, max(intact_4 + lesion_4) + 5.0)
    ax1.set_ylim(y_min, y_max)
    ax1.set_ylabel("4-Task Avg (ARC-C/OBQA/BoolQ/Wino %)", fontsize=9.5)
    ax1.set_title("Intra-Core Top-Down Causal Lesion (L12..L18 -> L11..L17)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5)

    for key, col, lab in (
        ("step4_midloop_locked_p1", "#2563eb", "Locked-P1 Step Delta"),
        ("step4_midloop_coadapt", "#9333ea", "Co-Adapt Step Delta"),
    ):
        sd = conds[key]["stability_100"]["step_deltas"]
        ax2.plot(np.arange(1, len(sd) + 1), sd, color=col, linewidth=2.0, label=lab)
    ax2.set_xscale("log")
    ax2.set_xlabel("Middle-Core Pass Index (1..100, log scale)", fontsize=10)
    ax2.set_ylabel("Relative Core Hidden Step Delta", fontsize=10)
    ax2.set_title("100-Pass Middle-Core Fixed-Point Stability", fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Step 4 Intra-Core Causal Lesion & 100-Loop Contraction Dynamics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "step4_core_lesion_and_stability.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: Loop L11..L18 on Step 3 surgical connectome")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_surgery_step4")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_step4_midloop.json"

    if args.plot_only:
        with open(summary_path) as f:
            summary = json.load(f)
        make_step4_plots(summary, out_dir)
        print(f"Re-plotted Step 4 figures -> {out_dir}", flush=True)
        return

    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else root / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pruned_ckpt = ckpt_dir / "smollm2_step1_pruned_uniform15.pt"
    step3_ckpt = ckpt_dir / "smollm2_step3_bio_plus_random_all2all.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Step 4 Mid-Loop Surgical Connectome on {MODEL_ID} ({device}, {gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _, wiki_chunks, qa_chunks, _ = prepare_training_data(tokenizer)
    benchmarks = load_heldout_benchmarks()
    ood_benchmarks = load_ood_reasoning_benchmarks(max_items=300)
    pools = load_reasoning_train_pools()
    val_items = load_reasoning_val_items(max_per_ds=60)

    with open(root / "results_surgery_step3" / "summary_step3_connectome.json") as f:
        step3_summary = json.load(f)

    conds: dict[str, Any] = {
        "intact_0pct": step3_summary["conditions"]["intact_0pct"]["metrics"],
        "step1_pruned_uniform15": step3_summary["conditions"]["pruned_uniform15pct"]["metrics"],
        "step2_bio_plus_random": step3_summary["conditions"]["step2_bio_plus_random_ref"],
        "step3_bio_plus_random_p1": step3_summary["conditions"]["step3_bio_plus_random_all2all"]["passes"]["pass_1"],
        "step3_bio_plus_random_p2": step3_summary["conditions"]["step3_bio_plus_random_all2all"]["passes"]["pass_2"],
    }

    for spec in CONDITIONS:
        conds[spec["name"]] = run_condition(
            spec,
            pruned_ckpt,
            step3_ckpt,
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
        "step3_warmstart_ckpt_filename": step3_ckpt.name,
        "steps": int(args.steps),
        "grad_accum": int(args.grad_accum),
        "conditions": conds,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    make_step4_plots(summary, out_dir)
    print(f"\nSaved Step 4 summary & plots -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()