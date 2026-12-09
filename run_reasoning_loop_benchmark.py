"""Contrastive + CoT Reasoning-Loop benchmark on warm-started middle-loop Mesh models.

Compares non-LoRA `v2 Mid-Core Mesh` (544K) vs Pass-Gated `Refinement LoRA + Mesh`
(1.85M, lora_active_from_pass=2) head-to-head after explicit multi-pass contrastive MC
self-correction + GSM8K CoT training, measuring core benchmarks, unseen OOD tasks
(BoolQ & Winogrande), self-correction flip rates, WikiPPL, speed, and 100-loop stability.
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

from lora_middle_loop import LoRAMiddleLoopWrapper
from middle_loop_pulse import MiddleLoopHybridLLM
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
from run_smartness_benchmark import (
    MODEL_ID,
    benchmark_throughput,
    load_heldout_benchmarks,
)
from scattered_pulse import ScatteredHybridLLM


REASONING_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "reasoning_v2_mesh",
        "label": "Reasoning v2 Mid-Core Mesh (544K, no LoRA)",
        "kind": "v2_mesh",
        "warm_ckpt_name": "inkling_v2_mesh_544k.pt",
        "bridge_lr": 6e-4,
        "adapter_lr": 1.5e-4,
        "lora_lr": 0.0,
    },
    {
        "name": "reasoning_refine_lora_mesh",
        "label": "Reasoning Pass-2/3 Refine LoRA + Mesh (1.85M)",
        "kind": "refine_lora_mesh",
        "warm_ckpt_name": "converged_refine_lora_mesh.pt",
        "bridge_lr": 6e-4,
        "adapter_lr": 1.0e-4,
        "lora_lr": 2.5e-4,
    },
]

MC_SAMPLE_WEIGHTS: list[tuple[str, float]] = [
    ("arc_challenge", 0.25),
    ("openbookqa", 0.20),
    ("arc_easy", 0.15),
    ("commonsense_qa", 0.15),
    ("piqa", 0.15),
    ("sciq", 0.10),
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


def _build_warm_model(
    kind: str,
    warm_path: Path,
    train_loops: int,
    device: torch.device,
) -> tuple[Any, MiddleLoopHybridLLM]:
    if not warm_path.exists():
        raise FileNotFoundError(f"Missing warm-start checkpoint: {warm_path}")
    warm = torch.load(warm_path, map_location="cpu", weights_only=True)

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    scattered = ScatteredHybridLLM(
        base_model,
        mode="scattered_cross_layer_mesh",
        seed=42,
        gate_init=1.0,
    ).to(device)

    mid = MiddleLoopHybridLLM(
        scattered=scattered,
        bridge_type="pulse",
        k_bridge=32,
        max_train_loops=train_loops,
        seed=777,
        rms_match_bridge=True,
        use_delta_input=True,
        use_pass_embed=True,
        use_pulse_feedback=True,
    ).to(device)

    if kind == "v2_mesh":
        mid.load_adapter_state_dict(warm["adapter_state"], device=device)
        return mid, mid

    if kind == "refine_lora_mesh":
        rank = int(warm.get("lora_rank", 16))
        wrapper = LoRAMiddleLoopWrapper(
            mid,
            lora_rank=rank,
            lora_alpha=float(2 * rank),
            lora_active_from_pass=int(warm.get("lora_active_from_pass", 2)),
        ).to(device)
        wrapper.load_state_dict_payload(warm["payload"], device=device)
        return wrapper, mid

    raise ValueError(f"Unknown condition kind={kind!r}")


def _state_payload(kind: str, model: Any) -> dict[str, Any]:
    if kind == "v2_mesh":
        return {"kind": kind, "adapter_state": copy.deepcopy(model.adapter_state_dict())}
    return {"kind": kind, "payload": copy.deepcopy(model.state_dict_payload())}


def _load_state_payload(kind: str, model: Any, state_obj: dict[str, Any], device: torch.device) -> None:
    if kind == "v2_mesh":
        model.load_adapter_state_dict(state_obj["adapter_state"], device=device)
    else:
        model.load_state_dict_payload(state_obj["payload"], device=device)


def _optimizer_groups(spec: dict[str, Any], model: Any, mid: MiddleLoopHybridLLM) -> list[dict[str, Any]]:
    if spec["kind"] == "refine_lora_mesh":
        return model.optimizer_param_groups(
            lora_lr=float(spec["lora_lr"]),
            bridge_lr=float(spec["bridge_lr"]),
            adapter_lr=float(spec["adapter_lr"]),
        )
    bridge_params = [p for p in mid.bridge.parameters() if p.requires_grad]
    if mid.loop_gates.requires_grad:
        bridge_params.append(mid.loop_gates)
    if mid.pass_embeds is not None and mid.pass_embeds.requires_grad:
        bridge_params.append(mid.pass_embeds)
    adapter_params = [p for p in mid.scattered.modules_per_layer.parameters() if p.requires_grad]
    return [
        {"params": bridge_params, "lr": float(spec["bridge_lr"])},
        {"params": adapter_params, "lr": float(spec["adapter_lr"])},
    ]


def _anchor_wiki_loss(model: Any, batch: torch.Tensor, train_loops: int) -> torch.Tensor:
    readout = (1, 2, train_loops)
    l_map = model.forward_middle_loops(
        batch,
        n_loops=train_loops,
        detach_between_loops=False,
        carry_pulse_state=False,
        readout_passes=readout,
    )

    def _ce(lg: torch.Tensor) -> torch.Tensor:
        sl = lg[:, :-1, :].contiguous().float()
        tg = batch[:, 1:].contiguous()
        return F.cross_entropy(sl.view(-1, sl.shape[-1]), tg.view(-1))

    return 0.15 * _ce(l_map[1]) + 0.30 * _ce(l_map[2]) + 0.55 * _ce(l_map[train_loops])


def _evaluate_flips_suite(
    model: Any,
    core_benchmarks: dict[str, list[dict[str, object]]],
    ood_benchmarks: dict[str, list[dict[str, object]]],
    tokenizer,
    device: torch.device,
) -> dict[str, Any]:
    out: dict[str, Any] = {"core_flips": {}, "ood_passes": {}}
    for key in ("arc_challenge", "openbookqa"):
        out["core_flips"][key] = eval_reasoning_val_and_flips(
            model,
            core_benchmarks[key],
            tokenizer,
            device,
            n_loops=4,
            carry_pulse_state=False,
        )
    for ood_key, ood_items in ood_benchmarks.items():
        out["ood_passes"][ood_key] = eval_reasoning_val_and_flips(
            model,
            ood_items,
            tokenizer,
            device,
            n_loops=4,
            carry_pulse_state=False,
        )
        out["ood_passes"][f"{ood_key}_stateful_p3"] = eval_reasoning_val_and_flips(
            model,
            ood_items,
            tokenizer,
            device,
            n_loops=3,
            carry_pulse_state=True,
        )
    return out


def _evaluate_pre_baselines(
    ckpt_dir: Path,
    core_benchmarks: dict[str, list[dict[str, object]]],
    ood_benchmarks: dict[str, list[dict[str, object]]],
    val_items: list[dict[str, object]],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    baselines: dict[str, Any] = {}
    for spec in REASONING_CONDITIONS:
        cname = spec["name"]
        warm_path = ckpt_dir / spec["warm_ckpt_name"]
        model, mid = _build_warm_model(spec["kind"], warm_path, args.train_loops, device)
        model.eval()
        val_stat = eval_reasoning_val_and_flips(
            model,
            val_items,
            tokenizer,
            device,
            n_loops=args.train_loops,
        )
        flips_eval = _evaluate_flips_suite(model, core_benchmarks, ood_benchmarks, tokenizer, device)
        baselines[cname] = {
            "warm_ckpt": spec["warm_ckpt_name"],
            "val_reasoning": val_stat,
            **flips_eval,
        }
        boolq_p1 = flips_eval["ood_passes"]["boolq"]["acc_by_pass"]["1"] * 100.0
        boolq_p3 = flips_eval["ood_passes"]["boolq"]["acc_by_pass"]["3"] * 100.0
        wino_p1 = flips_eval["ood_passes"]["winogrande"]["acc_by_pass"]["1"] * 100.0
        wino_p3 = flips_eval["ood_passes"]["winogrande"]["acc_by_pass"]["3"] * 100.0
        print(
            f"[Pre-Reasoning Baseline {cname}] val P1/P3="
            f"{val_stat['acc_by_pass']['1']*100:.2f}%/{val_stat['acc_by_pass']['3']*100:.2f}% "
            f"| BoolQ P1/P3={boolq_p1:.1f}/{boolq_p3:.1f}% "
            f"| Winogrande P1/P3={wino_p1:.1f}/{wino_p3:.1f}%",
            flush=True,
        )
        model.remove_hooks()
        del model, mid
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return baselines


def _build_step_schedule(
    mc_pools: dict[str, list[dict[str, object]]],
    gsm8k_train: list[dict[str, str]],
    wiki_train: torch.Tensor,
    steps: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    names = [k for k, _ in MC_SAMPLE_WEIGHTS]
    weights = [w for _, w in MC_SAMPLE_WEIGHTS]
    n_wiki = wiki_train.size(0)
    n_gsm = len(gsm8k_train)

    schedule: list[dict[str, Any]] = []
    for _ in range(steps):
        chosen_mc = []
        for pool_name in rng.choices(names, weights=weights, k=2):
            pool = mc_pools[pool_name]
            chosen_mc.append(pool[rng.randrange(len(pool))])
        gsm_pair = [gsm8k_train[rng.randrange(n_gsm)], gsm8k_train[rng.randrange(n_gsm)]]
        wiki_idx = [rng.randrange(n_wiki), rng.randrange(n_wiki)]
        schedule.append({"mc": chosen_mc, "gsm": gsm_pair, "wiki_idx": wiki_idx})
    return schedule


def _train_or_load_reasoning(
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
    ckpt_out = ckpt_dir / f"{cname}.pt"
    if ckpt_out.exists() and not args.force_retrain:
        print(f"Loading cached reasoning checkpoint {ckpt_out}...", flush=True)
        return torch.load(ckpt_out, map_location="cpu", weights_only=True)

    torch.manual_seed(args.seed)
    warm_path = ckpt_dir / spec["warm_ckpt_name"]
    model, mid = _build_warm_model(spec["kind"], warm_path, args.train_loops, device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    trainable_params = sum(p.numel() for p in mid.parameters() if p.requires_grad)
    v0 = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=args.train_loops)
    best_p3 = float(v0["acc_by_pass"][str(args.train_loops)])
    best_step = 0
    best_state = _state_payload(spec["kind"], model)
    val_curve: list[dict[str, Any]] = [{"step": 0, **v0}]

    groups = _optimizer_groups(spec, model, mid)
    all_params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        _cosine_warmup_lambda(args.steps, warmup=40, min_lr_ratio=0.10),
    )

    print(
        f"\n=== Training {cname} ({spec['label']}) | trainable={trainable_params:,} "
        f"| initial val P1/P2/P3="
        f"{[round(v0['acc_by_pass'][str(p)] * 100.0, 2) for p in (1, 2, args.train_loops)]}% "
        f"| flip1->3={v0['flips']['p1_to_p3']['wrong_to_right']}w->r / {v0['flips']['p1_to_p3']['right_to_wrong']}r->w ===",
        flush=True,
    )

    t0 = time.time()
    norm_denom = 1.75  # 0.5 + 0.5 + 0.5 + 0.25

    def _save_best(elapsed_s: float, peak_mb: float) -> None:
        torch.save(
            {
                "name": cname,
                "kind": spec["kind"],
                "warm_ckpt_name": spec["warm_ckpt_name"],
                "trainable_params": trainable_params,
                "best_step": best_step,
                "best_val_p3": best_p3,
                "steps_run": args.steps,
                "val_curve": val_curve,
                "train_time_sec": elapsed_s,
                "peak_vram_mb": peak_mb,
                "state": best_state,
            },
            ckpt_out,
        )

    for step_idx in range(args.steps):
        model.train()
        optimizer.zero_grad()
        item_pack = train_schedule[step_idx]
        total_loss_val = 0.0

        for mc_item in item_pack["mc"]:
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
            scaled = (0.50 / norm_denom) * mc_loss
            if not torch.isfinite(scaled):
                raise FloatingPointError(f"Non-finite MC loss at step {step_idx + 1}")
            scaled.backward()
            total_loss_val += float(scaled.detach().item())

        cot_ids, cot_attn, cot_mask = build_cot_batch(tokenizer, item_pack["gsm"], max_len=224)
        cot_loss = compute_cot_sft_loss(
            model,
            cot_ids.to(device),
            cot_mask.to(device),
            train_loops=args.train_loops,
            attention_mask=cot_attn.to(device),
        )
        scaled_cot = (0.50 / norm_denom) * cot_loss
        if not torch.isfinite(scaled_cot):
            raise FloatingPointError(f"Non-finite CoT loss at step {step_idx + 1}")
        scaled_cot.backward()
        total_loss_val += float(scaled_cot.detach().item())

        wiki_batch = wiki_train[item_pack["wiki_idx"], :192].to(device)
        wiki_loss = _anchor_wiki_loss(model, wiki_batch, args.train_loops)
        scaled_wiki = (0.25 / norm_denom) * wiki_loss
        if not torch.isfinite(scaled_wiki):
            raise FloatingPointError(f"Non-finite Wiki loss at step {step_idx + 1}")
        scaled_wiki.backward()
        total_loss_val += float(scaled_wiki.detach().item())

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        scheduler.step()

        step_done = step_idx + 1
        if step_done % args.eval_every == 0 or step_done == args.steps:
            vs = eval_reasoning_val_and_flips(model, val_items, tokenizer, device, n_loops=args.train_loops)
            val_curve.append({"step": step_done, **vs})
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
                best_step = step_done
                best_state = _state_payload(spec["kind"], model)
                _save_best(elapsed_now, peak_now)
                tag = "*NEW BEST*"
            f3 = vs["flips"]["p1_to_p3"]
            print(
                f"  [{cname}] step {step_done:4d}/{args.steps} | loss={total_loss_val:.4f} "
                f"| val P1/P2/P3={[round(vs['acc_by_pass'][str(p)] * 100.0, 1) for p in (1, 2, args.train_loops)]}% "
                f"| flips 1->3: +{f3['wrong_to_right']}/-{f3['right_to_wrong']} (net {f3['net_gain']:+d}) "
                f"| best={best_p3 * 100.0:.2f}%@{best_step} ({tag}) | {elapsed_now:.1f}s",
                flush=True,
            )

    elapsed_total = time.time() - t0
    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if torch.cuda.is_available()
        else 0.0
    )
    _save_best(elapsed_total, peak_vram)

    model.remove_hooks()
    del optimizer, scheduler, all_params, groups, model, mid
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return torch.load(ckpt_out, map_location="cpu", weights_only=True)


def _evaluate_post_reasoning(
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
    warm_path = ckpt_dir / spec["warm_ckpt_name"]
    model, mid = _build_warm_model(spec["kind"], warm_path, args.train_loops, device)
    _load_state_payload(spec["kind"], model, ckpt_data["state"], device=device)
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    passes_eval: dict[str, Any] = {}
    for p_num in (1, 2, 3, 4):
        passes_eval[f"pass_{p_num}"] = evaluate_mid_pass_suite(
            model,
            core_benchmarks,
            wiki_chunks["test"],
            tokenizer,
            device,
            n_loops=p_num,
            carry_pulse_state=False,
            collect_stats=True,
        )
    passes_eval["pass_3_stateful"] = evaluate_mid_pass_suite(
        model,
        core_benchmarks,
        wiki_chunks["test"],
        tokenizer,
        device,
        n_loops=3,
        carry_pulse_state=True,
        collect_stats=True,
    )

    model.eval_carry_state = False
    pass6_wiki = eval_mid_wiki_ppl(model, wiki_chunks["test"], device, n_loops=6)

    flips_suite = _evaluate_flips_suite(model, core_benchmarks, ood_benchmarks, tokenizer, device)

    toks_by_pass: dict[str, float] = {}
    for p_num in (1, 2, 3):
        model.eval_loops = p_num
        model.eval_carry_state = False
        toks_by_pass[str(p_num)] = float(benchmark_throughput(model, wiki_chunks["test"], device))

    model.eval_loops = 3
    model.eval_carry_state = False
    adaptive_sweep = compute_adaptive_pareto_sweep(model, core_benchmarks, tokenizer, device)

    prompt_ids = torch.tensor(
        tokenizer.encode(PROMPTS["science"], add_special_tokens=False)[:24],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    stab_stateless = probe_100loop_middle_core(
        model,
        tokenizer,
        prompt_ids,
        carry_pulse_state=False,
        n_loops=100,
    )
    stab_stateful = probe_100loop_middle_core(
        model,
        tokenizer,
        prompt_ids,
        carry_pulse_state=True,
        n_loops=100,
    )

    peak_vram = max(
        float(ckpt_data.get("peak_vram_mb", 0.0)),
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() else 0.0,
    )
    entry: dict[str, Any] = {
        "name": cname,
        "label": spec["label"],
        "kind": spec["kind"],
        "warm_ckpt_name": spec["warm_ckpt_name"],
        "trainable_params": int(ckpt_data.get("trainable_params", 0)),
        "loop_start": int(mid.loop_start),
        "loop_end": int(mid.loop_end),
        "looped_weight_fraction": float(mid.loop_end - mid.loop_start) / float(mid.scattered.num_layers),
        "best_step": int(ckpt_data.get("best_step", 0)),
        "best_val_p3": float(ckpt_data.get("best_val_p3", 0.0)),
        "train_time_sec": float(ckpt_data.get("train_time_sec", 0.0)),
        "peak_vram_mb": peak_vram,
        "loop_gates_tanh": [float(x) for x in torch.tanh(mid.loop_gates.detach().cpu()).tolist()],
        "val_curve": ckpt_data.get("val_curve", []),
        "passes": passes_eval,
        "pass_6_wiki_ppl": float(pass6_wiki),
        **flips_suite,
        "tok_per_sec_by_pass": toks_by_pass,
        "adaptive_early_exit": adaptive_sweep,
        "stability_100_stateless": stab_stateless,
        "stability_100_stateful": stab_stateful,
    }

    model.remove_hooks()
    del model, mid
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    p_macros = [passes_eval[f"pass_{p}"]["macro_avg"] * 100.0 for p in (1, 2, 3, 4)]
    p_arcc = [passes_eval[f"pass_{p}"]["scores"]["arc_challenge"] * 100.0 for p in (1, 2, 3, 4)]
    bq_p1 = flips_suite["ood_passes"]["boolq"]["acc_by_pass"]["1"] * 100.0
    bq_p3 = flips_suite["ood_passes"]["boolq"]["acc_by_pass"]["3"] * 100.0
    wg_p1 = flips_suite["ood_passes"]["winogrande"]["acc_by_pass"]["1"] * 100.0
    wg_p3 = flips_suite["ood_passes"]["winogrande"]["acc_by_pass"]["3"] * 100.0
    print(
        f"-> {cname}: best@{entry['best_step']} | Macro P1..P4={[round(v, 2) for v in p_macros]}% "
        f"| ARC-C P1..P4={[round(v, 1) for v in p_arcc]}% "
        f"| BoolQ {bq_p1:.1f}->{bq_p3:.1f}% | Winogrande {wg_p1:.1f}->{wg_p3:.1f}% "
        f"| WikiPPL P1/P3/P6={passes_eval['pass_1']['wiki_test_ppl']:.2f}/"
        f"{passes_eval['pass_3']['wiki_test_ppl']:.2f}/{pass6_wiki:.2f}",
        flush=True,
    )
    return entry


def make_reasoning_plots(
    results: dict[str, Any],
    v2_refs: dict[str, Any],
    refine_refs: dict[str, Any],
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
        "reasoning_v2_mesh": "#2ca02c",
        "reasoning_refine_lora_mesh": "#d62728",
        "pre_v2": "#7f7f7f",
        "pre_lora": "#1f77b4",
    }

    # --- Plot 1: 6-Task Core Macro Avg & ARC-Challenge Before vs After Reasoning Training ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.0))
    xs = [1, 2, 3, 4]
    for metric_key, ylabel, ax in [
        ("macro_avg", "6-Task Core Macro Avg (%)", axes[0]),
        ("arc_challenge", "ARC-Challenge Accuracy (%)", axes[1]),
    ]:
        y_vals = []
        if "inkling_v2_mesh_544k" in v2_refs:
            vm = v2_refs["inkling_v2_mesh_544k"]
            vy = [
                (vm["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else vm["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in xs
            ]
            y_vals.extend(vy)
            ax.plot(xs, vy, "--^", color=cols["pre_v2"], linewidth=1.6, markersize=5.5, label="Pre-Reasoning v2 Mesh (544K)")

        if "converged_refine_lora_mesh" in refine_refs:
            rm = refine_refs["converged_refine_lora_mesh"]
            ry = [
                (rm["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else rm["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in xs
            ]
            y_vals.extend(ry)
            ax.plot(xs, ry, "--s", color=cols["pre_lora"], linewidth=1.6, markersize=5.5, label="Pre-Reasoning Refine LoRA + Mesh (1.85M)")

        y_by_cond: dict[str, list[float]] = {}
        for cname, cond in results["conditions"].items():
            col = cols[cname]
            cy = [
                (cond["passes"][f"pass_{p}"]["macro_avg"] if metric_key == "macro_avg" else cond["passes"][f"pass_{p}"]["scores"]["arc_challenge"]) * 100.0
                for p in xs
            ]
            y_by_cond[cname] = cy
            y_vals.extend(cy)
            ax.plot(xs, cy, "-o", color=col, linewidth=2.3, markersize=7, label=cond["label"], zorder=6)

        v2_vals = y_by_cond.get("reasoning_v2_mesh", [])
        lr_vals = y_by_cond.get("reasoning_refine_lora_mesh", [])
        for idx_p, xi in enumerate(xs):
            if idx_p < len(v2_vals) and idx_p < len(lr_vals):
                yv, yl = v2_vals[idx_p], lr_vals[idx_p]
                if metric_key == "arc_challenge" and idx_p == 0:
                    dy_lr, dy_v2 = -14, 9
                elif yl >= yv:
                    dy_lr, dy_v2 = 9, -14
                else:
                    dy_v2, dy_lr = 9, -14
                ax.annotate(f"{yv:.1f}", (xi, yv), textcoords="offset points", xytext=(0, dy_v2), ha="center", fontsize=8.5, color=cols["reasoning_v2_mesh"], fontweight="bold")
                ax.annotate(f"{yl:.1f}", (xi, yl), textcoords="offset points", xytext=(0, dy_lr), ha="center", fontsize=8.5, color=cols["reasoning_refine_lora_mesh"], fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels(["Pass 1\n(1.00×)", "Pass 2\n(1.27×)", "Pass 3\n(1.53×)", "Pass 4\n(1.80×)"])
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} Across Middle-Core Passes")
        if y_vals:
            yr = max(y_vals) - min(y_vals)
            pad = max(0.75, 0.18 * yr)
            ax.set_ylim(min(y_vals) - pad, max(y_vals) + pad)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Core Benchmarks Before vs After Contrastive + CoT Reasoning Training", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    fig.savefig(out_dir / "reasoning_accuracy_progression.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: Strictly OOD Zero-Shot Benchmarks + Self-Correction Flip Counts ---
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.4))
    ax_ood, ax_flip = axes

    ood_cats = ["BoolQ P1", "BoolQ P3", "Winogrande P1", "Winogrande P3"]
    bx = np.arange(len(ood_cats))
    pre_v2 = results["pre_baselines"].get("reasoning_v2_mesh", {}).get("ood_passes", {})
    pre_lr = results["pre_baselines"].get("reasoning_refine_lora_mesh", {}).get("ood_passes", {})
    post_v2 = results["conditions"].get("reasoning_v2_mesh", {}).get("ood_passes", {})
    post_lr = results["conditions"].get("reasoning_refine_lora_mesh", {}).get("ood_passes", {})

    def _ood_vec(src: dict[str, Any]) -> list[float]:
        return [
            src.get("boolq", {}).get("acc_by_pass", {}).get("1", 0.0) * 100.0,
            src.get("boolq", {}).get("acc_by_pass", {}).get("3", 0.0) * 100.0,
            src.get("winogrande", {}).get("acc_by_pass", {}).get("1", 0.0) * 100.0,
            src.get("winogrande", {}).get("acc_by_pass", {}).get("3", 0.0) * 100.0,
        ]

    series = [
        ("Pre v2 Mesh", _ood_vec(pre_v2), cols["pre_v2"]),
        ("Post Reasoning v2 Mesh", _ood_vec(post_v2), cols["reasoning_v2_mesh"]),
        ("Pre Refine LoRA", _ood_vec(pre_lr), cols["pre_lora"]),
        ("Post Reasoning Refine LoRA", _ood_vec(post_lr), cols["reasoning_refine_lora_mesh"]),
    ]
    w = 0.20
    all_ood_vals = []
    for idx_s, (s_lbl, vec, s_col) in enumerate(series):
        all_ood_vals.extend(vec)
        bars = ax_ood.bar(bx + (idx_s - 1.5) * w, vec, width=w, color=s_col, alpha=0.88, label=s_lbl)
        ax_ood.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5, rotation=45)
    ax_ood.set_xticks(bx)
    ax_ood.set_xticklabels(ood_cats)
    ax_ood.set_ylabel("Zero-Shot Accuracy (%)")
    ax_ood.set_title("Strictly Unseen OOD Reasoning (BoolQ & Winogrande)")
    if all_ood_vals:
        ax_ood.set_ylim(max(0.0, min(all_ood_vals) - 4.0), max(all_ood_vals) + 9.0)
    ax_ood.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, framealpha=0.95, fontsize=8)

    flip_ds = ["ARC-C", "OBQA", "BoolQ", "Winogrande"]
    fx = np.arange(len(flip_ds))
    w_f = 0.34
    for idx_c, cname in enumerate(["reasoning_v2_mesh", "reasoning_refine_lora_mesh"]):
        cond = results["conditions"].get(cname)
        if not cond:
            continue
        col = cols[cname]
        short = "v2 Mesh" if cname == "reasoning_v2_mesh" else "Refine LoRA"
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
    ax_flip.set_title("Self-Correction vs Regression Flips Across 300-Item Benchmarks")
    y_lo, y_hi = ax_flip.get_ylim()
    ax_flip.set_ylim(min(y_lo - 5, -10), max(y_hi + 12, 34))
    ax_flip.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, framealpha=0.95, fontsize=8)

    fig.suptitle("Out-of-Distribution Generalization & Multi-Pass Self-Correction Flips", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_dir / "reasoning_ood_and_flips.png", dpi=160)
    plt.close(fig)

    # --- Plot 3: Validation Convergence, WikiPPL Generalization & 100-Loop Dynamics ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))
    ax_val, ax_ppl, ax_dyn = axes

    val_vals = []
    for cname, cond in results["conditions"].items():
        col = cols[cname]
        short = "v2 Mesh" if cname == "reasoning_v2_mesh" else "Refine LoRA"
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
        ax_val.set_ylim(min(val_vals) - 2.0, max(val_vals) + 3.0)
    ax_val.legend(loc="best", framealpha=0.92)

    px = np.arange(5)
    p_lbls = ["P1", "P2", "P3", "P4", "P6"]
    ppl_vals = []
    for cname, cond in results["conditions"].items():
        col = cols[cname]
        short = "v2 Mesh" if cname == "reasoning_v2_mesh" else "Refine LoRA"
        ppls = [cond["passes"][f"pass_{p}"]["wiki_test_ppl"] for p in (1, 2, 3, 4)] + [cond["pass_6_wiki_ppl"]]
        ppl_vals.extend(ppls)
        ax_ppl.plot(px, ppls, "-o", color=col, linewidth=2.1, markersize=6, label=short)
        for xi, yi in zip(px, ppls):
            dy = 8 if short == "v2 Mesh" else -13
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
        short = "v2 Mesh" if cname == "reasoning_v2_mesh" else "Refine LoRA"
        d_sl = cond["stability_100_stateless"]["curves"]["rel_step_delta"]
        d_sf = cond["stability_100_stateful"]["curves"]["rel_step_delta"]
        lx = np.arange(1, len(d_sl) + 1)
        ax_dyn.plot(lx, d_sl, "-", color=col, linewidth=1.8, label=f"{short} (stateless)")
        ax_dyn.plot(lx, d_sf, "--", color=col, linewidth=1.4, alpha=0.75, label=f"{short} (stateful E/I)")
    ax_dyn.set_xscale("log")
    ax_dyn.set_xlabel("Loop Pass Index (1..100, log scale)")
    ax_dyn.set_ylabel("Relative Step Delta")
    ax_dyn.set_title("100-Loop Stability (Bounded Fixed Point)")
    ax_dyn.legend(loc="upper right", framealpha=0.92)

    fig.suptitle("Reasoning Convergence, Perplexity Retention & 100-Loop Dynamics", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "reasoning_val_ppl_and_100loop.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Contrastive + CoT reasoning-loop benchmark")
    parser.add_argument("--ckpt-dir", default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", default="results_reasoning_loop")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--train-loops", type=int, default=3)
    parser.add_argument("--seed", type=int, default=505)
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
    print(f"Running Contrastive + CoT Reasoning-Loop Benchmark on {device} ({gpu_name})", flush=True)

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

    pre_baselines = _evaluate_pre_baselines(
        ckpt_dir,
        core_benchmarks,
        ood_benchmarks,
        val_items,
        tokenizer,
        args,
        device,
    )

    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "steps": int(args.steps),
        "train_loops": int(args.train_loops),
        "seed": int(args.seed),
        "pre_baselines": pre_baselines,
        "conditions": {},
    }

    for spec in REASONING_CONDITIONS:
        ckpt_data = _train_or_load_reasoning(
            spec,
            ckpt_dir,
            train_schedule,
            wiki_chunks["train"],
            val_items,
            tokenizer,
            args,
            device,
        )
        results["conditions"][spec["name"]] = _evaluate_post_reasoning(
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

    v2_refs: dict[str, Any] = {}
    v2_path = root / "results_middle_loop_v2" / "summary_middle_loop_v2.json"
    if v2_path.exists():
        v2_refs = json.loads(v2_path.read_text()).get("conditions", {})

    refine_refs: dict[str, Any] = {}
    ref_path = root / "results_refine_lora" / "summary_refine_lora.json"
    if ref_path.exists():
        refine_refs = json.loads(ref_path.read_text()).get("conditions", {})

    make_reasoning_plots(results, v2_refs, refine_refs, out_dir)
    (out_dir / "summary_reasoning_loop.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved Reasoning-Loop summary and plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
