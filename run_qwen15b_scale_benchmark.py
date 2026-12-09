"""Scale Two-Stage Locked-P1 Combined Connectome + Refinement LoRA to Qwen2.5-1.5B-Instruct.

Runs on a single 16 GB GPU (AMD Radeon RX 9060 XT, bfloat16 frozen base + gradient checkpointing):
- Stage 0: Frozen `Qwen/Qwen2.5-1.5B-Instruct` zero-shot baseline across full official benchmarks
- Stage 1 (`qwen15b_connectome_all2all`): `28L x 16 = 448` nodes (`200,256` active E/I synapses)
- Stage 2 (`qwen15b_combined_locked_p1`): Frozen Stage-1 Connectome + `L9..L17` (`9/28` layers, `27.3%`
  weights <= 1/3) Pass-2/3 `r=16` Refinement LoRA + `PulseFeedbackBridge`, evaluated on full test splits,
  Core-TD causal lesion, adaptive early-exit Pareto, and 100-loop middle-core stability.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

# Avoid ROCm 7.2 RDNA4 hipBLASLt/rocBLASLt dynamic-shape Tensile host crashes.
os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from connectome_refine_lora import ConnectomeMidLoopLoRALLM
from global_connectome_pulse import GlobalConnectomePulseLLM
from qwen15b_eval_harness import (
    _prepare_wikitext2,
    benchmark_throughput_qwen,
    eval_suite_qwen,
    eval_wiki_ppl_qwen,
    load_full_qwen15b_suite,
    make_qwen15b_plots,
    make_qwen15b_stage1_scaling_plots,
    probe_100loop_qwen,
)
from reasoning_loop_trainer import (
    build_cot_batch,
    build_mc_attention_mask,
    compute_cot_sft_loss,
    compute_reasoning_mc_loss,
    encode_mc_item,
    load_reasoning_train_pools,
    load_reasoning_val_items,
    score_mc_choices_from_logits,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BYTE_NORM_TASKS = {"arc_challenge", "openbookqa", "piqa"}


def _cosine_warmup(max_steps: int, warmup: int = 30, min_lr_ratio: float = 0.10):
    def lr_scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        progress = float(step - warmup) / float(max(max_steps - warmup, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_scale


def _load_base_15b(device: torch.device) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    ).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def _free_gpu(*objs: Any) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return 0.0


def _pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    return 0


def _tag_val_norm_mode(val_items: list[dict[str, object]]) -> list[dict[str, Any]]:
    tagged: list[dict[str, Any]] = []
    for it in val_items:
        src = str(it.get("source", ""))
        mode = "bytes" if ("arc_" in src or "openbookqa" in src or "piqa" in src) else "sum"
        tagged.append({
            "prompt": str(it["prompt"]),
            "choices": [str(c) for c in it["choices"]],  # type: ignore[attr-defined]
            "gold": int(it["gold"]),  # type: ignore[arg-type]
            "norm_mode": mode,
        })
    return tagged


def _sample_qa_nll_batch(
    mc_pools: dict[str, list[dict[str, object]]],
    tokenizer,
    rng: random.Random,
    device: torch.device,
    seq_len: int = 160,
    batch_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    pad_id = _pad_id(tokenizer)
    keys = [k for k, v in mc_pools.items() if v]
    seqs: list[list[int]] = []
    for _ in range(batch_size):
        k = rng.choice(keys)
        item = rng.choice(mc_pools[k])
        gold_txt = str(item["choices"][int(item["gold"])]).strip()  # type: ignore[index,arg-type]
        txt = f"{str(item['prompt']).rstrip()} {gold_txt}"
        ids = tokenizer.encode(txt, add_special_tokens=False)[:seq_len]
        if len(ids) < 4:
            ids = [pad_id, pad_id, pad_id, pad_id]
        seqs.append(ids)
    raw_max_l = max(len(s) for s in seqs)
    max_l = min(seq_len, ((raw_max_l + 31) // 32) * 32)
    inp = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((batch_size, max_l), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        s_l = min(len(s), max_l)
        inp[i, :s_l] = torch.tensor(s[:s_l], dtype=torch.long, device=device)
        attn[i, :s_l] = 1
    return inp, attn


def _eval_val_subset(
    model: Any,
    val_items: list[dict[str, Any]],
    tokenizer,
    device: torch.device,
    pass_nums: tuple[int, ...] = (1,),
) -> dict[str, Any]:
    res = eval_suite_qwen(
        model,
        tokenizer,
        {"val": val_items},
        device,
        pass_nums=pass_nums,
        batch_seqs=8,
        carry_pulse_state=False,
        collect_stats=False,
        max_seq_len=192,
    )
    acc = {str(p): float(res["passes"][f"pass_{p}"]["scores"]["val"]) for p in pass_nums}
    return {"acc": acc, "flips": res.get("flips", {}).get("val", {})}


def _train_or_load_stage1(
    ckpt_dir: Path,
    tokenizer,
    pools: dict[str, Any],
    wiki_chunks: dict[str, torch.Tensor],
    val_items: list[dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    npl = int(getattr(args, "nodes_per_layer", 16))
    s1_lr = float(getattr(args, "s1_lr", 3.5e-4))
    ckpt_name = "qwen15b_connectome_all2all.pt" if npl == 16 else f"qwen15b_connectome_{npl}n.pt"
    ckpt_path = ckpt_dir / ckpt_name
    if ckpt_path.exists() and not args.force_retrain and not args.smoke_test:
        print(f"Loading cached Stage-1 checkpoint {ckpt_path}...", flush=True)
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    base = _load_base_15b(device)
    conn = GlobalConnectomePulseLLM(
        base,
        nodes_per_layer=npl,
        sparsity_p=1.0,
        gate_init=0.20,
        use_triton=True,
        gradient_checkpointing=True,
        seed=args.seed,
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    trainable_params = conn.trainable_parameter_count()
    active_synapses = conn.active_synapse_count()
    total_steps = args.s1_nll_steps + args.s1_reason_steps
    warmup = min(40, max(1, total_steps // 10))
    optimizer = torch.optim.AdamW(
        [p for p in conn.parameters() if p.requires_grad],
        lr=s1_lr,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_warmup(total_steps, warmup))

    v0 = _eval_val_subset(conn, val_items, tokenizer, device, pass_nums=(1,))
    val_curve: list[dict[str, Any]] = [{"step": 0, "p1": v0["acc"]["1"]}]
    best_val = v0["acc"]["1"]
    best_step = 0
    best_adapter = conn.adapter_state_dict()
    print(
        f"\n=== Stage 1: Qwen2.5-1.5B Global Connectome ({conn.total_nodes} nodes, {active_synapses:,} synapses, "
        f"trainable={trainable_params:,}) | init Val P1={best_val*100:.2f}% ===",
        flush=True,
    )

    mc_pools = pools["mc_pools"]
    gsm_pool = pools["gsm8k_train"]
    mc_keys = [k for k in mc_pools if mc_pools[k]]
    wiki_tr = wiki_chunks["train"]
    t0 = time.time()

    for step_idx in range(total_steps):
        conn.train()
        optimizer.zero_grad()
        grad_accum = max(1, int(args.grad_accum))
        loss_sum = 0.0

        for micro in range(grad_accum):
            if step_idx < args.s1_nll_steps:
                n_loops = 2 if (step_idx % 4 == 3 and micro == 0) else 1
                readout = (1, 2) if n_loops == 2 else (1,)
                if (step_idx * grad_accum + micro) % 2 == 0 and wiki_tr.shape[0] > 0:
                    idx = torch.randint(0, wiki_tr.shape[0], (1,))
                    batch = wiki_tr[idx].to(device)
                    attn = None
                else:
                    batch, attn = _sample_qa_nll_batch(mc_pools, tokenizer, rng, device, seq_len=160, batch_size=2)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = conn.forward_passes(
                        batch,
                        attention_mask=attn,
                        n_loops=n_loops,
                        detach_between_loops=False,
                        readout_passes=readout,
                    )
                    loss_p = 0.0
                    for pk in readout:
                        lg_pk = lg_map[pk]
                        sl = lg_pk[:, :-1, :].reshape(-1, lg_pk.shape[-1]).float()
                        tg = batch[:, 1:].reshape(-1)
                        if attn is not None:
                            msk = attn[:, 1:].reshape(-1) > 0
                            ce = F.cross_entropy(sl[msk], tg[msk], reduction="mean")
                        else:
                            ce = F.cross_entropy(sl, tg, reduction="mean")
                        loss_p = loss_p + (ce if len(readout) == 1 else (0.4 * ce if pk == 1 else 0.6 * ce))
                    loss = loss_p / float(grad_accum)
            else:
                r = rng.random()
                if r < 0.70:
                    tk = rng.choice(mc_keys)
                    item = rng.choice(mc_pools[tk])
                    byte_lens = (
                        [max(1, len((" " + str(c).strip()).encode("utf-8"))) for c in item["choices"]]  # type: ignore[attr-defined]
                        if tk in BYTE_NORM_TASKS
                        else None
                    )
                    inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, item, max_len=144)
                    attn = build_mc_attention_mask(inp_cpu, p_len, c_lens).to(device)
                    inp = inp_cpu.to(device)
                    gold = int(item["gold"])  # type: ignore[arg-type]
                    gold_t = torch.tensor([gold], dtype=torch.long, device=device)
                    tau = 6.0 if byte_lens is not None else 2.0
                    n_loops = 2 if (step_idx % 4 == 3 and micro == 0) else 1
                    readout = (1, 2) if n_loops == 2 else (1,)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg_map = conn.forward_passes(
                            inp,
                            attention_mask=attn,
                            n_loops=n_loops,
                            detach_between_loops=False,
                            readout_passes=readout,
                        )
                        loss_p = 0.0
                        for pk in readout:
                            sc = score_mc_choices_from_logits(
                                lg_map[pk], inp, p_len, c_lens, choice_byte_lens=byte_lens
                            )
                            ce = F.cross_entropy((tau * sc).unsqueeze(0), gold_t) + 0.05 * (-sc[gold])
                            loss_p = loss_p + (ce if len(readout) == 1 else (0.4 * ce if pk == 1 else 0.6 * ce))
                        loss = loss_p / float(grad_accum)
                elif r < 0.85 and gsm_pool:
                    cot_ex = [rng.choice(gsm_pool)]
                    b_ids, b_attn, b_msk = build_cot_batch(tokenizer, cot_ex, max_len=176)
                    b_ids = b_ids.to(device)
                    b_attn = b_attn.to(device)
                    s_msk = b_msk[:, 1:].to(device) > 0.5
                    s_tg = b_ids[:, 1:]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg_1 = conn.forward_passes(
                            b_ids, attention_mask=b_attn, n_loops=1, detach_between_loops=False, readout_passes=(1,)
                        )[1]
                        if s_msk.any():
                            ce = F.cross_entropy(lg_1[:, :-1, :][s_msk].float(), s_tg[s_msk], reduction="mean")
                        else:
                            ce = (lg_1[:, :1, :1].float() * 0.0).sum()
                        loss = ce / float(grad_accum)
                else:
                    idx = torch.randint(0, max(1, wiki_tr.shape[0]), (1,))
                    batch = wiki_tr[idx].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg_1 = conn.forward_passes(
                            batch, attention_mask=None, n_loops=1, detach_between_loops=False, readout_passes=(1,)
                        )[1]
                        sl = lg_1[:, :-1, :].reshape(-1, lg_1.shape[-1]).float()
                        loss = F.cross_entropy(sl, batch[:, 1:].reshape(-1)) / float(grad_accum)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Stage-1 non-finite loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_([p for p in conn.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == total_steps:
            val = _eval_val_subset(conn, val_items, tokenizer, device, pass_nums=(1,))
            p1 = val["acc"]["1"]
            val_curve.append({"step": done, "p1": p1})
            tag = "kept"
            if p1 >= best_val:
                best_val = p1
                best_step = done
                best_adapter = conn.adapter_state_dict()
                tag = "*NEW BEST*"
            phase = "NLL" if done <= args.s1_nll_steps else "Reason"
            print(
                f"  [Stage1-{phase}] step {done:4d}/{total_steps} | loss={loss_sum:.4f} "
                f"| Val_P1={p1*100:.2f}% | best={best_val*100:.2f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
                flush=True,
            )

        if device.type == "cuda" and (done % 50 == 0 or done % args.eval_every == 0):
            torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        "adapter_state": best_adapter,
        "trainable_params": trainable_params,
        "active_synapses": active_synapses,
        "best_step": best_step,
        "best_val_p1": best_val,
        "val_curve": val_curve,
        "train_time_sec": time.time() - t0,
        "peak_vram_mb": _peak_vram_mb(device),
    }
    if not args.smoke_test:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, ckpt_path)
    _free_gpu(optimizer, scheduler, conn, base)
    return payload


def _train_or_load_stage2(
    ckpt_dir: Path,
    s1_payload: dict[str, Any],
    tokenizer,
    pools: dict[str, Any],
    wiki_chunks: dict[str, torch.Tensor],
    val_items: list[dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    ckpt_path = ckpt_dir / "qwen15b_combined_locked_p1.pt"
    if ckpt_path.exists() and not args.force_retrain and not args.smoke_test:
        print(f"Loading cached Stage-2 checkpoint {ckpt_path}...", flush=True)
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)

    torch.manual_seed(args.seed + 101)
    rng = random.Random(args.seed + 101)
    base = _load_base_15b(device)
    conn = GlobalConnectomePulseLLM(
        base,
        nodes_per_layer=16,
        sparsity_p=1.0,
        gate_init=0.20,
        use_triton=True,
        gradient_checkpointing=True,
        seed=args.seed,
    ).to(device)
    conn.load_adapter_state_dict(s1_payload["adapter_state"], device=device)

    comb = ConnectomeMidLoopLoRALLM(
        connectome=conn,
        k_bridge=32,
        max_train_loops=3,
        lora_rank=16,
        lora_alpha=32.0,
        lora_active_from_pass=2,
        loop_start=9,
        loop_end=18,
        freeze_connectome=True,
        gradient_checkpointing=True,
        seed=args.seed + 101,
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    trainable_params = comb.trainable_parameter_count()
    lora_params = comb.lora_parameter_count()
    optimizer = torch.optim.AdamW(
        comb.optimizer_param_groups(lora_lr=1.5e-4, bridge_lr=5.0e-4, connectome_lr=0.0),
        weight_decay=0.01,
    )
    warmup = min(40, max(1, args.s2_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_warmup(args.s2_steps, warmup))

    v0 = _eval_val_subset(comb, val_items, tokenizer, device, pass_nums=(1, 2, 3))
    val_curve: list[dict[str, Any]] = [
        {"step": 0, "p1": v0["acc"]["1"], "p2": v0["acc"]["2"], "p3": v0["acc"]["3"]}
    ]
    best_val_p3 = v0["acc"]["3"]
    best_step = 0
    best_payload = comb.state_dict_payload()
    print(
        f"\n=== Stage 2: Qwen2.5-1.5B Combined Locked-P1 Connectome + L{comb.loop_start}..L{comb.loop_end-1} "
        f"({comb.looped_weight_fraction*100:.1f}% weights, trainable={trainable_params:,}, LoRA={lora_params:,}) "
        f"| init Val P1/P2/P3={[round(v0['acc'][str(p)]*100,1) for p in (1,2,3)]}% ===",
        flush=True,
    )

    mc_pools = pools["mc_pools"]
    gsm_pool = pools["gsm8k_train"]
    mc_keys = [k for k in mc_pools if mc_pools[k]]
    wiki_tr = wiki_chunks["train"]
    t0 = time.time()

    for step_idx in range(args.s2_steps):
        comb.train()
        optimizer.zero_grad()
        grad_accum = max(1, int(args.grad_accum))
        loss_sum = 0.0

        for _ in range(grad_accum):
            r = rng.random()
            if r < 0.65:
                tk = rng.choice(mc_keys)
                item = rng.choice(mc_pools[tk])
                byte_lens = (
                    [max(1, len((" " + str(c).strip()).encode("utf-8"))) for c in item["choices"]]  # type: ignore[attr-defined]
                    if tk in BYTE_NORM_TASKS
                    else None
                )
                inp_cpu, p_len, c_lens = encode_mc_item(tokenizer, item, max_len=144)
                inp = inp_cpu.to(device)
                gold = int(item["gold"])  # type: ignore[arg-type]
                tau = 6.0 if byte_lens is not None else 2.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, _ = compute_reasoning_mc_loss(
                        comb,
                        inp,
                        prompt_len=p_len,
                        choice_lens=c_lens,
                        gold=gold,
                        train_loops=3,
                        tau=tau,
                        choice_byte_lens=byte_lens,
                    )
                    loss = loss / float(grad_accum)
            elif r < 0.85 and gsm_pool:
                cot_ex = [rng.choice(gsm_pool)]
                b_ids, b_attn, b_msk = build_cot_batch(tokenizer, cot_ex, max_len=176)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = compute_cot_sft_loss(
                        comb,
                        b_ids.to(device),
                        b_msk.to(device),
                        train_loops=3,
                        attention_mask=b_attn.to(device),
                    )
                    loss = loss / float(grad_accum)
            else:
                idx = torch.randint(0, max(1, wiki_tr.shape[0]), (1,))
                batch = wiki_tr[idx, :160].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg_map = comb.forward_middle_loops(
                        batch, n_loops=3, detach_between_loops=False, readout_passes=(2, 3)
                    )
                    tg = batch[:, 1:].reshape(-1)
                    l2 = F.cross_entropy(lg_map[2][:, :-1, :].reshape(-1, lg_map[2].shape[-1]).float(), tg)
                    l3 = F.cross_entropy(lg_map[3][:, :-1, :].reshape(-1, lg_map[3].shape[-1]).float(), tg)
                    loss = (0.35 * l2 + 0.65 * l3) / float(grad_accum)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Stage-2 non-finite loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            loss_sum += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_([p for p in comb.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.s2_steps:
            val = _eval_val_subset(comb, val_items, tokenizer, device, pass_nums=(1, 2, 3))
            p1, p2, p3 = val["acc"]["1"], val["acc"]["2"], val["acc"]["3"]
            val_curve.append({"step": done, "p1": p1, "p2": p2, "p3": p3})
            tag = "kept"
            if p3 >= best_val_p3:
                best_val_p3 = p3
                best_step = done
                best_payload = comb.state_dict_payload()
                tag = "*NEW BEST*"
            fl = val.get("flips", {}).get("p1_to_p3", {})
            td = [round(float(x), 4) for x in torch.tanh(comb.core_td_gates.detach().cpu()).tolist()]
            print(
                f"  [Stage2-Combined] step {done:4d}/{args.s2_steps} | loss={loss_sum:.4f} "
                f"| Val P1/P2/P3=[{p1*100:.1f}, {p2*100:.1f}, {p3*100:.1f}]% "
                f"| flips 1->3: +{fl.get('wrong_to_right',0)}/-{fl.get('right_to_wrong',0)} "
                f"| core_td={td} | best={best_val_p3*100:.2f}%@{best_step} ({tag}) | {time.time()-t0:.1f}s",
                flush=True,
            )

        if device.type == "cuda" and (done % 50 == 0 or done % args.eval_every == 0):
            torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        "payload": best_payload,
        "trainable_params": trainable_params,
        "lora_params": lora_params,
        "loop_start": int(comb.loop_start),
        "loop_end": int(comb.loop_end),
        "looped_weight_fraction": float(comb.looped_weight_fraction),
        "best_step": best_step,
        "best_val_p3": best_val_p3,
        "val_curve": val_curve,
        "train_time_sec": time.time() - t0,
        "peak_vram_mb": _peak_vram_mb(device),
    }
    if not args.smoke_test:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, ckpt_path)
    _free_gpu(optimizer, scheduler, comb, conn, base)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale 2-Stage Locked-P1 Connectome+LoRA to Qwen2.5-1.5B")
    parser.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--out-dir", type=str, default="results_qwen15b")
    parser.add_argument("--s1-nll-steps", type=int, default=40)
    parser.add_argument("--s1-reason-steps", type=int, default=460)
    parser.add_argument("--s1-lr", type=float, default=3.5e-4)
    parser.add_argument("--nodes-per-layer", type=int, default=16)
    parser.add_argument("--s2-steps", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--compare-json", type=str, default="")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    smoke_limit = None
    max_test_chunks = 64
    if args.smoke_test:
        args.s1_nll_steps = 2
        args.s1_reason_steps = 2
        args.s2_steps = 2
        args.eval_every = 2
        smoke_limit = 10
        max_test_chunks = 4

    root = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else root / args.ckpt_dir
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else root / args.out_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("hipblas")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Scaling Two-Stage Locked-P1 Connectome+LoRA to {MODEL_ID} on {device} ({gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    suite = load_full_qwen15b_suite(max_boolq=1000, max_mmlu=1000, smoke_limit=smoke_limit)
    print("Loaded full benchmark counts:", {k: len(v) for k, v in suite.items()}, flush=True)
    wiki_chunks = _prepare_wikitext2(tokenizer, seq_len=192, max_train_chunks=1200, max_test_chunks=max_test_chunks)
    pools = load_reasoning_train_pools()
    val_items = _tag_val_norm_mode(load_reasoning_val_items(max_per_ds=60 if smoke_limit is None else 8))

    # Stage 0: Frozen 1.5B Base Baseline (cacheable across resumes)
    fr_cache = ckpt_dir / "qwen15b_frozen_base_eval.json"
    if fr_cache.exists() and not args.force_retrain and not args.smoke_test:
        with open(fr_cache) as f:
            fr_cached = json.load(f)
        total_base_params = int(fr_cached["total_base_params"])
        fr_eval = {"passes": fr_cached["passes"]}
        fr_wiki = float(fr_cached["wiki_test_ppl"])
        fr_toks = float(fr_cached["tok_per_sec"])
        fr_p1 = fr_eval["passes"]["pass_1"]
        print(f"Loaded cached Stage-0 Frozen Base eval from {fr_cache}...", flush=True)
    else:
        base0 = _load_base_15b(device)
        total_base_params = sum(p.numel() for p in base0.parameters())
        fr_eval = eval_suite_qwen(base0, tokenizer, suite, device, pass_nums=(1,), batch_seqs=8, max_seq_len=320)
        fr_wiki = eval_wiki_ppl_qwen(base0, wiki_chunks["test"], device, n_loops=1)
        fr_toks = benchmark_throughput_qwen(base0, wiki_chunks["test"], device, n_loops=1)
        fr_p1 = fr_eval["passes"]["pass_1"]
        _free_gpu(base0)
        if not args.smoke_test:
            with open(fr_cache, "w") as f:
                json.dump(
                    {
                        "total_base_params": total_base_params,
                        "passes": fr_eval["passes"],
                        "wiki_test_ppl": fr_wiki,
                        "tok_per_sec": fr_toks,
                    },
                    f,
                    indent=2,
                )
    print(
        f"-> Frozen Base: CoreAvg={fr_p1['core_avg']*100:.2f}% | OODAvg={fr_p1['ood_avg']*100:.2f}% "
        f"| All7={fr_p1['overall_7_avg']*100:.2f}% | WikiPPL={fr_wiki:.2f} | tok/s={fr_toks:.0f}\n"
        f"   Scores: { {k: round(v*100, 1) for k, v in fr_p1['scores'].items()} }",
        flush=True,
    )

    # Stage 1: Train & Evaluate All-to-All 28L Connectome
    s1_payload = _train_or_load_stage1(ckpt_dir, tokenizer, pools, wiki_chunks, val_items, args, device)
    base1 = _load_base_15b(device)
    conn1 = GlobalConnectomePulseLLM(
        base1,
        nodes_per_layer=args.nodes_per_layer,
        sparsity_p=1.0,
        gate_init=0.20,
        use_triton=True,
        gradient_checkpointing=False,
        seed=args.seed,
    ).to(device)
    conn1.load_adapter_state_dict(s1_payload["adapter_state"], device=device)
    s1_eval = eval_suite_qwen(
        conn1, tokenizer, suite, device, pass_nums=(1, 2), batch_seqs=8, collect_stats=True, max_seq_len=320, compute_mult_step=1.0
    )
    wiki_passes = (1, 2, 3, 6) if args.stage1_only else (1, 2)
    s1_wiki = {f"pass_{p}": eval_wiki_ppl_qwen(conn1, wiki_chunks["test"], device, n_loops=p) for p in wiki_passes}
    s1_toks = {str(p): benchmark_throughput_qwen(conn1, wiki_chunks["test"], device, n_loops=p) for p in (1, 2)}
    s1_diag = conn1.analyze_connectome()
    p_ids = torch.tensor(tokenizer.encode("When ice melts in warm water, it", add_special_tokens=False)[:20], device=device).unsqueeze(0)
    s1_100 = conn1.probe_connectome_dynamics(tokenizer, p_ids, n_passes=20 if args.smoke_test else 100)
    print(
        f"-> Stage 1 Connectome ({conn1.total_nodes}n): Core P1/P2={[round(s1_eval['passes'][f'pass_{p}']['core_avg']*100,2) for p in (1,2)]}% "
        f"| OOD P1/P2={[round(s1_eval['passes'][f'pass_{p}']['ood_avg']*100,2) for p in (1,2)]}% "
        f"| All7 P1/P2={[round(s1_eval['passes'][f'pass_{p}']['overall_7_avg']*100,2) for p in (1,2)]}% "
        f"| WikiPPL={s1_wiki['pass_1']:.2f}/{s1_wiki['pass_2']:.2f} | tok/s={int(s1_toks['1'])}\n"
        f"   Scores P1: { {k: round(v*100, 1) for k, v in s1_eval['passes']['pass_1']['scores'].items()} }\n"
        f"   Scores P2: { {k: round(v*100, 1) for k, v in s1_eval['passes']['pass_2']['scores'].items()} }",
        flush=True,
    )

    if args.stage1_only:
        conn1.eval_disable_top_down = True
        td_lesion_suite = {
            "arc_challenge": suite["arc_challenge"],
            "openbookqa": suite["openbookqa"],
            "boolq": suite["boolq"],
        }
        td_lesion = eval_suite_qwen(conn1, tokenizer, td_lesion_suite, device, pass_nums=(2,), batch_seqs=8, max_seq_len=320)
        conn1.eval_disable_top_down = False
        _free_gpu(conn1, base1)

        s1_only_results: dict[str, Any] = {
            "model_id": MODEL_ID,
            "base_total_params": int(total_base_params),
            "gpu_name": gpu_name,
            "nodes_per_layer": int(args.nodes_per_layer),
            "total_nodes": int(28 * args.nodes_per_layer),
            "s1_lr": float(args.s1_lr),
            "task_counts": {k: len(v) for k, v in suite.items()},
            "smoke_test": bool(args.smoke_test),
            "frozen_base": {
                "passes": fr_eval["passes"],
                "wiki_test_ppl": fr_wiki,
                "tok_per_sec": fr_toks,
            },
            "stage1_connectome": {
                "trainable_params": s1_payload["trainable_params"],
                "active_synapses": s1_payload["active_synapses"],
                "best_step": s1_payload["best_step"],
                "best_val_p1": s1_payload["best_val_p1"],
                "val_curve": s1_payload["val_curve"],
                "train_time_sec": s1_payload["train_time_sec"],
                "peak_vram_mb": s1_payload["peak_vram_mb"],
                "passes": s1_eval["passes"],
                "flips": s1_eval["flips"],
                "pulse_stats": s1_eval["pulse_stats"],
                "wiki_ppl": s1_wiki,
                "tok_per_sec_by_pass": s1_toks,
                "connectome_diagnostics": s1_diag,
                "stability_100": s1_100,
                "top_down_lesion": td_lesion["passes"],
            },
        }
        out_json = out_dir / "summary_qwen15b_stage1.json"
        with open(out_json, "w") as f:
            json.dump(s1_only_results, f, indent=2)
        compare_1x = None
        if args.compare_json:
            cmp_path = Path(args.compare_json) if Path(args.compare_json).is_absolute() else root / args.compare_json
            if cmp_path.exists():
                with open(cmp_path) as cf:
                    compare_1x = json.load(cf)
        make_qwen15b_stage1_scaling_plots(s1_only_results, out_dir, compare_1x=compare_1x)
        print(
            f"-> Top-Down Causal Lesion (P2 no-TD): { {k: round(v*100, 2) for k, v in td_lesion['passes']['pass_2']['scores'].items()} }\n"
            f"   Saved Stage-1-only results & plots to {out_dir}",
            flush=True,
        )
        return

    _free_gpu(conn1, base1)

    # Stage 2: Train & Evaluate Combined Locked-P1 Connectome + L9..L17 LoRA
    s2_payload = _train_or_load_stage2(ckpt_dir, s1_payload, tokenizer, pools, wiki_chunks, val_items, args, device)
    base2 = _load_base_15b(device)
    conn2 = GlobalConnectomePulseLLM(
        base2,
        nodes_per_layer=args.nodes_per_layer,
        sparsity_p=1.0,
        gate_init=0.20,
        use_triton=True,
        gradient_checkpointing=False,
        seed=args.seed,
    ).to(device)
    comb2 = ConnectomeMidLoopLoRALLM(
        connectome=conn2,
        k_bridge=32,
        max_train_loops=3,
        lora_rank=16,
        lora_alpha=32.0,
        lora_active_from_pass=2,
        loop_start=9,
        loop_end=18,
        freeze_connectome=True,
        gradient_checkpointing=False,
        seed=args.seed + 101,
    ).to(device)
    comb2.load_state_dict_payload(s2_payload["payload"], device=device)

    step_f = float(comb2.looped_layer_fraction)
    s2_eval = eval_suite_qwen(
        comb2,
        tokenizer,
        suite,
        device,
        pass_nums=(1, 2, 3),
        batch_seqs=6,
        carry_pulse_state=False,
        collect_stats=True,
        max_seq_len=320,
        compute_mult_step=step_f,
    )
    st_suite = {k: v[:500] for k, v in suite.items()}
    s2_st_p3 = eval_suite_qwen(
        comb2, tokenizer, st_suite, device, pass_nums=(3,), batch_seqs=6, carry_pulse_state=True, max_seq_len=320
    )
    comb2.eval_disable_core_td = True
    lesion_suite = {"arc_challenge": suite["arc_challenge"], "openbookqa": suite["openbookqa"]}
    s2_lesion = eval_suite_qwen(comb2, tokenizer, lesion_suite, device, pass_nums=(2, 3), batch_seqs=6, max_seq_len=320)
    comb2.eval_disable_core_td = False

    s2_wiki = {f"pass_{p}": eval_wiki_ppl_qwen(comb2, wiki_chunks["test"], device, n_loops=p) for p in (1, 2, 3, 6)}
    s2_toks = {str(p): benchmark_throughput_qwen(comb2, wiki_chunks["test"], device, n_loops=p) for p in (1, 2, 3)}
    n_probe = 12 if args.smoke_test else 100
    s2_100_st = probe_100loop_qwen(comb2, tokenizer, p_ids, n_loops=n_probe, carry_pulse_state=False)
    s2_100_sf = probe_100loop_qwen(comb2, tokenizer, p_ids, n_loops=n_probe, carry_pulse_state=True)

    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "base_total_params": int(total_base_params),
        "gpu_name": gpu_name,
        "task_counts": {k: len(v) for k, v in suite.items()},
        "smoke_test": bool(args.smoke_test),
        "frozen_base": {
            "passes": fr_eval["passes"],
            "wiki_test_ppl": fr_wiki,
            "tok_per_sec": fr_toks,
        },
        "stage1_connectome": {
            "trainable_params": s1_payload["trainable_params"],
            "active_synapses": s1_payload["active_synapses"],
            "best_step": s1_payload["best_step"],
            "best_val_p1": s1_payload["best_val_p1"],
            "val_curve": s1_payload["val_curve"],
            "train_time_sec": s1_payload["train_time_sec"],
            "peak_vram_mb": s1_payload["peak_vram_mb"],
            "passes": s1_eval["passes"],
            "flips": s1_eval["flips"],
            "pulse_stats": s1_eval["pulse_stats"],
            "wiki_ppl": s1_wiki,
            "tok_per_sec_by_pass": s1_toks,
            "connectome_diagnostics": s1_diag,
            "stability_100": s1_100,
        },
        "stage2_combined_locked_p1": {
            "trainable_params": s2_payload["trainable_params"],
            "lora_params": s2_payload["lora_params"],
            "loop_start": s2_payload["loop_start"],
            "loop_end": s2_payload["loop_end"],
            "looped_weight_fraction": s2_payload["looped_weight_fraction"],
            "compute_mult_step": step_f,
            "best_step": s2_payload["best_step"],
            "best_val_p3": s2_payload["best_val_p3"],
            "val_curve": s2_payload["val_curve"],
            "train_time_sec": s2_payload["train_time_sec"],
            "peak_vram_mb": s2_payload["peak_vram_mb"],
            "loop_gates_tanh": [float(x) for x in torch.tanh(comb2.loop_gates.detach().cpu()).tolist()],
            "core_td_gates_tanh": [float(x) for x in torch.tanh(comb2.core_td_gates.detach().cpu()).tolist()],
            "passes": s2_eval["passes"],
            "stateful_passes": s2_st_p3["passes"],
            "flips": s2_eval["flips"],
            "adaptive_early_exit": s2_eval["adaptive_early_exit"],
            "pulse_stats": s2_eval["pulse_stats"],
            "core_td_lesion": s2_lesion["passes"],
            "wiki_ppl": s2_wiki,
            "tok_per_sec_by_pass": s2_toks,
            "stability_100_stateless": s2_100_st,
            "stability_100_stateful": s2_100_sf,
        },
    }
    _free_gpu(comb2, conn2, base2)

    out_json = out_dir / "summary_qwen15b.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    make_qwen15b_plots(results, out_dir)
    s2_c = [round(s2_eval["passes"][f"pass_{p}"]["core_avg"] * 100, 2) for p in (1, 2, 3)]
    print(
        f"-> Stage 2 Combined: Core P1..P3={s2_c}% | OOD P3={s2_eval['passes']['pass_3']['ood_avg']*100:.2f}% "
        f"| All7 P3={s2_eval['passes']['pass_3']['overall_7_avg']*100:.2f}% "
        f"| Peak VRAM S1/S2={s1_payload['peak_vram_mb']:.0f}/{s2_payload['peak_vram_mb']:.0f} MB "
        f"| Saved to {out_dir}\n"
        f"   Scores P3: { {k: round(v*100, 1) for k, v in s2_eval['passes']['pass_3']['scores'].items()} }",
        flush=True,
    )


if __name__ == "__main__":
    main()
