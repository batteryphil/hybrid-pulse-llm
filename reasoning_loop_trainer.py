"""Contrastive + CoT self-correction reasoning trainer for middle-loop models.

Provides strictly separated HuggingFace train / validation / OOD test dataset
loaders (zero overlap with held-out benchmarks in `run_smartness_benchmark.py`),
differentiable multi-pass multiple-choice contrastive + stop-gradient margin
improvement losses, masked CoT SFT loss, and self-correction flip telemetry.
"""

from __future__ import annotations

import random
from typing import Any

from datasets import load_dataset
import torch
import torch.nn.functional as F


def _pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    return 0


def _mc_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:"


def load_reasoning_train_pools() -> dict[str, Any]:
    """Load strictly `train` splits ONLY across 6 reasoning datasets + GSM8K CoT."""
    rng = random.Random(42)
    mc_pools: dict[str, list[dict[str, object]]] = {}

    for key, arc_cfg in (("arc_challenge", "ARC-Challenge"), ("arc_easy", "ARC-Easy")):
        ds = load_dataset("allenai/ai2_arc", arc_cfg, split="train")
        items: list[dict[str, object]] = []
        for row in ds:
            ch = row["choices"]
            ak = row["answerKey"]
            if ak not in ch["label"]:
                continue
            items.append(
                {
                    "prompt": _mc_prompt(str(row["question"])),
                    "choices": [str(t).strip() for t in ch["text"]],
                    "gold": ch["label"].index(ak),
                }
            )
        mc_pools[key] = items

    obqa_ds = load_dataset("allenai/openbookqa", "main", split="train")
    obqa_items: list[dict[str, object]] = []
    for row in obqa_ds:
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:
            continue
        obqa_items.append(
            {
                "prompt": _mc_prompt(str(row["question_stem"])),
                "choices": [str(t).strip() for t in ch["text"]],
                "gold": ch["label"].index(ak),
            }
        )
    mc_pools["openbookqa"] = obqa_items

    sciq_ds = load_dataset("allenai/sciq", split="train")
    sciq_items: list[dict[str, object]] = []
    for row in sciq_ds:
        ans = str(row["correct_answer"]).strip()
        choices = [
            ans,
            str(row["distractor1"]).strip(),
            str(row["distractor2"]).strip(),
            str(row["distractor3"]).strip(),
        ]
        rng.shuffle(choices)
        sciq_items.append(
            {
                "prompt": _mc_prompt(str(row["question"])),
                "choices": choices,
                "gold": choices.index(ans),
            }
        )
    mc_pools["sciq"] = sciq_items

    piqa_ds = load_dataset("baber/piqa", split="train")
    mc_pools["piqa"] = [
        {
            "prompt": f"Goal: {str(row['goal']).strip()}\nSolution:",
            "choices": [str(row["sol1"]).strip(), str(row["sol2"]).strip()],
            "gold": int(row["label"]),
        }
        for row in piqa_ds
    ]

    csqa_ds = load_dataset("tau/commonsense_qa", split="train")
    csqa_items: list[dict[str, object]] = []
    for row in csqa_ds:
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:
            continue
        csqa_items.append(
            {
                "prompt": _mc_prompt(str(row["question"])),
                "choices": [str(t).strip() for t in ch["text"]],
                "gold": ch["label"].index(ak),
            }
        )
    mc_pools["commonsense_qa"] = csqa_items

    gsm_ds = load_dataset("openai/gsm8k", "main", split="train")
    gsm8k_train = [
        {
            "prompt": f"Question: {str(row['question']).strip()}\nLet's solve step by step:\n",
            "target": str(row["answer"]).strip(),
        }
        for row in gsm_ds
    ]

    return {"mc_pools": mc_pools, "gsm8k_train": gsm8k_train}


def load_reasoning_val_items(max_per_ds: int = 50) -> list[dict[str, object]]:
    """Load strictly `validation` splits ONLY for reasoning checkpoint selection."""
    val_items: list[dict[str, object]] = []

    arc_val = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    cnt = 0
    for row in arc_val:
        if cnt >= max_per_ds:
            break
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:
            continue
        val_items.append(
            {
                "source": "arc_challenge_val",
                "prompt": _mc_prompt(str(row["question"])),
                "choices": [str(t).strip() for t in ch["text"]],
                "gold": ch["label"].index(ak),
            }
        )
        cnt += 1

    obqa_val = load_dataset("allenai/openbookqa", "main", split="validation")
    cnt = 0
    for row in obqa_val:
        if cnt >= max_per_ds:
            break
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:
            continue
        val_items.append(
            {
                "source": "openbookqa_val",
                "prompt": _mc_prompt(str(row["question_stem"])),
                "choices": [str(t).strip() for t in ch["text"]],
                "gold": ch["label"].index(ak),
            }
        )
        cnt += 1

    csqa_val = load_dataset("tau/commonsense_qa", split="validation")
    cnt = 0
    for row in csqa_val:
        if cnt >= max_per_ds:
            break
        ch = row["choices"]
        ak = row["answerKey"]
        if ak not in ch["label"]:
            continue
        val_items.append(
            {
                "source": "commonsense_qa_val",
                "prompt": _mc_prompt(str(row["question"])),
                "choices": [str(t).strip() for t in ch["text"]],
                "gold": ch["label"].index(ak),
            }
        )
        cnt += 1

    return val_items


def load_ood_reasoning_benchmarks(max_items: int = 300) -> dict[str, list[dict[str, object]]]:
    """Load strictly unseen-task OOD zero-shot reasoning benchmarks (BoolQ & Winogrande)."""
    benchmarks: dict[str, list[dict[str, object]]] = {}

    boolq_ds = load_dataset("google/boolq", split="validation")
    boolq_items: list[dict[str, object]] = []
    for row in boolq_ds:
        if len(boolq_items) >= max_items:
            break
        passage = str(row["passage"])[:450].strip()
        question = str(row["question"]).strip().rstrip("?")
        ans_raw = row["answer"]
        ans_bool = ans_raw if isinstance(ans_raw, bool) else str(ans_raw).strip().lower() == "true"
        boolq_items.append(
            {
                "prompt": f"Passage: {passage}\nQuestion: {question}?\nAnswer:",
                "choices": ["No", "Yes"],
                "gold": 1 if ans_bool else 0,
            }
        )
    benchmarks["boolq"] = boolq_items

    wino_ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    wino_items: list[dict[str, object]] = []
    for row in wino_ds:
        if len(wino_items) >= max_items:
            break
        sent = str(row["sentence"])
        if "_" not in sent:
            continue
        prefix, suffix = sent.split("_", 1)
        ans = str(row["answer"]).strip()
        if ans not in ("1", "2"):
            continue
        opt1 = str(row["option1"]).strip()
        opt2 = str(row["option2"]).strip()
        wino_items.append(
            {
                "prompt": prefix.rstrip(),
                "choices": [f"{opt1}{suffix}", f"{opt2}{suffix}"],
                "gold": int(ans) - 1,
            }
        )
    benchmarks["winogrande"] = wino_items
    return benchmarks


def encode_mc_item(
    tokenizer,
    item: dict[str, Any],
    max_len: int = 144,
) -> tuple[torch.Tensor, int, list[int]]:
    """Encode an MC item into padded `[C, L]` `input_ids`, shared `prompt_len`, and `choice_lens`."""
    pad_id = _pad_id(tokenizer)
    p_ids = list(tokenizer.encode(str(item["prompt"]), add_special_tokens=False))
    if not p_ids:
        p_ids = [pad_id]

    choice_token_lists: list[list[int]] = []
    max_c_cap = max(8, max_len // 2)
    for ch in item["choices"]:
        c_ids = list(tokenizer.encode(" " + str(ch).strip(), add_special_tokens=False))
        if not c_ids:
            c_ids = [pad_id]
        if len(c_ids) > max_c_cap:
            c_ids = c_ids[:max_c_cap]
        choice_token_lists.append(c_ids)

    max_c_len = max(len(c) for c in choice_token_lists)
    max_p_len = max(1, max_len - max_c_len)
    if len(p_ids) > max_p_len:
        p_ids = p_ids[-max_p_len:]
    prompt_len = len(p_ids)
    choice_lens = [len(c) for c in choice_token_lists]
    seq_len = prompt_len + max_c_len

    input_ids = torch.full((len(choice_token_lists), seq_len), pad_id, dtype=torch.long)
    for c_idx, c_ids in enumerate(choice_token_lists):
        full = p_ids + c_ids
        input_ids[c_idx, : len(full)] = torch.tensor(full, dtype=torch.long)
    return input_ids, prompt_len, choice_lens


def build_mc_attention_mask(
    input_ids: torch.Tensor,
    prompt_len: int,
    choice_lens: list[int],
) -> torch.Tensor:
    """Build exact 1/0 attention mask matching `[0 : prompt_len + choice_lens[c]]` per choice."""
    attn = torch.zeros_like(input_ids, dtype=torch.long)
    for c_idx, cl in enumerate(choice_lens):
        attn[c_idx, : min(input_ids.shape[1], prompt_len + int(cl))] = 1
    return attn


def score_mc_choices_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_len: int,
    choice_lens: list[int],
    choice_byte_lens: list[int] | None = None,
) -> torch.Tensor:
    """Differentiable length- or byte-normalized conditional log-prob for each choice `[C]`.

    Slices each choice window directly before casting to fp32 (avoiding full `[C, T, V]`
    fp32 log_softmax allocations that OOM on large-vocab models such as Qwen2.5 `V=151936`).
    When `choice_byte_lens` is provided, computes exact EleutherAI `acc_norm` scoring
    (`sum(log_p) / byte_len`); otherwise computes token-mean log-prob.
    """
    scores: list[torch.Tensor] = []
    for c_idx, cl in enumerate(choice_lens):
        if cl <= 0 or prompt_len <= 0:
            scores.append(logits.new_tensor(-1e9, dtype=torch.float32))
            continue
        target_ids = input_ids[c_idx, prompt_len : prompt_len + cl]
        choice_logits = logits[c_idx, prompt_len - 1 : prompt_len + cl - 1, :].float()
        if choice_byte_lens is None:
            scores.append(-F.cross_entropy(choice_logits, target_ids, reduction="mean"))
        else:
            b_len = float(max(1, int(choice_byte_lens[c_idx])))
            scores.append(-F.cross_entropy(choice_logits, target_ids, reduction="sum") / b_len)
    return torch.stack(scores)


def compute_reasoning_mc_loss(
    model: Any,
    input_ids: torch.Tensor,
    prompt_len: int,
    choice_lens: list[int],
    gold: int,
    train_loops: int = 3,
    tau: float = 2.0,
    choice_byte_lens: list[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-pass contrastive MC cross-entropy + stop-gradient self-correction margin loss."""
    attn = build_mc_attention_mask(input_ids, prompt_len, choice_lens)
    readout = tuple(sorted({1, 2, int(train_loops)}))
    logits_map = model.forward_middle_loops(
        input_ids,
        attention_mask=attn,
        n_loops=train_loops,
        detach_between_loops=False,
        carry_pulse_state=False,
        readout_passes=readout,
    )

    scores_by_p: dict[int, torch.Tensor] = {}
    margins_by_p: dict[int, torch.Tensor] = {}
    losses_by_p: dict[int, torch.Tensor] = {}
    gold_t = torch.tensor([int(gold)], dtype=torch.long, device=input_ids.device)
    n_choices = input_ids.shape[0]
    other_mask = torch.ones(n_choices, dtype=torch.bool, device=input_ids.device)
    other_mask[int(gold)] = False

    for p_num in readout:
        sc = score_mc_choices_from_logits(
            logits_map[p_num],
            input_ids,
            prompt_len,
            choice_lens,
            choice_byte_lens=choice_byte_lens,
        )
        scores_by_p[p_num] = sc
        max_other = sc[other_mask].max() if other_mask.any() else sc.new_tensor(0.0)
        margins_by_p[p_num] = sc[int(gold)] - max_other
        losses_by_p[p_num] = F.cross_entropy((tau * sc).unsqueeze(0), gold_t) + 0.05 * (-sc[int(gold)])

    m1 = margins_by_p[1]
    m2 = margins_by_p[2] if 2 in margins_by_p else m1
    m3 = margins_by_p[int(train_loops)]
    err_w = 2.0 if float(m1.detach().item()) <= 0.0 else 1.0
    l_imp = err_w * (
        F.relu(0.08 - (m2 - m1.detach()))
        + F.relu(0.05 - (m3 - m2.detach()))
    )

    total_loss = (
        0.20 * losses_by_p[1]
        + 0.35 * (losses_by_p[2] if 2 in losses_by_p else losses_by_p[int(train_loops)])
        + 0.45 * losses_by_p[int(train_loops)]
        + 0.35 * l_imp
    )
    metrics = {
        "m1": float(m1.detach().item()),
        "m2": float(m2.detach().item()),
        "m3": float(m3.detach().item()),
        "p1_correct": float(int(torch.argmax(scores_by_p[1]).item()) == int(gold)),
        "p3_correct": float(int(torch.argmax(scores_by_p[int(train_loops)]).item()) == int(gold)),
    }
    return total_loss, metrics


def build_cot_batch(
    tokenizer,
    examples: list[dict[str, str]],
    max_len: int = 224,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build padded `(batch_ids, attention_mask, loss_mask)` for masked CoT SFT."""
    pad_id = _pad_id(tokenizer)
    seqs: list[list[int]] = []
    masks: list[list[float]] = []

    for ex in examples:
        p_ids = list(tokenizer.encode(ex["prompt"], add_special_tokens=False))
        t_ids = list(tokenizer.encode(ex["target"], add_special_tokens=False))
        if not t_ids:
            t_ids = [pad_id]
        if len(p_ids) + len(t_ids) > max_len:
            keep_t = min(len(t_ids), max(max_len // 2, max_len - min(len(p_ids), 64)))
            t_ids = t_ids[:keep_t]
            keep_p = max(1, max_len - len(t_ids))
            p_ids = p_ids[-keep_p:]
        full = p_ids + t_ids
        m = [0.0] * len(p_ids) + [1.0] * len(t_ids)
        seqs.append(full)
        masks.append(m)

    max_b = max(len(s) for s in seqs)
    batch_ids = torch.full((len(seqs), max_b), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_b), dtype=torch.long)
    loss_mask = torch.zeros((len(seqs), max_b), dtype=torch.float32)
    for row_i, (s, m) in enumerate(zip(seqs, masks)):
        n = len(s)
        batch_ids[row_i, :n] = torch.tensor(s, dtype=torch.long)
        attn_mask[row_i, :n] = 1
        loss_mask[row_i, :n] = torch.tensor(m, dtype=torch.float32)
    return batch_ids, attn_mask, loss_mask


def compute_cot_sft_loss(
    model: Any,
    batch_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    train_loops: int = 3,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked next-token cross-entropy over reasoning + answer tokens across Passes 1..3."""
    readout = tuple(sorted({1, 2, int(train_loops)}))
    logits_map = model.forward_middle_loops(
        batch_ids,
        attention_mask=attention_mask,
        n_loops=train_loops,
        detach_between_loops=False,
        carry_pulse_state=False,
        readout_passes=readout,
    )
    shift_targets = batch_ids[:, 1:].contiguous()
    shift_mask = loss_mask[:, 1:].contiguous() > 0.5

    def _masked_ce(logits: torch.Tensor) -> torch.Tensor:
        if not shift_mask.any():
            return (logits[:, :1, :1].float() * 0.0).sum()
        active_logits = logits[:, :-1, :][shift_mask].float()
        active_targets = shift_targets[shift_mask]
        return F.cross_entropy(active_logits, active_targets, reduction="mean")

    l1 = _masked_ce(logits_map[1])
    l2 = _masked_ce(logits_map[2]) if 2 in logits_map else _masked_ce(logits_map[int(train_loops)])
    l3 = _masked_ce(logits_map[int(train_loops)])
    return 0.15 * l1 + 0.30 * l2 + 0.55 * l3


@torch.no_grad()
def eval_reasoning_val_and_flips(
    model: Any,
    items: list[dict[str, object]],
    tokenizer,
    device: torch.device,
    n_loops: int = 3,
    carry_pulse_state: bool = False,
) -> dict[str, Any]:
    """Evaluate per-pass accuracy and Pass-1 -> Pass-k self-correction flips on MC items."""
    model.eval()
    model.set_collect_stats(False)
    req = tuple(range(1, n_loops + 1))

    preds_by_pass: dict[int, list[int]] = {p: [] for p in req}
    golds: list[int] = []

    for it in items:
        inp, p_len, c_lens = encode_mc_item(tokenizer, it, max_len=144)
        inp = inp.to(device)
        attn = build_mc_attention_mask(inp, p_len, c_lens).to(device)
        logits_map = model.forward_middle_loops(
            inp,
            attention_mask=attn,
            n_loops=n_loops,
            carry_pulse_state=carry_pulse_state,
            readout_passes=req,
        )
        golds.append(int(it["gold"]))  # type: ignore[arg-type]
        for p_num in req:
            sc = score_mc_choices_from_logits(logits_map[p_num], inp, p_len, c_lens)
            preds_by_pass[p_num].append(int(torch.argmax(sc).item()))

    n_items = max(len(golds), 1)
    acc_by_pass = {
        str(p): float(sum(int(preds_by_pass[p][i] == golds[i]) for i in range(len(golds))) / n_items)
        for p in req
    }

    def _flip_stats(p_tgt: int) -> dict[str, int]:
        w2r = 0
        r2w = 0
        same_r = 0
        same_w = 0
        for i, g in enumerate(golds):
            c1 = preds_by_pass[1][i] == g
            ct = preds_by_pass[p_tgt][i] == g
            if not c1 and ct:
                w2r += 1
            elif c1 and not ct:
                r2w += 1
            elif c1 and ct:
                same_r += 1
            else:
                same_w += 1
        return {
            "wrong_to_right": w2r,
            "right_to_wrong": r2w,
            "net_gain": w2r - r2w,
            "kept_right": same_r,
            "kept_wrong": same_w,
        }

    flips: dict[str, dict[str, int]] = {}
    if n_loops >= 2:
        flips["p1_to_p2"] = _flip_stats(2)
    if n_loops >= 3:
        flips["p1_to_p3"] = _flip_stats(3)
    if n_loops >= 4:
        flips["p1_to_p4"] = _flip_stats(4)

    return {
        "n_items": len(golds),
        "acc_by_pass": acc_by_pass,
        "flips": flips,
    }
