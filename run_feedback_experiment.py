"""100-iteration closed-loop feedback experiment across latent, soft, and discrete text self-feeding."""

from __future__ import annotations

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
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_hybrid_experiments import MODEL_ID, build_token_chunks
from run_smartness_benchmark import (
    BATCH_SIZE,
    GRAD_ACCUM,
    LR,
    SEQ_LEN,
    TRAIN_STEPS,
    _compute_nll_loss,
    _load_rows,
    _lr_lambda,
    _texts_to_chunks,
    eval_ppl_and_stats,
    load_qa_train_texts,
)
from scattered_pulse import ScatteredHybridLLM


PROMPTS: dict[str, str] = {
    "science": (
        "Why does ice float on liquid water? Because frozen water molecules arrange into a "
        "crystal lattice that is less dense than liquid water around them."
    ),
    "factual": (
        "The speed of light in a vacuum is approximately three hundred thousand kilometers per "
        "second, and nothing with rest mass can travel faster through empty space."
    ),
    "creative": (
        "At the edge of the quiet silver forest, a strange blue pulse of light began to "
        "rhythmically echo across the dark valley beneath the winter stars."
    ),
}

CONDITION_SPECS: list[dict[str, Any]] = [
    {
        "name": "baseline_frozen",
        "label": "Frozen Base",
        "ckpt_key": None,
        "mode": None,
        "carry_state": False,
        "is_pulse": False,
        "color": "#4c566a",
        "linestyle": "-",
    },
    {
        "name": "scattered_dense_mlp_500k",
        "label": "30L Dense MLP",
        "ckpt_key": "scattered_dense_mlp_500k",
        "mode": "scattered_dense_mlp",
        "carry_state": False,
        "is_pulse": False,
        "color": "#7f8c8d",
        "linestyle": "-",
    },
    {
        "name": "scattered_pulse_stateless",
        "label": "30L Pulse (Stateless)",
        "ckpt_key": "scattered_random_nodes_500k",
        "mode": "scattered_random_nodes",
        "carry_state": False,
        "is_pulse": True,
        "color": "#1f77b4",
        "linestyle": "--",
    },
    {
        "name": "scattered_pulse_stateful",
        "label": "30L Pulse (Stateful)",
        "ckpt_key": "scattered_random_nodes_500k",
        "mode": "scattered_random_nodes",
        "carry_state": True,
        "is_pulse": True,
        "color": "#2ca02c",
        "linestyle": "-",
    },
    {
        "name": "scattered_mesh_stateless",
        "label": "30L Mesh (Stateless)",
        "ckpt_key": "scattered_cross_layer_mesh_500k",
        "mode": "scattered_cross_layer_mesh",
        "carry_state": False,
        "is_pulse": True,
        "color": "#d62728",
        "linestyle": "--",
    },
    {
        "name": "scattered_mesh_stateful",
        "label": "30L Mesh (Stateful)",
        "ckpt_key": "scattered_cross_layer_mesh_500k",
        "mode": "scattered_cross_layer_mesh",
        "carry_state": True,
        "is_pulse": True,
        "color": "#9467bd",
        "linestyle": "-",
    },
]

SNAPSHOT_ITERS = (0, 1, 2, 3, 5, 10, 20, 35, 50, 75, 100)


# ---------------------------------------------------------------------------
# Dynamical, Rank, Cycle & Spectral Helpers
# ---------------------------------------------------------------------------

def compute_effective_rank(mat: torch.Tensor) -> float:
    """Roy-Vetterli effective SVD rank exp(H(sigma / sum(sigma))) for a 2D hidden state matrix."""
    x = mat.detach().float()
    if x.ndim == 3:
        x = x.squeeze(0)
    if x.numel() == 0 or not torch.isfinite(x).all():
        return 0.0
    s = torch.linalg.svdvals(x)
    total = float(s.sum().item())
    if total <= 1e-12:
        return 0.0
    p = s / total
    p = p[p > 1e-12]
    entropy = -(p * p.log()).sum()
    return float(torch.exp(entropy).item())


def compute_token_homogeneity(mat: torch.Tensor) -> float:
    """Mean off-diagonal pairwise cosine similarity across token vectors in a sequence."""
    x = mat.detach().float()
    if x.ndim == 3:
        x = x.squeeze(0)
    t = x.shape[0]
    if t < 2 or not torch.isfinite(x).all():
        return 1.0
    x_norm = F.normalize(x, dim=-1, eps=1e-8)
    sim = x_norm @ x_norm.transpose(0, 1)
    mask = ~torch.eye(t, dtype=torch.bool, device=sim.device)
    return float(sim[mask].mean().item())


def detect_cycle_period(items: list[Any], tol: float | None = None) -> tuple[int | None, int | None]:
    """Find earliest index j > i matching items[i] (exact string if tol is None, else L2 <= tol)."""
    n = len(items)
    if n < 2:
        return None, None
    if tol is None:
        seen: dict[Any, int] = {}
        for j, val in enumerate(items):
            if val in seen:
                i = seen[val]
                return j, j - i
            seen[val] = j
        return None, None

    vecs = [np.asarray(v, dtype=np.float64).ravel() for v in items]
    for j in range(1, n):
        vj = vecs[j]
        for i in range(j):
            if float(np.linalg.norm(vj - vecs[i])) <= tol:
                return j, j - i
    return None, None


def compute_fft_peak(series: list[float]) -> dict[str, float]:
    """Compute dominant non-DC Fourier frequency, period, and fractional power of a 1D series."""
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    if n < 4 or not np.all(np.isfinite(arr)):
        return {"dominant_freq": 0.0, "dominant_period": 0.0, "power_ratio": 0.0}
    centered = arr - np.mean(arr)
    var = float(np.sum(centered * centered))
    if var <= 1e-12:
        return {"dominant_freq": 0.0, "dominant_period": 0.0, "power_ratio": 0.0}
    spec = np.fft.rfft(centered)
    power = np.abs(spec) ** 2
    ac_power = power[1:]
    total_ac = float(np.sum(ac_power))
    if total_ac <= 1e-12 or len(ac_power) == 0:
        return {"dominant_freq": 0.0, "dominant_period": 0.0, "power_ratio": 0.0}
    k_rel = int(np.argmax(ac_power))
    k = k_rel + 1
    freq = float(k / n)
    period = float(n / k)
    ratio = float(ac_power[k_rel] / total_ac)
    return {"dominant_freq": freq, "dominant_period": period, "power_ratio": ratio}


def classify_trajectory(
    step_deltas: list[float],
    states: list[torch.Tensor],
    fp_tol: float = 1e-3,
    cycle_tol: float = 5e-2,
) -> dict[str, Any]:
    """Classify a 100-loop trajectory into diverged, fixed_point, limit_cycle, or aperiodic."""
    if not step_deltas or not all(math.isfinite(d) for d in step_deltas):
        return {"attractor_type": "diverged", "cycle_period": None, "first_repeat_iter": None}

    tail = step_deltas[-10:] if len(step_deltas) >= 10 else step_deltas
    if max(tail) <= fp_tol:
        return {"attractor_type": "fixed_point", "cycle_period": 1, "first_repeat_iter": None}

    # Check relative cosine/normalized L2 recurrence over normalized tail states
    tail_start = max(0, len(states) - 40)
    tail_vecs = [F.normalize(s.detach().float().reshape(-1), dim=0).cpu().numpy() for s in states[tail_start:]]
    first_rep, period = detect_cycle_period(tail_vecs, tol=cycle_tol)
    if period is not None:
        if period == 1:
            return {"attractor_type": "fixed_point", "cycle_period": 1, "first_repeat_iter": tail_start + first_rep}
        return {
            "attractor_type": f"limit_cycle_p{period}",
            "cycle_period": int(period),
            "first_repeat_iter": int(tail_start + first_rep),
        }

    return {"attractor_type": "aperiodic_drift", "cycle_period": None, "first_repeat_iter": None}


def unique_trigram_ratio(text: str) -> float:
    """Fraction of unique word 3-grams (falls back to char 3-grams if < 3 words)."""
    words = text.strip().split()
    if len(words) >= 3:
        grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        return float(len(set(grams)) / len(grams))
    s = text.strip()
    if len(s) >= 3:
        grams_c = [s[i : i + 3] for i in range(len(s) - 2)]
        return float(len(set(grams_c)) / len(grams_c))
    return 1.0 if s else 0.0


# ---------------------------------------------------------------------------
# Model & Adapter Loading / Exact 1,200-step Training Cache
# ---------------------------------------------------------------------------

def prepare_training_data(tokenizer) -> tuple[list[tuple[str, torch.Tensor]], dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    wiki_chunks = build_token_chunks(tokenizer, seq_len=SEQ_LEN)
    qa_texts = load_qa_train_texts()
    qa_chunks = _texts_to_chunks(tokenizer, qa_texts, seq_len=SEQ_LEN)

    sciq_val_rows = _load_rows(
        "datasets--allenai--sciq/snapshots/*/data/validation-*.parquet",
        "allenai/sciq",
        None,
        "validation",
        ["question", "correct_answer"],
    )
    sciq_val_texts = [
        f"Question: {str(row['question']).strip()}\nAnswer: {str(row['correct_answer']).strip()}"
        for row in sciq_val_rows
    ]
    sciq_val_chunks = _texts_to_chunks(tokenizer, sciq_val_texts, seq_len=SEQ_LEN)[:32]
    val_mix_chunks = torch.cat([wiki_chunks["validation"][:32], sciq_val_chunks], dim=0)

    rng = torch.Generator().manual_seed(42)
    train_batches: list[tuple[str, torch.Tensor]] = []
    for k in range(TRAIN_STEPS * GRAD_ACCUM):
        if k % 2 == 0:
            idx = torch.randint(0, qa_chunks.size(0), (BATCH_SIZE,), generator=rng)
            train_batches.append(("qa", idx))
        else:
            idx = torch.randint(0, wiki_chunks["train"].size(0), (BATCH_SIZE,), generator=rng)
            train_batches.append(("wiki", idx))
    return train_batches, wiki_chunks, qa_chunks, val_mix_chunks


def load_or_train_adapter(
    ckpt_key: str,
    mode: str,
    ckpt_dir: Path,
    tokenizer,
    device: torch.device,
    train_cache: dict[str, Any],
) -> tuple[Path, float]:
    """Return path to converged ~2MB adapter state_dict, training 1,200 steps if missing."""
    ckpt_path = ckpt_dir / f"{ckpt_key}.pt"
    if ckpt_path.exists():
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        return ckpt_path, float(meta.get("val_ppl", 0.0))

    if "data" not in train_cache:
        train_cache["data"] = prepare_training_data(tokenizer)
    train_batches, wiki_chunks, qa_chunks, val_mix_chunks = train_cache["data"]

    print(f"[train] Training converged adapter {ckpt_key} ({mode}) for {TRAIN_STEPS} steps...")
    torch.manual_seed(42)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    model = ScatteredHybridLLM(base_model, mode=mode, seed=42, gate_init=1.0).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    t0 = time.perf_counter()
    for step in range(TRAIN_STEPS):
        model.train()
        model.set_collect_stats(False)
        optimizer.zero_grad(set_to_none=True)
        for micro in range(GRAD_ACCUM):
            src_name, idx = train_batches[step * GRAD_ACCUM + micro]
            pool = qa_chunks if src_name == "qa" else wiki_chunks["train"]
            batch = pool[idx].to(device, non_blocking=True)
            out = model(batch)
            loss = _compute_nll_loss(out.logits, batch) / GRAD_ACCUM
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in {ckpt_key} at step {step}")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

    torch.cuda.synchronize()
    val_ppl, _ = eval_ppl_and_stats(model, val_mix_chunks, device)  # type: ignore[arg-type]
    if not math.isfinite(val_ppl):
        raise FloatingPointError(f"Non-finite validation PPL for {ckpt_key}")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.modules_per_layer.state_dict().items()}
    torch.save(
        {
            "ckpt_key": ckpt_key,
            "mode": mode,
            "seed": 42,
            "trainable_params": model.trainable_parameter_count(),
            "val_ppl": float(val_ppl),
            "modules_state_dict": cpu_state,
        },
        ckpt_path,
    )
    elapsed = time.perf_counter() - t0
    print(f"[train] Saved {ckpt_path.name} (val_ppl={val_ppl:.2f}, {elapsed:.1f}s)")

    model.remove_hooks()
    del model, base_model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt_path, float(val_ppl)


def build_eval_model(spec: dict[str, Any], ckpt_dir: Path, device: torch.device) -> Any:
    """Instantiate the frozen or adapted model configured for the requested condition spec."""
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    if spec["mode"] is None:
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(False)
        return base_model

    model = ScatteredHybridLLM(base_model, mode=spec["mode"], seed=42, gate_init=1.0).to(device)
    ckpt_path = ckpt_dir / f"{spec['ckpt_key']}.pt"
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.modules_per_layer.load_state_dict(payload["modules_state_dict"], strict=True)
    model.eval()
    model.set_carry_state(bool(spec["carry_state"]))
    model.set_record_membrane_stats(bool(spec["is_pulse"]))
    return model


# ---------------------------------------------------------------------------
# Forward & Telemetry Extraction
# ---------------------------------------------------------------------------

def _forward_hidden_and_logits(
    model: Any,
    inputs_embeds: torch.Tensor,
    collect_stats: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(model, ScatteredHybridLLM):
        model._emitted_pulses = []
        model._last_stats = []
        model.set_collect_stats(collect_stats)
        try:
            out_m = model.base_model.model(inputs_embeds=inputs_embeds, use_cache=False)
            h_out = out_m.last_hidden_state
            logits = model.base_model.lm_head(h_out)
        finally:
            model._emitted_pulses = []
        return h_out, logits

    out_m = model.model(inputs_embeds=inputs_embeds, use_cache=False)
    h_out = out_m.last_hidden_state
    logits = model.lm_head(h_out)
    return h_out, logits


def _extract_pulse_telemetry(model: Any) -> tuple[dict[str, float] | None, dict[str, list[float]] | None]:
    if not isinstance(model, ScatteredHybridLLM):
        return None, None
    stats = model.get_last_stats()
    if not stats:
        return None, None

    keys_mean = (
        "sparsity",
        "fire_rate",
        "pos_fire_rate",
        "neg_fire_rate",
        "e_fire_rate",
        "i_fire_rate",
        "rel_delta_norm",
        "v_abs_mean",
        "m_abs_mean",
        "m_mean",
    )
    global_stats: dict[str, float] = {}
    for k in keys_mean:
        vals = [float(s[k]) for s in stats if k in s]
        if vals:
            global_stats[k] = float(np.mean(vals))
    vmax_vals = [float(s["v_abs_max"]) for s in stats if "v_abs_max" in s]
    if vmax_vals:
        global_stats["v_abs_max"] = float(np.max(vmax_vals))

    per_layer = {
        "sparsity": [round(float(s.get("sparsity", 0.0)), 5) for s in stats],
        "pos_minus_neg": [round(float(s.get("pos_fire_rate", 0.0) - s.get("neg_fire_rate", 0.0)), 5) for s in stats],
        "v_abs_mean": [round(float(s.get("v_abs_mean", 0.0)), 5) for s in stats],
        "m_abs_mean": [round(float(s.get("m_abs_mean", 0.0)), 5) for s in stats],
    }
    return global_stats, per_layer


def _logit_entropy_and_top1(logits_last: torch.Tensor, tokenizer) -> tuple[float, float, str]:
    lp = F.log_softmax(logits_last.float(), dim=-1)
    probs = lp.exp()
    entropy = float(-(probs * lp).sum().item())
    top1_prob, top1_id = torch.max(probs, dim=-1)
    tok_str = tokenizer.decode([int(top1_id.item())], clean_up_tokenization_spaces=False)
    return entropy, float(top1_prob.item()), tok_str


# ---------------------------------------------------------------------------
# Regimes A1 (Raw Latent), A2 (RMS-Matched Latent + Lyapunov), B (Soft Dist)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_continuous_feedback_loop(
    model: Any,
    spec: dict[str, Any],
    tokenizer,
    prompt_ids: torch.Tensor,
    regime: str,
    iters: int,
    record_heatmaps: bool = False,
) -> dict[str, Any]:
    """Run 100-iteration continuous feedback ('raw_latent', 'rms_latent', or 'soft_dist')."""
    is_pulse = bool(spec["is_pulse"])
    if isinstance(model, ScatteredHybridLLM):
        model.reset_states()

    embed_tokens = model.base_model.model.embed_tokens if isinstance(model, ScatteredHybridLLM) else model.model.embed_tokens
    embed_weight = embed_tokens.weight.detach().float()

    h0 = embed_tokens(prompt_ids).detach()  # (1, T_lat, d_model)
    rms0 = float(h0.float().pow(2).mean().sqrt().item())
    h_cur = h0.clone()

    curves: dict[str, list[Any]] = {
        "rms_norm": [],
        "rel_step_delta": [],
        "cos_to_init": [],
        "cos_to_prev": [],
        "effective_rank": [],
        "token_homogeneity": [],
        "logit_entropy": [],
        "top1_prob": [],
        "last_token_decoded": [],
        "sparsity": [],
        "pos_fire_rate": [],
        "neg_fire_rate": [],
        "e_fire_rate": [],
        "i_fire_rate": [],
        "rel_delta_norm": [],
        "v_abs_mean": [],
        "v_abs_max": [],
        "m_abs_mean": [],
        "m_mean": [],
    }
    heatmaps: dict[str, list[list[float]]] | None = (
        {"sparsity": [], "pos_minus_neg": [], "v_abs_mean": [], "m_abs_mean": []}
        if (is_pulse and record_heatmaps)
        else None
    )

    clean_states: list[torch.Tensor] = []
    first_nan_iter: int | None = None
    thought_snapshots: dict[str, str] = {}

    for k in range(1, iters + 1):
        h_out, logits = _forward_hidden_and_logits(model, h_cur, collect_stats=is_pulse)
        if not torch.isfinite(h_out).all() or not torch.isfinite(logits).all():
            first_nan_iter = k
            break

        if regime == "raw_latent":
            h_next = h_out
        elif regime == "rms_latent":
            rms_out = float(h_out.float().pow(2).mean().sqrt().item())
            if rms_out <= 1e-12 or not math.isfinite(rms_out):
                first_nan_iter = k
                break
            h_next = (h_out.float() * (rms0 / rms_out)).to(h0.dtype)
        elif regime == "soft_dist":
            probs = F.softmax(logits.float(), dim=-1)
            h_next = (probs @ embed_weight).to(h0.dtype)
        else:
            raise ValueError(f"Unknown regime={regime!r}")

        rms_next = float(h_next.float().pow(2).mean().sqrt().item())
        rel_delta = float(((h_next.float() - h_cur.float()).norm() / (h_cur.float().norm() + 1e-8)).item())
        cos_init = float(
            F.cosine_similarity(h_next.float().reshape(1, -1), h0.float().reshape(1, -1)).item()
        )
        cos_prev = float(
            F.cosine_similarity(h_next.float().reshape(1, -1), h_cur.float().reshape(1, -1)).item()
        )
        eff_rank = compute_effective_rank(h_next)
        homog = compute_token_homogeneity(h_next)
        entropy, top1_p, tok_str = _logit_entropy_and_top1(logits[0, -1], tokenizer)

        curves["rms_norm"].append(rms_next)
        curves["rel_step_delta"].append(rel_delta)
        curves["cos_to_init"].append(cos_init)
        curves["cos_to_prev"].append(cos_prev)
        curves["effective_rank"].append(eff_rank)
        curves["token_homogeneity"].append(homog)
        curves["logit_entropy"].append(entropy)
        curves["top1_prob"].append(top1_p)
        curves["last_token_decoded"].append(tok_str)

        if k in SNAPSHOT_ITERS:
            seq_ids = logits[0].argmax(dim=-1).tolist()
            thought_snapshots[str(k)] = tokenizer.decode(seq_ids, clean_up_tokenization_spaces=False)

        g_stats, layer_stats = _extract_pulse_telemetry(model)
        if g_stats is not None:
            for pk in (
                "sparsity",
                "pos_fire_rate",
                "neg_fire_rate",
                "e_fire_rate",
                "i_fire_rate",
                "rel_delta_norm",
                "v_abs_mean",
                "v_abs_max",
                "m_abs_mean",
                "m_mean",
            ):
                curves[pk].append(g_stats.get(pk, 0.0))
        if heatmaps is not None and layer_stats is not None:
            for hk in heatmaps:
                heatmaps[hk].append(layer_stats[hk])

        if regime == "rms_latent":
            clean_states.append(h_next.detach().cpu())
        h_cur = h_next

    attractor = (
        classify_trajectory(curves["rel_step_delta"], clean_states)
        if regime == "rms_latent" and first_nan_iter is None
        else {"attractor_type": "diverged" if first_nan_iter else "unclassified", "cycle_period": None, "first_repeat_iter": first_nan_iter}
    )

    fft_stats: dict[str, float] | None = None
    if is_pulse and curves["sparsity"]:
        fire_series = [1.0 - s for s in curves["sparsity"]]
        fft_stats = compute_fft_peak(fire_series)

    # Twin perturbation / Lyapunov divergence probe strictly for rms_latent
    lyapunov: dict[str, Any] | None = None
    if regime == "rms_latent" and first_nan_iter is None and len(clean_states) == iters:
        if isinstance(model, ScatteredHybridLLM):
            model.reset_states()
        eps_gen = torch.Generator(device=h0.device).manual_seed(999)
        eps_raw = torch.randn(h0.shape, generator=eps_gen, device=h0.device, dtype=torch.float32)
        eps_rms = float(eps_raw.pow(2).mean().sqrt().item())
        eps = eps_raw * ((1e-4 * rms0) / (eps_rms + 1e-12))
        eps_norm = float(eps.norm().item())
        h_pert = (h0.float() + eps).to(h0.dtype)

        log10_ratios: list[float] = []
        for k in range(iters):
            h_out_p, _ = _forward_hidden_and_logits(model, h_pert, collect_stats=False)
            if not torch.isfinite(h_out_p).all():
                break
            rms_p = float(h_out_p.float().pow(2).mean().sqrt().item())
            if rms_p <= 1e-12 or not math.isfinite(rms_p):
                break
            h_pert = (h_out_p.float() * (rms0 / rms_p)).to(h0.dtype)
            diff_norm = float((h_pert.float() - clean_states[k].to(h0.device).float()).norm().item())
            log10_ratios.append(math.log10(max(diff_norm / (eps_norm + 1e-12), 1e-8)))

        early_slope = float((log10_ratios[min(9, len(log10_ratios) - 1)] - log10_ratios[0]) / 9.0) if len(log10_ratios) >= 10 else 0.0
        lyapunov = {
            "log10_ratio": log10_ratios,
            "final_log10_ratio": float(log10_ratios[-1]) if log10_ratios else 0.0,
            "early_slope_per_iter": early_slope,
        }

    if not is_pulse:
        for pk in (
            "sparsity",
            "pos_fire_rate",
            "neg_fire_rate",
            "e_fire_rate",
            "i_fire_rate",
            "rel_delta_norm",
            "v_abs_mean",
            "v_abs_max",
            "m_abs_mean",
            "m_mean",
        ):
            curves[pk] = []

    return {
        "regime": regime,
        "completed_iters": len(curves["rms_norm"]),
        "first_nan_iter": first_nan_iter,
        "final_rms_norm": float(curves["rms_norm"][-1]) if curves["rms_norm"] else float("nan"),
        "final_step_delta": float(curves["rel_step_delta"][-1]) if curves["rel_step_delta"] else float("nan"),
        "final_cos_to_init": float(curves["cos_to_init"][-1]) if curves["cos_to_init"] else float("nan"),
        "final_eff_rank": float(curves["effective_rank"][-1]) if curves["effective_rank"] else float("nan"),
        "final_homogeneity": float(curves["token_homogeneity"][-1]) if curves["token_homogeneity"] else float("nan"),
        "final_entropy": float(curves["logit_entropy"][-1]) if curves["logit_entropy"] else float("nan"),
        "attractor": attractor,
        "fft_fire_rate": fft_stats,
        "lyapunov": lyapunov,
        "thought_snapshots": thought_snapshots,
        "curves": curves,
        "heatmaps": heatmaps,
    }


# ---------------------------------------------------------------------------
# Regime C: Discrete Text-to-Text Self-Feeding Loop (20 tokens x 100 loops)
# ---------------------------------------------------------------------------

def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator) -> tuple[int, float]:
    lp = F.log_softmax(logits.float(), dim=-1)
    probs_raw = lp.exp()
    entropy = float(-(probs_raw * lp).sum().item())
    if temperature <= 0.0:
        tok = int(logits.argmax(dim=-1).item())
        return tok, entropy

    scaled = logits.float() / temperature
    sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumprobs - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()
    sampled_pos = int(torch.multinomial(sorted_probs, 1, generator=gen).item())
    tok = int(sorted_idx[sampled_pos].item())
    return tok, entropy


@torch.no_grad()
def run_discrete_text_feedback(
    model: Any,
    spec: dict[str, Any],
    tokenizer,
    seed_prompt: str,
    iters: int,
    gen_tokens: int = 20,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> dict[str, Any]:
    """Generate 20 tokens, feed ONLY those 20 tokens back as next prompt, repeat 100 times."""
    is_pulse = bool(spec["is_pulse"])
    is_stateful = bool(spec["carry_state"])
    device = next(model.parameters()).device
    embed_tokens = model.base_model.model.embed_tokens if isinstance(model, ScatteredHybridLLM) else model.model.embed_tokens

    if isinstance(model, ScatteredHybridLLM):
        model.reset_states()

    seed_ids = tokenizer.encode(seed_prompt, add_special_tokens=False)
    cur_ids = torch.tensor(seed_ids[:24], dtype=torch.long, device=device).unsqueeze(0)
    seed_mean_emb = embed_tokens(cur_ids).float().mean(dim=1)  # (1, d_model)
    samp_gen = torch.Generator(device=device).manual_seed(42)

    texts: list[str] = []
    cos_to_seed: list[float] = []
    trigram_divs: list[float] = []
    entropies: list[float] = []
    sparsities: list[float] = []
    snapshots: dict[str, str] = {"0": tokenizer.decode(cur_ids[0].tolist(), clean_up_tokenization_spaces=False)}

    for k in range(1, iters + 1):
        gen_list: list[int] = []
        loop_ent: list[float] = []

        if not is_pulse:
            # Exact KV-cache generation for models with zero causal delay taps
            base_m = model.base_model if isinstance(model, ScatteredHybridLLM) else model
            if isinstance(model, ScatteredHybridLLM):
                model.set_collect_stats(False)
            out = base_m(cur_ids, use_cache=True)
            past = out.past_key_values
            next_logits = out.logits[0, -1]
            for _t in range(gen_tokens):
                tok, ent = _sample_next_token(next_logits, temperature, top_p, samp_gen)
                gen_list.append(tok)
                loop_ent.append(ent)
                tok_t = torch.tensor([[tok]], dtype=torch.long, device=device)
                out = base_m(tok_t, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_logits = out.logits[0, -1]
        else:
            # Full-sequence forward so 4-tap causal delays work faithfully
            snap_start = model.snapshot_states() if is_stateful else None
            seq = cur_ids
            for _t in range(gen_tokens):
                if is_stateful and snap_start is not None:
                    model.restore_states(snap_start)
                model.set_collect_stats(False)
                out = model(seq, use_cache=False)
                tok, ent = _sample_next_token(out.logits[0, -1], temperature, top_p, samp_gen)
                gen_list.append(tok)
                loop_ent.append(ent)
                seq = torch.cat([seq, torch.tensor([[tok]], dtype=torch.long, device=device)], dim=1)

            # Advance carried LIF state over the newly produced prompt + collect 30-layer stats
            next_prompt_ids = torch.tensor(gen_list, dtype=torch.long, device=device).unsqueeze(0)
            if is_stateful and snap_start is not None:
                model.restore_states(snap_start)
            model.set_collect_stats(True)
            _ = model(next_prompt_ids, use_cache=False)
            g_stats, _ = _extract_pulse_telemetry(model)
            if g_stats is not None:
                sparsities.append(g_stats.get("sparsity", 0.0))

        cur_ids = torch.tensor(gen_list, dtype=torch.long, device=device).unsqueeze(0)
        txt = tokenizer.decode(gen_list, clean_up_tokenization_spaces=False)
        texts.append(txt)
        if k in SNAPSHOT_ITERS:
            snapshots[str(k)] = txt

        mean_emb = embed_tokens(cur_ids).float().mean(dim=1)
        cos_s = float(F.cosine_similarity(mean_emb, seed_mean_emb).item())
        cos_to_seed.append(cos_s)
        trigram_divs.append(unique_trigram_ratio(txt))
        entropies.append(float(np.mean(loop_ent)))

    # Normalize texts for verbatim loop lock check
    norm_texts = [" ".join(t.split()) for t in texts]
    first_rep, cycle_p = detect_cycle_period(norm_texts, tol=None)
    rolling_div = unique_trigram_ratio(" ".join(norm_texts[-20:]))

    return {
        "completed_iters": len(texts),
        "first_repeat_iter": (first_rep + 1) if first_rep is not None else None,
        "cycle_period": cycle_p,
        "final_cos_to_seed": float(cos_to_seed[-1]) if cos_to_seed else 0.0,
        "final_trigram_div": float(trigram_divs[-1]) if trigram_divs else 0.0,
        "tail20_rolling_trigram_div": float(rolling_div),
        "mean_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "snapshots": snapshots,
        "curves": {
            "cos_to_seed": cos_to_seed,
            "trigram_div": trigram_divs,
            "entropy": entropies,
            "sparsity": sparsities,
        },
    }


# ---------------------------------------------------------------------------
# Transcript Export & 4 Clean Diagnostic Plots
# ---------------------------------------------------------------------------

def write_transcripts_markdown(results: dict[str, Any], out_dir: Path) -> None:
    lines: list[str] = [
        "# 100-Iteration Feedback Loop Transcripts & Latent Thoughts",
        "",
        "## Discrete Self-Feeding Text Loops (`20 tokens -> next prompt × 100`)",
        "",
    ]
    disc = results["discrete_text"]
    for track_name, track_data in disc.items():
        lines.append(f"### Track: `{track_name}`")
        lines.append("")
        for cname, cdata in track_data.items():
            lines.append(
                f"#### `{cname}` (first_repeat={cdata['first_repeat_iter']}, period={cdata['cycle_period']}, tail20_div={cdata['tail20_rolling_trigram_div']:.3f})"
            )
            lines.append("")
            for it_str, txt in cdata["snapshots"].items():
                clean = txt.replace("\n", "\\n")
                lines.append(f"- **Iter {it_str}:** `{clean}`")
            lines.append("")

    lines.extend(["## Latent Thoughts (`argmax logits`, `science` prompt, RMS-Matched 100× Loop)", ""])
    rms_lat = results["rms_latent"]
    for cname, per_prompt in rms_lat.items():
        cdata = per_prompt["science"]
        lines.append(f"#### `{cname}` (attractor=`{cdata['attractor']['attractor_type']}`)")
        for it_str, txt in cdata["thought_snapshots"].items():
            clean = txt.replace("\n", "\\n")
            lines.append(f"- **Iter {it_str}:** `{clean}`")
        lines.append("")

    (out_dir / "transcripts.md").write_text("\n".join(lines), encoding="utf-8")


def _mean_curve_across_prompts(regime_dict: dict[str, dict[str, Any]], cname: str, curve_key: str) -> np.ndarray:
    arrs = []
    for p_data in regime_dict[cname].values():
        vals = p_data["curves"][curve_key]
        if vals:
            arrs.append(np.asarray(vals, dtype=np.float64))
    if not arrs:
        return np.array([], dtype=np.float64)
    min_len = min(len(a) for a in arrs)
    return np.mean([a[:min_len] for a in arrs], axis=0)


def make_feedback_plots(results: dict[str, Any], out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    spec_map = {s["name"]: s for s in CONDITION_SPECS}
    cond_names = [s["name"] for s in CONDITION_SPECS]

    # ------------------------------------------------------------------
    # Plot 1: Latent Feedback Dynamics (2x3 dashboard)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    raw_lat = results["raw_latent"]
    rms_lat = results["rms_latent"]

    for cname in cond_names:
        sp = spec_map[cname]
        kw = {"color": sp["color"], "linestyle": sp["linestyle"], "linewidth": 1.8, "label": sp["label"]}

        y_raw = _mean_curve_across_prompts(raw_lat, cname, "rms_norm")
        if len(y_raw) > 0:
            axes[0, 0].plot(np.arange(1, len(y_raw) + 1), np.clip(y_raw, 1e-4, 1e6), **kw)

        y_delta = _mean_curve_across_prompts(rms_lat, cname, "rel_step_delta")
        axes[0, 1].plot(np.arange(1, len(y_delta) + 1), np.clip(y_delta, 1e-5, 10.0), **kw)

        y_cos = _mean_curve_across_prompts(rms_lat, cname, "cos_to_init")
        axes[0, 2].plot(np.arange(1, len(y_cos) + 1), y_cos, **kw)

        y_rank = _mean_curve_across_prompts(rms_lat, cname, "effective_rank")
        axes[1, 0].plot(np.arange(1, len(y_rank) + 1), y_rank, **kw)

        y_ent = _mean_curve_across_prompts(rms_lat, cname, "logit_entropy")
        axes[1, 1].plot(np.arange(1, len(y_ent) + 1), y_ent, **kw)

        # Lyapunov perturbation mean across prompts
        lyap_arrs = [
            np.asarray(p_data["lyapunov"]["log10_ratio"], dtype=np.float64)
            for p_data in rms_lat[cname].values()
            if p_data.get("lyapunov") and p_data["lyapunov"]["log10_ratio"]
        ]
        if lyap_arrs:
            mlen = min(len(a) for a in lyap_arrs)
            y_lyap = np.mean([a[:mlen] for a in lyap_arrs], axis=0)
            axes[1, 2].plot(np.arange(1, len(y_lyap) + 1), y_lyap, **kw)

    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Raw Unscaled Loop: Hidden RMS Norm", fontweight="bold")
    axes[0, 0].set_ylabel("RMS(h_k) [log]")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("RMS-Matched Loop: Step Change ||Δh||/||h||", fontweight="bold")
    axes[0, 1].set_ylabel("Rel Step Delta [log]")
    axes[0, 2].set_title("Memory Retention: cos(h_k, h_0)", fontweight="bold")
    axes[0, 2].set_ylabel("Cosine Similarity")
    axes[1, 0].set_title("Effective SVD Rank (Collapsing vs Rich)", fontweight="bold")
    axes[1, 0].set_ylabel("Eff Rank (max 24)")
    axes[1, 1].set_title("Next-Token Logit Entropy Across Loops", fontweight="bold")
    axes[1, 1].set_ylabel("Entropy (nats)")
    axes[1, 2].set_title("Chaos Probe: log10(||Δh_pert|| / ||ε_0||)", fontweight="bold")
    axes[1, 2].set_ylabel("log10 Divergence")
    axes[1, 2].axhline(0.0, color="#222", linestyle=":", linewidth=1.0)

    for ax in axes.ravel():
        ax.set_xlabel("Feedback Iteration (k = 1..100)")
        ax.grid(linestyle="--", alpha=0.35)
    axes[0, 0].legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle("100-Iteration Closed-Loop Latent Feedback Dynamics (Mean over 3 Prompts)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_dir / "latent_feedback_dynamics.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: Spatiotemporal 30 Layers x 100 Iterations Heatmaps (science RMS-matched)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.2))
    hm_panels = [
        ("scattered_pulse_stateless", "sparsity", "30L Pulse (Stateless): Sparsity", "viridis", (0.0, 1.0)),
        ("scattered_pulse_stateful", "sparsity", "30L Pulse (Stateful): Sparsity", "viridis", (0.0, 1.0)),
        ("scattered_mesh_stateful", "sparsity", "30L Mesh (Stateful): Sparsity", "viridis", (0.0, 1.0)),
        ("scattered_pulse_stateful", "pos_minus_neg", "30L Pulse (Stateful): Bipolar Polarity (+ - -)", "RdBu_r", (-0.6, 0.6)),
        ("scattered_pulse_stateful", "v_abs_mean", "30L Pulse (Stateful): Membrane |v|", "magma", (0.0, None)),
        ("scattered_mesh_stateful", "m_abs_mean", "30L Mesh (Stateful): Slow Trace |m|", "inferno", (0.0, None)),
    ]
    for ax, (cname, hm_key, title, cmap, (vmin, vmax)) in zip(axes.ravel(), hm_panels):
        hm_data = rms_lat[cname]["science"]["heatmaps"][hm_key]
        arr = np.asarray(hm_data, dtype=np.float64).T  # (30, 100)
        im = ax.imshow(arr, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.set_xlabel("Feedback Iteration (1..100)")
        ax.set_ylabel("Layer Index (0..29)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Spatiotemporal Pulse Dynamics Across 30 Layers × 100 Feedback Loops (Science Prompt)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_dir / "pulse_spatiotemporal_heatmaps.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: Soft-Distribution Loop, Spectral FFT, E/I Firing & Residual Ratio
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    soft_lat = results["soft_dist"]
    for cname in cond_names:
        sp = spec_map[cname]
        y_ent = _mean_curve_across_prompts(soft_lat, cname, "logit_entropy")
        axes[0].plot(np.arange(1, len(y_ent) + 1), y_ent, color=sp["color"], linestyle=sp["linestyle"], linewidth=1.8, label=sp["label"])
    axes[0].set_title("Soft Prob->Embed Loop: Logit Entropy", fontweight="bold")
    axes[0].set_xlabel("Feedback Iteration (1..100)")
    axes[0].set_ylabel("Entropy (nats)")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.4, framealpha=0.92)

    pulse_names = [s["name"] for s in CONDITION_SPECS if s["is_pulse"]]
    for cname in pulse_names:
        sp = spec_map[cname]
        series = np.asarray([1.0 - s for s in rms_lat[cname]["science"]["curves"]["sparsity"]], dtype=np.float64)
        centered = series - np.mean(series)
        freqs = np.fft.rfftfreq(len(centered), d=1.0)
        power = np.abs(np.fft.rfft(centered)) ** 2
        axes[1].plot(freqs[1:], power[1:], color=sp["color"], linestyle=sp["linestyle"], linewidth=1.8, label=sp["label"])
    axes[1].set_title("FFT Power of Firing Rate (100 RMS Loops)", fontweight="bold")
    axes[1].set_xlabel("Cycles / Feedback Iteration")
    axes[1].set_ylabel("Spectral Power")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    for cname in ("scattered_pulse_stateful", "scattered_mesh_stateful"):
        sp = spec_map[cname]
        e_rate = _mean_curve_across_prompts(rms_lat, cname, "e_fire_rate")
        i_rate = _mean_curve_across_prompts(rms_lat, cname, "i_fire_rate")
        axes[2].plot(np.arange(1, len(e_rate) + 1), e_rate, color=sp["color"], linestyle="-", linewidth=1.8, label=f"{sp['label']} E")
        axes[2].plot(np.arange(1, len(i_rate) + 1), i_rate, color=sp["color"], linestyle=":", linewidth=2.0, label=f"{sp['label']} I")
    axes[2].set_title("Excitatory vs. Inhibitory Firing Over 100 Loops", fontweight="bold")
    axes[2].set_xlabel("Feedback Iteration (1..100)")
    axes[2].set_ylabel("Mean Fire Rate")
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(linestyle="--", alpha=0.35)
    axes[2].legend(loc="best", fontsize=7.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "soft_and_spectral_analysis.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 4: Discrete Text Self-Feeding Collapse & Drift (1x3)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    disc = results["discrete_text"]

    for cname in cond_names:
        sp = spec_map[cname]
        c_g = np.asarray(disc["science_greedy"][cname]["curves"]["cos_to_seed"], dtype=np.float64)
        axes[0].plot(np.arange(1, len(c_g) + 1), c_g, color=sp["color"], linestyle=sp["linestyle"], linewidth=1.8, label=sp["label"])
        d_s = np.asarray(disc["science_sampled"][cname]["curves"]["trigram_div"], dtype=np.float64)
        axes[1].plot(np.arange(1, len(d_s) + 1), d_s, color=sp["color"], linestyle=sp["linestyle"], linewidth=1.8, label=sp["label"])

    axes[0].set_title("Discrete Greedy Loop: Semantic Drift", fontweight="bold")
    axes[0].set_xlabel("Self-Feed Loop (1..100)")
    axes[0].set_ylabel("Embedding Cos to Seed")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.2, framealpha=0.92)

    axes[1].set_title("Discrete Sampled (T=0.7): Trigram Diversity", fontweight="bold")
    axes[1].set_xlabel("Self-Feed Loop (1..100)")
    axes[1].set_ylabel("Unique Trigram Ratio")
    axes[1].set_ylim(0, 1.12)
    axes[1].grid(linestyle="--", alpha=0.35)

    x = np.arange(len(cond_names))
    short_lbls = ["Frozen", "30L Dense", "Pulse\n(Reset)", "Pulse\n(Carry)", "Mesh\n(Reset)", "Mesh\n(Carry)"]
    tail_divs = [float(disc["science_greedy"][c]["tail20_rolling_trigram_div"]) * 100.0 for c in cond_names]
    samp_divs = [float(disc["science_sampled"][c]["tail20_rolling_trigram_div"]) * 100.0 for c in cond_names]
    bw = 0.36
    b1 = axes[2].bar(x - bw / 2, tail_divs, width=bw, color="#4c566a", edgecolor="#222", label="Greedy Tail-20 Div%")
    b2 = axes[2].bar(x + bw / 2, samp_divs, width=bw, color="#2ca02c", edgecolor="#222", label="Sampled Tail-20 Div%")
    for bar, v in zip(b1, tail_divs):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0)
    for bar, v in zip(b2, samp_divs):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_lbls, fontsize=7.8)
    axes[2].set_ylim(0, 118)
    axes[2].set_ylabel("Tail-20 Unique Trigram Diversity (%)")
    axes[2].set_title("Late-Loop Text Survival (Loops 81..100)", fontweight="bold")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper center", ncol=2, fontsize=7.2, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_dir / "text_feedback_collapse_and_drift.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="100-iteration feedback loop experiment on scattered Hybrid Pulse LLMs.")
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", type=str, default="results_feedback")
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required; refusing CPU fallback.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    root = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = root / ckpt_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Step 1: Ensure converged 1,200-step adapter checkpoints exist (train if absent)
    train_cache: dict[str, Any] = {}
    ckpt_meta: dict[str, float] = {}
    for spec in CONDITION_SPECS:
        ck = spec["ckpt_key"]
        if ck is not None and ck not in ckpt_meta:
            _, vppl = load_or_train_adapter(ck, spec["mode"], ckpt_dir, tokenizer, device, train_cache)
            ckpt_meta[ck] = vppl
    train_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()

    prompt_tensors = {
        pname: torch.tensor(tokenizer.encode(ptxt, add_special_tokens=False)[:24], dtype=torch.long, device=device).unsqueeze(0)
        for pname, ptxt in PROMPTS.items()
    }

    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "iters": int(args.iters),
        "ckpt_val_ppl": ckpt_meta,
        "raw_latent": {},
        "rms_latent": {},
        "soft_dist": {},
        "discrete_text": {"science_greedy": {}, "science_sampled": {}, "creative_greedy": {}},
    }

    # Step 2: Evaluate all 6 conditions across all 4 feedback regimes
    t_start = time.perf_counter()
    for spec in CONDITION_SPECS:
        cname = spec["name"]
        t_c = time.perf_counter()
        model = build_eval_model(spec, ckpt_dir, device)

        results["raw_latent"][cname] = {}
        results["rms_latent"][cname] = {}
        results["soft_dist"][cname] = {}
        for pname, pids in prompt_tensors.items():
            results["raw_latent"][cname][pname] = run_continuous_feedback_loop(
                model, spec, tokenizer, pids, regime="raw_latent", iters=args.iters, record_heatmaps=False
            )
            results["rms_latent"][cname][pname] = run_continuous_feedback_loop(
                model, spec, tokenizer, pids, regime="rms_latent", iters=args.iters, record_heatmaps=(pname == "science")
            )
            results["soft_dist"][cname][pname] = run_continuous_feedback_loop(
                model, spec, tokenizer, pids, regime="soft_dist", iters=args.iters, record_heatmaps=False
            )

        results["discrete_text"]["science_greedy"][cname] = run_discrete_text_feedback(
            model, spec, tokenizer, PROMPTS["science"], iters=args.iters, gen_tokens=20, temperature=0.0
        )
        results["discrete_text"]["science_sampled"][cname] = run_discrete_text_feedback(
            model, spec, tokenizer, PROMPTS["science"], iters=args.iters, gen_tokens=20, temperature=0.7, top_p=0.9
        )
        results["discrete_text"]["creative_greedy"][cname] = run_discrete_text_feedback(
            model, spec, tokenizer, PROMPTS["creative"], iters=args.iters, gen_tokens=20, temperature=0.0
        )

        # Print concise live summary line
        rms_sci = results["rms_latent"][cname]["science"]
        raw_sci = results["raw_latent"][cname]["science"]
        soft_sci = results["soft_dist"][cname]["science"]
        dg = results["discrete_text"]["science_greedy"][cname]
        print(
            f"[{cname:<26}] raw_rms={raw_sci['final_rms_norm']:.2f}(nan@{raw_sci['first_nan_iter']}) | "
            f"rms_delta={rms_sci['final_step_delta']:.4f} cos0={rms_sci['final_cos_to_init']:.3f} rank={rms_sci['final_eff_rank']:.2f} "
            f"attr={rms_sci['attractor']['attractor_type']} lyap={rms_sci['lyapunov']['final_log10_ratio'] if rms_sci['lyapunov'] else 0.0:+.2f} | "
            f"soft_ent={soft_sci['final_entropy']:.2f} | disc_rep={dg['first_repeat_iter']}(p={dg['cycle_period']}) ({time.perf_counter()-t_c:.1f}s)",
            flush=True,
        )

        if isinstance(model, ScatteredHybridLLM):
            model.remove_hooks()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    results["total_eval_sec"] = float(time.perf_counter() - t_start)

    make_feedback_plots(results, out_dir)
    write_transcripts_markdown(results, out_dir)
    with (out_dir / "summary_feedback.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved feedback experiment outputs to {out_dir} in {results['total_eval_sec']:.1f}s")


if __name__ == "__main__":
    main()
