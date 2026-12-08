"""Benchmark Triton-fused Numerical-Pulse LLM on Full Attention and Sliding-Window Attention."""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from hybrid_llm import HybridPulseLLM
from pulse_layers import FusedNumericalPulseLayer, NumericalPulseLayer
from run_hybrid_experiments import (
    MODEL_ID,
    PROMPTS,
    build_token_chunks,
)


SEQ_LEN = 256
TRAIN_STEPS = 300
BATCH_SIZE = 4
GRAD_ACCUM = 2
LR = 2e-3
WARMUP_STEPS = 20
EVAL_CHUNKS = 64
WIN_SIZE = 8

FULL_CONDITIONS: list[tuple[str, str]] = [
    ("baseline_frozen", "Frozen\nBase"),
    ("control_dense_mlp", "Dense\nMLP (3x)"),
    ("hybrid_interleaved_sparse", "Interleaved\nSparse (3x)"),
    ("hybrid_parallel_stream", "Parallel\n(256n)"),
    ("hybrid_all_to_all_neurons", "All-to-All\n(3x)"),
    ("hybrid_all_layer_hub", "All-Layer\nHub"),
]

WIN8_CONDITIONS: list[tuple[str, str, str]] = [
    ("win8_baseline_frozen", "baseline_frozen", "Win-8\nFrozen"),
    ("win8_control_dense_mlp", "control_dense_mlp", "Win-8\nDense MLP"),
    ("win8_hybrid_interleaved_sparse", "hybrid_interleaved_sparse", "Win-8\nInterleaved"),
    ("win8_hybrid_all_to_all_neurons", "hybrid_all_to_all_neurons", "Win-8\nAll-to-All"),
    ("win8_hybrid_parallel_stream", "hybrid_parallel_stream", "Win-8\nParallel"),
]


def _make_sliding_window_mask(
    seq_len: int, window: int, device: torch.device
) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    allow = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < window)
    return torch.where(allow, 0.0, -1e4).to(torch.bfloat16).view(1, 1, seq_len, seq_len)


def _compute_nll_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )


def benchmark_layer_micro(device: torch.device) -> dict[str, float]:
    """Compare Python-loop NumericalPulseLayer vs Triton-fused FusedNumericalPulseLayer."""
    py_layer = NumericalPulseLayer(d_model=576, n_neurons=128, n_delays=4).to(device)
    tri_layer = FusedNumericalPulseLayer(
        d_model=576, n_neurons=128, n_delays=4, use_triton=True
    ).to(device)
    with torch.no_grad():
        py_layer.w_out.weight.normal_(std=0.02)
        tri_layer.w_out.weight.normal_(std=0.02)

    x_inf = torch.randn(1, SEQ_LEN, 576, device=device, dtype=torch.bfloat16)
    x_trn = torch.randn(4, SEQ_LEN, 576, device=device, dtype=torch.bfloat16)

    @torch.no_grad()
    def time_inf(mod: torch.nn.Module) -> float:
        mod.eval()
        for _ in range(5):
            _ = mod(x_inf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(25):
            _ = mod(x_inf)
        torch.cuda.synchronize()
        return float((time.perf_counter() - t0) / 25.0 * 1000.0)

    def time_train(mod: torch.nn.Module) -> float:
        mod.train()
        for _ in range(3):
            mod.zero_grad(set_to_none=True)
            mod(x_trn).square().mean().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            mod.zero_grad(set_to_none=True)
            mod(x_trn).square().mean().backward()
        torch.cuda.synchronize()
        return float((time.perf_counter() - t0) / 15.0 * 1000.0)

    py_inf_ms = time_inf(py_layer)
    tri_inf_ms = time_inf(tri_layer)
    py_trn_ms = time_train(py_layer)
    tri_trn_ms = time_train(tri_layer)

    del py_layer, tri_layer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "python_inf_fwd_ms": py_inf_ms,
        "triton_inf_fwd_ms": tri_inf_ms,
        "inf_speedup": py_inf_ms / tri_inf_ms,
        "python_train_fwd_bwd_ms": py_trn_ms,
        "triton_train_fwd_bwd_ms": tri_trn_ms,
        "train_speedup": py_trn_ms / tri_trn_ms,
    }


@torch.no_grad()
def evaluate_split(
    model: HybridPulseLLM,
    chunks: torch.Tensor,
    device: torch.device,
    attn_mask_1x1: torch.Tensor | None = None,
    batch_size: int = 8,
    collect_stats: bool = False,
) -> tuple[float, dict[str, float] | None]:
    model.eval()
    model.set_fast_stdp(False)
    model.set_collect_stats(collect_stats)

    total_nll = 0.0
    total_tokens = 0
    stats_accum: dict[str, list[float]] = {
        "fire_rate": [],
        "e_fire_rate": [],
        "i_fire_rate": [],
        "sparsity": [],
        "rel_delta_norm": [],
    }

    for start in range(0, chunks.size(0), batch_size):
        batch = chunks[start : start + batch_size].to(device, non_blocking=True)
        kwargs = {}
        if attn_mask_1x1 is not None:
            kwargs["attention_mask"] = attn_mask_1x1.expand(batch.size(0), -1, -1, -1)
        out = model(batch, **kwargs)
        loss = _compute_nll_loss(out.logits, batch)
        n_tok = int(batch.size(0) * (batch.size(1) - 1))
        total_nll += float(loss.item()) * n_tok
        total_tokens += n_tok
        if collect_stats:
            for st in model.get_last_stats():
                for k, v in st.items():
                    stats_accum[k].append(float(v))

    model.set_collect_stats(False)
    ppl = math.exp(total_nll / max(total_tokens, 1))
    if collect_stats and stats_accum["fire_rate"]:
        return ppl, {k: float(np.mean(vs)) for k, vs in stats_accum.items()}
    return ppl, None


@torch.no_grad()
def benchmark_latency(
    model: HybridPulseLLM,
    sample_seq: torch.Tensor,
    device: torch.device,
    attn_mask_1x1: torch.Tensor | None = None,
    warmup: int = 5,
    iters: int = 20,
) -> tuple[float, float]:
    model.eval()
    model.set_collect_stats(False)
    x = sample_seq[:1].to(device)
    kwargs = {"attention_mask": attn_mask_1x1} if attn_mask_1x1 is not None else {}

    for _ in range(warmup):
        _ = model(x, **kwargs)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x, **kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return float((elapsed / iters) * 1000.0), float((iters * x.size(1)) / elapsed)


@torch.no_grad()
def generate_samples(
    model: HybridPulseLLM, tokenizer, device: torch.device, max_new_tokens: int = 40
) -> list[dict[str, str]]:
    model.eval()
    model.set_collect_stats(False)
    outputs: list[dict[str, str]] = []
    for prompt in PROMPTS:
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        comp = tokenizer.decode(
            gen_ids[0][enc["input_ids"].size(1) :], skip_special_tokens=True
        )
        outputs.append({"prompt": prompt, "completion": comp.strip()})
    return outputs


def _lr_lambda(step: int) -> float:
    if step < WARMUP_STEPS:
        return float(step + 1) / float(max(WARMUP_STEPS, 1))
    progress = float(step - WARMUP_STEPS) / float(max(TRAIN_STEPS - WARMUP_STEPS, 1))
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_condition(
    cond_name: str,
    mode: str,
    label: str,
    train_batch_indices: list[torch.Tensor],
    chunks: dict[str, torch.Tensor],
    tokenizer,
    device: torch.device,
    attn_mask_1x1: torch.Tensor | None = None,
    do_generate: bool = True,
) -> dict[str, object]:
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16
    ).to(device)
    model = HybridPulseLLM(
        base_model, mode=mode, seed=42, use_fused=True, gate_init=1.0
    ).to(device)
    trainable_params = model.trainable_parameter_count()

    steps_logged: list[int] = []
    losses_logged: list[float] = []
    train_time_sec = 0.0

    if trainable_params > 0:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        model.train()
        model.set_collect_stats(False)
        mask_train = (
            attn_mask_1x1.expand(BATCH_SIZE, -1, -1, -1)
            if attn_mask_1x1 is not None
            else None
        )

        t0 = time.perf_counter()
        running_loss = 0.0
        for step in range(TRAIN_STEPS):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(GRAD_ACCUM):
                idx = train_batch_indices[step * GRAD_ACCUM + micro]
                batch = chunks["train"][idx].to(device, non_blocking=True)
                out = (
                    model(batch, attention_mask=mask_train)
                    if mask_train is not None
                    else model(batch)
                )
                loss = _compute_nll_loss(out.logits, batch) / GRAD_ACCUM
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {cond_name} at step {step}")
                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += step_loss

            if step == 0 or (step + 1) % 20 == 0:
                denom = 1.0 if step == 0 else (19.0 if step == 19 else 20.0)
                steps_logged.append(step + 1)
                losses_logged.append(running_loss / denom)
                running_loss = 0.0

        torch.cuda.synchronize()
        train_time_sec = time.perf_counter() - t0

    val_ppl, _ = evaluate_split(model, chunks["validation"], device, attn_mask_1x1=attn_mask_1x1)
    test_ppl, pulse_stats = evaluate_split(
        model,
        chunks["test"],
        device,
        attn_mask_1x1=attn_mask_1x1,
        collect_stats=(len(model.pulse_layers) > 0),
    )
    ms_per_seq, tok_per_sec = benchmark_latency(
        model, chunks["test"], device, attn_mask_1x1=attn_mask_1x1
    )
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    samples = generate_samples(model, tokenizer, device) if do_generate else []

    res: dict[str, object] = {
        "name": cond_name,
        "mode": mode,
        "label": label.replace("\n", " "),
        "trainable_params": trainable_params,
        "val_ppl": float(val_ppl),
        "test_ppl": float(test_ppl),
        "ms_per_seq": ms_per_seq,
        "tok_per_sec": tok_per_sec,
        "peak_vram_mb": peak_vram_mb,
        "train_time_sec": float(train_time_sec),
        "train_curve": {"steps": steps_logged, "losses": losses_logged},
        "pulse_stats": pulse_stats,
        "samples": samples,
    }

    model.remove_hooks()
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def make_plots(
    micro: dict[str, float],
    full_res: list[dict[str, object]],
    win8_res: list[dict[str, object]],
    out_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # 1. Layer speedup & Full-attention rematch
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Microbenchmark panel
    cats = ["Inf Fwd\n(B=1, T=256)", "Train Fwd+Bwd\n(B=4, T=256)"]
    py_vals = [micro["python_inf_fwd_ms"], micro["python_train_fwd_bwd_ms"]]
    tri_vals = [micro["triton_inf_fwd_ms"], micro["triton_train_fwd_bwd_ms"]]
    mx = np.arange(2)
    axes[0].bar(mx - 0.18, py_vals, width=0.35, color="#bf616a", edgecolor="#222", label="Python Loop (v1)")
    axes[0].bar(mx + 0.18, tri_vals, width=0.35, color="#1f77b4", edgecolor="#222", label="Triton Fused (v2)")
    axes[0].set_xticks(mx)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel("Latency (ms, lower is faster)")
    axes[0].set_title(
        f"Layer Speedup: {micro['inf_speedup']:.1f}x Inf / {micro['train_speedup']:.1f}x Train",
        fontweight="bold",
    )
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)
    for i, (pv, tv) in enumerate(zip(py_vals, tri_vals)):
        axes[0].text(i - 0.18, pv + max(py_vals) * 0.02, f"{pv:.1f}ms", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(i + 0.18, tv + max(py_vals) * 0.02, f"{tv:.1f}ms", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Full-attn PPL panel
    f_labels = [lbl for _, lbl in FULL_CONDITIONS]
    f_colors = ["#4c566a", "#7f8c8d", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    fx = np.arange(len(full_res))
    f_ppls = [float(r["test_ppl"]) for r in full_res]
    bars = axes[1].bar(fx, f_ppls, width=0.60, color=f_colors, edgecolor="#222", linewidth=0.6)
    axes[1].set_xticks(fx)
    axes[1].set_xticklabels(f_labels, fontsize=7.8)
    axes[1].set_ylabel("Test Perplexity (lower is better)")
    axes[1].set_title("Full-Attention WikiText-2 (300 steps)", fontweight="bold")
    axes[1].set_ylim(min(f_ppls) * 0.85, max(f_ppls) * 1.10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, f_ppls):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Full-attn tok/s panel
    f_toks = [float(r["tok_per_sec"]) for r in full_res]
    bars_t = axes[2].bar(fx, f_toks, width=0.60, color=f_colors, edgecolor="#222", linewidth=0.6)
    axes[2].set_xticks(fx)
    axes[2].set_xticklabels(f_labels, fontsize=7.8)
    axes[2].set_ylabel("Throughput (tokens / sec)")
    axes[2].set_title("Full-Model Speed on RX 9060 XT", fontweight="bold")
    axes[2].set_ylim(0, max(f_toks) * 1.15)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_t, f_toks):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + max(f_toks) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    fig.suptitle("Triton-Fused Numerical-Pulse SNN + SmolLM2-135M (Full Attention)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "speedup_and_full_attn.png", dpi=160)
    plt.close(fig)

    # 2. Sliding-window (window=8) benchmark
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    w_labels = [lbl for _, _, lbl in WIN8_CONDITIONS]
    w_colors = ["#4c566a", "#7f8c8d", "#1f77b4", "#ff7f0e", "#2ca02c"]
    wx = np.arange(len(win8_res))
    w_val = [float(r["val_ppl"]) for r in win8_res]
    w_tst = [float(r["test_ppl"]) for r in win8_res]
    base_w_tst = w_tst[0]
    w_deltas = [p - base_w_tst for p in w_tst]

    bw = 0.36
    axes[0].bar(wx - bw / 2, w_val, width=bw, color="#a3be8c", edgecolor="#222", label="Val PPL")
    axes[0].bar(wx + bw / 2, w_tst, width=bw, color=w_colors, edgecolor="#222", label="Test PPL")
    axes[0].set_xticks(wx)
    axes[0].set_xticklabels(w_labels, fontsize=8.2)
    axes[0].set_ylabel("Perplexity (lower is better)")
    axes[0].set_title("Local Attention (Window=8) Perplexity", fontweight="bold")
    axes[0].set_ylim(min(w_val + w_tst) * 0.90, max(w_val + w_tst) * 1.08)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)
    for xi, tv in zip(wx, w_tst):
        axes[0].text(xi + bw / 2, tv + (max(w_tst) - min(w_val)) * 0.03, f"{tv:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    bars_wd = axes[1].bar(wx, w_deltas, width=0.58, color=w_colors, edgecolor="#222")
    axes[1].axhline(0.0, color="#222", linewidth=0.9)
    axes[1].set_xticks(wx)
    axes[1].set_xticklabels(w_labels, fontsize=8.2)
    axes[1].set_ylabel("Δ Test PPL vs. Win-8 Frozen Base")
    axes[1].set_title("Temporal Memory Gain Beyond Window=8", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, dv in zip(bars_wd, w_deltas):
        off = -1.2 if dv < 0 else 0.6
        va = "top" if dv < 0 else "bottom"
        axes[1].text(bar.get_x() + bar.get_width() / 2, dv + off, f"{dv:+.1f}", ha="center", va=va, fontsize=8, fontweight="bold")

    fig.suptitle("Sliding-Window Attention (W=8) — Persistent Pulse Memory vs. Dense MLP", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "sliding_window_comparison.png", dpi=160)
    plt.close(fig)

    # 3. Training curves & Pulse sparsity
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    for r, col in zip(full_res[1:], f_colors[1:]):
        curve = r["train_curve"]  # type: ignore[index]
        axes[0].plot(curve["steps"], curve["losses"], marker="o", markersize=3, linewidth=1.9, color=col, label=r["label"])
    axes[0].set_xlabel("Optimizer Step (300 steps)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Full-Attention Training Curves (gate_init=1.0)", fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    pulse_items = [r for r in full_res if r["pulse_stats"] is not None] + [
        r for r in win8_res if r["pulse_stats"] is not None
    ]
    p_names = [str(r["label"]) for r in pulse_items]
    sp_vals = [float(r["pulse_stats"]["sparsity"]) * 100.0 for r in pulse_items]  # type: ignore[index]
    px = np.arange(len(pulse_items))
    bars_sp = axes[1].bar(px, sp_vals, width=0.58, color="#1f77b4", edgecolor="#222")
    axes[1].set_xticks(px)
    axes[1].set_xticklabels(p_names, fontsize=7.3, rotation=22, ha="right")
    axes[1].set_ylabel("Pulse Silence / Sparsity (%)")
    axes[1].set_title("Event Sparsity Across Fused Pulse Models", fontweight="bold")
    axes[1].set_ylim(0, 108)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, sv in zip(bars_sp, sp_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, sv + 1.5, f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "fused_training_and_sparsity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required; refusing CPU fallback.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    os.environ.setdefault("HF_HOME", "/data/huggingface_cache")

    out_dir = Path(__file__).resolve().parent / "results_fused"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Micro-benchmark Triton vs Python loop
    micro = benchmark_layer_micro(device)
    print(
        f"Microbenchmark (128n, T=256): Inf {micro['python_inf_fwd_ms']:.2f}ms -> {micro['triton_inf_fwd_ms']:.2f}ms ({micro['inf_speedup']:.1f}x) | "
        f"Train {micro['python_train_fwd_bwd_ms']:.2f}ms -> {micro['triton_train_fwd_bwd_ms']:.2f}ms ({micro['train_speedup']:.1f}x)"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    chunks = build_token_chunks(tokenizer, seq_len=SEQ_LEN)
    rng = torch.Generator().manual_seed(42)
    n_train_chunks = chunks["train"].size(0)
    train_batch_indices = [
        torch.randint(0, n_train_chunks, (BATCH_SIZE,), generator=rng)
        for _ in range(TRAIN_STEPS * GRAD_ACCUM)
    ]

    # Benchmark A: Full attention
    full_results = [
        run_condition(
            cond_name=mode,
            mode=mode,
            label=label,
            train_batch_indices=train_batch_indices,
            chunks=chunks,
            tokenizer=tokenizer,
            device=device,
            attn_mask_1x1=None,
            do_generate=True,
        )
        for mode, label in FULL_CONDITIONS
    ]

    # Benchmark B: Sliding-window (W=8)
    win8_mask = _make_sliding_window_mask(SEQ_LEN, WIN_SIZE, device)
    win8_results = [
        run_condition(
            cond_name=cname,
            mode=mode,
            label=label,
            train_batch_indices=train_batch_indices,
            chunks=chunks,
            tokenizer=tokenizer,
            device=device,
            attn_mask_1x1=win8_mask,
            do_generate=False,
        )
        for cname, mode, label in WIN8_CONDITIONS
    ]

    make_plots(micro, full_results, win8_results, out_dir)

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seq_len": SEQ_LEN,
        "train_steps": TRAIN_STEPS,
        "tokens_trained": TRAIN_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN,
        "microbenchmark": micro,
        "full_attention": {str(r["name"]): r for r in full_results},
        "sliding_window_8": {str(r["name"]): r for r in win8_results},
    }
    with (out_dir / "summary_fused.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Benchmark A: Full Attention (300 steps) ===")
    print(f"{'Condition':<26} | {'TrainP':>7} | {'ValPPL':>7} | {'TestPPL':>7} | {'Spars%':>6} | {'Tok/s':>6} | {'Train(s)':>8}")
    print("-" * 82)
    for r in full_results:
        ps = r["pulse_stats"]
        sp = f"{float(ps['sparsity']) * 100:5.1f}%" if ps is not None else "     -"  # type: ignore[index]
        print(
            f"{str(r['name']):<26} | {int(r['trainable_params']):7d} | {float(r['val_ppl']):7.2f} | "
            f"{float(r['test_ppl']):7.2f} | {sp:>6} | {float(r['tok_per_sec']):6.0f} | {float(r['train_time_sec']):8.1f}"
        )

    print("\n=== Benchmark B: Sliding-Window Attention (W=8, 300 steps) ===")
    print(f"{'Condition':<30} | {'ValPPL':>7} | {'TestPPL':>7} | {'Spars%':>6} | {'Tok/s':>6} | {'Train(s)':>8}")
    print("-" * 76)
    for r in win8_results:
        ps = r["pulse_stats"]
        sp = f"{float(ps['sparsity']) * 100:5.1f}%" if ps is not None else "     -"  # type: ignore[index]
        print(
            f"{str(r['name']):<30} | {float(r['val_ppl']):7.2f} | {float(r['test_ppl']):7.2f} | "
            f"{sp:>6} | {float(r['tok_per_sec']):6.0f} | {float(r['train_time_sec']):8.1f}"
        )


if __name__ == "__main__":
    main()
