"""Benchmark Bipolar Soft-Reset Two-Timescale Pulse LIF in Full-Attention & Cross-Chunk Streaming."""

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
from run_hybrid_experiments import MODEL_ID, PROMPTS, build_token_chunks


SEQ_LEN = 256
CHUNK_LEN = 64
N_CHUNKS = SEQ_LEN // CHUNK_LEN
TRAIN_STEPS = 300
BATCH_SIZE = 4
GRAD_ACCUM = 2
LR = 2e-3
WARMUP_STEPS = 20
EVAL_CHUNKS = 64
D_HIDDEN_500K = 144

FULL_CONDITIONS: list[tuple[str, str, str]] = [
    ("baseline_frozen", "baseline_frozen", "Frozen\nBase"),
    ("control_dense_mlp_500k", "control_dense_mlp", "Dense MLP\n(500K)"),
    ("bipolar_interleaved_sparse", "hybrid_interleaved_sparse", "Bipolar\nSparse (498K)"),
    ("bipolar_interleaved_all_to_all", "hybrid_all_to_all_neurons", "Bipolar\nAll-to-All (498K)"),
]

STREAM_CONDITIONS: list[tuple[str, str, str]] = [
    ("stream_baseline_frozen", "baseline_frozen", "Stream\nFrozen"),
    ("stream_dense_mlp_500k", "control_dense_mlp", "Stream\nDense MLP"),
    ("stream_bipolar_interleaved_sparse", "hybrid_interleaved_sparse", "Stream\nBipolar Sparse"),
    ("stream_bipolar_all_to_all", "hybrid_all_to_all_neurons", "Stream\nBipolar All2All"),
    ("stream_bipolar_parallel", "hybrid_parallel_stream", "Stream\nBipolar Parallel"),
]


def _compute_nll_sum(logits: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()
    nll_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="sum",
    )
    return nll_sum, int(shift_labels.numel())


def _lr_lambda(step: int) -> float:
    if step < WARMUP_STEPS:
        return float(step + 1) / float(max(WARMUP_STEPS, 1))
    progress = float(step - WARMUP_STEPS) / float(max(TRAIN_STEPS - WARMUP_STEPS, 1))
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate_full(
    model: HybridPulseLLM,
    chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
    collect_stats: bool = False,
) -> tuple[float, dict[str, float] | None]:
    model.eval()
    model.set_persistent_state(False)
    model.set_collect_stats(collect_stats)

    total_nll = 0.0
    total_tok = 0
    stats_accum: dict[str, list[float]] = {}

    for start in range(0, chunks.size(0), batch_size):
        batch = chunks[start : start + batch_size].to(device, non_blocking=True)
        out = model(batch)
        nll, n_tok = _compute_nll_sum(out.logits, batch)
        total_nll += float(nll.item())
        total_tok += n_tok
        if collect_stats:
            for st in model.get_last_stats():
                for k, v in st.items():
                    stats_accum.setdefault(k, []).append(float(v))

    model.set_collect_stats(False)
    ppl = math.exp(total_nll / max(total_tok, 1))
    mean_stats = (
        {k: float(np.mean(vs)) for k, vs in stats_accum.items()}
        if (collect_stats and stats_accum)
        else None
    )
    return ppl, mean_stats


@torch.no_grad()
def evaluate_streaming(
    model: HybridPulseLLM,
    chunks: torch.Tensor,
    device: torch.device,
    persistent_state: bool = True,
    batch_size: int = 8,
    collect_stats: bool = False,
) -> dict[str, object]:
    """Evaluate 4 x 64-token streaming chunks with KV cache reset between chunks."""
    model.eval()
    model.set_persistent_state(persistent_state)
    model.set_collect_stats(collect_stats)

    nll_all = 0.0
    tok_all = 0
    nll_c234 = 0.0
    tok_c234 = 0
    nll_bnd = 0.0
    tok_bnd = 0
    stats_accum: dict[str, list[float]] = {}

    for start in range(0, chunks.size(0), batch_size):
        batch = chunks[start : start + batch_size].to(device, non_blocking=True)
        model.reset_stream_state()
        for c in range(N_CHUNKS):
            sub = batch[:, c * CHUNK_LEN : (c + 1) * CHUNK_LEN]
            out = model(sub)
            nll, n_tok = _compute_nll_sum(out.logits, sub)
            nll_all += float(nll.item())
            tok_all += n_tok
            if c >= 1:
                nll_c234 += float(nll.item())
                tok_c234 += n_tok
                # First 16 predicted positions immediately after chunk reset
                bnd_logits = out.logits[:, :16, :].contiguous().float()
                bnd_labels = sub[:, 1:17].contiguous()
                nll_bnd += float(
                    F.cross_entropy(
                        bnd_logits.view(-1, bnd_logits.size(-1)),
                        bnd_labels.view(-1),
                        reduction="sum",
                    ).item()
                )
                tok_bnd += int(bnd_labels.numel())
            if collect_stats:
                for st in model.get_last_stats():
                    for k, v in st.items():
                        stats_accum.setdefault(k, []).append(float(v))
        model.reset_stream_state()

    model.set_collect_stats(False)
    mean_stats = (
        {k: float(np.mean(vs)) for k, vs in stats_accum.items()}
        if (collect_stats and stats_accum)
        else None
    )
    return {
        "ppl_all": math.exp(nll_all / max(tok_all, 1)),
        "ppl_c234": math.exp(nll_c234 / max(tok_c234, 1)),
        "ppl_boundary": math.exp(nll_bnd / max(tok_bnd, 1)),
        "pulse_stats": mean_stats,
    }


@torch.no_grad()
def benchmark_throughput(
    model: HybridPulseLLM,
    sample_seq: torch.Tensor,
    device: torch.device,
    streaming: bool,
    warmup: int = 5,
    iters: int = 20,
) -> tuple[float, float]:
    model.eval()
    model.set_collect_stats(False)
    model.set_persistent_state(streaming)
    x = sample_seq[:1].to(device)

    def run_once():
        if not streaming:
            _ = model(x)
        else:
            model.reset_stream_state()
            for c in range(N_CHUNKS):
                _ = model(x[:, c * CHUNK_LEN : (c + 1) * CHUNK_LEN])
            model.reset_stream_state()

    for _ in range(warmup):
        run_once()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run_once()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return float((elapsed / iters) * 1000.0), float((iters * x.size(1)) / elapsed)


@torch.no_grad()
def generate_samples(
    model: HybridPulseLLM, tokenizer, device: torch.device, max_new_tokens: int = 40
) -> list[dict[str, str]]:
    model.eval()
    model.set_collect_stats(False)
    model.set_persistent_state(False)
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


def run_experiment(
    cond_name: str,
    mode: str,
    label: str,
    streaming: bool,
    train_batch_indices: list[torch.Tensor],
    chunks: dict[str, torch.Tensor],
    tokenizer,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16
    ).to(device)
    model = HybridPulseLLM(
        base_model,
        mode=mode,
        d_hidden_control=D_HIDDEN_500K,
        seed=42,
        pulse_variant="bipolar",
        gate_init=1.0,
        persistent_state=streaming,
    ).to(device)
    trainable_params = model.trainable_parameter_count()
    has_pulse = len(model.pulse_layers) > 0

    steps_logged: list[int] = []
    losses_logged: list[float] = []
    train_time_sec = 0.0

    if trainable_params > 0:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        model.train()
        model.set_collect_stats(False)

        t0 = time.perf_counter()
        running_loss = 0.0
        for step in range(TRAIN_STEPS):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(GRAD_ACCUM):
                idx = train_batch_indices[step * GRAD_ACCUM + micro]
                batch = chunks["train"][idx].to(device, non_blocking=True)
                if not streaming:
                    out = model(batch)
                    nll, n_tok = _compute_nll_sum(out.logits, batch)
                    loss = (nll / max(n_tok, 1)) / GRAD_ACCUM
                else:
                    model.reset_stream_state()
                    total_nll = torch.zeros((), device=device, dtype=torch.float32)
                    total_tok = 0
                    for c in range(N_CHUNKS):
                        sub = batch[:, c * CHUNK_LEN : (c + 1) * CHUNK_LEN]
                        out = model(sub)
                        nll, n_tok = _compute_nll_sum(out.logits, sub)
                        total_nll = total_nll + nll
                        total_tok += n_tok
                    loss = (total_nll / max(total_tok, 1)) / GRAD_ACCUM

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {cond_name} at step {step}")
                loss.backward()
                if streaming:
                    model.reset_stream_state()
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

    ms_per_seq, tok_per_sec = benchmark_throughput(model, chunks["test"], device, streaming=streaming)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

    if not streaming:
        val_ppl, _ = evaluate_full(model, chunks["validation"], device)
        test_ppl, pulse_stats = evaluate_full(
            model, chunks["test"], device, collect_stats=has_pulse
        )
        samples = generate_samples(model, tokenizer, device)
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
    else:
        val_eval = evaluate_streaming(model, chunks["validation"], device, persistent_state=True)
        test_eval = evaluate_streaming(
            model, chunks["test"], device, persistent_state=True, collect_stats=has_pulse
        )
        reset_eval = None
        if has_pulse:
            reset_eval = evaluate_streaming(
                model, chunks["test"], device, persistent_state=False, collect_stats=False
            )
        res = {
            "name": cond_name,
            "mode": mode,
            "label": label.replace("\n", " "),
            "trainable_params": trainable_params,
            "val_ppl_all": float(val_eval["ppl_all"]),  # type: ignore[arg-type]
            "val_ppl_c234": float(val_eval["ppl_c234"]),  # type: ignore[arg-type]
            "test_ppl_all": float(test_eval["ppl_all"]),  # type: ignore[arg-type]
            "test_ppl_c234": float(test_eval["ppl_c234"]),  # type: ignore[arg-type]
            "test_ppl_boundary": float(test_eval["ppl_boundary"]),  # type: ignore[arg-type]
            "test_ppl_c234_reset": (
                float(reset_eval["ppl_c234"]) if reset_eval is not None else None  # type: ignore[arg-type]
            ),
            "test_ppl_boundary_reset": (
                float(reset_eval["ppl_boundary"]) if reset_eval is not None else None  # type: ignore[arg-type]
            ),
            "memory_gain_c234_ppl": (
                float(reset_eval["ppl_c234"]) - float(test_eval["ppl_c234"])  # type: ignore[arg-type]
                if reset_eval is not None
                else None
            ),
            "memory_gain_boundary_ppl": (
                float(reset_eval["ppl_boundary"]) - float(test_eval["ppl_boundary"])  # type: ignore[arg-type]
                if reset_eval is not None
                else None
            ),
            "ms_per_seq": ms_per_seq,
            "tok_per_sec": tok_per_sec,
            "peak_vram_mb": peak_vram_mb,
            "train_time_sec": float(train_time_sec),
            "train_curve": {"steps": steps_logged, "losses": losses_logged},
            "pulse_stats": test_eval["pulse_stats"],
        }

    model.remove_hooks()
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def make_plots(
    full_res: list[dict[str, object]],
    stream_res: list[dict[str, object]],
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

    # 1. Full-Attention Parameter-Matched Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    f_labels = [lbl for _, _, lbl in FULL_CONDITIONS]
    f_colors = ["#4c566a", "#7f8c8d", "#1f77b4", "#ff7f0e"]
    fx = np.arange(len(full_res))
    val_p = [float(r["val_ppl"]) for r in full_res]
    tst_p = [float(r["test_ppl"]) for r in full_res]
    bw = 0.36
    axes[0].bar(fx - bw / 2, val_p, width=bw, color="#a3be8c", edgecolor="#222", label="Val PPL")
    axes[0].bar(fx + bw / 2, tst_p, width=bw, color=f_colors, edgecolor="#222", label="Test PPL")
    axes[0].set_xticks(fx)
    axes[0].set_xticklabels(f_labels, fontsize=8.5)
    axes[0].set_ylabel("Perplexity (lower is better)")
    axes[0].set_title("Exact Parameter-Matched (~499K) Full-Attention PPL", fontweight="bold")
    axes[0].set_ylim(min(val_p + tst_p) * 0.85, max(val_p + tst_p) * 1.08)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)
    for xi, tv in zip(fx, tst_p):
        axes[0].text(xi + bw / 2, tv + 0.4, f"{tv:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    tok_s = [float(r["tok_per_sec"]) for r in full_res]
    bars_t = axes[1].bar(fx, tok_s, width=0.55, color=f_colors, edgecolor="#222")
    axes[1].set_xticks(fx)
    axes[1].set_xticklabels(f_labels, fontsize=8.5)
    axes[1].set_ylabel("Throughput (tokens / sec)")
    axes[1].set_title("Inference Throughput on RX 9060 XT", fontweight="bold")
    axes[1].set_ylim(0, max(tok_s) * 1.15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, tv in zip(bars_t, tok_s):
        axes[1].text(bar.get_x() + bar.get_width() / 2, tv + max(tok_s) * 0.02, f"{tv:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle("Benchmark 1: Bipolar Soft-Reset Pulse vs. Dense MLP (~499K Trainable Params)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "full_attn_param_matched.png", dpi=160)
    plt.close(fig)

    # 2. Cross-Chunk Streaming Comparison
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    s_labels = [lbl for _, _, lbl in STREAM_CONDITIONS]
    s_colors = ["#4c566a", "#7f8c8d", "#1f77b4", "#ff7f0e", "#2ca02c"]
    sx = np.arange(len(stream_res))

    c234_p = [float(r["test_ppl_c234"]) for r in stream_res]
    bnd_p = [float(r["test_ppl_boundary"]) for r in stream_res]

    bars_c = axes[0].bar(sx, c234_p, width=0.58, color=s_colors, edgecolor="#222")
    axes[0].set_xticks(sx)
    axes[0].set_xticklabels(s_labels, fontsize=7.8)
    axes[0].set_ylabel("Test Perplexity (Chunks 2–4)")
    axes[0].set_title("Streaming Chunks 2–4 PPL (KV Reset)", fontweight="bold")
    axes[0].set_ylim(min(c234_p) * 0.85, max(c234_p) * 1.12)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_c, c234_p):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + max(c234_p) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    bars_b = axes[1].bar(sx, bnd_p, width=0.58, color=s_colors, edgecolor="#222")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(s_labels, fontsize=7.8)
    axes[1].set_ylabel("Test Perplexity (First 16 Tokens Post-Reset)")
    axes[1].set_title("Boundary-16 Recovery PPL", fontweight="bold")
    axes[1].set_ylim(min(bnd_p) * 0.85, max(bnd_p) * 1.12)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars_b, bnd_p):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(bnd_p) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Right panel: Causal state-reset ablation for pulse models
    pulse_stream = [r for r in stream_res if r["test_ppl_c234_reset"] is not None]
    p_lbls = [str(r["label"]).replace("Stream ", "") for r in pulse_stream]
    px = np.arange(len(pulse_stream))
    pers_v = [float(r["test_ppl_boundary"]) for r in pulse_stream]
    rst_v = [float(r["test_ppl_boundary_reset"]) for r in pulse_stream]
    axes[2].bar(px - 0.18, pers_v, width=0.35, color="#1f77b4", edgecolor="#222", label="Persistent State")
    axes[2].bar(px + 0.18, rst_v, width=0.35, color="#bf616a", edgecolor="#222", label="State Reset at Boundary")
    axes[2].set_xticks(px)
    axes[2].set_xticklabels(p_lbls, fontsize=8.2)
    axes[2].set_ylabel("Boundary-16 Test PPL")
    axes[2].set_title("Causal Ablation: Carried State vs. Wiped", fontweight="bold")
    axes[2].set_ylim(min(pers_v + rst_v) * 0.85, max(pers_v + rst_v) * 1.12)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8)
    for xi, (pv, rv) in enumerate(zip(pers_v, rst_v)):
        axes[2].text(xi - 0.18, pv + 0.8, f"{pv:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        axes[2].text(xi + 0.18, rv + 0.8, f"{rv:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    fig.suptitle("Benchmark 2: Cross-Chunk Streaming Memory (4x64 Tokens, KV Cache Reset Each Chunk)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "streaming_cross_chunk.png", dpi=160)
    plt.close(fig)

    # 3. Diagnostics: Streaming training curves + Bipolar (+/-) firing & sparsity
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    for r, col in zip(stream_res[1:], s_colors[1:]):
        curve = r["train_curve"]  # type: ignore[index]
        axes[0].plot(curve["steps"], curve["losses"], marker="o", markersize=3, linewidth=1.9, color=col, label=r["label"])
    axes[0].set_xlabel("Optimizer Step (300 steps)")
    axes[0].set_ylabel("Cross-Entropy Loss (4-chunk BPTT)")
    axes[0].set_title("Streaming Training Loss Curves", fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    pulse_all = [r for r in full_res if r["pulse_stats"] is not None] + [
        r for r in stream_res if r["pulse_stats"] is not None
    ]
    names_p = [str(r["label"]) for r in pulse_all]
    pos_r = [float(r["pulse_stats"]["pos_fire_rate"]) * 100.0 for r in pulse_all]  # type: ignore[index]
    neg_r = [float(r["pulse_stats"]["neg_fire_rate"]) * 100.0 for r in pulse_all]  # type: ignore[index]
    sp_r = [float(r["pulse_stats"]["sparsity"]) * 100.0 for r in pulse_all]  # type: ignore[index]
    kx = np.arange(len(pulse_all))
    axes[1].bar(kx, pos_r, width=0.55, color="#1f77b4", edgecolor="#222", label="+ Spike (%)")
    axes[1].bar(kx, neg_r, width=0.55, bottom=pos_r, color="#d62728", edgecolor="#222", label="- Spike (%)")
    axes[1].bar(kx, sp_r, width=0.55, bottom=np.array(pos_r) + np.array(neg_r), color="#d8dee9", edgecolor="#222", label="Silent (%)")
    axes[1].set_xticks(kx)
    axes[1].set_xticklabels(names_p, fontsize=7.5, rotation=18, ha="right")
    axes[1].set_ylabel("Tick Distribution (%)")
    axes[1].set_title("Bipolar Firing (+ / -) vs. Event Sparsity", fontweight="bold")
    axes[1].set_ylim(0, 108)
    axes[1].legend(loc="upper right", fontsize=8)
    for xi, sv in enumerate(sp_r):
        axes[1].text(xi, 101.5, f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "bipolar_diagnostics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required; refusing CPU fallback.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    os.environ.setdefault("HF_HOME", "/data/huggingface_cache")

    out_dir = Path(__file__).resolve().parent / "results_bipolar"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    full_results = [
        run_experiment(cname, mode, label, False, train_batch_indices, chunks, tokenizer, device)
        for cname, mode, label in FULL_CONDITIONS
    ]
    stream_results = [
        run_experiment(cname, mode, label, True, train_batch_indices, chunks, tokenizer, device)
        for cname, mode, label in STREAM_CONDITIONS
    ]

    make_plots(full_results, stream_results, out_dir)

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seq_len": SEQ_LEN,
        "chunk_len": CHUNK_LEN,
        "train_steps": TRAIN_STEPS,
        "tokens_trained": TRAIN_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN,
        "full_attention": {str(r["name"]): r for r in full_results},
        "streaming_4x64": {str(r["name"]): r for r in stream_results},
    }
    with (out_dir / "summary_bipolar.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Benchmark 1: Parameter-Matched Full Attention (T=256, 300 steps) ===")
    print(f"{'Condition':<32} | {'TrainP':>7} | {'ValPPL':>7} | {'TestPPL':>7} | {'Spars%':>6} | {'Tok/s':>6} | {'Train(s)':>8}")
    print("-" * 88)
    for r in full_results:
        ps = r["pulse_stats"]
        sp = f"{float(ps['sparsity']) * 100:5.1f}%" if ps is not None else "     -"  # type: ignore[index]
        print(
            f"{str(r['name']):<32} | {int(r['trainable_params']):7d} | {float(r['val_ppl']):7.2f} | "
            f"{float(r['test_ppl']):7.2f} | {sp:>6} | {float(r['tok_per_sec']):6.0f} | {float(r['train_time_sec']):8.1f}"
        )

    print("\n=== Benchmark 2: Cross-Chunk Streaming (4x64, KV Cache Reset Each Chunk) ===")
    print(f"{'Condition':<34} | {'TrainP':>7} | {'C2-4PPL':>7} | {'Bnd16':>6} | {'RstBnd':>6} | {'Gain':>6} | {'Spars%':>6} | {'Tok/s':>6}")
    print("-" * 97)
    for r in stream_results:
        ps = r["pulse_stats"]
        sp = f"{float(ps['sparsity']) * 100:5.1f}%" if ps is not None else "     -"  # type: ignore[index]
        rst = f"{float(r['test_ppl_boundary_reset']):6.2f}" if r["test_ppl_boundary_reset"] is not None else "     -"
        gn = f"{float(r['memory_gain_boundary_ppl']):+6.2f}" if r["memory_gain_boundary_ppl"] is not None else "     -"
        print(
            f"{str(r['name']):<34} | {int(r['trainable_params']):7d} | {float(r['test_ppl_c234']):7.2f} | "
            f"{float(r['test_ppl_boundary']):6.2f} | {rst} | {gn} | {sp:>6} | {float(r['tok_per_sec']):6.0f}"
        )


if __name__ == "__main__":
    main()
