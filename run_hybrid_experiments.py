"""Benchmark SmolLM2-135M with interleaved, parallel, all-to-all, and all-layer pulse layers."""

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


MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
WIKITEXT_DIR = Path(
    "/data/huggingface_cache/hub/datasets--Salesforce--wikitext/snapshots/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1"
)

SEQ_LEN = 256
TRAIN_STEPS = 180
BATCH_SIZE = 4
GRAD_ACCUM = 2
LR = 2e-3
WARMUP_STEPS = 15
EVAL_CHUNKS = 64

CONDITIONS: list[tuple[str, str]] = [
    ("baseline_frozen", "Frozen Base\n(SmolLM2-135M)"),
    ("control_dense_mlp", "Dense MLP\nControl (3x)"),
    ("hybrid_interleaved_sparse", "Interleaved\nSparse (3x)"),
    ("hybrid_parallel_stream", "Parallel\nStream (256n)"),
    ("hybrid_all_to_all_neurons", "All-to-All\nNeurons (3x)"),
    ("hybrid_all_layer_hub", "All-Layer\nHub (30->1)"),
]

PROMPTS = [
    "The discovery of electricity changed modern society because",
    "In a small neural network, timing delays allow",
]


def _load_wikitext_texts(split_name: str) -> list[str]:
    parquet_map = {
        "train": WIKITEXT_DIR / "train-00000-of-00001.parquet",
        "validation": WIKITEXT_DIR / "validation-00000-of-00001.parquet",
        "test": WIKITEXT_DIR / "test-00000-of-00001.parquet",
    }
    pq_path = parquet_map[split_name]
    if pq_path.exists():
        import pyarrow.parquet as pq

        table = pq.read_table(pq_path, columns=["text"])
        return [t for t in table["text"].to_pylist() if t and t.strip()]

    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name)
    return [row["text"] for row in ds if row["text"] and row["text"].strip()]


def build_token_chunks(tokenizer, seq_len: int = SEQ_LEN) -> dict[str, torch.Tensor]:
    """Tokenize WikiText-2 splits into fixed contiguous chunks of shape (N, seq_len)."""
    chunks: dict[str, torch.Tensor] = {}
    eos_id = tokenizer.eos_token_id
    for split in ("train", "validation", "test"):
        texts = _load_wikitext_texts(split)
        all_ids: list[int] = []
        for line in texts:
            ids = tokenizer.encode(line, add_special_tokens=False)
            if ids:
                all_ids.extend(ids)
                if eos_id is not None:
                    all_ids.append(eos_id)
        n_full = len(all_ids) // seq_len
        arr = torch.tensor(all_ids[: n_full * seq_len], dtype=torch.long).view(n_full, seq_len)
        if split in ("validation", "test"):
            arr = arr[:EVAL_CHUNKS]
        chunks[split] = arr
    return chunks


def _compute_nll_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )


@torch.no_grad()
def evaluate_split(
    model: HybridPulseLLM,
    chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
    fast_stdp: bool = False,
    collect_stats: bool = False,
) -> tuple[float, dict[str, float] | None]:
    """Compute exact token-level perplexity on a fixed chunk tensor."""
    model.eval()
    model.set_fast_stdp(fast_stdp)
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
        out = model(batch)
        loss = _compute_nll_loss(out.logits, batch)
        n_tok = int(batch.size(0) * (batch.size(1) - 1))
        total_nll += float(loss.item()) * n_tok
        total_tokens += n_tok
        if collect_stats:
            for st in model.get_last_stats():
                for k, v in st.items():
                    stats_accum[k].append(float(v))

    model.set_fast_stdp(False)
    model.set_collect_stats(False)
    ppl = math.exp(total_nll / max(total_tokens, 1))

    if collect_stats and stats_accum["fire_rate"]:
        mean_stats = {k: float(np.mean(vs)) for k, vs in stats_accum.items()}
        return ppl, mean_stats
    return ppl, None


@torch.no_grad()
def benchmark_latency(
    model: HybridPulseLLM,
    sample_seq: torch.Tensor,
    device: torch.device,
    warmup: int = 5,
    iters: int = 20,
) -> tuple[float, float]:
    """Measure batch=1 seq_len=256 forward latency (ms/seq and tok/s)."""
    model.eval()
    model.set_fast_stdp(False)
    model.set_collect_stats(False)
    x = sample_seq[:1].to(device)

    for _ in range(warmup):
        _ = model(x)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    ms_per_seq = (elapsed / iters) * 1000.0
    tok_per_sec = (iters * x.size(1)) / elapsed
    return float(ms_per_seq), float(tok_per_sec)


@torch.no_grad()
def generate_samples(
    model: HybridPulseLLM,
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 40,
) -> list[dict[str, str]]:
    """Generate short greedy completions to verify coherent language behavior."""
    model.eval()
    model.set_fast_stdp(False)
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
        completion = tokenizer.decode(
            gen_ids[0][enc["input_ids"].size(1) :], skip_special_tokens=True
        )
        outputs.append({"prompt": prompt, "completion": completion.strip()})
    return outputs


def _lr_lambda(step: int) -> float:
    if step < WARMUP_STEPS:
        return float(step + 1) / float(max(WARMUP_STEPS, 1))
    progress = float(step - WARMUP_STEPS) / float(max(TRAIN_STEPS - WARMUP_STEPS, 1))
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_one_condition(
    mode: str,
    label: str,
    train_batch_indices: list[torch.Tensor],
    chunks: dict[str, torch.Tensor],
    tokenizer,
    device: torch.device,
) -> dict[str, object]:
    """Load fresh SmolLM2-135M, graft mode, train (if trainable), and evaluate."""
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats(device)

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
    ).to(device)
    model = HybridPulseLLM(base_model, mode=mode, seed=42).to(device)
    trainable_params = model.trainable_parameter_count()
    total_params = sum(p.numel() for p in model.parameters())

    train_steps_logged: list[int] = []
    train_losses_logged: list[float] = []
    train_time_sec = 0.0

    if trainable_params > 0:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        model.train()
        model.set_fast_stdp(False)
        model.set_collect_stats(False)

        t0 = time.perf_counter()
        running_loss = 0.0
        for step in range(TRAIN_STEPS):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(GRAD_ACCUM):
                idx = train_batch_indices[step * GRAD_ACCUM + micro]
                batch = chunks["train"][idx].to(device, non_blocking=True)
                out = model(batch)
                loss = _compute_nll_loss(out.logits, batch) / GRAD_ACCUM
                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += step_loss

            if step == 0 or (step + 1) % 15 == 0:
                denom = 1.0 if step == 0 else (14.0 if step == 14 else 15.0)
                train_steps_logged.append(step + 1)
                train_losses_logged.append(running_loss / denom)
                running_loss = 0.0
        torch.cuda.synchronize()
        train_time_sec = time.perf_counter() - t0

    val_ppl, _ = evaluate_split(model, chunks["validation"], device)
    test_ppl, pulse_stats = evaluate_split(
        model,
        chunks["test"],
        device,
        collect_stats=(len(model.pulse_layers) > 0),
    )

    test_ppl_fast_stdp = None
    if len(model.pulse_layers) > 0:
        test_ppl_fast_stdp, _ = evaluate_split(
            model, chunks["test"], device, fast_stdp=True, collect_stats=False
        )

    ms_per_seq, tok_per_sec = benchmark_latency(model, chunks["test"], device)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    samples = generate_samples(model, tokenizer, device)

    layer_mix_weights = None
    if model.layer_mix_logits is not None:
        layer_mix_weights = F.softmax(model.layer_mix_logits.detach().float(), dim=0).cpu().tolist()

    result: dict[str, object] = {
        "mode": mode,
        "label": label.replace("\n", " "),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "val_ppl": float(val_ppl),
        "test_ppl": float(test_ppl),
        "test_ppl_fast_stdp": float(test_ppl_fast_stdp) if test_ppl_fast_stdp is not None else None,
        "ms_per_seq": ms_per_seq,
        "tok_per_sec": tok_per_sec,
        "peak_vram_mb": peak_vram_mb,
        "train_time_sec": float(train_time_sec),
        "train_curve": {
            "steps": train_steps_logged,
            "losses": train_losses_logged,
        },
        "pulse_stats": pulse_stats,
        "layer_mix_weights": layer_mix_weights,
        "samples": samples,
    }

    model.remove_hooks()
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def make_plots(results: list[dict[str, object]], out_dir: Path) -> None:
    """Render 3 diagnostic PNG plots in `results/`."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    short_labels = [lbl for _, lbl in CONDITIONS]
    colors = ["#4c566a", "#7f8c8d", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    base_test_ppl = float(results[0]["test_ppl"])

    # 1. Perplexity & Latency
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    x = np.arange(len(results))
    test_ppls = [float(r["test_ppl"]) for r in results]
    val_ppls = [float(r["val_ppl"]) for r in results]
    delta_ppls = [p - base_test_ppl for p in test_ppls]
    tok_s = [float(r["tok_per_sec"]) for r in results]

    w = 0.36
    axes[0].bar(x - w / 2, val_ppls, width=w, color="#a3be8c", edgecolor="#222", linewidth=0.6, label="Val PPL")
    axes[0].bar(x + w / 2, test_ppls, width=w, color=colors, edgecolor="#222", linewidth=0.6, label="Test PPL")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8)
    axes[0].set_ylabel("Perplexity (lower is better)")
    axes[0].set_title("Validation & Test Perplexity", fontweight="bold")
    ymin = min(val_ppls + test_ppls) * 0.94
    ymax = max(val_ppls + test_ppls) * 1.04
    axes[0].set_ylim(ymin, ymax)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)
    for xi, tp in zip(x, test_ppls):
        axes[0].text(xi + w / 2, tp + (ymax - ymin) * 0.015, f"{tp:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    bars_d = axes[1].bar(x, delta_ppls, color=colors, width=0.58, edgecolor="#222", linewidth=0.6)
    axes[1].axhline(0.0, color="#222", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8)
    axes[1].set_ylabel("Δ Test PPL vs. Frozen Base")
    axes[1].set_title("Test Perplexity Change (Δ PPL)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, dv in zip(bars_d, delta_ppls):
        offset = -0.08 if dv < 0 else 0.04
        va = "top" if dv < 0 else "bottom"
        axes[1].text(bar.get_x() + bar.get_width() / 2, dv + offset, f"{dv:+.2f}", ha="center", va=va, fontsize=8, fontweight="bold")

    bars_t = axes[2].bar(x, tok_s, color=colors, width=0.58, edgecolor="#222", linewidth=0.6)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_labels, fontsize=8)
    axes[2].set_ylabel("Throughput (tokens / sec, batch=1)")
    axes[2].set_title("Inference Throughput on RX 9060 XT", fontweight="bold")
    axes[2].set_ylim(0, max(tok_s) * 1.16)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, tv in zip(bars_t, tok_s):
        axes[2].text(bar.get_x() + bar.get_width() / 2, tv + max(tok_s) * 0.02, f"{tv:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle("SmolLM2-135M Hybrid Numerical-Pulse Integration — Perplexity & Speed", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "perplexity_and_latency.png", dpi=160)
    plt.close(fig)

    # 2. Training curves
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for r, col in zip(results[1:], colors[1:]):
        curve = r["train_curve"]  # type: ignore[index]
        ax.plot(curve["steps"], curve["losses"], marker="o", markersize=3.5, linewidth=2.0, color=col, label=r["label"])
    ax.set_xlabel("Optimizer Step (WikiText-2, 2048 tokens/step)")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss Across Grafted Architectures (Frozen Base = 135M)", fontweight="bold")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    # 3. Pulse diagnostics
    pulse_res = [r for r in results if r["pulse_stats"] is not None]
    p_labels = [lbl for (m, lbl), r in zip(CONDITIONS, results) if r["pulse_stats"] is not None]
    p_colors = [c for c, r in zip(colors, results) if r["pulse_stats"] is not None]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))
    px = np.arange(len(pulse_res))

    e_rates = [float(r["pulse_stats"]["e_fire_rate"]) * 100.0 for r in pulse_res]  # type: ignore[index]
    i_rates = [float(r["pulse_stats"]["i_fire_rate"]) * 100.0 for r in pulse_res]  # type: ignore[index]
    sparsities = [float(r["pulse_stats"]["sparsity"]) * 100.0 for r in pulse_res]  # type: ignore[index]
    rel_norms = [float(r["pulse_stats"]["rel_delta_norm"]) * 100.0 for r in pulse_res]  # type: ignore[index]

    axes[0].bar(px - 0.18, e_rates, width=0.36, color="#1f77b4", edgecolor="#222", linewidth=0.6, label="Excitatory (80%)")
    axes[0].bar(px + 0.18, i_rates, width=0.36, color="#d62728", edgecolor="#222", linewidth=0.6, label="Inhibitory (20%)")
    axes[0].set_xticks(px)
    axes[0].set_xticklabels(p_labels, fontsize=8)
    axes[0].set_ylabel("Firing Rate (% of ticks)")
    axes[0].set_title("E / I Firing Activity", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    bars_s = axes[1].bar(px, sparsities, width=0.55, color=p_colors, edgecolor="#222", linewidth=0.6)
    axes[1].set_xticks(px)
    axes[1].set_xticklabels(p_labels, fontsize=8)
    axes[1].set_ylabel("Pulse Silence / Sparsity (%)")
    axes[1].set_title("Event Sparsity (% Zero Pulses)", fontweight="bold")
    axes[1].set_ylim(0, 108)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, sv in zip(bars_s, sparsities):
        axes[1].text(bar.get_x() + bar.get_width() / 2, sv + 1.5, f"{sv:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    bars_n = axes[2].bar(px, rel_norms, width=0.55, color=p_colors, edgecolor="#222", linewidth=0.6)
    axes[2].set_xticks(px)
    axes[2].set_xticklabels(p_labels, fontsize=8)
    axes[2].set_ylabel("||delta|| / ||h|| (%)")
    axes[2].set_title("Residual Pulse Contribution", fontweight="bold")
    axes[2].set_ylim(0, max(rel_norms) * 1.22 if max(rel_norms) > 0 else 10.0)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, nv in zip(bars_n, rel_norms):
        axes[2].text(bar.get_x() + bar.get_width() / 2, nv + max(rel_norms) * 0.025, f"{nv:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle("Numerical-Pulse Layer Diagnostics on WikiText-2 Test Split", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "pulse_diagnostics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required for this experiment; refusing CPU fallback.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    os.environ.setdefault("HF_HOME", "/data/huggingface_cache")

    out_dir = Path(__file__).resolve().parent / "results"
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

    results = []
    for mode, label in CONDITIONS:
        res = run_one_condition(
            mode=mode,
            label=label,
            train_batch_indices=train_batch_indices,
            chunks=chunks,
            tokenizer=tokenizer,
            device=device,
        )
        results.append(res)

    make_plots(results, out_dir)

    summary = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "seq_len": SEQ_LEN,
        "train_steps": TRAIN_STEPS,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
        "tokens_trained": TRAIN_STEPS * BATCH_SIZE * GRAD_ACCUM * SEQ_LEN,
        "eval_chunks": EVAL_CHUNKS,
        "conditions": {str(r["mode"]): r for r in results},
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"GPU: {gpu_name} | Base: {MODEL_ID} | Train tokens: {summary['tokens_trained']}")
    header = (
        f"{'Condition':<26} | {'TrainP':>8} | {'ValPPL':>7} | {'TestPPL':>7} | "
        f"{'FastSTDP':>8} | {'Spars%':>6} | {'Tok/s':>6} | {'VRAM(MB)':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        fst = f"{float(r['test_ppl_fast_stdp']):8.2f}" if r["test_ppl_fast_stdp"] is not None else "       -"
        ps = r["pulse_stats"]
        sp = f"{float(ps['sparsity']) * 100:5.1f}%" if ps is not None else "     -"  # type: ignore[index]
        print(
            f"{str(r['mode']):<26} | {int(r['trainable_params']):8d} | "
            f"{float(r['val_ppl']):7.2f} | {float(r['test_ppl']):7.2f} | "
            f"{fst} | {sp:>6} | {float(r['tok_per_sec']):6.0f} | {float(r['peak_vram_mb']):8.0f}"
        )


if __name__ == "__main__":
    main()
