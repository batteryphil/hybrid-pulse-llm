"""100% Pure Biological Numerical-Pulse LM vs. Iso-Parameter Tiny Transformer benchmark.

Trains three matched ~6M-body-param from-scratch language models on the exact same
2,000 batches (80% TinyStories + 20% WikiText-2, ~8.2M tokens total on RX 9060 XT):
  1. `pure_pulse_connectome_lm`: 8L Pure StableBipolarLIF + all-to-all cross-layer connectome
  2. `pure_pulse_isolated_lm`: 8L Pure StableBipolarLIF, NO cross-layer connectome (iso-param)
  3. `tiny_transformer_gpt`: 8L Weight-Tied RoPE Attention + SwiGLU matched to exact body params

Evaluates held-out TinyStories val PPL, WikiText-2 test PPL, side-by-side generated
stories (saved to `samples.md`), context-length throughput scaling (T=128..1024),
and 8x8 connectome + firing-raster neuro-anatomy.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from datasets import load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from pure_pulse_lm import (
    PurePulseLM,
    build_iso_tiny_transformer,
    generate_transformer_text,
    transformer_body_parameter_count,
)
from run_feedback_experiment import prepare_training_data
from run_smartness_benchmark import MODEL_ID


PURE_CONDITIONS: list[dict[str, Any]] = [
    {
        "name": "pure_pulse_connectome_lm",
        "label": "100% Pure Biological Connectome LM (0 Attention)",
        "kind": "pulse_connectome",
    },
    {
        "name": "pure_pulse_isolated_lm",
        "label": "100% Pure Biological Isolated LM (No Cross-Layer)",
        "kind": "pulse_isolated",
    },
    {
        "name": "tiny_transformer_gpt",
        "label": "Iso-Param Tiny Transformer (RoPE Attention + SwiGLU)",
        "kind": "transformer",
    },
]

STORY_PROMPTS: list[str] = [
    "Once upon a time, there was a little",
    "One sunny morning, Lily found a shiny key",
    "Tom wanted to build a rocket out of",
    "The scientist looked at the glowing crystal and",
]


def _prepare_tinystories_chunks(tokenizer, seq_len: int = 256) -> dict[str, torch.Tensor]:
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    def _pack(split: str, max_stories: int, max_chunks: int) -> torch.Tensor:
        ds = load_dataset("roneneldan/TinyStories", split=split)
        buf: list[int] = []
        need_tokens = max_chunks * seq_len
        for idx, row in enumerate(ds):
            if idx >= max_stories or len(buf) >= need_tokens:
                break
            txt = str(row["text"]).strip()
            if not txt:
                continue
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            buf.append(int(eos))
        n_c = len(buf) // seq_len
        n_c = min(n_c, max_chunks)
        arr = torch.tensor(buf[: n_c * seq_len], dtype=torch.long).view(n_c, seq_len)
        return arr

    ts_train = _pack("train", max_stories=45000, max_chunks=40000)
    ts_val = _pack("validation", max_stories=2500, max_chunks=300)
    return {"train": ts_train, "val": ts_val}


def _cosine_warmup_lambda(max_steps: int, warmup: int = 100, min_lr_ratio: float = 0.10):
    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, max_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_fn


def _build_pure_model(
    kind: str,
    vocab_size: int,
    target_body_params: int | None,
    device: torch.device,
) -> tuple[Any, int, int]:
    if kind == "pulse_connectome":
        m = PurePulseLM(
            vocab_size=vocab_size,
            d_model=256,
            num_layers=8,
            n_temporal_groups=2,
            n_inter_groups=4,
            group_size=128,
            use_connectome=True,
            seed=42,
            use_triton=True,
        ).to(device)
        return m, m.body_parameter_count(), m.total_parameter_count()

    if kind == "pulse_isolated":
        m = PurePulseLM(
            vocab_size=vocab_size,
            d_model=256,
            num_layers=8,
            n_temporal_groups=2,
            n_inter_groups=7,
            group_size=128,
            use_connectome=False,
            seed=42,
            use_triton=True,
        ).to(device)
        return m, m.body_parameter_count(), m.total_parameter_count()

    if kind == "transformer":
        assert target_body_params is not None
        m_tf = build_iso_tiny_transformer(
            vocab_size=vocab_size,
            target_body_params=target_body_params,
            d_model=256,
            num_layers=8,
            num_heads=8,
            num_kv_heads=4,
            max_position_embeddings=1024,
        ).to(device)
        body = transformer_body_parameter_count(m_tf)
        tot = sum({id(p): p.numel() for p in m_tf.parameters()}.values())
        return m_tf, body, tot

    raise ValueError(f"Unknown kind={kind!r}")


@torch.no_grad()
def _eval_chunks_ppl(
    model: Any,
    chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> float:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for start in range(0, chunks.size(0), batch_size):
        batch = chunks[start : start + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(batch).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_targets = batch[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_targets.view(-1),
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_tok += int(shift_targets.numel())
    return float(math.exp(min(20.0, total_nll / max(total_tok, 1))))


@torch.no_grad()
def _benchmark_ctx_throughput(
    model: Any,
    vocab_size: int,
    device: torch.device,
    seq_lens: tuple[int, ...] = (128, 256, 512, 1024),
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for t_len in seq_lens:
        batch = torch.randint(0, vocab_size, (4, t_len), dtype=torch.long, device=device)
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = max(time.perf_counter() - t0, 1e-6)
        out[str(t_len)] = float((iters * 4 * t_len) / dt)
    return out


def _train_or_load_pure(
    spec: dict[str, Any],
    ckpt_dir: Path,
    vocab_size: int,
    target_body_params: int | None,
    ts_chunks: dict[str, torch.Tensor],
    wiki_chunks: dict[str, torch.Tensor],
    batch_schedule: list[tuple[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    ckpt_path = ckpt_dir / f"{cname}.pt"
    if ckpt_path.exists() and not args.force_retrain:
        print(f"Loading cached pure LM checkpoint {ckpt_path}...", flush=True)
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)

    torch.manual_seed(args.seed)
    model, body_params, total_params = _build_pure_model(
        spec["kind"], vocab_size, target_body_params, device
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    ts_p0 = _eval_chunks_ppl(model, ts_chunks["val"], device, batch_size=args.batch_size)
    wiki_p0 = _eval_chunks_ppl(model, wiki_chunks["test"], device, batch_size=args.batch_size)
    curve: list[dict[str, Any]] = [{"step": 0, "ts_val_ppl": ts_p0, "wiki_test_ppl": wiki_p0}]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _cosine_warmup_lambda(args.steps, warmup=100, min_lr_ratio=0.10)
    )

    print(
        f"\n=== Training {cname} ({spec['label']}) | body={body_params:,} | total={total_params:,} "
        f"| init TinyStories/Wiki PPL={ts_p0:.1f}/{wiki_p0:.1f} ===",
        flush=True,
    )
    t0 = time.time()
    best_ts_ppl = ts_p0
    best_step = 0

    def _get_state() -> dict[str, Any]:
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    best_state = _get_state()

    grad_accum = max(1, int(getattr(args, "grad_accum", 1)))
    for step_idx in range(args.steps):
        model.train()
        optimizer.zero_grad()
        train_loss_val = 0.0
        for micro in range(grad_accum):
            src, idx = batch_schedule[step_idx * grad_accum + micro]
            pool = ts_chunks["train"] if src == "ts" else wiki_chunks["train"]
            batch = pool[idx].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(batch).logits
                sl = logits[:, :-1, :].contiguous().float()
                tg = batch[:, 1:].contiguous()
                loss = F.cross_entropy(sl.view(-1, sl.shape[-1]), tg.view(-1))
                loss = loss / float(grad_accum)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {cname} step {step_idx + 1}: {loss.item()}")
            loss.backward()
            train_loss_val += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        done = step_idx + 1
        if done % args.eval_every == 0 or done == args.steps:
            ts_ppl = _eval_chunks_ppl(model, ts_chunks["val"], device, batch_size=args.batch_size)
            wiki_ppl = _eval_chunks_ppl(model, wiki_chunks["test"], device, batch_size=args.batch_size)
            curve.append({"step": done, "ts_val_ppl": ts_ppl, "wiki_test_ppl": wiki_ppl})
            if ts_ppl < best_ts_ppl:
                best_ts_ppl = ts_ppl
                best_step = done
                best_state = _get_state()
            print(
                f"  [{cname}] step {done:4d}/{args.steps} | train_loss={train_loss_val:.4f} "
                f"| TS_val_ppl={ts_ppl:.2f} | Wiki_test_ppl={wiki_ppl:.2f} "
                f"| best_TS={best_ts_ppl:.2f}@{best_step} | {time.time() - t0:.1f}s",
                flush=True,
            )

    elapsed = time.time() - t0
    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if torch.cuda.is_available()
        else 0.0
    )

    payload = {
        "name": cname,
        "kind": spec["kind"],
        "label": spec["label"],
        "body_params": int(body_params),
        "total_params": int(total_params),
        "best_step": int(best_step),
        "best_ts_val_ppl": float(best_ts_ppl),
        "curve": curve,
        "train_time_sec": float(elapsed),
        "peak_vram_mb": float(peak_vram),
        "state_dict": best_state,
    }
    torch.save(payload, ckpt_path)

    del optimizer, scheduler, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return torch.load(ckpt_path, map_location="cpu", weights_only=True)


def _evaluate_pure(
    spec: dict[str, Any],
    ckpt_data: dict[str, Any],
    vocab_size: int,
    target_body_params: int | None,
    ts_chunks: dict[str, torch.Tensor],
    wiki_chunks: dict[str, torch.Tensor],
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cname = spec["name"]
    model, body_params, total_params = _build_pure_model(
        spec["kind"], vocab_size, target_body_params, device
    )
    model.load_state_dict({k: v.to(device) for k, v in ckpt_data["state_dict"].items()}, strict=True)
    model.eval()

    ts_val_ppl = _eval_chunks_ppl(model, ts_chunks["val"], device, batch_size=args.batch_size)
    wiki_test_ppl = _eval_chunks_ppl(model, wiki_chunks["test"], device, batch_size=args.batch_size)
    toks_by_ctx = _benchmark_ctx_throughput(model, vocab_size, device)

    gen_samples: list[dict[str, str]] = []
    torch.manual_seed(99)
    for pr in STORY_PROMPTS:
        if spec["kind"] == "transformer":
            greedy = generate_transformer_text(model, tokenizer, pr, max_new_tokens=72, temperature=0.0)
            sampled = generate_transformer_text(model, tokenizer, pr, max_new_tokens=72, temperature=0.7, top_p=0.9)
        else:
            greedy = model.generate_text(tokenizer, pr, max_new_tokens=72, temperature=0.0)
            sampled = model.generate_text(tokenizer, pr, max_new_tokens=72, temperature=0.7, top_p=0.9)
        gen_samples.append({"prompt": pr, "greedy": greedy, "sampled": sampled})

    bio_stats: dict[str, Any] | None = None
    if spec["kind"] != "transformer":
        sample_ids = ts_chunks["val"][:4].to(device)
        with torch.no_grad():
            out_bio = model(sample_ids, return_stats=True, return_rasters=True)
        layer_st = model.get_last_stats()
        bio_stats = {
            "mean_sparsity": float(np.mean([s["sparsity"] for s in layer_st])),
            "mean_e_fire": float(np.mean([s["e_fire_rate"] for s in layer_st])),
            "mean_i_fire": float(np.mean([s["i_fire_rate"] for s in layer_st])),
            "per_layer_stats": layer_st,
            "layer_raster_32": out_bio.layer_rasters[:, :32].cpu().tolist(),
            "connectome_blocks": model.analyze_connectome_blocks(),
        }

    entry: dict[str, Any] = {
        "name": cname,
        "kind": spec["kind"],
        "label": spec["label"],
        "body_params": int(body_params),
        "total_params": int(total_params),
        "best_step": int(ckpt_data.get("best_step", 0)),
        "ts_val_ppl": float(ts_val_ppl),
        "wiki_test_ppl": float(wiki_test_ppl),
        "curve": ckpt_data.get("curve", []),
        "train_time_sec": float(ckpt_data.get("train_time_sec", 0.0)),
        "peak_vram_mb": float(ckpt_data.get("peak_vram_mb", 0.0)),
        "tok_per_sec_by_ctx": toks_by_ctx,
        "samples": gen_samples,
        "bio_stats": bio_stats,
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    spar_str = f" | sparsity={bio_stats['mean_sparsity']*100:.1f}%" if bio_stats else ""
    print(
        f"-> {cname}: body={body_params:,} | TS_val_ppl={ts_val_ppl:.2f} | Wiki_test_ppl={wiki_test_ppl:.2f}"
        f"{spar_str} | tok/s@256={toks_by_ctx['256']:.0f} tok/s@1024={toks_by_ctx['1024']:.0f}",
        flush=True,
    )
    return entry


def make_pure_pulse_plots(results: dict[str, Any], out_dir: Path) -> None:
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
        "pure_pulse_connectome_lm": "#d62728",
        "pure_pulse_isolated_lm": "#2ca02c",
        "tiny_transformer_gpt": "#1f77b4",
    }
    shorts = {
        "pure_pulse_connectome_lm": "Pure Bio Connectome (0 Attn)",
        "pure_pulse_isolated_lm": "Pure Bio Isolated (No Cross)",
        "tiny_transformer_gpt": "Iso Tiny Transformer",
    }

    # --- Plot 1: Validation PPL Curves & Final PPL ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))
    ax_ts, ax_wk, ax_bar = axes
    for cname, cond in results["conditions"].items():
        st = [pt["step"] for pt in cond["curve"] if pt["step"] >= 250]
        ts_v = [pt["ts_val_ppl"] for pt in cond["curve"] if pt["step"] >= 250]
        wk_v = [pt["wiki_test_ppl"] for pt in cond["curve"] if pt["step"] >= 250]
        ax_ts.plot(st, ts_v, "-o", color=cols[cname], linewidth=2.0, markersize=4.5, label=shorts[cname])
        ax_wk.plot(st, wk_v, "-o", color=cols[cname], linewidth=2.0, markersize=4.5, label=shorts[cname])
    ax_ts.set_xlabel("Training Step (from 250)")
    ax_ts.set_ylabel("TinyStories Val PPL (lower = better)")
    ax_ts.set_title("TinyStories Validation Convergence")
    ax_ts.legend(loc="upper right", framealpha=0.92)

    ax_wk.set_xlabel("Training Step (from 250)")
    ax_wk.set_ylabel("WikiText-2 Test PPL (lower = better)")
    ax_wk.set_title("WikiText-2 Test Convergence")
    ax_wk.legend(loc="upper right", framealpha=0.92)

    names = list(results["conditions"].keys())
    bx = np.arange(2)
    w = 0.24
    max_b = 0.0
    for i, cname in enumerate(names):
        cond = results["conditions"][cname]
        vals = [cond["ts_val_ppl"], cond["wiki_test_ppl"]]
        max_b = max(max_b, max(vals))
        bars = ax_bar.bar(bx + (i - 1) * w, vals, width=w, color=cols[cname], alpha=0.88, label=shorts[cname])
        ax_bar.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax_bar.set_xticks(bx)
    ax_bar.set_xticklabels(["TinyStories Val PPL", "WikiText-2 Test PPL"])
    ax_bar.set_ylabel("Final Perplexity (lower = better)")
    ax_bar.set_ylim(0, max_b * 1.24)
    ax_bar.set_title("Final Best Perplexity Comparison")
    ax_bar.legend(loc="upper left", fontsize=8, framealpha=0.92)

    fig.suptitle("100% Pure Biological Pulse LM (Zero Attention/MLP) vs. Iso-Param Tiny Transformer", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "pure_pulse_vs_transformer_ppl.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: Pure Biological Brain Anatomy ---
    conn_c = results["conditions"].get("pure_pulse_connectome_lm")
    iso_c = results["conditions"].get("pure_pulse_isolated_lm")
    if conn_c and conn_c.get("bio_stats"):
        fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))
        mat = np.asarray(conn_c["bio_stats"]["connectome_blocks"]["layer_abs_matrix"], dtype=np.float64) * 1e3
        im0 = axes[0].imshow(mat, cmap="magma", origin="lower", vmin=0.0, vmax=max(float(np.max(mat)), 1e-6))
        axes[0].set_xlabel("Source Layer (0..7)")
        axes[0].set_ylabel("Destination Layer (0..7)")
        axes[0].set_title("Learned 8×8 Connectome |W| (×1e-3)\n(Bottom-Up Cross-Layer Highway)")
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        rast = np.asarray(conn_c["bio_stats"]["layer_raster_32"], dtype=np.float64)
        im1 = axes[1].imshow(rast, cmap="viridis", origin="lower", aspect="auto")
        axes[1].set_xlabel("Token Position (0..31)")
        axes[1].set_ylabel("Biological Layer (0..7)")
        axes[1].set_title("Pure Connectome Firing Raster\n(First 32 Validation Tokens)")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        lx = np.arange(len(conn_c["bio_stats"]["per_layer_stats"]))
        sp_c = [s["sparsity"] * 100.0 for s in conn_c["bio_stats"]["per_layer_stats"]]
        ef_c = [s["e_fire_rate"] * 100.0 for s in conn_c["bio_stats"]["per_layer_stats"]]
        if_c = [s["i_fire_rate"] * 100.0 for s in conn_c["bio_stats"]["per_layer_stats"]]
        axes[2].plot(lx, sp_c, "-o", color="#d62728", linewidth=2.0, label="Connectome Silence %")
        axes[2].plot(lx, ef_c, "--^", color="#ff7f0e", linewidth=1.5, label="Excitatory Fire %")
        axes[2].plot(lx, if_c, ":v", color="#9467bd", linewidth=1.6, label="Inhibitory Fire %")
        if iso_c and iso_c.get("bio_stats"):
            sp_i = [s["sparsity"] * 100.0 for s in iso_c["bio_stats"]["per_layer_stats"]]
            axes[2].plot(lx, sp_i, "-s", color="#2ca02c", linewidth=1.8, alpha=0.85, label="Isolated Silence %")
        axes[2].set_xlabel("Layer Index (0..7)")
        axes[2].set_ylabel("Percentage (%)")
        axes[2].set_title("Per-Layer Silence & E/I Balance")
        axes[2].legend(loc="best", fontsize=8, framealpha=0.92)

        fig.suptitle("100% Pure Biological Pulse LM: Emergent Connectome, Firing Raster & E/I Sparsity", fontsize=12.5, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_dir / "pure_pulse_brain_anatomy.png", dpi=160)
        plt.close(fig)

    # --- Plot 3: Context-Length Scaling & Body Param / Speed Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    ax_ctx, ax_par = axes
    ctxs = ["128", "256", "512", "1024"]
    cx = [128, 256, 512, 1024]
    for cname, cond in results["conditions"].items():
        spds = [cond["tok_per_sec_by_ctx"][c] / 1000.0 for c in ctxs]
        ax_ctx.plot(cx, spds, "-o", color=cols[cname], linewidth=2.2, markersize=6, label=shorts[cname])
    ax_ctx.set_xticks(cx)
    ax_ctx.set_xlabel("Sequence Context Length T")
    ax_ctx.set_ylabel("Inference Speed (k tokens/sec)")
    ax_ctx.set_title("Inference Throughput Scaling (T = 128..1024)")
    ax_ctx.legend(loc="best", framealpha=0.92)

    px = np.arange(len(results["conditions"]))
    b_m = [results["conditions"][c]["body_params"] / 1e6 for c in results["conditions"]]
    bars = ax_par.bar(px, b_m, width=0.52, color=[cols[c] for c in results["conditions"]], alpha=0.88)
    ax_par.bar_label(bars, fmt="%.2fM", padding=4, fontsize=9, fontweight="bold")
    ax_par.set_xticks(px)
    ax_par.set_xticklabels([shorts[c] for c in results["conditions"]], rotation=12, ha="right")
    ax_par.set_ylabel("Non-Embedding Body Params (Millions)")
    ax_par.set_ylim(0, max(b_m) * 1.25)
    ax_par.set_title("Exact Iso-Body-Parameter Control Verification")

    fig.suptitle("Efficiency & Parameter Parity: O(T) Biological LIF vs. Transformer", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "pure_pulse_summary_bars.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="100% Pure Biological Pulse LM benchmark")
    parser.add_argument("--ckpt-dir", default=os.environ.get("HYBRID_PULSE_CKPT_DIR", "checkpoints"))
    parser.add_argument("--out-dir", default="results_pure_pulse")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=808)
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
    print(f"Running 100% Pure Biological Pulse LM Benchmark on {device} ({gpu_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    vocab_size = int(tokenizer.vocab_size)

    _, wiki_chunks, _, _ = prepare_training_data(tokenizer)
    ts_chunks = _prepare_tinystories_chunks(tokenizer, seq_len=args.seq_len)

    rng = torch.Generator().manual_seed(args.seed)
    grad_accum = max(1, int(args.grad_accum))
    batch_schedule: list[tuple[str, torch.Tensor]] = []
    for s in range(args.steps):
        for _ in range(grad_accum):
            if s % 5 == 4:
                idx = torch.randint(0, wiki_chunks["train"].size(0), (args.batch_size,), generator=rng)
                batch_schedule.append(("wiki", idx))
            else:
                idx = torch.randint(0, ts_chunks["train"].size(0), (args.batch_size,), generator=rng)
                batch_schedule.append(("ts", idx))

    results: dict[str, Any] = {
        "tokenizer_id": MODEL_ID,
        "vocab_size": vocab_size,
        "gpu_name": gpu_name,
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(grad_accum),
        "seq_len": int(args.seq_len),
        "tokens_trained": int(args.steps * args.batch_size * grad_accum * args.seq_len),
        "conditions": {},
    }

    target_body_params: int | None = None
    for spec in PURE_CONDITIONS:
        ckpt_data = _train_or_load_pure(
            spec,
            ckpt_dir,
            vocab_size,
            target_body_params,
            ts_chunks,
            wiki_chunks,
            batch_schedule,
            args,
            device,
        )
        if spec["name"] == "pure_pulse_connectome_lm":
            target_body_params = int(ckpt_data["body_params"])
        entry = _evaluate_pure(
            spec,
            ckpt_data,
            vocab_size,
            target_body_params,
            ts_chunks,
            wiki_chunks,
            tokenizer,
            args,
            device,
        )
        results["conditions"][spec["name"]] = entry

    make_pure_pulse_plots(results, out_dir)
    (out_dir / "summary_pure_pulse.json").write_text(json.dumps(results, indent=2))

    # Write verbatim generated text samples to samples.md
    lines = ["# 100% Pure Biological Numerical-Pulse LM — Generated Text Samples\n"]
    for p_idx, prompt in enumerate(STORY_PROMPTS):
        lines.append(f"## Prompt {p_idx + 1}: `{prompt}`\n")
        for cname, cond in results["conditions"].items():
            sm = cond["samples"][p_idx]
            lines.append(f"- **{cond['label']}**")
            lines.append(f"  - Greedy: `{sm['greedy'].strip()}`")
            lines.append(f"  - Sampled (`T=0.7, p=0.9`): `{sm['sampled'].strip()}`")
        lines.append("")
    (out_dir / "samples.md").write_text("\n".join(lines))
    print(f"\nSaved Pure Biological Pulse LM results, samples, and plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
