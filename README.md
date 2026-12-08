# Hybrid Numerical-Pulse LLM (`hybrid-pulse-llm`)

Experiments grafting **Triton-fused Numerical-Pulse Leaky Integrate-and-Fire (LIF) + Multi-Delay + Dale's-Law 80/20 Excitatory/Inhibitory** layers into a frozen tiny LLM (`HuggingFaceTB/SmolLM2-135M`).

Instead of binary `0/1` spikes, each firing neuron emits a **continuous graded numerical pulse** (`0` inside the deadzone, signed magnitude when thresholded), combined with causal 4-tap input/recurrent delays, sparse 15% vs. 100% all-to-all connectivity, and custom **Triton forward + backward kernels** verified on AMD ROCm (RX 9060 XT).

---

## Key Verified Results (AMD Radeon RX 9060 XT, ROCm 7.2)

### 1. Triton Kernel Speedup (`128` neurons, `T=256`)
- **Inference forward (`B=1, T=256`):** `77.16 ms` (Python loop) → **`0.63 ms`** (**122.5× speedup**)
- **Training forward + backward (`B=4, T=256`):** `225.03 ms` → **`3.01 ms`** (**74.7× speedup**)

![Triton Speedup & Full Attention](results_fused/speedup_and_full_attn.png)

### 2. Converged 1,200-Step Intelligence Benchmarks (`~499K` Trainable Params on Frozen `SmolLM2-135M`)
All trainable adapters (`~0.37%` of the 135M model) were trained for `1,200` steps (`2.46M` tokens, 50/50 mix of QA train splits + WikiText-2 train) and evaluated on **6 strictly held-out benchmarks** (`300` items each):

| Condition | Trainable Params | SciQ | ARC-Easy | ARC-Chal | OpenBookQA | PIQA | LAMBADA | **Macro Avg** | WikiText PPL | Pulse Sparsity | Tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_frozen` | 0 | 73.0% | 55.0% | **26.3%** | 34.0% | **67.3%** | 44.3% | 50.00% | 32.14 | — | 8,205 |
| `control_dense_mlp_500k` | 499,827 | **81.3%** | **65.7%** | 23.7% | 36.0% | **67.3%** | **47.3%** | 53.56% | **15.52** | — | 7,990 |
| `sparse_pulse_500k` | 498,243 | 81.0% | 64.7% | 26.0% | **39.0%** | **67.3%** | 46.7% | **54.11%** | 16.48 | **51.3%** | 7,085 |
| `mixed_mlp_and_pulse_500k` | 498,771 | **81.3%** | 65.0% | 24.3% | 35.3% | 67.0% | **47.3%** | 53.39% | 16.13 | 46.6% | 6,841 |

![Held-Out Intelligence Benchmarks](results_smart/intelligence_benchmarks.png)
![Convergence Curves](results_smart/convergence_curves.png)

### 3. Cross-Chunk Streaming Memory (`4 × 64` Tokens, KV Cache Reset Every Chunk)
- Carrying `BipolarPulseLayer` membrane + slow-trace state across 64-token KV-cache resets yielded **`+14.41` PPL** recovery right after chunk boundaries (`67.36` vs. `81.76` when state is wiped) on `stream_bipolar_interleaved_sparse`, while exposing why unbounded soft reset requires hard-reset / bounded `tanh` clamping (implemented in `triton_stable_bipolar_kernel.py`).
- Across all experiments, **15% sparse E/I wiring** matched or outperformed **100% all-to-all** connectivity.

---

## Repository Layout

- `pulse_layers.py`: `NumericalPulseLayer`, `FusedNumericalPulseLayer`, `BipolarPulseLayer`, `StableBipolarPulseLayer`, and `DenseAdapterControl`.
- `triton_pulse_kernel.py`: Fused Triton forward/backward kernels for unipolar full-discharge LIF (`122.5×` inf / `74.7×` train speedup).
- `triton_bipolar_pulse_kernel.py`: Fused Triton forward/backward kernels with carried cross-chunk streaming state (`v`, `m`, `p_hist`).
- `triton_stable_bipolar_kernel.py`: Explosion-proof hard-reset bounded bipolar two-timescale LIF Triton kernels.
- `hybrid_llm.py`: Hook-based `HybridPulseLLM` supporting interleaved (`[7, 15, 23]`), parallel stream (`256n`), all-to-all neurons, all-layer hub (`30 → 1`), and mixed pulse+MLP grafting.
- `run_hybrid_experiments.py`, `run_fused_experiments.py`, `run_streaming_bipolar_experiments.py`, `run_smartness_benchmark.py`: Reproducible benchmark scripts.
- `tests/`: Unit tests for zero-init identity, causality, E/I Dale's-law masks, and Triton vs. PyTorch forward/backward gradient parity.

---

## Quickstart

```bash
pip install -r requirements.txt

# Run CPU unit tests
HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg pytest -v

# Run full GPU tests (includes Triton forward/backward parity)
# On AMD ROCm RDNA4 GPUs, set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 MPLBACKEND=Agg pytest -v

# Run the converged 1,200-step intelligence benchmark
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 MPLBACKEND=Agg python run_smartness_benchmark.py
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
