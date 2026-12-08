# hybrid_pulse_llm

Controlled experiments grafting differentiable **Numerical-Pulse LIF + Multi-Delay + E/I** layers into a frozen `HuggingFaceTB/SmolLM2-135M` language model on ROCm (`torch 2.14.0+rocm7.2`).

## Architectures Compared
1. `baseline_frozen`: Unmodified `SmolLM2-135M` (`0` trainable params).
2. `control_dense_mlp`: Parameter-matched zero-init residual GELU adapters after layers `[7, 15, 23]`.
3. `hybrid_interleaved_sparse`: 3 sparse (15%) `NumericalPulseLayer` (`128` neurons, `4` delays, 80/20 E/I) interleaved after layers `[7, 15, 23]`.
4. `hybrid_parallel_stream`: 1 sparse `256`-neuron `NumericalPulseLayer` running in parallel from token embeddings to final norm.
5. `hybrid_all_to_all_neurons`: 3 all-to-all (100% off-diagonal) `128`-neuron `NumericalPulseLayer` modules after layers `[7, 15, 23]`.
6. `hybrid_all_layer_hub`: 1 global all-to-all `128`-neuron `NumericalPulseLayer` wired to all 30 Transformer layers via learnable softmax mixing.

## Commands

Run CPU unit tests:
```bash
HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg /home/phil/.gemini/antigravity/scratch/venv/bin/python -m pytest -v
```

Run ROCm GPU benchmark (after releasing local GPU server):
```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 HF_HOME=/data/huggingface_cache MPLBACKEND=Agg /home/phil/.gemini/antigravity/scratch/venv/bin/python run_hybrid_experiments.py
```

Run Triton-fused GPU benchmarks (Micro-benchmark + Full Attention + Window-8 Local Attention):
```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 HF_HOME=/data/huggingface_cache MPLBACKEND=Agg /home/phil/.gemini/antigravity/scratch/venv/bin/python run_fused_experiments.py
```

Run Bipolar Soft-Reset + Cross-Chunk Streaming GPU benchmarks:
```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 HF_HOME=/data/huggingface_cache MPLBACKEND=Agg /home/phil/.gemini/antigravity/scratch/venv/bin/python run_streaming_bipolar_experiments.py
```

Run 1,200-step Converged Intelligence Benchmark (SciQ, ARC-E/C, OpenBookQA, PIQA, LAMBADA):
```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 HF_HOME=/data/huggingface_cache MPLBACKEND=Agg /home/phil/.gemini/antigravity/scratch/venv/bin/python run_smartness_benchmark.py
```
