# Cross-Model KV-Cache Transfer Experiments

This note summarizes how I transferred KV caches between related models, trained lightweight adapters, and evaluated quality and latency.

## Core idea

Instead of making the smaller/final model prefill the whole context, I:

1. Ran the source model on the prompt or audio prefix.
2. Captured its per-layer key/value tensors.
3. Converted them into the target model's KV geometry with a learned adapter.
4. Injected the converted cache into the frozen target model.
5. Generated normally with the target model and compared against native target prefill.

The model weights remained frozen. Only the cache adapter was trained.

## Experiment 1: Ultravox 70B → 8B

### Setup

- Source: Ultravox Llama 3.3 70B, NF4
- Target: frozen Ultravox 8B, BF16
- Data: VoiceBench OpenBookQA audio
- Hardware: 2× NVIDIA H100 80 GB
- Training: 320 audio prefixes
- Validation: indices 320–383
- Sealed test: indices 384–454, 71 examples

### Adapter training

For every target layer:

1. Selected the two nearest source layers by normalized model depth.
2. RoPE-normalized the captured caches into content space.
3. Standardized the source features.
4. Fit independent ridge regressions for every target K/V head.
5. Used ridge regularization `lambda = 10`.
6. Refit using NF4 source activations because a BF16-trained adapter did not transfer correctly to NF4 activations.

For deployment, I packed the centered affine transformations into a GPU-resident kernel. Only the 64 selected source layers were transferred between GPUs.

### Results

| Path | Accuracy | TTFT | Decode TPS | Audio + 128 tokens |
|---|---:|---:|---:|---:|
| Native 8B | 49/71, 69.0% | 44.2 ms | 63.82 | 2.035 s |
| Mapped 70B → 8B | **58/71, 81.7%** | 229.9 ms | 59.64 | 2.380 s |
| Native 70B | 64/71, 90.1% | 169.6 ms | 14.63 | 8.853 s |

The mapped path gained **12.7 accuracy points** over native 8B, retained **90.6% of 70B accuracy**, and was **3.72× faster than native 70B** for the complete response. It was not faster than native 8B.

### What worked

- Quantization-aware adapter training
- Per-head K/V mapping
- Normalized-depth layer matching
- GPU-resident, centered packed mapping
- Keeping both models resident and transferring caches directly in memory

### What failed

- Applying a BF16-trained adapter to NF4 caches: validation accuracy fell to **46.9%**.
- Nearest-layer copying without training: **0%** accuracy.
- A nonlinear reconstruction residual slightly improved cache MSE but reduced task accuracy.
- 70B→1B and 8B→1B direct mappings lost too much quality.

## Experiment 2: Minitron 4B → Llama 3.1 8B

### Setup

- Source: NVIDIA Llama 3.1 Minitron 4B Width Base
- Target: frozen Llama 3.1 8B
- Final evaluation: 64 untouched WikiText-103 prompts
- Adapter screen: 20 configurations, followed by three-seed confirmation

### Adapter training

Because the models have compatible KV geometry, direct cache copying was the strongest base. I trained a small correction network on top:

- Base: direct KV transfer
- Adapter: rank-8 linear residual
- Features: directly transferred cache
- Learning rate: `1e-3` with cosine decay
- KV-MSE warm-up: 20 steps
- Selected checkpoint: step 120
- Residual scale: `0.75`

The training objective optimized target continuation behavior, measured with forced-token KL and top-1 agreement. Ridge-only mapping was tested but performed worse than direct copying.

### Results

| Method | KL32 ↓ | Top-1 agreement ↑ |
|---|---:|---:|
| Native Llama prefill | 0 | 100% |
| Direct KV transfer | 0.20051 | 81.84% |
| Direct + rank-8 residual | **0.18138** | **82.52%** |
| Ridge-only | 0.37489 | 75.10% |

The residual reduced KL by **9.54%** relative to direct transfer and won on 54/64 prompts.

| 8K-context path | TTFT | Speedup vs native |
|---|---:|---:|
| Native Llama prefill | 302.69 ms | 1.00× |
| Learned transfer, source cache resident | 38.25 ms | **7.91×** |
| Learned transfer, including Minitron prefill | 241.56 ms | **1.25×** |

### Important limitation

The Llama result measured forced continuation KL and token agreement, not validated free-generation or downstream task quality. Minitron is also a pruned/distilled derivative of the Llama 3.1 lineage, so this does not prove transfer between unrelated models.

## Main lessons

1. Preserve compatible cache structure whenever possible. Direct transfer plus a small residual beat generic ridge mapping for Minitron→Llama.
2. Train against behavioral outputs, not cache MSE alone.
3. Match the adapter's training precision and quantization to deployment.
4. Measure TTFT, total latency, decode TPS, and task quality separately.
5. Large→small transfer is most useful as a quality/latency tradeoff or when the source prefill is already available or amortized.
