# Qwen3-4B → 32B mapped-cache speculative decoding

## Result

On eight fresh approximately 7.9K-token FineWeb-Edu prompts, with 256 generated tokens, one excluded warmup, and three measured repetitions, the 4B-draft mapped method reached **39.11 effective tokens/s** and **6.546 s** median end-to-end latency. Native 32B BF16 reached 23.69 tokens/s and 10.805 s, while native 4B reached 51.94 tokens/s and 4.929 s.

Prompt-paired medians show that mapped 4B→32B was **1.624× faster than native 32B** (95% prompt-bootstrap CI [1.525, 1.699]) and reduced TTFT **3.647×**, from 1.137 s to 0.312 s. It remained slower than native 4B: the native-4B/mapped total-latency ratio was 0.741× (CI [0.695, 0.777]). All three arms produced deterministic token arrays across repetitions.

| Arm | Median TTFT | Median total | Effective TPS | Target NLL |
|---|---:|---:|---:|---:|
| Native 4B | 212.8 ms | 4,929.1 ms | 51.94 | 0.5504 |
| Mapped 4B→32B | 312.0 ms | 6,546.3 ms | 39.11 | 0.2578 |
| Native 32B BF16 | 1,137.3 ms | 10,805.4 ms | 23.69 | 0.3491 |

The mapped verifier accepted 5,772/5,985 proposals (**96.44%**). This is agreement with the approximate mapped-cache verifier, not native-32B acceptance.

![End-to-end throughput](figures/figure1_throughput.svg)

*Figure 1. Median request-level throughput over 24 runs per arm. Mapped inference uses two H100s; each native baseline uses one.*

![Paired latency ratios](figures/figure2_paired_latency.svg)

*Figure 2. Ratios from per-prompt median latency. Values above one favor mapped inference. Mapped beat native 32B on all eight prompts and lost to native 4B on all eight.*

![Frozen task accuracy](figures/figure3_task_accuracy.svg)

*Figure 3. Accuracy on 64 frozen HellaSwag and 64 frozen PIQA examples. The mapped cache did not preserve native 4B or native 32B task accuracy.*

## What changed

The confirmed policy uses:

1. Qwen3-4B on GPU 0 to prefill the prompt and draft tokens.
2. Direct normalized-depth nearest-layer copy of the 4B KV cache into target-shaped Qwen3-32B BF16 cache tensors on GPU 1.
3. No learned mapper coefficients and no target suffix recomputation.
4. Adaptive proposal blocks beginning at 8 tokens and growing to at most 32 after full acceptance.
5. Known-mismatch bypass and bonus-token commits.
6. The approximate mapped 32B state as verifier. There is no separate native-32B revalidation pass.

The main mechanism was **draft-size alignment**, not a better learned cache map. On the same eight prompts in a one-repetition matched scale control, mapped 4B was 1.391× faster than mapped 8B (95% prompt-bootstrap CI [1.168, 1.641]), lowered TTFT 1.270×, and raised mapped-verifier acceptance from 73.35% to 96.44%. The smaller draft was both cheaper and, on these prompts, more compatible with the approximate verifier trajectory.

## Quality interpretation

The mapped continuation's target NLL was 0.2578, compared with 0.5504 for native 4B. The paired native-4B-minus-mapped difference was +0.2925 NLL (95% prompt-bootstrap CI [0.1039, 0.4399]), with mapped lower on 7/8 prompts. Relative to native 32B's own continuation, the mean difference favored mapped by 0.0913, but its CI crossed zero [-0.0598, 0.2499].

This NLL result is **not evidence that mapped output is better than native 32B**. Each arm generated different text, and easier-to-predict text can receive lower target NLL. It is a target-model likelihood proxy only.

The public 128-case multiple-choice acceptance test gives the opposite quality signal. Predictions maximize unnormalized full-choice log likelihood, so the HellaSwag values are not canonical length-normalized `acc_norm` scores:

| Arm | HellaSwag (64) | PIQA (64) | Overall (128) |
|---|---:|---:|---:|
| Native 4B | 54.69% | 79.69% | **67.19%** |
| Mapped 4B→32B cache | 43.75% | 78.13% | **60.94%** |
| Native 32B BF16 | 65.63% | 84.38% | **75.00%** |

Mapped accuracy was **6.25 percentage points below native 4B** and **14.06 points below native 32B**. The losses were concentrated in HellaSwag. Thus the lower NLL did not translate to higher task accuracy, and the stated goal of retaining a quality upgrade was **not met** by this 4B direct-copy policy.

## Critical fidelity limitation

Mapped output matched native 4B in **0/24 runs** and native 32B in **0/24 runs**. The common prefix was zero tokens for both references. It is not native-32B-authoritative. Therefore, this is a successful **approximate speed point**, but it is not exact speculative decoding, does not preserve native-32B behavior, and did not improve frozen-task accuracy over native 4B.

The result is viable only where approximate generation is acceptable. For applications requiring exact native-32B semantics, the mapped cache must remain proposal-only and a native target state must revalidate committed tokens. That exact path still loses the desired prefill advantage.

## Experimental design

- Models: pinned Qwen3-4B and Qwen3-32B BF16 checkpoints.
- Hardware: two H100 80GB GPUs for mapped inference.
- Prompts: eight unique long prompts from 69 FineWeb-Edu source documents at offsets 90,000–90,068.
- Prompt lengths: 7,888–7,900 tokens.
- Continuation: 256 greedy tokens per request.
- Timing: one excluded warmup and three repetitions, fixed arm order.
- Statistics: each prompt's three timing repetitions are reduced to a median; ratios use geometric means; 10,000 fixed-seed nonparametric prompt bootstrap resamples.
- Reproducibility: `analyze.py` reads only retained JSON artifacts. `make_figures.py` uses only `summary-v2.json` and writes exactly three dependency-free SVGs.

## Reproduction

From this directory, regenerate source/command provenance first, then the aggregate and figures:

```bash
python3 make_provenance.py
python3 analyze.py
python3 make_figures.py
python3 validate.py
```

Expected outputs are `summary-v2.json` and exactly three 900×520 white-background SVG files in `figures/`.

## Caveats

1. Eight prompts from one domain are insufficient for a broad quality claim.
2. Repetitions establish timing stability, not additional independent quality samples, because greedy outputs were deterministic.
3. Arms ran sequentially in fixed order. Prompt pairing cannot remove ordering, thermal, or clock effects.
4. Mapped inference uses two GPUs versus one GPU for each native baseline.
5. Direct mapping is nearest-layer KV copy. The passed mapper path and mapping alpha are inert metadata in this mode.
6. Proposal acceptance measures mapped-verifier agreement, not native-32B agreement.
7. NLL scores different free-running continuations and is not a human preference, factuality, safety, or task-success metric.
8. The frozen task test covers only HellaSwag and PIQA. Its 128 examples are stronger evidence than NLL but still do not represent all downstream quality.
9. Exact native-32B output fidelity is zero on this sample.

See `summary-v2.json` for all per-prompt ratios, bootstrap intervals, exactness counts, definitions, input paths, byte sizes, and SHA-256 checksums.
