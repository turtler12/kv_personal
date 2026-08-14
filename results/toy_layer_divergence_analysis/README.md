# Exact diagnosis of deeper-layer toy KV divergence

![Layer divergence and intervention analysis](layer_divergence_analysis.png)

## Bottom line

The deeper-layer failure is primarily a **representation problem**, not a lack of training data or a badly chosen ridge penalty.

Layer 1 starts from identical source and target hidden states, so its K/V relationship is exactly linear. The changed layer-1 block then creates a **13.43% hidden-state difference**. That difference grows to **18.37% after layer 2** and **22.09% after layer 3**. An affine map can remove part, but not all, of the nonlinear divergence.

## Where divergence enters

| Layer | Input hidden difference | After attention | After MLP |
|---:|---:|---:|---:|
| 0, shared | 0.00% | 0.00% | 0.00% |
| 1 | 0.00% | 10.92% | 13.43% |
| 2 | 13.77% | 17.34% | 18.37% |
| 3 | 18.63% | 21.28% | 22.09% |

The important observation is layer 1: its **input is identical**, but its changed attention weights immediately create a 10.92% difference, and its changed MLP increases that to 13.43%. The next layers inherit and amplify that different residual stream.

## Why the cache maps cannot fully repair it

| Layer | Best affine hidden-state error | Mapped key error | Mapped value error |
|---:|---:|---:|---:|
| 0 | ~0.00% | ~0.00% | ~0.00% |
| 1 | ~0.00% | ~0.00% | ~0.00% |
| 2 | 8.58% | 8.15% | 8.89% |
| 3 | 12.12% | 11.83% | 11.73% |

The best affine map between source and target hidden states has almost the same residual error as the K/V maps. This identifies the main ceiling: **the deeper target representation is not an affine function of the deeper source representation**.

Using the target's own projection matrices on the wrong source hidden state still gives 13–19% error at layers 2 and 3. The learned cache maps reduce this to 8–12%, showing that they compensate for some representation mismatch, but cannot reverse all information changed by softmax attention, GELU, RMSNorm, and residual mixing.

Training and held-out errors are also close:

| Layer | Key train → test | Value train → test |
|---:|---:|---:|
| 2 | 7.98% → 8.15% | 8.66% → 8.89% |
| 3 | 11.18% → 11.83% | 10.93% → 11.73% |

That small generalization gap argues against ordinary overfitting. Layer 3's design matrix is relatively ill-conditioned (`κ ≈ 5,944`), but a ridge sweep from `0` through `10` did not improve the default result. Logit error was best near zero ridge (`0.05365`) and worsened slightly with stronger regularization. Conditioning is therefore secondary here, not the root cause.

## Which bad cache layers matter to behavior?

We performed diagnostic oracle interventions by replacing selected mapped layers with the real target cache while leaving all other layers mapped.

| Cache supplied to target decoder | Logit error | Top-1 agreement |
|---|---:|---:|
| Raw source cache | 14.78% | 79.2% |
| All mapped | 5.37% | 97.9% |
| Mapped + real target layer 2 | 4.13% | 100.0% |
| Mapped + real target layer 3 | 3.05% | 100.0% |
| Mapped + real target layers 2 and 3 | ~0.00% | 100.0% |
| Full target cache | ~0.00% | 100.0% |

Layer 3 has the largest individual effect on logit fidelity. Replacing both imperfect layers makes the result numerically almost exact because layers 0 and 1 were already mapped almost exactly.

These are causal diagnostic interventions, but they are **not free serving operations**. Producing a real target cache requires target-side prefix computation.

## Can we compute selected target cache layers?

Yes, with an important dependency constraint.

A target cache at layer `l` is generated from the target hidden state entering layer `l`. To obtain that hidden state, target layers below `l` must already have processed the prefix. Therefore, target layers cannot generally be computed independently in arbitrary order.

For this toy model, the exact layer-0 boundary is shared:

```text
shared embedding + layer 0
          ↓ exact boundary hidden state
run target layer 1 block
          ↓
compute exact layer-2 K/V projections
          ↓ optional
run target layer 2 block
          ↓
compute exact layer-3 K/V projections
```

This creates useful hybrid choices:

### Option A: recompute through the layer-2 cache anchor

1. Reuse the exact layer-0 cache and saved layer-0 boundary states.
2. Run the target layer-1 block over the prefix.
3. Compute the target layer-2 K/V projections.
4. Keep the mapped layer-3 cache.

The actual partial-recompute implementation reached **100% top-1**, produced an exactly correct layer-2 anchor cache, and reduced logit error to **4.13%** while retaining the mapped layer-3 cache. This is the most promising lower-compute hybrid, but it must be tested across seeds and rollouts because 48/48 is a noisy discrete result.

### Option B: recompute through the layer-3 cache anchor

1. Run target layers 1 and 2 over the saved exact boundary states.
2. Compute exact layer-3 K/V projections.
3. Continue target decoding.

This was also executed rather than only inferred: the recomputed layer-3 anchor cache had **zero measured cache error**, end-to-end logit error fell to `3.16e-9`, and agreement was **100%**. It constructs exact caches for layers 1–3 without needing to run layer 3's prefix attention/MLP or final LM head. It saves less compute than mapping but is much safer.

### Important clarification

“Hardcoding” a target cache only works for one fixed prefix. KV tensors depend on the actual tokens and positions. For arbitrary user prompts, they must be computed or predicted at runtime.

## Recommended fixes, ranked

### 1. Exact shared-boundary partial target prefill

Use the saved hidden state after the last byte-identical layer, then run only the necessary target suffix. This is the strongest method because it removes divergence rather than approximating it.

### 2. Add a target-side anchor at the first consequential bad layer

The current result suggests anchoring layer 2 is a plausible quality/compute tradeoff. Recompute enough target prefix computation to obtain exact layer-2 K/V, then map only deeper layers. Benchmark actual latency because projection and memory-transfer costs matter.

### 3. Map hidden states with a nonlinear residual adapter

The affine-hidden ceiling is 8.58% at layer 2 and 12.12% at layer 3. A small residual MLP could model:

```text
H_target ≈ H_source A + b + MLP(H_source)
```

Then generate target K/V with the target's real `Wk` and `Wv`. This shares one corrected target representation between keys and values and directly attacks the measured bottleneck. It needs strict held-out and rollout testing because extra capacity can overfit.

### 4. Use multiple source-layer features

Predict each target layer from several source layers rather than only the matching source layer. Earlier source layers may retain information that later source transformations discarded. This is close to the NVIDIA paper's top-k source-layer design.

### 5. Refresh during long generation

Even a good mapped prefix can drift during autoregressive rollout. Periodically recomputing the target suffix from a saved exact/shared boundary can reset accumulated error.

### 6. Do not rely on stronger ridge alone

The tested ridge sweep did not improve this case. Regularization is useful for numerical stability, but it cannot turn a nonlinear representation relationship into a linear one.

## What the evidence supports

The strongest causal interpretation is:

```text
changed layer-1 attention and MLP
→ target and source residual streams diverge
→ deeper K/V tensors depend on different nonlinear representations
→ affine cache maps hit a representation ceiling
→ layer-3 cache error has the largest individual logit impact
```

The best practical response is not to “fix” the cache matrix indefinitely. It is to combine mapping with an **exact target-side anchor or partial target prefill** at the point where representation divergence becomes consequential.

## Public acceptance verification

The documented command was rerun from the repository root:

```bash
uv run --project research/kv-transfer python results/toy_layer_divergence_analysis/generate.py

# Or keep the generated package separate:
uv run --project research/kv-transfer python results/toy_layer_divergence_analysis/generate.py \
  --output-dir /path/to/output
```

Observed acceptance behavior on the generated public `analysis.json`:

- mapped baseline logit error: `0.053650330060`;
- recompute-through-L2 logit error: `0.041276387863`, a **23.06% reduction**, with top-1 agreement non-decreasing from 97.9% to 100%;
- recompute-through-L3 logit error: `3.159e-9`, with 100% top-1 agreement;
- the focused public/integration suite passed **13/13**, including invalid layer ranges, layer counts, hidden shapes, cache lengths, graph formats, and output packaging;
- whole-source Ruff passed.

A broader repository run reached **101 passed and 15 skipped**, but had three failures outside this toy analysis: two real-transfer tests and one missing `safetensors` dependency. Therefore, the toy workflow's acceptance behavior is directly validated, while the repository-wide gate is not clean and CUDA/real-checkpoint generalization remains outside this result.

## Artifacts

- `analysis.json`: full machine-readable results
- `layer_diagnostics.csv`: per-layer causal diagnostics
- `cache_interventions.csv`: oracle layer-replacement results
- `ridge_sweep.csv`: regularization sensitivity results
- `suffix_recomputation.csv`: executed partial target-prefill results
- `layer_divergence_analysis.svg`: vector graph
- `generate.py`: deterministic analysis generator
