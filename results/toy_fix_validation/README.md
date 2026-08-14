# Ten-seed validation of selective target-cache recomputation

![Ten-seed fix validation](fix_validation.png)

## What was changed

The original affine mapper remains unchanged. Two executable hybrid paths were added and rerun:

1. **L2 anchor:** start from the exact shared layer-0 boundary, run target layer 1 over the prefix, compute exact target layer-2 K/V, and retain the mapped layer-3 cache.
2. **L3 anchor:** start from the same boundary, run target layers 1 and 2 over the prefix, and compute exact target layer-3 K/V. This produces exact target caches for all changed layers without running layer 3's prefix attention/MLP or LM head.

These are real target-prefix computations, not oracle cache splices.

## Rerun protocol

- Seeds: `17..26`
- Perturbation: `α=0.12`
- Training prompts: 192 per seed
- Disjoint held-out prompts: 48 per seed
- Total held-out comparisons: 480 per variant

## Aggregate results

| Variant | Mean logit error | Ten-seed range | Mean top-1 | Top-1 range |
|---|---:|---:|---:|---:|
| Raw source cache | 13.96% | 11.39–18.14% | 81.67% | 77.08–93.75% |
| Affine mapped cache | 5.20% | 4.46–6.36% | 92.71% | 81.25–100% |
| **Recompute through L2** | **4.09%** | 3.53–5.24% | **95.21%** | 89.58–100% |
| **Recompute through L3** | **1.42e-6%** | 2.11e-7–9.94e-6% | **100%** | 100–100% |
| Full target cache | 4.52e-14% | 4.05e-14–4.95e-14% | 100% | 100–100% |

## Did the fixes hold up?

### L2 anchor

- Reduced continuous target-logit error by an average **21.32% relative to mapping**.
- Improved continuous logit error on **10/10 seeds**.
- Raised mean top-1 agreement by **2.50 percentage points**.
- Discrete agreement improved on 7 seeds, tied on 2, and regressed by one prompt on 1 seed.

The L2 anchor is a real but moderate improvement. It is not a guarantee of monotonic top-1 behavior because argmax is noisy near token-decision boundaries.

### L3 anchor

- Reduced mapped logit error by effectively **100%** on **10/10 seeds**.
- Reached **100% top-1 agreement on every seed**.
- Mean residual relative logit error was only `1.42e-8` (`1.42e-6%`).

The L3 anchor is the high-fidelity fix for this toy architecture. Because the embedding and layer 0 are exactly shared, running target layers 1 and 2 reconstructs the exact hidden state entering layer 3. Exact target K/V projections then make the entire prefix cache target-compatible.

## Which fix should be used?

| Goal | Recommended path | Reason |
|---|---|---|
| Lowest target-side work | Affine mapping | No target prefix blocks are recomputed, but mean agreement is only 92.71%. |
| Better quality with partial recompute | L2 anchor | Continuous error improves on every seed, but one seed had a one-token top-1 regression. |
| Target-faithful behavior | **L3 anchor** | 100% agreement across all 480 held-out cases and near-zero logit error. |

The L3 anchor is the clear correctness winner. Its economic value still needs a latency benchmark: it runs two of the three changed target blocks over the prefix, then only the layer-3 K/V projections. It should save less work than pure mapping but more than a complete target prefill. This experiment validates quality, not speed.

## Reading the graph

- **A:** Agreement for every seed. The L3 anchor remains at 100%; L2 generally improves mapping but has one small discrete regression.
- **B:** Continuous logit error for every seed. Both fixes improve every seed, with L3 becoming nearly exact.
- **C:** Mean and full ten-seed range. This shows the result is not driven by seed 17.
- **D:** Per-seed relative improvement over the affine mapper. Every observation is above zero for both fixes.

## Reproduce

```bash
uv run --project research/kv-transfer python results/toy_fix_validation/generate.py

# Isolated output package
uv run --project research/kv-transfer python results/toy_fix_validation/generate.py \
  --output-dir /path/to/output
```

## Artifacts

- `fix_validation_by_seed.csv`: all 50 seed/variant rows
- `fix_validation_summary.json`: aggregate metrics and improvement counts
- `fix_validation.png`: rendered graph
- `fix_validation.svg`: vector graph
- `generate.py`: deterministic public generator
