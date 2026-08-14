# Can One Transformer Borrow Another's Memory?

*What a controlled toy experiment teaches us about transferring KV caches between related language models.*

Every time a decoder-only language model reads a prompt, it performs a substantial amount of work before generating the first new token. Part of that work is saved in the **key-value cache**, or KV cache. The cache lets each subsequent token attend to the prompt without running the entire prompt through the model again.

That raises an appealing systems question:

> If one model has already processed a prompt, can a related model reuse its KV cache instead of repeating the prefill?

If the answer were yes, a serving system might process a long prefix with a smaller model and hand the resulting cache to a larger model for generation. But a KV cache is not a model-independent memory. Its tensors are coordinates inside one checkpoint's learned representation space. Even models with identical cache shapes can assign different meanings to those coordinates.

We built a small, deterministic experiment to separate what is possible in principle from what still fails in practice. The result is encouraging but bounded: a learned affine map recovered much of the target model's behavior, while deeper nonlinear representation drift imposed a clear ceiling. A small amount of selective target recomputation removed that ceiling in the toy setting.

## The controlled setup

The experiment uses two four-layer decoder-only transformers with the same architecture:

| Component | Setting |
|---|---:|
| Vocabulary | 97 tokens |
| Hidden dimension | 24 |
| Attention heads | 3 |
| Head dimension | 8 |
| Transformer layers | 4 |
| MLP hidden dimension | 48 |

These are randomly initialized toy models, not pretrained language models. The source checkpoint is initialized with seed 17. The target begins as a copy and is then perturbed:

```text
W_target = W_source + αE
```

The token embeddings and layer 0 remain exactly shared. Layers 1 through 3 and the language-model head change. This construction gives us both a positive control, where cache reuse should be exact, and a progressively incompatible region, where transfer must do real work.

The default run uses `α = 0.12`, 192 random training prompts, and 48 disjoint held-out prompts. A broader sweep evaluates five perturbation strengths across ten seeds, for 50 runs in total.

## What is actually being transferred?

At every transformer layer, the KV cache stores a key tensor and a value tensor for each prefix position:

```text
cache[layer] = (K, V)
```

Keys determine which earlier positions receive attention. Values determine what information is retrieved from those positions. If either is expressed in the wrong model's basis, the target model can attend to the wrong places or retrieve the wrong content.

The simplest baseline is **raw transfer**:

1. Run the prefix through the source model.
2. Insert the source KV cache directly into the target model.
3. Ask the target to decode the next token.

The learned alternative fits a separate affine map for keys and values at every layer:

```text
canonical target key ≈ canonical source key × A_key + b_key
target value          ≈ source value          × A_value + b_value
```

There is one positional complication. The stored keys have already received rotary positional encoding, or RoPE. Fitting one global map directly to those rotated keys would mix representation conversion with a different rotation at every token position. The experiment therefore:

1. removes RoPE from each source key;
2. applies the learned affine map in the canonical, position-independent basis;
3. restores RoPE at the original position.

Values are not rotated, so their map is applied directly. The maps are fitted only on the 192 training prompts, then evaluated on the 48 held-out prompts.

## First result: mapping helps, substantially

![Four-panel graph of toy KV-cache transfer performance](../results/toy_kv_transfer_figures/toy_kv_transfer_performance.png)

*[Open the vector figure](../results/toy_kv_transfer_figures/toy_kv_transfer_performance.svg) or [inspect the 50-run sweep data](../results/toy_kv_transfer_figures/toy_kv_transfer_sweep.csv).*

In the default run, raw transfer and mapped transfer are compared against the target model's own full-prefill result:

| Held-out measurement | Raw source cache | Mapped cache |
|---|---:|---:|
| Changed-layer cache error | 0.1748 | **0.0674** |
| Target-logit error | 0.1478 | **0.0537** |
| Target top-1 agreement | 79.2% (38/48) | **97.9% (47/48)** |

Here, cache and logit errors are relative L2 errors. “Top-1 agreement” means agreement with the target model's own next-token choice, not agreement with a human label.

The four panels tell different parts of the story:

- **Panel A** shows that layer 0 transfers exactly because it is shared. Mapping also reconstructs layer 1 almost perfectly, then leaves growing residual error in layers 2 and 3.
- **Panel B** shows that mapping remains useful as the target moves farther from the source, but absolute quality declines. At `α = 0.12`, ten-seed mean agreement rises from 81.7% to 92.7%. At `α = 1.0`, mapping still beats raw transfer, but mean agreement is only 57.7%.
- **Panel C** shows a 61.4% reduction in aggregate cache error and a 63.7% reduction in target-logit error for the default run.
- **Panel D** shows why continuous logit error matters. Better logits usually preserve the selected token, but top-1 agreement is a coarse and noisy measure near decision boundaries.

The sweep gives the first important boundary condition: **relative improvement is not enough**. A method can be much better than raw transfer and still be too inaccurate to use. Any production acceptance test would need absolute quality thresholds as well as a latency win.

## Why layer 1 is deceptively easy

The near-perfect layer-1 result is not magic, and it is not strong evidence for arbitrary model pairs.

Because the embeddings and layer 0 are shared, both models feed the same hidden state, `H`, into layer 1. Before RoPE:

```text
K_source = H Wk_source
K_target = H Wk_target
```

In this toy architecture, the projection matrices are square. If `Wk_source` is invertible, an exact linear map exists:

```text
K_target = K_source (Wk_source)⁻¹ Wk_target
```

The same argument applies to values. Layer 1 is therefore a construction control: identical inputs plus square linear projections make exact mapping possible.

That guarantee disappears at deeper layers. After the changed layer-1 attention and MLP blocks run, the source and target residual streams are no longer the same. The mapper is no longer translating two projections of a shared hidden state. It is trying to bridge two hidden states that have already followed different nonlinear trajectories.

## Second result: the ceiling is representation drift

![Four-panel diagnosis of deeper-layer KV divergence](../results/toy_layer_divergence_analysis/layer_divergence_analysis.png)

*[Open the vector figure](../results/toy_layer_divergence_analysis/layer_divergence_analysis.svg) or [read the full diagnostic analysis](../results/toy_layer_divergence_analysis/README.md).*

Tracing the two models layer by layer reveals where the residual error comes from:

| Layer | Input hidden difference | After attention | After MLP |
|---:|---:|---:|---:|
| 0, shared | 0.00% | 0.00% | 0.00% |
| 1 | 0.00% | 10.92% | 13.43% |
| 2 | 13.77% | 17.34% | 18.37% |
| 3 | 18.63% | 21.28% | 22.09% |

Layer 1 begins with identical inputs, but its changed attention and MLP immediately create a 13.43% hidden-state difference. Later layers inherit and amplify that divergence.

Several checks point to a **representation ceiling**, rather than ordinary regression failure:

- The best affine hidden-state maps leave 8.58% error at layer 2 and 12.12% at layer 3, close to the residual errors of the KV maps themselves.
- Training and held-out errors are similar, which argues against simple overfitting.
- Sweeping the ridge penalty from 0 through 10 does not improve the result.
- Applying the target's exact K/V projections to the wrong source hidden states still leaves substantial error.

The affine cache maps compensate for some mismatch, but they cannot undo all of the information changed by softmax attention, GELU, RMS normalization, and residual mixing.

A causal cache intervention sharpens the diagnosis. Starting from the mapped cache, replacing only layer 2 or only layer 3 with the real target cache improves the target logits. Replacing both imperfect layers makes the decode numerically almost exact. Layer 3 has the largest individual effect on logit fidelity.

That experiment localizes the damage, but copying an oracle target cache is not a serving strategy. The target cache depends on the actual prompt and must be computed at runtime.

## Third result: partial recomputation closes the gap

The shared lower layer gives us a more practical option. Instead of mapping every changed layer, we can resume target-side prefix computation from the last exact shared boundary.

Two hybrid paths were tested:

- **L2 anchor:** run target layer 1 over the saved shared-boundary hidden states, compute exact layer-2 K/V, and retain the mapped layer-3 cache.
- **L3 anchor:** run target layers 1 and 2, then compute exact layer-3 K/V. This reconstructs target-compatible caches for all changed layers without completing a full target prefill.

![Four-panel ten-seed validation of selective target-cache recomputation](../results/toy_fix_validation/fix_validation.png)

*[Open the vector figure](../results/toy_fix_validation/fix_validation.svg) or [inspect the complete validation report](../results/toy_fix_validation/README.md).*

Across ten seeds and 480 held-out comparisons per variant:

| Method | Mean logit error | Mean target top-1 agreement |
|---|---:|---:|
| Raw source cache | 13.96% | 81.67% |
| Affine mapped cache | 5.20% | 92.71% |
| Recompute through L2 | **4.09%** | **95.21%** |
| Recompute through L3 | **0.00000142%** | **100%** |
| Full target cache | effectively zero | 100% |

The L2 anchor improves continuous logit error on all ten seeds, though top-1 agreement regresses by one prompt on one seed. The L3 anchor reaches 100% agreement on all 480 held-out cases and drives the residual logit error nearly to zero.

This makes the engineering tradeoff explicit:

- Pure mapping performs the least target-side prefix work, but accepts approximation error.
- An intermediate anchor spends more target compute to improve quality.
- A late anchor approaches target-faithful behavior, but gives up more of the hoped-for prefill savings.

The quality result is strong for this controlled setup. The economic result is still unknown because the experiment does not benchmark wall-clock latency, cache transfer, kernel overhead, or distributed communication.

## What the toy scenario establishes

The experiment provides a useful mechanism test:

1. Cached one-token decoding matches a full forward pass within the same checkpoint.
2. Byte-identical lower layers produce exactly reusable cache tensors.
3. Matching tensor shapes do not make changed-layer caches compatible.
4. A learned affine map can substantially improve held-out cache transfer between deliberately related models.
5. Deeper nonlinear representation drift creates a measurable ceiling for layer-local affine maps.
6. Selective target recomputation from an exact shared boundary can trade compute for fidelity.

It does **not** show that arbitrary models can exchange KV caches. The setup is unusually favorable: the models share a token-ID space, architecture, embeddings, and a full lower layer; the changed checkpoint is a controlled perturbation of the source; and the attention projections are square rather than reduced as in grouped-query or multi-query attention.

The test also covers only one-token continuation. During a long autoregressive rollout, small errors can compound as each generated token contributes new state. Production models would add further constraints around quantization, cache layout, sharding, bandwidth, and positional-encoding compatibility.

## The broader lesson

A KV cache is best understood not as portable text memory, but as **checkpoint-specific intermediate state**. Transferring it requires more than matching dimensions. It requires aligning the internal representation used by the model that created the cache with the representation expected by the model consuming it.

In the toy scenario, affine alignment works where the models still share the same underlying hidden state. It becomes approximate once nonlinear computation sends their residual streams in different directions. The most reliable fix is not an ever more elaborate matrix fitted at the end. It is to identify an exact shared boundary, map where the relationship is simple, and recompute where the target's own nonlinear representation matters.

That suggests a practical research direction for real model pairs: treat cache transfer as a spectrum between reuse and recomputation, then search for the point that satisfies both a quality threshold and a latency budget.

## Reproduce and inspect

Run the base toy probe:

```bash
PYTHONPATH=research uv run --project research/kv-transfer \
  python -m router.research.kv_transfer
```

Regenerate the performance graph and its source data:

```bash
uv run --project research/kv-transfer \
  python results/toy_kv_transfer_figures/generate.py
```

Regenerate the diagnostic and selective-recomputation analyses:

```bash
uv run --project research/kv-transfer \
  python results/toy_layer_divergence_analysis/generate.py

uv run --project research/kv-transfer \
  python results/toy_fix_validation/generate.py
```

Further reading:

- [Exact toy experiment math and procedure](toy-kv-transfer-math.md)
- [Base implementation](../research/router/research/kv_transfer.py)
- [Performance graph package](../results/toy_kv_transfer_figures/README.md)
- [Layer-divergence diagnosis](../results/toy_layer_divergence_analysis/README.md)
- [Ten-seed fix validation](../results/toy_fix_validation/README.md)
