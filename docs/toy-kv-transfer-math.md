# Toy KV-Cache Transfer Experiment: Exact Math and Procedure

## 1. The question

There are two related decoder-only transformers:

- **Source model** `S`
- **Target model** `T`

For the same prefix, the source creates cache `Cˢ` and the target creates cache `Cᵗ`. The experiment asks whether we can learn a mapping `F` such that:

```text
F(Cˢ) ≈ Cᵗ
```

Then the target can decode with the mapped source cache instead of recomputing the prefix:

```text
Target full prefill  ≈  Target decode using F(source prefix cache)
```

The map is trained on one set of random prompts and tested on disjoint held-out prompts.

---

## 2. Model configuration

Both models have the same architecture:

```text
Vocabulary size       V = 97
Hidden dimension      d_model = 24
Attention heads       H = 3
Dimension per head    d_head = 24 / 3 = 8
Transformer layers    L = 4
MLP hidden dimension  48
```

The source weights are randomly initialized with seed `17`. A typical matrix is sampled as:

```text
W[i,j] ~ Normal(0,1) / sqrt(input_dimension)
```

The target is constructed by perturbing the source:

```text
W_target = W_source + αE
E[i,j] ~ Normal(0,1) / sqrt(input_dimension)
α = 0.12 by default
```

In the default experiment:

- Token embeddings are exactly shared.
- Layer 0 is exactly shared.
- Layers 1, 2, and 3 are perturbed.
- The target language-model head is perturbed.

These are deliberately related toy checkpoints, not independently trained models.

---

## 3. Full transformer computation

For token IDs:

```text
x₀, x₁, ..., xₙ₋₁
```

the initial hidden state at position `i` is:

```text
X⁽⁰⁾ᵢ = Embedding[xᵢ]
```

### 3.1 RMS normalization

At each layer, each token vector `x` is normalized as:

```text
RMSNorm(x) = x / sqrt(mean(x²) + ε)
ε = 10⁻⁶
```

Let:

```text
Z⁽ˡ⁾ = RMSNorm(X⁽ˡ⁾)
```

### 3.2 Query, key, and value projections

At layer `l`:

```text
Q̃⁽ˡ⁾ = Z⁽ˡ⁾ Wq⁽ˡ⁾
K̃⁽ˡ⁾ = Z⁽ˡ⁾ Wk⁽ˡ⁾
V⁽ˡ⁾  = Z⁽ˡ⁾ Wv⁽ˡ⁾
```

Each 24-dimensional vector is reshaped into 3 heads of dimension 8.

---

## 4. Rotary positional encoding, or RoPE

RoPE rotates each pair of query and key coordinates according to token position.

For coordinate pair `j`, the frequency is:

```text
ωⱼ = 1 / 10000^(2j / d_head)
```

At position `p`, the angle is:

```text
θₚⱼ = pωⱼ
```

A coordinate pair `(a,b)` is rotated into:

```text
rotated_even = a cos(θ) - b sin(θ)
rotated_odd  = a sin(θ) + b cos(θ)
```

Writing the rotation at position `p` as `Rₚ`:

```text
Qₚ = Rₚ Q̃ₚ
Kₚ = Rₚ K̃ₚ
```

Values are not rotated.

The cache at layer `l` stores:

```text
C⁽ˡ⁾ = (K⁽ˡ⁾, V⁽ˡ⁾)
```

Its shape is:

```text
[token positions, attention heads, head dimension]
```

---

## 5. Why prediction depends on the KV cache

For current position `t`, previous position `s`, and head `h`, the attention score is:

```text
score[t,s,h] = dot(Q[t,h], K[s,h]) / sqrt(d_head)
```

Only positions `s ≤ t` are allowed by the causal mask. Attention probabilities are:

```text
P[t,s,h] = exp(score[t,s,h]) / Σᵣ≤ₜ exp(score[t,r,h])
```

The context retrieved by a head is:

```text
context[t,h] = Σₛ≤ₜ P[t,s,h] V[s,h]
```

Therefore:

```text
cached keys   determine which earlier positions receive attention
cached values determine what information is retrieved from those positions
```

The attention output is merged, projected, and added through a residual connection:

```text
X′ = X + MergeHeads(context) Wo
```

The MLP then computes:

```text
U = RMSNorm(X′)
X_next = X′ + GELU(U Wup) Wdown
```

After all four layers, the model produces vocabulary logits:

```text
logits = RMSNorm(X_final) W_lm
predicted_token = argmax(logits)
```

An incorrect cache can therefore change attention weights, retrieved context, hidden states, logits, and the selected token.

---

## 6. Full prefill versus cached decoding

Take a held-out sequence:

```text
x₀, x₁, ..., xₙ₋₂, xₙ₋₁
```

The experiment uses:

```text
prefix        = x₀, ..., xₙ₋₂
current token = xₙ₋₁
```

The target oracle runs the entire sequence:

```text
z* = final-position logits from T(x₀, ..., xₙ₋₁)
```

These logits predict the token that would come **after** `xₙ₋₁`.

Cached decoding first creates a prefix cache and then processes only the current token:

```text
z_cached = T.decode(xₙ₋₁, target_prefix_cache)
```

With the target's correct cache:

```text
z_cached ≈ z*
```

The observed numerical discrepancy is around `10⁻¹⁵`, confirming that cached decoding matches a full forward pass.

---

## 7. What is mapped

At every transformer layer, two independent affine maps are learned:

```text
canonical source keys  → canonical target keys
source values          → target values
```

The experiment does **not** map queries, hidden states, attention probabilities, or logits.

Only prefix keys and values are transferred. The target still computes the current token's query, key, value, attention, MLP, and logits using target weights.

---

## 8. Why RoPE is removed before key mapping

A stored source key at position `p` is:

```text
Kˢₚ = Rₚ K̃ˢₚ
```

The target key is:

```text
Kᵗₚ = Rₚ K̃ᵗₚ
```

Directly fitting rotated keys would force one map to handle a different rotation at each position. Instead, the experiment reverses the rotation:

```text
K̃ˢₚ = R₋ₚ Kˢₚ
K̃ᵗₚ = R₋ₚ Kᵗₚ
```

It learns a position-independent map in this canonical, pre-RoPE basis:

```text
K̃ᵗₚ ≈ K̃ˢₚ A_key + b_key
```

After mapping, the correct position rotation is restored:

```text
K̂ᵗₚ = Rₚ(K̃ˢₚ A_key + b_key)
```

Values need no rotation handling:

```text
V̂ᵗₚ = Vˢₚ A_value + b_value
```

---

## 9. Exact affine regression

For each layer, the three heads are flattened into one 24-dimensional row. All token rows from all 192 training prompts are concatenated.

For keys:

```text
X_key = matrix of canonical source-key rows, shape [N, 24]
Y_key = matrix of canonical target-key rows, shape [N, 24]
```

A column of ones adds a bias term:

```text
X̄_key = [X_key, 1], shape [N, 25]
```

The coefficient matrix has shape `[25,24]`:

```text
M_key = [A_key; b_key]
```

The implementation solves ridge regression:

```text
M_key = (X̄_keyᵀ X̄_key + Λ)⁻¹ X̄_keyᵀ Y_key
```

where:

```text
Λ = diag(10⁻⁶, ..., 10⁻⁶, 0)
```

The final zero means the bias is not regularized.

The same operation is performed separately for values:

```text
M_value = (X̄_valueᵀ X̄_value + Λ)⁻¹ X̄_valueᵀ Y_value
```

There is one key map and one value map for each of the four layers.

---

## 10. Applying the map to a held-out cache

At every layer and prefix position `p`:

### Keys

```text
1. Remove RoPE:      K̃ˢₚ = R₋ₚ Kˢₚ
2. Apply affine map: K̂̃ᵗₚ = [K̃ˢₚ, 1] M_key
3. Restore RoPE:     K̂ᵗₚ = Rₚ K̂̃ᵗₚ
```

### Values

```text
V̂ᵗₚ = [Vˢₚ, 1] M_value
```

The complete mapped cache is:

```text
Ĉᵗ = {(K̂ᵗ⁽ˡ⁾, V̂ᵗ⁽ˡ⁾)} for layers l = 0,1,2,3
```

---

## 11. The three evaluation paths

For each of the 48 held-out sequences, three paths are compared.

### A. Target oracle

```text
z* = final-position logits from the target's full forward pass
```

### B. Direct cache transfer

The source creates a prefix cache, which is inserted unchanged into the target:

```text
Cˢ = S.prefill(prefix)
z_direct = T.decode(current_token, Cˢ)
```

### C. Mapped cache transfer

The source cache is transformed before insertion:

```text
Ĉᵗ = F(Cˢ)
z_mapped = T.decode(current_token, Ĉᵗ)
```

The experiment compares both `z_direct` and `z_mapped` against the target oracle `z*`.

---

## 12. Cache-error metric

At each layer, keys and values are flattened and concatenated:

```text
c = concat(flatten(K), flatten(V))
```

The reported normalized error is:

```text
relative_L2(observed, expected)
    = ||observed - expected||₂ / max(||expected||₂, 10⁻¹²)
```

Although the code calls this `NRMSE`, it is technically relative L2 error.

Direct layer error:

```text
||Cˢ - Cᵗ||₂ / ||Cᵗ||₂
```

Mapped layer error:

```text
||Ĉᵗ - Cᵗ||₂ / ||Cᵗ||₂
```

The aggregate cache metric excludes the exactly shared layer so its zero does not dilute the changed-layer error.

---

## 13. Logit-error metric

The same relative L2 error is applied to the 97-dimensional vocabulary logit vectors:

```text
direct logit error = ||z_direct - z*||₂ / ||z*||₂
mapped logit error = ||z_mapped - z*||₂ / ||z*||₂
```

These values are averaged over the 48 held-out prompts.

This is more sensitive than token agreement. Two runs can select the same argmax token while assigning substantially different scores to the vocabulary.

---

## 14. Next-token agreement

For held-out sequence `i`, the target oracle's selected token is:

```text
y*ᵢ = argmax(z*ᵢ)
```

Mapped agreement is:

```text
A_mapped = (1 / N_test) Σᵢ 1[argmax(z_mapped,i) = y*ᵢ]
```

Direct agreement is:

```text
A_direct = (1 / N_test) Σᵢ 1[argmax(z_direct,i) = y*ᵢ]
```

With 48 test prompts:

```text
Direct agreement = 79.2% ≈ 38/48
Mapped agreement = 97.9% ≈ 47/48
```

The reference is the target model's own full-forward prediction. It is not a human label, and it is not agreement with the randomly generated final prompt token.

---

## 15. Default results

Using seed `17`, 192 training prompts, 48 held-out prompts, one shared layer, and perturbation `0.12`:

| Measurement | Direct | Mapped |
|---|---:|---:|
| Changed-layer aggregate cache error | 0.1748 | 0.0674 |
| Target-logit error | 0.1478 | 0.0537 |
| Next-token agreement | 79.2% | 97.9% |

Per-layer cache errors:

| Layer | Direct | Mapped | Meaning |
|---|---:|---:|---|
| 0 | 0.0000 | approximately 0 | Exactly shared |
| 1 | 0.1174 | approximately 0 | First changed layer |
| 2 | 0.1866 | 0.0849 | Changed |
| 3 | 0.2204 | 0.1174 | Changed |

---

## 16. Why the first changed layer maps almost perfectly

The embeddings and layer 0 are exactly shared, so the hidden-state inputs arriving at layer 1 are identical in the two models. Call that common input `H`.

Before RoPE:

```text
K̃ˢ = H Wkˢ
K̃ᵗ = H Wkᵗ
```

If the square random source projection `Wkˢ` is invertible:

```text
H = K̃ˢ (Wkˢ)⁻¹
```

Therefore:

```text
K̃ᵗ = K̃ˢ (Wkˢ)⁻¹ Wkᵗ
```

This is an exact linear map with:

```text
A_key = (Wkˢ)⁻¹ Wkᵗ
```

The same reasoning holds for values:

```text
A_value = (Wvˢ)⁻¹ Wvᵗ
```

This explains the first changed layer's near-zero mapped error. It is a construction property, not evidence that unrelated production models are linearly compatible.

At later layers, source and target hidden states have already diverged:

```text
Hˢ⁽ˡ⁾ ≠ Hᵗ⁽ˡ⁾
```

An exact projection-based mapping is no longer guaranteed.

---

## 17. Complete workflow

```text
1. Initialize source model S.
2. Construct related target model T by perturbing upper layers.
3. Generate 192 deterministic random training prompts.
4. Run both models on every training prompt and collect every layer's K and V.
5. Undo RoPE on all stored keys.
6. Fit separate ridge-affine K and V maps at every layer.
7. Generate 48 disjoint deterministic test prompts.
8. For each test sequence:
   a. Split it into prefix and current token.
   b. Run full target forward pass to obtain oracle logits and target cache.
   c. Build the source prefix cache.
   d. Decode in target with raw source cache.
   e. Map source cache and decode in target with mapped cache.
   f. Compare cache tensors, logits, and argmax tokens with target oracle.
9. Average held-out errors and agreement rates.
```

---

## 18. What this experiment proves and does not prove

It demonstrates that:

1. Correct cached decoding matches full-prefix recomputation.
2. Exactly shared layers produce directly reusable cache tensors.
3. Equal cache shapes do not make changed layers compatible.
4. Affine maps can improve held-out transfer between deliberately related toy models.
5. Better cache reconstruction can better preserve target-model predictions.

It does not establish that:

- independently trained models have linearly related KV spaces,
- different tokenizers or architectures can share caches,
- the method remains accurate during long autoregressive generation,
- mapping plus transfer is faster than target prefill,
- the result generalizes to production models.

The experiment is a deterministic mechanism and sanity-check oracle, not proof of production-ready cross-model KV-cache transfer.

---

## Source

Implementation: [`../research/router/research/kv_transfer.py`](../research/router/research/kv_transfer.py)
