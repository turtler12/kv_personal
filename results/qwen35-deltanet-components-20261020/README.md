# Qwen3.5-9B → Qwen3.8-27B DeltaNet component mappability

Date: 2026-10-20

## Question

Are the token-dependent variables that update the DeltaNet recurrent state easier to map than the accumulated state itself?

## Variables

For every token and selected DeltaNet layer, the probe reconstructs the exact full-prefill variables used by the official Qwen3.5 recurrence:

- `q`: post-convolution query, repeated from key heads to value heads
- `k`: post-convolution key, repeated from key heads to value heads
- `v`: post-convolution value
- `a`: raw decay projection
- `b`: raw update-rate projection
- `beta = sigmoid(b)`: bounded update rate
- `g = -exp(A_log) * softplus(a + dt_bias)`: log-decay applied to the previous state
- `z`: output gate, reported separately because it gates the layer output rather than updating the recurrent state

The recurrence itself is approximately:

```text
S_t = exp(g_t) * S_(t-1)
error_t = v_t - k_t^T S_t
S_t = S_t + beta_t * k_t * error_t^T
output_t = q_t^T S_t
```

## Protocol

- Real pinned Qwen3.5-9B and Qwen3.8-27B weights.
- Receiver-tokenized FineWeb documents split by whole document.
- Target DeltaNet layers 0, 32, and 62.
- Identical width-8 proportional source-layer bands for every variable.
- For each variable, compare target-mean, affine ridge, and a `256 → 128 → 48` GELU MLP.
- Vector variables `q`, `k`, `v`, and `z` are fitted coordinate-by-coordinate across layer/head features. Scalar gates are fitted per token across layer/head features.

Primary replication: 16 training documents, 4 selection documents, 8 test documents, 1,024 tokens each, with all selection decisions made only on the selection documents.

## Primary results

Averages across target layers 0, 32, and 62:

| Variable | Mean baseline NRMSE | Ridge NRMSE | MLP NRMSE | Ridge R² | Ridge cosine |
|---|---:|---:|---:|---:|---:|
| `q` | 0.9968 | **0.4309** | **0.3784** | 0.7927 | 0.8873 |
| `k` | 0.9817 | **0.5191** | **0.4666** | 0.7103 | 0.8457 |
| `v` | 0.9939 | **0.4981** | **0.4579** | 0.6906 | 0.8216 |
| `a` | 0.6987 | **0.3412** | 0.3354 | 0.7580 | 0.9390 |
| `b` | 0.4060 | **0.2407** | 0.2342 | 0.6442 | 0.9706 |
| `beta` | 0.2248 | **0.1347** | 0.1327 | 0.6153 | 0.9909 |
| `g` | 0.3937 | **0.1972** | 0.1951 | 0.7370 | 0.9777 |
| `z` | 0.8933 | **0.4407** | **0.4085** | 0.7553 | 0.8966 |

A smaller 6/2/4-document run produced similar ridge NRMSE values: `q` 0.4415, `k` 0.5289, `v` 0.4975, `a` 0.3778, `b` 0.2670, `beta` 0.1441, and `g` 0.2162.

## Interpretation

1. **The individual update variables are much more linearly mappable than the accumulated recurrent state.** The previous accumulated-state ridge NRMSE was 0.8412. Here, raw recurrence components range from 0.197 for `g` to 0.519 for `k`.
2. **`q`, `k`, and `v` contain strong transferable signal.** Ridge explains about 69% to 79% of their held-out variance. A small MLP gives a meaningful but still moderate improvement for these vector variables.
3. **The decay and update gates are especially predictable.** `a`, `b`, and `g` have high cosine similarity. The very low NRMSE of `beta` partly reflects its bounded, nearly constant scale, so R² is the more conservative measure.
4. **Middle-layer value features are the hardest case.** At target layer 32, ridge NRMSE is 0.766 for `v`, compared with 0.184 at layer 0 and 0.545 at layer 62.
5. **Learning component mappings is promising, but it does not eliminate the state problem.** Even accurately predicted `q/k/v/beta/g` must be replayed through the target recurrence over every prefix token to construct `S`. Mapping only the final `S` is fast but inaccurate. Replaying mapped update variables is more faithful but costs a prefix scan.

## Acceptance status

The component-prediction workflow is validated through the repository CLI on real pinned weights, and both disjoint-document runs show substantially lower held-out error than direct final-state mapping. However, end-user acceptance is **blocked** until a mapper artifact can replay predicted `k`, `v`, `beta`, and `g` through Qwen3.8's native recurrence. The current JSON diagnostic is not a `qwen35-hybrid-v1` artifact and therefore cannot yet be evaluated through `kvt evaluate-benchmark`, boundary-KL continuation, or the serving path. Those tests would be misleading until recurrence replay is implemented because individually accurate updates can still accumulate drift over a long prefix.

## Recommended next experiment

Build a target-state constructor that maps `k`, `v`, `beta`, and `g` for each source prefix token and applies the native Qwen3.8 recurrence. Compare:

1. direct final-state mapper
2. recurrence replay using linearly mapped components
3. recurrence replay using MLP-mapped `q/k/v` and linear gates
4. native target state

Judge these on final-state NRMSE, one-step transition consistency, boundary KL, and continuation quality. `q` is needed for outputs but not for constructing the recurrent state itself. `z` is not needed to construct the state.

## Validation and limitations

- Two real-weight, whole-document-disjoint runs completed successfully.
- Focused helper tests passed: 5 tests.
- The first GPU attempt exposed an inference-tensor boundary bug. Reconstruction was moved inside inference mode and both real runs then passed.
- Causal convolution is reconstructed for full prefill and cropped exactly to input length.
- This experiment maps each vector coordinate independently. It does not yet learn rotations across the 128-dimensional key/value coordinates.
- It measures component prediction, not the accumulated error after replaying hundreds or thousands of recurrent updates.

## Artifacts

- `deltanet-components-16-4-8-1k.json`
  - SHA-256: `c9a2d25554679b38de399ba69e6b0738c7b61efa99a98e275adff2b2d16e8d6a`
- `deltanet-components-6-2-4.json`
  - SHA-256: `502c678d4527ae87ece8993af8f045cdaeb0fc19a98edca7655c5b2ed1cef6a5`
- Implementation: `tools/probe_qwen35_deltanet_components.py`
