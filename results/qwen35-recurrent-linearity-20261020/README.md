# Qwen3.5-9B → Qwen3.8-27B recurrent-state comparability probe

Date: 2026-10-20

## Question

Can the Qwen3.8-27B DeltaNet recurrent state be predicted from Qwen3.5-9B recurrent states with a learned linear matrix, or is a basic nonlinear mapper required?

## Method

- Models: pinned repository entries `qwen35-9B` and `qwen38-27B`.
- Data: receiver-tokenized FineWeb documents, split by whole document into disjoint training, model-selection, and test sets.
- Layers: representative early, middle, and late target DeltaNet layers 0, 32, and 62.
- Inputs: the existing width-8 same-type proportional source-layer band. Each recurrent cell receives 256 source features, from 8 layers × 32 source heads.
- Outputs: 48 target-head values for the same recurrent-cell coordinate.
- Arms:
  1. training-target mean baseline
  2. affine ridge map, with alpha selected only on selection documents
  3. two-layer GELU MLP, `256 → 128 → 48`, checkpoint selected only on selection documents
- Metrics: held-out normalized RMSE, R², and cosine similarity.

The probe deliberately uses the same recurrent-cell coordinate on source and target. It tests the current shared-coordinate head/layer-mixing hypothesis. It does not test learned left/right transforms across the two 128-dimensional recurrent coordinates.

## Results

### Larger replication, primary result

Configuration: 16 training documents, 4 selection documents, 8 test documents, 1,024 tokens per document, 500 MLP steps.

| Target layer | Mean baseline NRMSE | Ridge NRMSE | Ridge R² | Ridge cosine | MLP NRMSE | MLP R² | MLP cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.9998 | 0.7958 | 0.3665 | 0.6056 | 0.7631 | 0.4175 | 0.6464 |
| 32 | 0.9998 | 0.8777 | 0.2292 | 0.4792 | 0.8666 | 0.2487 | 0.4991 |
| 62 | 0.9996 | 0.8500 | 0.2770 | 0.5268 | 0.8449 | 0.2856 | 0.5349 |
| **Mean NRMSE** | **0.9997** | **0.8412** | | | **0.8249** | | |

The affine matrix reduces mean held-out NRMSE by 0.1586, or about 15.9%, relative to predicting the target mean. The small MLP reduces NRMSE by another 0.0163 absolute over ridge. The ridge map explains 23% to 37% of held-out variance, depending on depth.

### Small confirmation run

Configuration: 6 training documents, 2 selection documents, 4 test documents, 512 tokens per document, 300 MLP steps.

| Arm | Mean held-out NRMSE |
|---|---:|
| Mean baseline | 0.9997 |
| Ridge | 0.8436 |
| MLP | 0.8367 |

The two runs agree closely on the ridge result, 0.8436 versus 0.8412, which makes the existence of a generalizing linear signal credible. The larger run gives the MLP more data and shows a somewhat larger nonlinear gain.

## Conclusion

**Yes, a matrix can learn a real, generalizing relationship between the two models' recurrent states. It is useful but not sufficient.** The current cellwise linear head/layer mixer leaves about 0.84 normalized error and explains only roughly one quarter to one third of target-state variance. A basic pointwise MLP helps, especially in the early layer, but the mean improvement over ridge is only 0.016 NRMSE in the larger run.

This points to missing structure rather than simply needing a generic nonlinear function. The most informative next arm is a coordinate-aware low-rank residual that can rotate or transform the two 128-dimensional recurrent coordinates, for example a structured approximation to `L S Rᵀ`, while retaining the existing head/layer mixer. That arm should then be judged on held-out state error, one-step transition consistency, boundary KL, and short native continuation quality.

## Validation and acceptance status

- The full capture-and-fit CLI completed on pinned real weights.
- The cached-capture public CLI path was replayed offline with the same seed. It reproduced the mean baseline, ridge, and MLP NRMSE values exactly and preserved the token digest.
- Invalid empty document splits fail closed before model or data loading.
- End-to-end mapper acceptance is currently blocked by design: the diagnostic MLP and fitted ridge weights are not emitted as a `qwen35-hybrid-v1` production artifact, so they cannot yet be passed to `kvt evaluate-benchmark` or the continuation evaluator. Integrating the next coordinate-aware arm into `Qwen35Map` is required before transition, boundary-KL, rollout, and benchmark acceptance tests are meaningful.

## Scope and limitations

- This is a real-weight, document-disjoint endpoint-state test.
- It is representative of the mapper's recurrent-state interface, but it is not an end-to-end acceptance benchmark.
- It does not measure whether mapped states evolve correctly under the target DeltaNet recurrence.
- It does not measure boundary logits, continuation KL, or downstream benchmark accuracy.
- It tests only three representative target layers and one width-8 source-band policy.
- Therefore it answers whether a shared-coordinate matrix contains predictive signal, not whether that matrix alone is good enough for production transfer.

## Artifacts

- `linearity-16-4-8-1k.json`
  - SHA-256: `17ede771aa8c9a4d708f07fe3e01343e0aacfb4926d2c1d2882b61e3464f31f7`
- `linearity-6-2-4.json`
  - SHA-256: `b99f04a92241c99b0f0759c7f6f361cf7f4c655e8ab1f5bb523ae52598b8c81b`
- Probe implementation: `tools/probe_qwen35_recurrent_linearity.py`
