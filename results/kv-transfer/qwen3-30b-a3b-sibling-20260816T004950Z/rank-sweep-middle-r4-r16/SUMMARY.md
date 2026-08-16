# Qwen3-30B intermediate rollout-residual ranks

## Result

Adding ranks 4 and 16 changes the selected model. Across the complete **2, 4, 8, 16, 32** sweep, the best frozen validation result is:

- **Validation KL32: 0.01604461669921875**
- **Rank: 4**
- **Base cache: direct**
- **Checkpoint: step 5**
- Validation top-1: 0.921875

This KL32 is 9.10% lower than the direct-base rank-8 control.

| Base cache | Rank | Best validation KL32 | Step | Validation top-1 |
|---|---:|---:|---:|---:|
| Direct | 2 | 0.0163230896 | 5 | 0.9375 |
| Direct | **4** | **0.0160446167** | 5 | 0.9219 |
| Direct | 8 | 0.0176506042 | 5 | 0.9297 |
| Direct | 16 | 0.0215034485 | 5 | 0.9141 |
| Direct | 32 | 0.0313415527 | 5 | 0.9219 |
| Ridge | 2 | 0.0230789185 | 60 | 0.9297 |
| Ridge | 4 | 0.0227432251 | 40 | 0.9297 |
| Ridge | 8 | 0.0212326050 | 70 | 0.9062 |
| Ridge | 16 | 0.0217208862 | 40 | 0.9062 |
| Ridge | 32 | 0.0212326050 | 5 | 0.9375 |

Lower is better.

## Controls

- The same 32 FineWeb training examples and frozen four-example validation set were used for every rank. All ten sample manifests match the rank-8 reference.
- Linear K/V rollout residual, 32 oracle-forced rollout steps, batch size 1, seed 20260816.
- Direct-base runs used 40 optimizer steps at learning rate 1e-3.
- Ridge-base runs used 40 steps at 3e-4 followed by 40 steps at 1e-4.
- Validation and checkpoints were recorded every five steps.
- Selection used the lowest validation KL32, breaking exact ties by earlier step.

## Audit status and limitations

- **Classification:** real model-execution experiment, not a toy or synthetic benchmark. The reported KL32 values came from the pinned Qwen3-30B-A3B siblings on two H100 GPUs. Synthetic data is used only by the analysis failure-path tests and does not contribute any reported metric.
- **Source:** `Qwen/Qwen3-30B-A3B-Instruct-2507` at `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`.
- **Target:** `Qwen/Qwen3-30B-A3B-Thinking-2507` at `144afc2f379b542fdd4e85a1fcd5e1f79112d95d`.
- **Execution:** bfloat16 model execution, seed 20260816, source on `cuda:0`, target on `cuda:1`; all ten rank/base histories and progress records are complete.
- **Retained remote checkpoints:** eight periodic plus one final checkpoint for each direct rank-4/rank-16 arm; sixteen periodic plus one final checkpoint for each ridge rank-4/rank-16 arm.

The frozen validation set has only four examples and one seed. Selecting the minimum among repeated validation checkpoints adds model-selection optimism. This result identifies the best tested validation configuration; it is not a final-set or multi-seed generalization estimate.

## Evidence

Run the following from this directory:

```bash
python3 analyze_full_rank_sweep.py >/dev/null
python3 test_analyze_complete_rank_sweep.py -v
shasum -a 256 -c SHA256SUMS
shasum -a 256 -c INTEGRATION_SHA256SUMS
```

The aggregator regenerates [`full_summary.json`](full_summary.json), verifies sample identity, and fails closed on incomplete or duplicate checkpoint histories, non-finite metrics, invalid top-1 values, incomplete progress markers, malformed JSONL, and manifest drift. The 12-test suite includes an end-to-end synthetic ten-arm workflow and proves that corruption in the separate rank-2/8/32 dependency bundle is rejected. `SHA256SUMS` authenticates this rank-4/16 bundle; `INTEGRATION_SHA256SUMS` authenticates every real metrics, progress, and sample-manifest input consumed across all ten arms.

Large rank-4 and rank-16 checkpoints remain on `ubuntu@192.222.52.220` under `/home/ubuntu/kv-runs/qwen3-30b-rank-sweep-middle-20260816T081740Z/`.
