# Qwen3 32B-prefill → 8B-decode residual-NN ablation plan

## Status and decision boundary

**Status: implementation only; GPU execution is not authorized.** No training or evaluation
job in this plan may start until the user explicitly approves it.

The previous k=2 ridge map preserved 8B-like decode throughput but reduced quality:
HellaSwag was 62.1% versus 72.6% for native 8B and 79.6% for native 32B; PIQA
was 76.3% versus 78.3% and 81.1%. The new experiment asks whether a nonlinear
cache residual trained against the **32B teacher's logits**, rather than merely
reconstructing the native 8B cache, can move the 8B decoder above native 8B and
toward native 32B.

This is a hypothesis, not an expected result. The 8B decoder weights remain fixed, so
matching native 32B may be impossible even with a better transferred cache.

## Why this differs from the failed ridge-only run

The frozen base remains the selected k=2 centered ridge cache, but a zero-initialized
per-layer, per-KV-head residual is added:

\[
\hat z = z_{\text{ridge}} + \alpha\,W_{out}\,\mathrm{SiLU}
\left(W_{in}\,\mathrm{RMSNorm}(f) + b\right).
\]

The output projection is initialized to zero, so step zero exactly reproduces ridge.
Keys are corrected in RoPE-free content space and target RoPE is reapplied. Values are
corrected directly. The default deployable feature is `base`, meaning
\(f=z_{\text{ridge}}\), because the prior Qwen feature ablation found that ridge input
beat source-only, source-minus-ridge, and concatenated inputs. A single `source_base`
control is retained to test whether the large-teacher objective changes that conclusion.

Most importantly, the principal training loss uses the large model as teacher:

\[
L = \mathrm{KL}(p_{32B}\;\|\;p_{8B+residual})
  + \beta\,\mathrm{KL}(p_{8B,native}\;\|\;p_{8B+residual}).
\]

Teacher-greedy tokens drive both models during the oracle-forced rollout. The optional
native-8B anchor \(\beta\) is intended to prevent the residual from destroying the
small model's stable behavior while it learns from 32B.

## Fixed comparators

Every stage reports these unchanged arms:

1. `8b_native`: 8B prefill and 8B decode.
2. `ridge_k2`: frozen 32B prefill → k=2 ridge cache → 8B decode.
3. `32b_native`: 32B prefill and 32B decode.
4. `residual_candidate`: the same frozen ridge cache plus one residual candidate.

Model revisions, tokenizer identity, BF16 SDPA, greedy decoding, prompt IDs, and cache
boundaries remain identical to the completed three-arm experiment.

## Ablations

### Stage A: cheap mechanism screen

Use disjoint FineWeb-Edu samples, 32 train + 8 validation, 128 tokens, 40 optimizer
steps, one H100 per model, and no task benchmarks.

| ID | Residual | Training objective | Feature | Rank | Purpose |
|---|---|---|---|---:|---|
| A0 | none | none | ridge | 0 | Frozen ridge baseline |
| A1 | prior linear | native-8B rollout KL | base | 8 | Reproduce the previous residual recipe |
| A2 | nonlinear MLP | native-8B rollout KL | base | 8 | Isolate nonlinear architecture |
| A3 | nonlinear MLP | source-32B teacher KL | base | 8 | Isolate the large-teacher objective |
| A4 | nonlinear MLP | teacher KL + 0.25 native anchor | base | 8 | Primary stability candidate |
| A5 | nonlinear MLP | teacher KL + 0.25 native anchor | source_base | 8 | Minimal feature-input check |
| A6 | nonlinear MLP | teacher KL + 0.25 native anchor | base | 16 | Negative-control capacity check; prior rank ≥16 did not help |

All candidates start from exact ridge identity. Selection uses source-teacher validation
KL first, then native-8B anchor KL, top-1 teacher agreement, lower rank, and lower
latency. Task accuracy is not opened during selection.

### Stage B: scaled residual training

Promote at most two candidates from Stage A. First use 128 train + 32 validation samples,
256 tokens, batch size 2 or the largest non-OOM deterministic batch, 120 steps, 12-step
KV-MSE warm start, optimizer reset, 12-step LR warmup, cosine decay from 3e-4 to 3e-5,
and checkpoints at steps 40, 80, and 120. Sweep only the predeclared residual scales
\(\alpha\in\{0.5,1.0\}\) without retraining. Prior work showed that unconstrained or
post-hoc scale searches create selection optimism, so no additional scale may be opened.

If and only if the 256-token run passes every validation gate, repeat the selected arm
with 1,024-token sequences and batch size 4, or the largest deterministic non-OOM batch.
This conditional length check addresses the prior short-calibration-to-long-context
extrapolation risk without spending the full budget on a failed mechanism.

A candidate advances only if, on frozen validation:

- its paired source-teacher KL improvement over ridge has a 95% interval below zero;
- source-teacher KL improves by at least 10% relative;
- native-8B anchor KL does not worsen by more than 10%;
- all outputs and caches are finite; and
- the result repeats on a second untouched validation window.

### Stage C: untouched quality confirmation

Open quality tasks once, only after one candidate and scale are frozen.

- WikiText: 64 untouched 1,024-token prefixes, 32 teacher-forced rollout tokens.
- HellaSwag: the exact frozen 1,000 examples used for all three existing baselines.
- PIQA: the exact frozen 1,000 examples used for all three existing baselines.
- ContractNLI: 500 frozen held-out contract examples, reporting exact label accuracy and
  macro-F1, to test the intended long-legal-document use case directly.
- Long-context retrieval: 1K, 4K, 8K, and 16K prefixes with the existing token hashes.
- Report paired 10,000-resample confidence intervals and per-example disagreements.

## Quality gates

The **minimum promotion gate** is deliberately tied to the user's goal:

1. Residual 32B→8B must beat native 8B on at least one task with the paired 95%
   lower confidence bound above zero and be non-inferior within 2 points on the other.
2. It must recover at least 50% of the native-8B-to-native-32B gap on both tasks:
   HellaSwag ≥ 76.1% and PIQA ≥ 79.7%.
3. Stretch goal, considered “close to native large”: at least 80% gap recovery,
   HellaSwag ≥ 78.2% and PIQA ≥ 80.5%.
4. WikiText teacher KL, continuation NLL, degeneration, and repetition metrics must not
   indicate a hidden quality collapse.
5. ContractNLI must be non-inferior to native 8B within 2 points. If native 32B exceeds
   native 8B on the frozen set, report gap recovery and require at least 50%.

## Performance and cost gates

Only a quality-passing candidate receives a full systems sweep.

- Prefixes: 1K, 4K, 8K, and 16K.
- One warmup plus 10 measured repetitions for the pilot; 30 for confirmation.
- Fixed 64-token greedy generation.
- Decode throughput must retain at least 90% of native 8B throughput.
- Residual application may add at most 25% to ridge-mapped TTFT at 8K.
- The 16K cell must complete without OOM.
- Report source prefill, transfer, ridge, residual, first-token and decode phases,
  peak VRAM, active GPU-seconds, two-GPU reserved seconds, and USD at the frozen
  configurable H100-hour rate.

## Leakage and reproducibility

- Ridge calibration/selection IDs, residual train IDs, residual validation IDs, and all
  confirmation IDs must be disjoint and SHA-256 listed before training.
- Use the pinned FineWeb-Edu and WikiText revisions already corrected in the campaign.
- No HellaSwag or PIQA outcome may influence architecture, checkpoint, scale, or anchor
  selection.
- Every checkpoint records both model pins, tokenizer hashes, mapper digest, residual
  architecture, objective, feature mode, anchor weight, sample hashes, and code commit.
- Failed and OOM attempts remain labeled as failures and are never treated as results.

## Stop rules

Stop before full task evaluation if no Stage-B candidate clears all validation gates.
Stop immediately on token mismatch, reinjection-control failure, non-finite values,
16K OOM after the bounded-memory implementation is enabled, or sample overlap. Do not
expand rank, data, or steps after seeing final task results without a new protocol
amendment. The planned two-H100 budget ceiling is eight hours, but no GPU time may be
used until explicit approval.

## Execution order after approval

1. Re-run local/unit validation and remote doctor only.
2. Freeze sample manifests and protocol hashes.
3. Run Stage A and publish the complete ablation table.
4. Run Stage B only for the top two Stage-A candidates.
5. Freeze one checkpoint and residual scale.
6. Run Stage C once.
7. Run systems/cost confirmation only if quality passes.

The primary A4 arm is exposed through the existing public trainer. After authorization,
and only after `MAPPER_PATH`, `OUTPUT_DIR`, and a manifest-derived disjoint
`RESIDUAL_SAMPLE_OFFSET` are frozen, its command is:

```bash
PYTHONPATH=research uv run --project research/kv-transfer --locked python \
  -m router.research.real_kv_transfer.residual_rollout \
  --config configs/kv-transfer/qwen3-32b-to-8b.yaml \
  --mapper "${MAPPER_PATH}" --output-dir "${OUTPUT_DIR}" \
  --base-mode ridge --feature-mode base --residual-kind mlp --rank 8 \
  --objective source_32b_teacher_kl --native-8b-anchor-weight 0.25 \
  --sample-offset "${RESIDUAL_SAMPLE_OFFSET}" \
  --train-samples 32 --val-samples 8 --final-samples 0 \
  --max-seq-len 128 --steps 40 --rollout-steps 32 --batch-size 1 \
  --lr 3e-4 --eval-every 10 --save-every 40 \
  --source-device cuda:0 --target-device cuda:1 --no-resume
```

This command is documentation, not authorization to execute it.
