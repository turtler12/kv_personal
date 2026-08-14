# Dual-H100 KV-transfer experiment results

## Status

**Production decision: NO-GO for the current learned linear KV mapper.**

The mapper improves substantially over direct cross-model cache reuse, preserves most multiple-choice task quality, and can be executed end to end. It does not satisfy the primary fidelity gate. The strongest retained Qwen3 1.7B to 4B run reached 65% next-token agreement against an 80% requirement, and free-running generations diverged after 2.45 tokens on average.

The final reserved WikiText test slice was intentionally not consumed. Two corrections were tested prospectively on validation data and neither met its frozen promotion rule.

## Hardware and artifact root

- Hardware: 2 NVIDIA H100 80 GB GPUs
- Source: `Qwen/Qwen3-1.7B`
- Target: `Qwen/Qwen3-4B`
- Durable run root: `/home/ubuntu/kv-runs/qwen3-1p7b-to-4b-diagnostics-20260814T061727Z`
- Dataset: `Salesforce/wikitext`, `wikitext-2-raw-v1`
- Every canonical long-running job recorded its command, terminal status, GPU telemetry, log, and infrastructure hashes under `logs/`. Two aliases for an abandoned wrong-`k` intervention attempt retain their original `started` records; `diagnostics/status-reconciliation.json` preserves and reconciles them against the completed canonical replacement.
- Scientific audits and their checksums are under `diagnostics/`.

## Experimental story

### 1. Establish that the pipeline is real and controlled

The stage-0 real-checkpoint control passed. Learned mapping raised next-token agreement from 79.17% for direct reuse to 97.92% in the bounded control. Same-model, reinjection, RoPE, position, layer, and head controls also passed after correcting the Qwen3-4B layer count and BF16 handling.

The paper-scale capture produced approximately 26.4 GB of source activations and 18.9 GB of target activations. An initial all-k fit exhausted an H100. The fit was changed to use a bounded FP32 design matrix, after which all requested mappers fit without changing the statistical objective.

What this established: the later failure is not explained by a broken cache path, indexing error, RoPE implementation, or inability to solve and execute the mapper.

### 2. Measure retained end-to-end quality

The strongest retained mapper used `k=24` and was evaluated on 100 held-out WikiText chunks plus 1,000 HellaSwag and 1,000 PIQA examples.

| Metric | Mapped | Oracle or gate | Result |
|---|---:|---:|---|
| Next-token agreement | 0.650 | at least 0.800 | fail |
| Next-token KL | 0.9224 | 0.0 oracle | diagnostic |
| Attention-output cosine | 0.7431 | 1.0 oracle | diagnostic |
| Continuation NLL | 2.6926 | 2.4787 oracle | diagnostic |
| Perplexity | 14.7698 | 11.9260 oracle | ratio 1.2384 |
| HellaSwag | 0.624 | 0.665 oracle | 90.12% floor-normalized retention |
| PIQA | 0.741 | 0.761 oracle | 92.34% floor-normalized retention |
| Mean floor-normalized task retention | 0.9123 | at least 0.800 | pass |
| Rollout token agreement | 0.04945 | 1.0 oracle | fail |
| Mean exact common prefix | 2.45 / 128 | 128 oracle | fail |

A target-cache reinjection control produced 100% top-1 agreement and KL 0.00056. This shows that the target execution path preserves a correct cache. The learned representation itself is the limiting factor.

Authoritative task-complete artifact: `diagnostics/e1-final-audit.json`. The earlier `diagnostics/e1-audit.json` is preserved as a WikiText-complete snapshot taken while HellaSwag evaluation was still in progress; its WikiText and rollout metrics remain valid, while final task scores and sample counts come from `evaluation.json` and `evaluation_sample_ids.json`.

### 3. Test whether mapper rank is the main problem

A 16-sample all-k pilot selected `k=10` under the one-standard-error rule, while raw KL continued improving through `k=24`. A disjoint 48-sample confirmation selected `k=16`; `k=24` remained the lowest-KL candidate.

On confirmation data:

- `k=16` multistep KL: 0.5639
- `k=24` multistep KL: 0.5433

The smaller mapper is a compute-quality tradeoff, not a fidelity fix. Increasing rank within the tested range does not approach the required quality.

Artifacts: `diagnostics/e2-pilot-audit.json` and `diagnostics/e2-confirm-audit.json`.

### 4. Localize the damage causally

K-only, V-only, and joint KV oracle replacements were tested by layer on 24 new validation chunks, followed by true 32-step forced decoding for the most informative interventions.

- Best single K-layer recovery: 7.2%
- Median single K-layer recovery: 0.9%
- Best single V-layer recovery: 24.3%
- Median single V-layer recovery: 1.8%
- Best single KV-layer recovery: 24.5%
- Median single KV-layer recovery: 4.2%
- First intervention exceeding 80% boundary-KL recovery: top-down replacement through layer 12, or 24 of 36 layers
- Frozen localization budget: at most 12 layers

Conclusion: representation damage is diffuse across the upper stack. It is not a one-layer, K-only, or V-only defect. Broad oracle replacement recovers near-exact behavior, which again validates the intervention and target execution machinery.

Artifact: `diagnostics/e3-audit.json`.

### 5. Test numerical conditioning

The same `k=16` mapper was refit in standardized FP64 ridge with frozen lambdas 0.01, 0.1, 1.0, and 10.0. All variants were replayed on byte-identical samples.

- Baseline multistep KL: 0.59245, standard error 0.05088
- Best lambda-10 KL: 0.59078
- Improvement: 0.00167
- Required improvement: greater than 0.05088

Decision: reject. Numerical conditioning is not the dominant problem.

Artifact: `diagnostics/e4-fit-hygiene-audit.json`.

### 6. Test calibration-document diversity at fixed design size

The calibration set was expanded from 500 to 2,000 prompts while changing the position stride from 4 to 16. Both baseline and candidate therefore used 128,000 fitted positions. This isolates document diversity without increasing solve size or memory.

Capture and k=16/k=24 fitting completed. The candidate and baseline were replayed on the same 15 unique token hashes at validation offset 112, with zero overlap against earlier measured artifacts.

| k | Baseline KL | Expanded KL | Improvement | Expanded top-1 | Expanded PPL ratio |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.61881 | 0.58681 | 0.03200 | 0.4667 | 1.1465 |
| 24 | 0.61071 | 0.58227 | 0.02844 | 0.5333 | 1.1802 |

The best baseline standard error was 0.05207. The frozen rule required an improvement strictly larger than that value. The observed 0.02844 improvement was encouraging but insufficient.

Decision: reject. Do not consume the reserved final test slice.

Artifact: `diagnostics/e4-more-data-audit.json`, SHA-256 `d517dfd4496224f21b87d5c16b3ddf2025a40cc52ecc5112d962dbf61a43f845`.

## Root-cause conclusion

The evidence rules out several narrow explanations:

1. **Not a cache injection or target execution bug.** Reinjection and broad oracle interventions recover near-exact behavior.
2. **Not primarily insufficient rank.** KL improves gradually through k=24, but no tested rank closes the fidelity gap.
3. **Not primarily numerical conditioning.** Standardized FP64 ridge changes KL negligibly.
4. **Not primarily too few sampled positions.** Holding 128,000 positions fixed and quadrupling document diversity helps modestly, but not beyond the frozen uncertainty threshold.
5. **Not localized to a small layer set or one cache component.** Recovery requires replacing most of the upper stack.

The current evidence is most consistent with a **model- and context-dependent nonlinear representation mismatch that accumulates across target layers**. A single static per-layer linear KV transform is too weak for faithful free-running transfer between these checkpoints.

## Best next research steps

Run these as new hypotheses, not post-hoc tuning on the exhausted validation slices:

1. **Anchor plus partial target recomputation.** Transfer only the lower portion of the cache, then recompute the upper 24 target layers. This directly follows from the intervention result and offers the clearest quality-latency frontier.
2. **Context-conditioned mapping.** Replace one static matrix with a small gated or low-rank residual mapper conditioned on source hidden state, token position, or attention statistics. Evaluate against the same reinjection and causal controls.
3. **Train on rollout-aware objectives.** Fit to target logits or multi-step forced-decoding KL in addition to cache reconstruction. The current least-squares cache objective does not prevent rapid autoregressive divergence.
4. **Test closer model pairs.** Repeat the protocol for same-size or more structurally aligned checkpoints. The 1.7B to 4B jump changes width, depth, and learned representation enough that static transfer may be intrinsically difficult.
5. **Use a new dataset slice and freeze rules before each branch.** The current validation range is exhausted through chunk 127. Keep test chunks 100 through 143 reserved until a new method passes a prospective validation gate.

Latency remains intentionally unmeasured for the rejected mapper because the public workflow gates latency on quality. Any later H100 timings should be labeled as hardware deviations from the declared L40S production gate.

## Final verification authority

`diagnostics/whole-result-acceptance.json` is the authoritative aggregate acceptance record. On deployed commit `0f5d792`, real-checkpoint `doctor`, `stage0`, `smoke`, and `controls` passed; a completed replay resumed without changing its SHA-256; the diagnostic report regenerated as complete; and the repository-wide gate passed 182 tests, Ruff, and Pyright. The earlier `diagnostics/final-research-report.json` remains a scientific snapshot from commit `6a06c60` and its 156-test validation count is superseded by the whole-result record.

An independent read-only audit is preserved at `diagnostics/independent-recheck.json` (SHA-256 `b20dceb708e6c7a4e26efdd844d7076c36122b9304b4ccd8a918e4d9c83ecb1b`). It confirmed the E1 NO-GO and conditional-stop decisions, and classified the historical all-attempts-terminal claim as partial because the two abandoned aliases remain unchanged.

Direct public-interface acceptance was then rerun on acceptance commit `7886216` and independently verified. `doctor`, `stage0`, `smoke`, `controls`, immutable replay resume, diagnostic report generation, 182 tests, Ruff, and Pyright all passed. The checksummed record is `diagnostics/independent-public-acceptance.json` (SHA-256 `b163db88be0e42a4f8d557382fbd21433ce5dfe9deef8c6e38ce6d8afdc0c0d5`).
