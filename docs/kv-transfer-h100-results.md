# Dual-H100 KV-transfer experiment results

## Status

**Production decision: NO-GO for the current learned linear KV mapper.**

The mapper improves substantially over direct cross-model cache reuse, preserves most multiple-choice task quality, and can be executed end to end. It does not satisfy the primary fidelity gate. The strongest retained Qwen3 1.7B to 4B run reached 65% next-token agreement against an 80% requirement, and free-running generations diverged after 2.45 tokens on average.

The final reserved WikiText test slice was intentionally not consumed. Numerical conditioning, calibration diversity, and hidden-boundary suffix recomputation were tested prospectively on non-final data. None met its frozen promotion rule.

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

### 7. Test a learned hidden anchor plus real target suffix recomputation

KV alone cannot initialize target suffix recomputation because the KV projections are lossy. The next experiment therefore retained the mapped lower `k=24` KV, learned a separate FP64 standardized ridge map from a source hidden-state tap to a target boundary input, and executed the real remaining target layers. The frozen pairs were source tap 9 to target layer 12, tap 14 to layer 18, and tap 19 to layer 24, with ridge lambdas 0.01, 0.1, 1.0, and 10.0.

The maps were fit on 112 pinned FineWeb-edu prompts and checked on 16 internal holdout prompts. Hidden-state cosine looked deceptively strong: approximately 0.990 at boundary 12, 0.950 at boundary 18, and 0.936 at boundary 24. The causal experiment showed that this geometric similarity was not sufficient for decoding fidelity.

The authoritative pilot used 16 exact preflight-audited WikiText train chunks, all disjoint from prior measured artifacts. The exact suffix control reproduced both caches and logits with zero maximum absolute error. Operational controls using exact target boundary hidden states recovered the mapped-to-exact KL gap as follows:

| Target boundary | Recomputed target layers | Oracle gap recovery | Theoretical target-layer speedup |
|---:|---:|---:|---:|
| 12 | 24 / 36 | 0.8134 | 1.5x |
| 18 | 18 / 36 | 0.6977 | 2.0x |
| 24 | 12 / 36 | 0.4924 | 3.0x |

Only boundary 12 crossed the frozen 0.80 oracle-feasibility rule. The protocol therefore froze boundary 12, source tap 9, and lambda 0.01 before confirmation. This was intentionally carried forward even though its pilot candidate metrics were already poor.

The 48-sample confirmation used the exact separately preflight-audited chunks and produced no execution failures:

| Metric | Mapped KV baseline | Exact-boundary oracle | Learned hidden anchor | Gate |
|---|---:|---:|---:|---:|
| Forced 32-step KL | 0.5970 | 0.0651 | 1.2566 | diagnostic |
| KL-gap recovery | 0.0000 | 0.8910 | -1.5939 | at least 0.8000 |
| Next-token top-1 | 0.6875 | 0.9375 | 0.4792 | at least 0.8000 |
| Top-1 Wilson 95% lower bound | n/a | n/a | 0.3447 | at least 0.7500 |
| Continuation PPL ratio | 1.2255 | 1.0407 | 1.2058 | at most 1.2500 |
| Mean exact rollout prefix, 32 tokens | 2.3542 | 10.5625 | 0.8958 | diagnostic |

The candidate passed only the perplexity-ratio gate. It made multistep KL substantially worse than mapped KV alone, failed both top-1 gates, and could not meet the 2x speed target because boundary 12 has a 1.5x theoretical target-layer ceiling. The instrumented H100 path was also unoptimized and slower than exact target prefill, at 0.165x; this is reported only as an H100 hardware deviation, not an L40S latency acceptance result.

Three implementation defects were found through real H100 feedback rather than hidden: the first partial pilot mixed full-prefill and incremental-decode numerical paths, the second completed pilot applied an exclusive offset as inclusive, and the initial selection code gated the candidate rather than the protocol's oracle boundary. All three artifacts were preserved. The comparator and offset were corrected and the 16-sample pilot rerun; all 16 pilot and all 48 confirmation hashes then matched the frozen preflight. The selection was deterministically recomputed from the already-frozen rule and written before confirmation.

Decision: reject this hidden-anchor method for the 1.7B to 4B pair. Do not run the conditional final evaluation. The reserved WikiText test slice and task evaluations remain untouched.

Authoritative artifact: `diagnostics/e6-hidden-anchor-audit.json`, SHA-256 `e90a2fa69b41460d29ad354de82d22001a51e52a0c7c0d8fb142738f8e056f51`. The confirmation artifact SHA-256 is `d4ae2659d7e202d449c065c7e1efd75ee9db3aed364bd4738b1e724b99159406`.

An independent post-run recheck recomputed the decision from the raw 288
confirmation rows, verified every authoritative artifact checksum, confirmed
the retained `mapper-k24.safetensors` digest, found no overlap with earlier
measured artifacts, and confirmed that the reserved test split was untouched.
It also made two representation details explicit:

- The runtime artifact hashes token arrays as compact JSON, while the frozen
  preflight used comma-separated token IDs. The digest strings therefore differ.
  Rehashing the stored token arrays with the frozen preflight encoding matched
  all 16 pilot and all 48 confirmation samples exactly, with zero pilot-to-
  confirmation overlap.
- The reported recovery, `-1.5939`, is the mean of the 48 per-sample recovery
  ratios used by the implementation. Applying the same formula once to the
  aggregate KL means gives `-1.2401`. Both are negative and fail the frozen
  `0.80` gate, so this estimand distinction does not change the decision.

Independent recheck artifact:
`diagnostics/e6-hidden-anchor-independent-recheck.json`, SHA-256
`0c7d2c3753a8220c096b34be044013279e5e65ef0d5cf408bcc233dc125e48f7`.

## Root-cause conclusion

The evidence rules out several narrow explanations:

1. **Not a cache injection or target execution bug.** Reinjection and broad oracle interventions recover near-exact behavior.
2. **Not primarily insufficient rank.** KL improves gradually through k=24, but no tested rank closes the fidelity gap.
3. **Not primarily numerical conditioning.** Standardized FP64 ridge changes KL negligibly.
4. **Not primarily too few sampled positions.** Holding 128,000 positions fixed and quadrupling document diversity helps modestly, but not beyond the frozen uncertainty threshold.
5. **Not localized to a small layer set or one cache component.** Recovery requires replacing most of the upper stack.
6. **Not repaired by a static hidden-state anchor.** Even a boundary-12 map with 0.990 held-out hidden cosine worsens forced-decoding KL; the exact hidden-state oracle succeeds, isolating the learned bridge as the failure.

The current evidence is most consistent with a **model- and context-dependent nonlinear representation mismatch that accumulates across target layers**. A single static per-layer linear KV transform is too weak for faithful free-running transfer between these checkpoints.

## Best next research steps

Run these as new hypotheses, not post-hoc tuning on the exhausted validation slices:

1. **Construct and test an exact shared-layer checkpoint pair.** This is now the strongest production direction because it avoids learning a cross-model representation bridge. It still needs a real aligned checkpoint pair, not only toy and deterministic-probe evidence.
2. **Train a context-conditioned bridge end to end.** Replace static least-squares KV and hidden maps with a small gated or low-rank residual mapper conditioned on hidden state, token position, or attention statistics.
3. **Use rollout-aware objectives.** Train the bridge against target logits and multi-step forced-decoding KL, not only representation reconstruction. High hidden cosine did not predict causal fidelity.
4. **Test closer model pairs.** Repeat the protocol for same-size or structurally aligned checkpoints. The 1.7B to 4B jump changes both width and depth.
5. **Freeze new data and rules before another learned branch.** Keep test chunks 100 through 143 reserved until a genuinely new method passes prospective pilot and confirmation gates.

Latency remains intentionally unmeasured for the rejected mapper because the public workflow gates latency on quality. Any later H100 timings should be labeled as hardware deviations from the declared L40S production gate.

## Final verification authority

`diagnostics/whole-result-acceptance.json` is the authoritative aggregate acceptance record. On deployed commit `0f5d792`, real-checkpoint `doctor`, `stage0`, `smoke`, and `controls` passed; a completed replay resumed without changing its SHA-256; the diagnostic report regenerated as complete; and the repository-wide gate passed 182 tests, Ruff, and Pyright. The earlier `diagnostics/final-research-report.json` remains a scientific snapshot from commit `6a06c60` and its 156-test validation count is superseded by the whole-result record.

An independent read-only audit is preserved at `diagnostics/independent-recheck.json` (SHA-256 `b20dceb708e6c7a4e26efdd844d7076c36122b9304b4ccd8a918e4d9c83ecb1b`). It confirmed the E1 NO-GO and conditional-stop decisions, and classified the historical all-attempts-terminal claim as partial because the two abandoned aliases remain unchanged.

Direct public-interface acceptance was then rerun on acceptance commit `7886216` and independently verified. `doctor`, `stage0`, `smoke`, `controls`, immutable replay resume, diagnostic report generation, 182 tests, Ruff, and Pyright all passed. The checksummed record is `diagnostics/independent-public-acceptance.json` (SHA-256 `b163db88be0e42a4f8d557382fbd21433ce5dfe9deef8c6e38ce6d8afdc0c0d5`).

The hidden-anchor extension was finally verified on report commit `e417d82`. The repository-wide suite passed 188 tests; the focused real-KV suite passed 164 tests locally and on the H100 host; Ruff passed; and Pyright reported zero errors when explicitly bound to the locked CUDA environment. The public `capture-fit` CLI, authoritative 16-sample pilot, and frozen 48-sample confirmation all completed on real Qwen3 checkpoints. Their acceptance decision is `diagnostics/e6-hidden-anchor-audit.json` (SHA-256 `e90a2fa69b41460d29ad354de82d22001a51e52a0c7c0d8fb142738f8e056f51`).
