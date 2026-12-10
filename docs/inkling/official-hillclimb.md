# Official quality hillclimb, December 10

The target is near-native Small quality with lower end-to-end prefill time. The official quality lane evaluates one frozen mapper chosen on development data on **13 benchmarks ×100 questions**, preserving exact original prompts and output budgets. It does not choose which passage Mini reads: Mini sees the entire translated prefix; Small receives a deterministic opening and document tail. Auxiliary candidates additionally run the same fixed early Small blocks over every prefix token; this is recorded explicitly and is not token selection.

## Frozen evidence

- Canonical suite: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-official/suite/` (`membership.json`, exact plans, scorer/source definitions, disjointness audit).
- Existing measured baseline: `../frozen/baseline/paired.jsonl`, 1,100 questions, three actual answers each. All 11 original tasks are complete. These questions have been exposed previously and are a **regression panel**, not an untouched test set.
- New MATH-500 and DevEval inputs: `../supplemental-inputs/`. Each has 100 selected questions; selection seed 20261210. Math excludes 24 historically exposed questions. DevEval uses canonical v 2 with no source-length filter. Their native controls and transfer scores are pending.
- Stable graph: [official-hillclimb.html](figures/official-hillclimb.html). Missing scores appear as pending, never zero.

## Benchmark contracts

| Source task | Questions | Mode | Repository scorer | Output budget | Documents |
|---|---:|---|---|---:|---:|
| arc_chat@off | 100 | generate | letter | 2048 | 100 |
| bamboo@off | 84 | choice | frozen_option_mean_nll | all option tokens | 22 |
| contractnli@off | 100 | choice | frozen_option_mean_nll | all option tokens | 46 |
| deveval@off | 100 | generate | deveval | 2048 | 50 |
| hellaswag@off | 100 | choice | frozen_option_mean_nll | all option tokens | 100 |
| locomo@off | 100 | generate | locomo | 2048 | 10 |
| longbench2_chat@off | 100 | generate | letter | 2048 | 100 |
| math500@off | 100 | generate | math500 | 4096 | 100 |
| mrcr@off | 100 | generate | mrcr | 2048 | 100 |
| piqa@off | 100 | choice | frozen_option_mean_nll | all option tokens | 100 |
| quality_chat@off | 100 | generate | letter | 2048 | 41 |
| ruler@off | 100 | generate | ruler | 2048 | 100 |
| zebralogic@off | 100 | generate | letter | 4096 | 100 |

BAMBOO is the declared mixture of 84 canonical 16 K examples and 16 distinct examples from the same-release 4 K source. LongBench v 2 includes 23 prompts above 32 K (maximum 64,705 tokens); no prompt is truncated. Choice tasks use frozen mean option token negative-log-likelihood; mapped continuations are teacher-forced and prove every receiver-cache restoration. Generation is greedy, seed 42, thinking off, with the original per-task caps. Partial-credit metrics stay partial-credit; a mean score ratio is not an accuracy percentage.

## Execution and validation

The primary candidate must be frozen before official evaluation. Training/calibration/reconstruction documents and synthetic fit/dev/confirmation prompts are compared against all 1,300 official UIDs, token hashes and context hashes. This exact-identity audit cannot establish absence of shared substrings or pretraining contamination. New confirmation answers are not used to alter the sample or candidate.

The durable dispatcher waits for an explicit host-owner GPU lease, then holds its own shared host lock. Existing services and paused supervisors are managed by their owners. Each phase checks config, code and checkpoint hashes; failed partial batches remain for audit. A successful chunk is scored, uploaded, and downloaded for verification before disposable activation tensors are removed.

The quality path uses the existing batch 8 decoder with native batch membership preserved. Trained depth 6/12/24 checkpoints accept the corresponding early states from a full 48-visit capture; that slower capture is an evaluation implementation, not a latency claim. TP 8 donor capture, BF 16 map weights/features and the actual fixed map row chunk (4,096 for the aux11 development proof; 8,192 for the aux17 candidate) are explicit settings. GPU source-state/map-output parity and a short decode comparison against the production transport are required before linking quality to its latency. Small's original prompt IDs, fixed-tail boundaries, all six state groups at 48 receiver visits, and all 8 receiver ranks are checked.

A native-Small auxiliary candidate pins both checkpoints in one `recipe_digest`. It executes five, eleven or seventeen complete Small blocks, then constructs K/V at the next global block without completing that attention operation. An optional flag copies the completed early blocks’ six state groups exactly. The disk evaluator captures all eight ranks at all original prefix positions and invokes the same live `AuxMapper.replace_globals` function (BF16, 512-row chunks), then uses the existing batch decoder. Every auxiliary trace, matrix hash, fixed tail and final receiver cache is retained in the answer evidence. This composite path requires its own live-versus-disk state parity check.

Canonical DevEval tests run in an isolated CPU container using the pinned source archive and original dependency constraints. Its pass@1 scorer and timeout retry rule are unchanged. Batched scoring restores the harness once per answer arm. Math uses the repository's pinned math-verify 0.8.0 harness. Environment locks and reference-code diagnostics are retained.

## Finite schedule and reporting

Prior measured batch-generation time alone was 3.6 GPU-host hours; prior phase intervals were approximately 3.6 h for the 500-question DeepSeek shard and 4.5 h for the 600-question Inkling shard, with some interruption/startup overhead and incomplete capture intervals. The plan is a single complete candidate across both hosts after nomination, with new 200 native controls on DeepSeek first. These are planning observations, not guaranteed runtimes. Deadline:17:44 UTC; incomplete tasks keep their actual denominator.

Every candidate gets its own paired JSONL, checkpoint/index hashes, fixed policy, full raw answers/output token IDs, official scorer receipts, and interesting flags. The report shows actual paired counts and document-bootstrap confidence intervals; questions from one document are not treated as independent documents. Actual optimized-native latency is measured separately on identical prompts/hardware. CPU disk-stage runtime is never substituted for serving TTFT.
