# Subprompt Routing Closed-Choice Benchmark Report

Status: **INCONCLUSIVE**

## Frozen benchmark scope

- Task mode: **closed_choice**
- Categories: **lookup**
- Suite: **ledger**
- Device: **mps**
- Transfer mode: **direct_approximate**
- Checker mode: **source_choice_agreement**
- Options per task: **8**
- Interpretation: constrained single-label classification; this is not free-text generation evidence.

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### mapped

- Cases: 6
- Accuracy: 1
- Total latency p50 / p95: 8370 ms / 1.329e+04 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 0
- Retained truncations: 0

### native_cached

- Cases: 6
- Accuracy: 1
- Total latency p50 / p95: 1.51e+04 ms / 4.461e+04 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 0
- Retained truncations: 0

### shuffled

- Cases: 6
- Accuracy: 0.3333
- Total latency p50 / p95: 8128 ms / 1.846e+04 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 5
- Retained truncations: 0

### singleB

- Cases: 6
- Accuracy: 1
- Total latency p50 / p95: 8675 ms / 2.228e+04 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 6
- Retained truncations: 0

## Candidate comparisons

### mapped_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 6
- Mean quality delta: 0
- Quality delta 95% case-bootstrap interval: [0, 0]
- p50 / p95 speedup: 1.804x / 3.356x
- Mean paired-case speedup: 2.222x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex


Coverage: complete (24/24 rows).

Frozen case manifest: verified against protocol and execution metadata.

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

mapped: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 100.0%.

native_cached: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 100.0%.

shuffled: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 33.3%.

singleB: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
