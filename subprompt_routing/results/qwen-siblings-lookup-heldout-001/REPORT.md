# Subprompt Routing Closed-Choice Benchmark Report

Status: **FAIL**

## Frozen benchmark scope

- Task mode: **closed_choice**
- Categories: **lookup**
- Suite: **ledger**
- Device: **mps**
- Transfer mode: **direct_approximate**
- Checker mode: **binary_verdict**
- Options per task: **8**
- Interpretation: constrained single-label classification; this is not free-text generation evidence.

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### mapped

- Cases: 40
- Accuracy: 1
- Total latency p50 / p95: 9204 ms / 1.599e+04 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 2
- Retained truncations: 0

### native_cached

- Cases: 40
- Accuracy: 1
- Total latency p50 / p95: 1.919e+04 ms / 2.506e+04 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 2
- Retained truncations: 0

### no_context

- Cases: 40
- Accuracy: 0.2125
- Total latency p50 / p95: 1040 ms / 1253 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 40
- Retained truncations: 0

### shuffled

- Cases: 40
- Accuracy: 0.15
- Total latency p50 / p95: 9502 ms / 1.701e+04 ms
- Accepted-answer correctness: 0.1351
- False accepts: 64
- Unresolved invalid rows: 39
- Retained truncations: 0

### singleB

- Cases: 40
- Accuracy: 1
- Total latency p50 / p95: 7866 ms / 1.28e+04 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 40
- Retained truncations: 0

## Candidate comparisons

### mapped_vs_native_cached

- Status: **FAIL**
- Paired cases: 40
- Mean quality delta: 0
- Quality delta 95% case-bootstrap interval: [0, 0]
- p50 / p95 speedup: 2.085x / 1.567x
- Mean paired-case speedup: 1.853x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex


Coverage: complete (200/200 rows).

Frozen case manifest: verified against protocol and execution metadata.

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

mapped: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 2 false rejections; verified-correct fraction 97.5%.

native_cached: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 2 false rejections; verified-correct fraction 97.5%.

no_context: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.

shuffled: across all retained attempts, 0 truncations and 0 incomplete formats; 64 checker false approvals; 2 false rejections; verified-correct fraction 12.5%.

singleB: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
