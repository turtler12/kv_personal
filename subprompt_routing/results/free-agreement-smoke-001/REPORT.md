# Subprompt Routing MVP Benchmark Report

Status: **INCONCLUSIVE**

## Frozen benchmark scope

- Task mode: **free_generation**
- Categories: **lookup**
- Suite: **ledger**
- Device: **mps**
- Transfer mode: **direct_approximate**
- Checker mode: **source_answer_agreement**

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### native_cached

- Cases: 1
- Accuracy: 0
- Total latency p50 / p95: 2.538e+05 ms / 2.538e+05 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 1
- Retained truncations: 1

## Candidate comparisons

### mapped_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex


Coverage: INCOMPLETE; no pass is valid (1/3 rows).

Frozen case manifest: verified against protocol and execution metadata.

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

native_cached: across all retained attempts, 2 truncations and 2 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
