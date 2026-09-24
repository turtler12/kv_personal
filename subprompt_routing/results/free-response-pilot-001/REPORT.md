# Subprompt Routing MVP Benchmark Report

Status: **INCONCLUSIVE**

## Frozen benchmark scope

- Task mode: **free_generation**
- Categories: **addition, comparison, lookup**
- Suite: **ledger**
- Device: **mps**
- Transfer mode: **direct_approximate**
- Checker mode: **binary_verdict**

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### mapped

- Cases: 6
- Accuracy: 1
- Total latency p50 / p95: 1.16e+05 ms / 1.856e+05 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 4
- Retained truncations: 0

### native_cached

- Cases: 6
- Accuracy: 0.9167
- Total latency p50 / p95: 1.572e+05 ms / 2.384e+05 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 5
- Retained truncations: 1

### singleB

- Cases: 6
- Accuracy: 0.9167
- Total latency p50 / p95: 1.431e+05 ms / 2.139e+05 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 6
- Retained truncations: 1

## Candidate comparisons

### mapped_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 6
- Mean quality delta: 0.08333
- Quality delta 95% case-bootstrap interval: [0, 0.25]
- p50 / p95 speedup: 1.355x / 1.284x
- Mean paired-case speedup: 1.603x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex


Coverage: complete (18/18 rows).

Frozen case manifest: verified against protocol and execution metadata.

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

mapped: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 6 false rejections; verified-correct fraction 50.0%.

native_cached: across all retained attempts, 1 truncations and 1 incomplete formats; 0 checker false approvals; 6 false rejections; verified-correct fraction 41.7%.

singleB: across all retained attempts, 1 truncations and 1 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
