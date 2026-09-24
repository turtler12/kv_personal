# Subprompt Routing MVP Benchmark Report

Status: **INCONCLUSIVE**

## Frozen benchmark scope

- Task mode: **free_generation**
- Categories: **addition, comparison, lookup**
- Suite: **ledger**
- Device: **mps**
- Transfer mode: **direct_approximate**
- Checker mode: **ledger_evidence**

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### mapped

- Cases: 3
- Accuracy: 1
- Total latency p50 / p95: 8.073e+04 ms / 9.743e+04 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 0
- Retained truncations: 0
- Truncated independent checker references: 0
- Invalid independent checker reference formats: 0

### native_cached

- Cases: 3
- Accuracy: 1
- Total latency p50 / p95: 1.546e+05 ms / 1.743e+05 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 0
- Retained truncations: 0
- Truncated independent checker references: 0
- Invalid independent checker reference formats: 0

### singleB

- Cases: 3
- Accuracy: 1
- Total latency p50 / p95: 1.296e+05 ms / 1.436e+05 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 3
- Retained truncations: 0
- Truncated independent checker references: 0
- Invalid independent checker reference formats: 0

## Candidate comparisons

### mapped_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 3
- Mean quality delta: 0
- Quality delta 95% case-bootstrap interval: [0, 0]
- p50 / p95 speedup: 1.915x / 1.789x
- Mean paired-case speedup: 1.614x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex


Coverage: complete (9/9 rows).

Frozen case manifest: verified against protocol and execution metadata.

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

mapped: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 100.0%.

native_cached: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 100.0%.

singleB: across all retained attempts, 0 truncations and 0 incomplete formats; 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
