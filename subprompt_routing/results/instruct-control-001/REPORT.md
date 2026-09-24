# Subprompt Routing MVP Benchmark Report

Status: **INCONCLUSIVE**

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### mapped

- Cases: 3
- Accuracy: 0.5
- Total latency p50 / p95: 5090 ms / 7201 ms
- Accepted-answer correctness: 0.6
- False accepts: 2
- Unresolved invalid rows: 2
- Retained truncations: 0

### native_cached

- Cases: 3
- Accuracy: 0.5
- Total latency p50 / p95: 4325 ms / 1.443e+04 ms
- Accepted-answer correctness: 0.6
- False accepts: 2
- Unresolved invalid rows: 2
- Retained truncations: 0

### no_context

- Cases: 3
- Accuracy: 0
- Total latency p50 / p95: 768.4 ms / 845.4 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 3
- Retained truncations: 0

## Candidate comparisons

### mapped_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 3
- Mean quality delta: 0
- Quality delta 95% case-bootstrap interval: [0, 0]
- p50 / p95 speedup: 0.8499x / 2.003x
- Mean paired-case speedup: 1.336x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex


Coverage: complete (9/9 rows).

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

mapped: across all retained attempts, 0 truncations and 2 checker false approvals; 0 false rejections; verified-correct fraction 50.0%.

native_cached: across all retained attempts, 0 truncations and 2 checker false approvals; 0 false rejections; verified-correct fraction 50.0%.

no_context: across all retained attempts, 0 truncations and 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
