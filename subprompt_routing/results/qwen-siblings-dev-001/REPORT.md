# Subprompt Routing MVP Benchmark Report

Status: **INCONCLUSIVE**

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### mapped

- Cases: 1
- Accuracy: 0
- Total latency p50 / p95: 1.778e+04 ms / 1.778e+04 ms
- Accepted-answer correctness: 0
- False accepts: 2
- Unresolved invalid rows: 1
- Retained truncations: 1

### native_cached

- Cases: 1
- Accuracy: 0
- Total latency p50 / p95: 2.423e+04 ms / 2.423e+04 ms
- Accepted-answer correctness: 0
- False accepts: 2
- Unresolved invalid rows: 1
- Retained truncations: 1

### no_context

- Cases: 1
- Accuracy: 0
- Total latency p50 / p95: 8402 ms / 8402 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 1
- Retained truncations: 1

### shuffled

- Cases: 1
- Accuracy: 0
- Total latency p50 / p95: 2.435e+04 ms / 2.435e+04 ms
- Accepted-answer correctness: 0
- False accepts: 2
- Unresolved invalid rows: 1
- Retained truncations: 1

## Candidate comparisons

### mapped_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 1
- Mean quality delta: 0
- Quality delta 95% case-bootstrap interval: [0, 0]
- p50 / p95 speedup: 1.363x / 1.363x
- Mean paired-case speedup: 1.363x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex


Coverage: INCOMPLETE; no pass is valid (4/36 rows).

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

mapped: across all retained attempts, 2 truncations and 2 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.

native_cached: across all retained attempts, 2 truncations and 2 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.

no_context: across all retained attempts, 2 truncations and 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.

shuffled: across all retained attempts, 2 truncations and 2 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
