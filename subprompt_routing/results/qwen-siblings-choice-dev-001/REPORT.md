# Subprompt Routing MVP Benchmark Report

Status: **INCONCLUSIVE**

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### adaptive

- Cases: 6
- Accuracy: 0.5
- Total latency p50 / p95: 4122 ms / 7122 ms
- Accepted-answer correctness: 0.4545
- False accepts: 6
- Unresolved invalid rows: 4
- Retained truncations: 0

### mapped

- Cases: 6
- Accuracy: 0.5
- Total latency p50 / p95: 3994 ms / 7292 ms
- Accepted-answer correctness: 0.5556
- False accepts: 4
- Unresolved invalid rows: 4
- Retained truncations: 0

### native_cached

- Cases: 6
- Accuracy: 0.5
- Total latency p50 / p95: 5266 ms / 1.868e+04 ms
- Accepted-answer correctness: 0.4545
- False accepts: 6
- Unresolved invalid rows: 4
- Retained truncations: 0

### no_context

- Cases: 6
- Accuracy: 0.1667
- Total latency p50 / p95: 1206 ms / 4223 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 6
- Retained truncations: 0

### shuffled

- Cases: 6
- Accuracy: 0
- Total latency p50 / p95: 3770 ms / 4157 ms
- Accepted-answer correctness: 0
- False accepts: 11
- Unresolved invalid rows: 6
- Retained truncations: 0

### singleB

- Cases: 6
- Accuracy: 0.5
- Total latency p50 / p95: 2539 ms / 2861 ms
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
- p50 / p95 speedup: 1.319x / 2.562x
- Mean paired-case speedup: 1.59x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 6
- Mean quality delta: 0
- Quality delta 95% case-bootstrap interval: [0, 0]
- p50 / p95 speedup: 1.277x / 2.623x
- Mean paired-case speedup: 1.936x


Coverage: complete (36/36 rows).

The singleB arm is an unchecked answer-only control. Its time is not time to a checked result.

adaptive: across all retained attempts, 0 truncations and 6 checker false approvals; 2 false rejections; verified-correct fraction 41.7%.

mapped: across all retained attempts, 0 truncations and 4 checker false approvals; 1 false rejections; verified-correct fraction 41.7%.

native_cached: across all retained attempts, 0 truncations and 6 checker false approvals; 1 false rejections; verified-correct fraction 41.7%.

no_context: across all retained attempts, 0 truncations and 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.

shuffled: across all retained attempts, 0 truncations and 11 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.

singleB: across all retained attempts, 0 truncations and 0 checker false approvals; 0 false rejections; verified-correct fraction 0.0%.
