# Subprompt Routing MVP Benchmark Report

Status: **INCONCLUSIVE**

Passing these predeclared gates qualifies only this bounded MVP experiment; it is not production approval.

## Arm aggregates

### mapped

- Cases: 2
- Accuracy: 1
- Total latency p50 / p95: 574.8 ms / 602 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 0
- Retained truncations: 0

### native_cached

- Cases: 2
- Accuracy: 1
- Total latency p50 / p95: 1080 ms / 1210 ms
- Accepted-answer correctness: 1
- False accepts: 0
- Unresolved invalid rows: 0
- Retained truncations: 0

### no_context

- Cases: 2
- Accuracy: 0
- Total latency p50 / p95: 188.4 ms / 200.5 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 2
- Retained truncations: 0

### singleB

- Cases: 2
- Accuracy: 1
- Total latency p50 / p95: 407.8 ms / 421.6 ms
- Accepted-answer correctness: unavailable
- False accepts: 0
- Unresolved invalid rows: 2
- Retained truncations: 0

## Candidate comparisons

### mapped_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 2
- Mean quality delta: 0
- Quality delta 95% case-bootstrap interval: [0, 0]
- p50 / p95 speedup: 1.879x / 2.01x
- Mean paired-case speedup: 1.898x

### adaptive_vs_native_cached

- Status: **INCONCLUSIVE**
- Paired cases: 0
- Mean quality delta: unavailable
- Quality delta 95% case-bootstrap interval: unavailable
- p50 / p95 speedup: unavailablex / unavailablex
- Mean paired-case speedup: unavailablex
