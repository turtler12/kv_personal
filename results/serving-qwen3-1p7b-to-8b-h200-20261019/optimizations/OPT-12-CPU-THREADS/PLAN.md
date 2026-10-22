# OPT-12: Pin CPU thread pools to one thread

Status: **PROMOTED**

## Hypothesis

The single-request, concurrency-one serving path does not benefit from large CPU
thread pools. Pinning common numerical-library thread pools to one thread may
reduce CPU scheduling noise and improve TTFT while leaving model execution and
generated outputs unchanged.

## Candidate

Promote these environment-only settings together:

```text
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

No runtime, model, mapper, cache, API, or benchmark code changes are part of the
candidate.

## Acceptance gate

1. Exact generated outputs in every matched baseline/candidate pair.
2. Repeatable p50 improvement in two independent 200-pair primary chat runs.
3. No material long-prefix regression.
4. Supporting improvement on the 128-token decode workload.
5. A separate 200-pair simple-prompt A/B must not contradict the primary result.
6. Verify all four variables in the promoted production process environment.
