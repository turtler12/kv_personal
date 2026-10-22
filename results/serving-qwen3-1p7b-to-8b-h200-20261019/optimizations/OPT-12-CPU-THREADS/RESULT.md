# OPT-12 result: CPU thread pools pinned to one thread

Status: **PROMOTED**  
Date: 2026-10-21 PDT, 2026-10-22 UTC  
Acceptance hardware: NVIDIA H200

## Decision

Promote the environment-only configuration below:

```text
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

The two independent primary 200-pair chat runs improved p50 by **2.51%** and
**2.08%**, with lower p95 in both runs. The long-prefix result was neutral at
**-0.10%** p50, the 128-token decode check improved by **3.37%**, and the
separate 200-pair simple-prompt A/B improved p50 by **1.29%** with p95
essentially neutral. Every paired gate preserved exact outputs.

## Paired results

| Workload | Pairs | Baseline p50 | Candidate p50 | Relative p50 | Baseline p95 | Candidate p95 | Exact outputs |
|---|---:|---:|---:|---:|---:|---:|---|
| chat, primary | 200 | 102.271 ms | 99.700 ms | **+2.51%** | 106.282 ms | 103.642 ms | 200/200 |
| chat, repeat | 200 | 102.575 ms | 100.446 ms | **+2.08%** | 106.992 ms | 104.206 ms | 200/200 |
| long prefix | 30 | 334.612 ms | 334.949 ms | **-0.10%** | 337.743 ms | 338.568 ms | 30/30 |
| decode 128 | 10 | 104.727 ms | 101.203 ms | **+3.37%** | 106.332 ms | 104.213 ms | 10/10 |
| simple prompt | 200 | 107.226 ms | 105.846 ms | **+1.29%** | 138.630 ms | 138.861 ms | 200/200 |

For the simple-prompt check, the raw file calls the arms `default` and
`threads1`; the table maps those to baseline and candidate. Its 0.232 ms p95
increase is approximately 0.17%, which is treated as essentially neutral.

## Correctness

All five raw results record `all_equal: true`. Across 640 matched pairs, every
candidate response matched its paired baseline response exactly.

## Production promotion

Production PID `29825` was checked through `/proc/29825/environ` on the H200.
The live process contained all four promoted values:

```text
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
```

## Scope and evidence

This promotion changes only process environment settings. No runtime source or
unrelated working-tree files were changed. The preserved evidence is indexed in
`raw/README.md`.
