# OPT-13 result: GPU0 NUMA affinity

Status: **REJECTED**  
Date: 2026-10-21 PDT, 2026-10-22 UTC  
Acceptance hardware: NVIDIA H200

## Decision

Reject pinning the GPU0 service to NUMA node 1 CPUs `48-95,144-191`. The
candidate used `taskset` plus the four promoted thread environment variables,
but both 200-pair measurements regressed. Exact outputs passed throughout.

## Results

| Workload | Unpinned p50 | NUMA-pinned p50 | Relative p50 | Exact outputs |
|---|---:|---:|---:|---|
| canonical chat | 106.657 ms | 112.159 ms | **-5.16%** | 200/200 |
| simple prompt | 107.020 ms | 110.683 ms | **-3.42%** | 200/200 |

In `numa1-simple-200.json`, the labels are misleading: port 8000 `threads1` is
the unpinned production service, while port 8004 `default` is the NUMA-pinned
candidate. The table above maps those labels to their actual configurations.
The raw file's `threads1_improvement_pct` uses the pinned value as its
denominator; stated as pinned regression relative to unpinned production, the
change is approximately 3.42%.

## Disposition

No production change. Preserve the raw evidence in `raw/` and leave the live
service unpinned with the four single-thread environment settings unchanged.
