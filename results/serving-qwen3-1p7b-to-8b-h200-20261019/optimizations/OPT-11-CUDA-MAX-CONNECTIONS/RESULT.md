# OPT-11 result: CUDA_DEVICE_MAX_CONNECTIONS=1

Status: **REJECTED_UNSTABLE_NO_WIN**
Date: 2026-10-21 PDT, 2026-10-22 UTC
Acceptance hardware: NVIDIA H200

## Decision

Reject `CUDA_DEVICE_MAX_CONNECTIONS=1`. The initial 100-pair chat screen showed
a 2.41% p50 improvement, but the decisive 200-pair chat rerun reversed to a
0.82% p50 regression and also worsened p95. The small supporting gains were not
stable enough to justify changing the runtime environment.

## Paired results

| Workload | Pairs | Baseline p50 | Candidate p50 | Relative p50 | Baseline p95 | Candidate p95 | Exact outputs |
|---|---:|---:|---:|---:|---:|---:|---|
| chat, initial | 100 | 105.685 ms | 103.135 ms | +2.41% | 118.143 ms | 106.106 ms | 100/100 |
| long prefix | 30 | 337.692 ms | 333.427 ms | +1.26% | 340.802 ms | 336.853 ms | 30/30 |
| decode 128 | 10 | 104.472 ms | 103.926 ms | +0.52% | 108.489 ms | 105.475 ms | 10/10 |
| chat, decisive | 200 | 102.160 ms | 103.001 ms | **-0.82%** | 106.113 ms | 106.767 ms | 200/200 |

Every raw result records `all_equal: true`, so all 340 paired requests preserved
exact generated outputs. Performance nevertheless failed the repeatability gate.

## Evidence and disposition

- `raw/maxconn1-chat.json`
- `raw/maxconn1-long.json`
- `raw/maxconn1-decode128.json`
- `raw/maxconn1-chat-200.json`
- No runtime changes were made or promoted.
