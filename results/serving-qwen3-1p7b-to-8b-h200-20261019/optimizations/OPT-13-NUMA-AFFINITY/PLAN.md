# OPT-13: GPU-local NUMA affinity

Status: **REJECTED**

## Hypothesis

Pin the GPU0 service to its local NUMA node to reduce CPU scheduling and memory
locality noise. GPU0 maps to NUMA node 1, CPUs `48-95,144-191`.

## Candidate

Run the service through `taskset -c 48-95,144-191` while retaining the four
promoted single-thread settings:

```text
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

## Gate

Require exact outputs and a TTFT improvement on the canonical 200-pair chat
workload. Use the independent 200-pair simple-prompt run as a supporting check.
Do not change production if either workload regresses materially.
