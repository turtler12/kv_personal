# Compact BMM sparse-alignment candidate v1

This directory is an isolated, opt-in CPU candidate. It does not modify the
frozen alignment, pipeline, benchmark, or protocol modules.

`candidate.apply_alignment_bmm(features, plan, edge_chunk_size=1024)` accepts
the frozen `SparseTokenAlignment` API and the same
`[..., source_sequence, feature]` layout as the existing sparse application.
It reuses the plan's canonical degree buckets and edge order. Exact-degree rows
are gathered in groups whose total edge count is bounded by `edge_chunk_size`,
then reduced with compact batched `torch.matmul`. A row whose degree exceeds the
bound is reduced through consecutive canonical chunks. No full
target-by-source dense plan is constructed.

## CPU verification

Run from the repository root:

```sh
OMP_NUM_THREADS=1 research/kv-transfer/.venv/bin/python -m pytest -q \
  results/cache-alignment-optimization-20260928/bmm-candidate-v1/test_candidate.py

research/kv-transfer/.venv/bin/python -m ruff check \
  results/cache-alignment-optimization-20260928/bmm-candidate-v1/candidate.py \
  results/cache-alignment-optimization-20260928/bmm-candidate-v1/test_candidate.py

PYTHONPATH=research:results/cache-alignment-optimization-20260928/bmm-candidate-v1 \
  research/kv-transfer/.venv/bin/python -m pyright \
  results/cache-alignment-optimization-20260928/bmm-candidate-v1/candidate.py \
  results/cache-alignment-optimization-20260928/bmm-candidate-v1/test_candidate.py
```

The targeted suite has 24 tests covering dense GEMM, the existing sparse
implementation, a float64 CPU reference, outputs and gradients, variable
interval lengths, mixed degrees, duplicate spans, multiple zero-width
special/padding-like offsets, exact chunk boundaries, degrees above the chunk
bound, arbitrary leading dimensions, repeated determinism, empty targets,
validation, the gather bound, and absence of dense-plan construction.

[`cpu-evidence.json`](cpu-evidence.json) binds the candidate, tests, and frozen
sparse module. With one excluded warmup and five measured single-thread CPU
repetitions on `[22, 1546, 512]`, the candidate was bitwise equal to dense GEMM
for that case, while the existing sparse application differed by
`2.384185791015625e-07` maximum absolute error. Across the smaller evidence
cases, candidate-versus-dense maximum error ranged from zero to
`5.960464477539063e-08`; candidate gradient error reached
`2.384185791015625e-07` in the forced degree-above-bound case.

The candidate is slower on this CPU measurement: median application time was
52.322 ms, versus 40.199 ms for the existing sparse reducer and 27.501 ms for
dense GEMM. This is a numerical-kernel candidate, not a CPU speed improvement.

## Limits

CPU accumulation and timing do not predict MPS accumulation or full-pipeline
latency. The candidate has not loaded model weights, run on MPS/GPU, or entered
the frozen benchmark. It has no quality, parity, speed-gate, route, or
certification status. Any integration must face the unchanged first-logit, KL,
generated-output, and paired-speed gates.
