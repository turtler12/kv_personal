# Implementation and verification summary

## New code

- Added the pinned public RULER import, balanced-case, six-arm runner, scoring, hallucination metrics, negative controls, and fail-closed acceptance workflow.
- Added deterministic LongBench v2 exact-fit sampling, constrained-choice scoring, split-GPU execution, resumable output, direct-cache conversion, and bounded 64K cache lifetimes.
- Streamed learned residual base features one layer at a time so the selected optimized arm fits an 80GB H100 without changing its computation.
- Added synchronized split-H100 TTFT, mapping-only latency, GPU-seconds, transfer bytes, peak memory, configurable pricing, and empirical break-even reports.
- Added a frozen-evidence final report generator that emits `summary.json` and `RESULTS.md` with recall, quality, TTFT, cost, confidence intervals, validity gates, and a fail-closed conclusion.

## Campaign commits

- `f8cfd5f`: audit prior Qwen sibling artifacts and candidate provenance.
- `448d2f7`, `09b1437`, `0d7f0b3`, `193a610`, `474ac9e`, `2819d8c`, `fa97ca8`: freeze and complete the RULER workflow and acceptance evidence.
- `774c8aa`, `893fc84`, `46fe4e8`, `2de2279`, `8ebd745`, `025a7a7`, `31ebaa0`: freeze and complete the LongBench workflow, including 64K integration and memory fixes.
- `0d6ac0a`, `c5e38d3`, `2d85d63`, `f1a5dec`: implement TTFT and cost measurement.
- `4810209`, `fb820b6`, `fffaca2`, `a45fdf6`: implement and complete the final evidence report, including exact position-slice semantics.
- `daa23f2`, `78ca95b`: freeze reproduction instructions and final report metadata before final evaluation.
- `8be7b46`, `271b448`: commit the complete evidence bundle and its final reporting clarification.

## Tests and runtime validation

- Final report and LongBench CPU workflows: 30 passed.
- RULER recall, runner, and protocol workflows: 20 passed, 1 skipped.
- RULER acceptance workflow: 8 passed.
- Split-GPU TTFT workflow: 7 passed.
- Campaign torch environment on the H100 host, residual and TTFT tests: 31 passed.
- Final report generator after table expansion: 26 passed.
- Runtime completion checks: RULER 240 cases and 1,440 rows, LongBench 60 cases and 240 rows, TTFT six prefix cells with 10 warmups and 30 measured repetitions per cell.

The local Python 3.13 torch import aborts before collection, so torch-dependent tests were run successfully in the campaign's pinned Python 3.12.13, torch 2.9.1+cu128 environment on the H100 host.
