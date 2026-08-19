# Validation and commit summary

## Requested deliverable index

1. Prior-experiment audit: `../audit/CANDIDATE_AUDIT.md` and `../audit/candidate-audit.json`.
2. Optimized-parameter justification and checkpoint hashes: the audit artifacts above, plus the frozen protocol and amendments under `../frozen/`.
3. Raw results, manifests, hashes, and acceptance: `../ruler/`, `../longbench/`, `../ttft/`, `FINAL_VALIDATION.json`, `report-manifest.json`, and the campaign-level `../SHA256SUMS`.
4. Blog-ready report: `BLOG_RESULTS.md` with provenance, audit, baselines, RULER, LongBench, TTFT, cost, confidence intervals, examples, limitations, and the inconclusive decision.
5. Exact reproduction commands: `../REPRODUCE.md`, mirrored at `../reproduction/REPRODUCE.md`, using a fresh timestamped output directory.
6. Code changes, commits, and tests: the sections below.

## Final artifact validation

- RULER: 1,440 unique `(case_id, variant)` rows, covering 240 frozen cases and six arms with 240 rows per arm. The strict acceptance workflow returned `invalid_experiment`, as recorded rather than overridden.
- LongBench v2: 240 unique `(case_id, variant)` rows, covering 60 frozen questions and four arms with 60 rows per arm. Malformed-answer and truncation counts were both zero.
- TTFT and cost: six required prefix-length cells, four arms per cell, 10 warmups and 30 measured repetitions per cell. Output status is `complete`.
- Hashes: the portable top-level `SHA256SUMS` has 49 entries covering every other campaign file, including nested hash manifests, and verifies with zero mismatches. It excludes only itself to avoid a recursive digest.

## Final test evidence

Tests ran on `ubuntu@192.222.53.114` with `/home/ubuntu/kv_cache/research/kv-transfer/.venv` (Python 3.12.14, torch 2.9.1+cu128, transformers 4.57.3):

- Ruff on changed report code and tests: passed.
- Pyright on `campaign_report.py`, `longbench_v2_runner.py`, and `split_gpu_ttft_cost.py`: 0 errors, 0 warnings.
- `tests/test_campaign_report.py`: 2 passed.
- Complete real-KV-transfer suite plus LongBench workflow regression: 316 passed.
- Focused RULER acceptance regression: 8 passed.
- Focused LongBench workflow regression after the direct-cache adapter fix: 4 passed.

## Code changes

- Faithfully load direct-base/base-feature optimized residual checkpoints and preserve stable `optimized_mapped` labeling.
- Correct shuffled-cache semantics by keeping positional keys fixed and independently shuffling values.
- Add official RULER freezing, balanced selection, six-arm execution, descriptive scoring, and fail-closed acceptance checks.
- Add exact-fit LongBench v2 freezing, constrained A/B/C/D decoding, four-arm scoring, paired bootstrap intervals, and sparse-category reporting.
- Fix direct-cache conversion and release/stream long-context caches to keep 64K evaluation within H100 memory.
- Add split-H100 synchronized TTFT measurement, component latency, GPU-seconds, active/reserved cost, bytes, memory, and break-even calculations.
- Add protocol-aware blog reporting with concise component tables, representative successes/failures, explicit validity limitations, provenance, and portable manifests.

## Campaign commits

- `cac89e6` RULER optimized direct/base handling
- `474ac9e` shuffled-cache control correction
- `f1a5dec` split-H100 TTFT and cost runner
- `c29eff0`, `6b6938c`, `bdf0c8b` exact-fit LongBench selection and length strata
- `36cf93c` RULER per-case GPU cache release
- `d81cfbe`, `025a7a7`, `31ebaa0` LongBench long-context memory reductions
- `8ebd745` LongBench direct-cache conversion fix
- `ae99920`, `6c2b054`, `0e95a54`, `426d640` frozen inputs, fitted config, reproduction commands, and prelaunch cost estimate
- `9c1315a` final RULER artifacts
- `372a28a` final LongBench v2 pilot artifacts
- `573d85b` final TTFT and cost artifacts
- `fd7b55b`, `c51bfc4` protocol-aware blog reporting and reproducible execution notes
- `0efcec9` final blog report and machine-readable summary
- `f0ab302`, `ee1f3b6` validation/commit summary and finalized deliverable package
- `6e22551` statically safe long-context cleanup plus final reporting validation
- `8565b24` final machine-readable verification and refreshed manifests

Only campaign-related files were staged in these result commits. Concurrent unrelated experiment artifacts remained uncommitted by this work.
