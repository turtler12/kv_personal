# Multiquery launcher and development scorer review

## Verdict

The launcher command matches the frozen multiquery experiment: the V2 warm start, online target supervision, scale-v1 source captures, position adapter dimensions, eight-query maximum, 6,144/1,536 schedule, loss weights, MPS controls, and seed are all carried through unchanged. The scorer also implements the intended distinction between the lexicographically selected development artifact and the best checkpoint eligible for promotion.

Two fail-closed gaps should be fixed before relying on the scorer for a promotion decision. The launcher additionally needs its probe-result prerequisite bound to the current hypothesis and exact 69-item execution contract. These are evidence-integrity issues; they do not change training math or workload.

## Material findings

### P1: a completed run can omit scheduled evaluations and still be promotable

[`score-multiquery-run.py`](score-multiquery-run.py#L45) accepts every summary it happens to find and, at [lines 91–93](score-multiquery-run.py#L91), checks only that the last discovered step equals 6,144 for a completed run. A set containing step 0 and step 6,144 therefore passes completeness even if steps 1,536, 3,072, or 4,608 are missing. The frozen schedule requires evaluation at all five steps, and promotion selection is defined over those scheduled checkpoints.

Require the exact step set `{0, 1536, 3072, 4608, 6144}` when `DONE.json` exists. For a progress report, require the discovered steps to be the contiguous scheduled prefix through the latest completed evaluation. This prevents an incomplete evidence set from producing a promotion candidate.

### P1: run identity and hypothesis lineage are recorded but not verified

The scorer hashes the hypothesis at scoring time and hashes each checkpoint at [lines 78–86](score-multiquery-run.py#L78), but it never verifies `config.json`, `DONE.json`, the launch record, or checkpoint provenance against the frozen hypothesis and launcher command. A different run copied into the expected directory could be scored, and a hypothesis edit after launch would silently become the reported hash. The launcher records `hypothesis_sha256` at [lines 88–93](run-multiquery-v1.py#L88), which provides the needed immutable launch-time binding.

Before scoring, require the run configuration to match source `qwen3`, target `phi3`, V2 checkpoint SHA, online supervision, scale-v1 captures/case digest, position adapter dimensions, `queries_per_prefix=8`, schedule, seed, dtype/attention, and loss weights. Require the launch record hypothesis hash to equal the current frozen hypothesis hash, and verify each checkpoint's saved step and provenance. A completed decision should also parse and validate `DONE.json`, rather than treating existence alone as completion.

### P1: the execution-probe prerequisite is boolean-only

The training launcher accepts `multiquery-probe-v1-result.json` when `execution_passed` is truthy at [lines 48–53](run-multiquery-v1.py#L48). It does not verify that the result belongs to the current hypothesis, launch, capture files, or implementation, and it does not enforce the newly frozen `expected_query_loss_items=69`. A stale or manually incomplete probe result can therefore authorize the full run.

Bind the probe result to the probe launch/config/training log hashes and the current hypothesis SHA. Recompute from `training.jsonl` that there are 20 optimizer-step records and exactly 69 query records, with the frozen eight case IDs and seeded visit counts. Then derive `execution_passed`; do not accept an unbound boolean as the authority.

### P2: non-finite row values can evade consistency checks

The scorer checks that the recomputed native/mapped NLL difference is finite at [lines 58–68](score-multiquery-run.py#L58), but it does not separately require the stored `nll_delta` or summary values to be finite. In Python, comparisons such as `abs(finite - NaN) > tolerance` are false, so a serialized `NaN` can bypass the mismatch checks and contaminate thresholding and selection. Exact correctness fields are also consumed by truthiness without requiring booleans.

Reject non-finite stored deltas, summaries, baseline thresholds, and checkpoint metrics explicitly. Require correctness fields to be JSON booleans and scored-token counts to be integers. This is a small validation repair around the existing calculations.

## Correct behavior already present

- The full launcher refuses an existing output path, requires a successful functional-span exit, prelaunch verification, and successful execution probe, and checks for another active model experiment.
- The command uses the same V2/scaled-run training controls and changes only `--queries-per-prefix 8` plus the new output path.
- The scorer independently recomputes regressions, exact counts, natural NLL deltas, and natural-document improvements from row evidence.
- Mapped traces are checked for zero receiver-prefix forwarding.
- Development selection and promotion are separate: the best completed development artifact is always reported, while the promotion candidate is selected only from checkpoints satisfying all three conditions.
- The scorer never labels the route quality-certified; held-out protocol-v2 evaluation remains a later independent stage.

## Stop condition

The launcher command itself is consistent with the frozen experiment. The full launch should remain blocked until prelaunch verification exists, the execution probe passes with a bound 69-query record, and the scorer fixes the completed-step, provenance, and finite-value checks above.
