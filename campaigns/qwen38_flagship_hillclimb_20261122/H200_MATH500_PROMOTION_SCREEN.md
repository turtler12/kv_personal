# Guarded H200 MATH-500 promotion screen runner

`run_h200_math500_promotion_screen.py` is the local, fail-closed launcher for
`math500-promotion-screen-20261124.json`. It does not discover work, contact a
remote, fetch a model, or submit a GPU job by itself.

## Fixed contract

The runner pins and reports:

- source commit `cacdf71c8836bcde1f2d0757e7ebe75fa0f02b08`;
- the exact ordered 32 IDs and their prompt digests from the screen manifest;
- Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`;
- Qwen3.8-27B revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`;
- pair `qwen3.5-4b__qwen3.8-27b`, generic map `sup1k_s2_tok`, and math candidate
  `task_math500_t1024`;
- prompt strings, `math500@v1`, `math500_lenient@v1`, harness lock
  `9899c2d7a885`, population provenance, and stage order `formatting`, `thinking`,
  `math_map`;
- SHA256 pins for the manifest, model files, pair, recipes, and exact recovery
  implementation.

The supplied stage harness is
`campaigns/qwen38_flagship_hillclimb_20261122/math500_stage_harness.py`. It is a
regular local executable whose SHA256 must be supplied to the guard runner. It
uses `configs/pipelines/qwen3.5-4b-q38-math500-promotion-20261124.toml` and a
32-row schema-v2 lock derived from the frozen 500-row lock. Generation is always
delegated to `exact_id_recovery.py`; completed arms are scored by
`exact_score_recovery.py` with `math500@v1`. The harness pins the source commit,
model revisions, pipeline, eval config, lock, recovery tools, scorer, and scorer
worker hashes in every immutable evidence record.


## Mandatory guards

Every mode, including preflight, requires:

1. exactly one visible 140,000 MiB or larger H200;
2. an exact GPU UUID, bounded memory use and utilization, and no compute process;
3. an exact protected Jupyter PID and argv declaration, with no second Jupyter or
   ipykernel process;
4. absence of both explicitly named native and mapped recovery lock paths;
5. absence of active native/mapped provider recovery process command lines;
6. absent OpenRouter, AWS, and R2 credentials;
7. immutable source/config hashes and the pinned source commit as a local ancestor;
8. exact prior-stage declarations;
9. a nonblocking singleton runner lock and no-clobber report creation.

A lock file is treated as active even if it looks stale. An operator must resolve
ownership explicitly rather than having the runner guess.

## Modes and sequence

Run only one stage per invocation. Use a new report path each time.

```bash
python campaigns/qwen38_flagship_hillclimb_20261122/run_h200_math500_promotion_screen.py \
  preflight --stage formatting --gpu-uuid GPU-... \
  --protected-jupyter /operator/protected-jupyter.json \
  --native-recovery-lock /operator/native-provider-recovery.lock \
  --mapped-recovery-lock /operator/mapped-provider-recovery.lock \
  --harness /bundle/math500-stage-harness.py --harness-sha256 SHA256 \
  --output-root /results/math500-screen --report /reports/formatting-preflight.json
```

After reviewing preflight, run `probe-load` with the same identity and guard
arguments. Only after probe-load succeeds may `execute` be called, with
`--probe-report` pointing to that exact stage's probe report. The GPU state in the
probe report must still match. Execution is bounded by `--max-items` in `[1, 32]`,
with a default of 8. The harness chooses the first incomplete arm in fixed stage
order and runs only chunk zero, so every invocation is bounded by `--max-items`.
Repeated calls re-plan against canonical RowLogs under `<output-root>/kvt` and
resume without replacing prior rows. Exact panel locks and evidence JSON files
are create-once and may only be reused when byte-identical.

For later stages, declare exact predecessors in order:

```text
thinking: --completed-stage formatting
math_map: --completed-stage formatting --completed-stage thinking
```

`report` validates all guards and writes a fresh report without invoking the
harness. `preflight` also does not invoke the harness. No command in this document
was run against a GPU while preparing the bundle.
