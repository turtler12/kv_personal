# ifc_J-pipeline: requests from agent J (pipeline + sync)

No frozen file was edited. Everything below is either a doc update to SCHEMAS.md or wiring that phase 3 owns.

## 1. SCHEMAS.md section 2, `step_key`: `out` is the LOGICAL output key (doc change)
- **What.** `out` = h16 of exactly the config fields the output is a function of:
  - `kvt.pipeline.dag.{answers_out, stats_out, fit_out, control_out, result_out}`;
  - mapped / control evals embed the fit / control logical key in place of the digest.
- **Why.** The content keys can't be computed at plan time:
  - `answers_key` needs the prompt sha and the stop ids;
  - `run_key` needs the stage-1 doc sha;
  - a mapped `result_key` needs the map digest, which only exists after the fit (ext critic L1).
- **What the logical key gives.** The plan stays stable across a fit finishing, and `kvt step <key>` can find its node.
- **What bodies do.** They resolve the real keys and paths when they run.
- **Proposed text.** "`out` = the node's logical output key (configs only; `kvt/pipeline/dag.py`); content keys are resolved by the step body."

## 2. SCHEMAS.md section 11: ledger meta keys and new hot-only names (doc change)
- **Ledger `meta` keys:**
  - `pipeline`, `pipeline_path`, `runner_pid`, `pod`, `plan_sha`;
  - `stop:<step_key>` = `finalize` | `pause`;
  - `stop_runner`.
- **New hot-only names:**
  - `_hot/push.lock` (the one-I/O-stream flock);
  - `_hot/push_snapshot/`;
  - `_hot/restore_displaced/<relpath>.<ts>` (hot files that restore replaced; never deleted);
  - `_hot/setup/*.log`;
  - `_hot/runner.log`.
- **One runner per pod.** `kvt run` refuses while another live runner owns the ledger.

## 3. `kvt/cli.py` (phase 3 wiring)
- **`kvt run P --only <kind,...>`** → `kvt.pipeline.runner.run(P, plan_only=..., takeover=..., kinds=...)`. `scripts/pod_setup.sh` builds the scorer envs this way; it calls `run(..., kinds=("scorer_env",), restore=False)` through `python -c` until the flag exists.
- **`kvt restore --pipeline P`** → `kvt.store.sync.restore_report(kvt.pipeline.runner.restore_scope(kvt.pipeline.dag.plan(kvt.pipeline.dag.load_context(P))))`. `restore_scope` = `runs/<p>/` plus every node body's `inputs() + outputs()`.
- **`kvt push`** already calls `sync.push(relpaths or None)`. `kvt push --resume none|moments|other|all` would expose `push(resume=...)`.

## 4. `kvt/pipeline/steps.py` (phase 3): what the runner expects
- **Bodies.** Register one body factory per step kind with `@kvt.pipeline.dag.register_body("<kind>")`:
  - the factory signature is `(node, ctx) -> StepBody{outputs, inputs, done, run}`;
  - `node.spec.args` holds the plain arguments: pair, map, control, eval, arm label, model, items, n / rows, scorer, plot, endpoint, backend;
  - `kvt run` refuses to start if a DAG kind has no body.
- **`run_step(key)`:**
  ```python
  node, ctx = runner.planned_node(key)
  with StepHeartbeat(key):
      node.run(runner.step_context(node, ctx))
  ```
  - Return `kvt.pipeline.runner.OOM_EXIT` (75) on `torch.OutOfMemoryError`. The runner also scans the log tail for OOM lines.
  - After resolving each `"auto"` knob, call `Ledger().record_knobs(key, {...})`. The OOM halving can only halve knobs that were recorded.
  - On a retry, use the stored values (they come through `step_context` -> `effective_speed`) instead of re-resolving.
  - Training bodies (fit, control) pass `kvt.pipeline.ledger.LedgerStopSignal(key)` as their `StopSignal`. Other kinds are paused with SIGTERM, which flushes their RowLogs.
- **`done()`** must be a pure predicate on hot files: rows present for n, a record exists, scores cover every row. `kvt run` re-checks it for every node on start.

## 5. Schema: `JobConfig.stop_after_screen: bool = False` (DECISIONS #22 says "optional"; it is not in the schema)
- **Effect today.** The runner always goes from screen to full. So `configs/pipelines/smoke.toml` also runs the full phase of every eval: e.g. zebralogic n = 200 and quality_off n = 500 per arm, which is far more than PLAN S6's "screen_n 10".
- **Proposed diff.**
  - Add `stop_after_screen: bool = False` to `JobConfig`. It is not hashed.
  - In `kvt/pipeline/dag.py` `eval_arms`, skip the full node, the full score and the full plot deps for such jobs.
  - Set it in `smoke.toml`.
- **Alternative.** Keep the field out of the schema and give the smoke jobs `n_all`-style overrides in the pairs instead.
