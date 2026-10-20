# Ops critic: overnight chain, pod-death resume, add-an-eval, re-plot

Judged against PLAN.md, DECISIONS 1-17, SCHEMAS.md, design.md §4-7, `kvt/pipeline/*`, `kvt/store/{sync,writer}.py`, `kvt/cli.py`, `kvt/paths.py`, `kvt/config/{schema,keys}.py` and `configs/pipelines|pairs|evals`. The phase-2 stubs are judged by their interfaces only.

## 1. Step-by-step change list a future agent would follow today

**A. Overnight chain on a fresh pod**
1. Write `configs/pipelines/<P>.toml`:
   - `[[jobs]]` with `pair`, `maps`, `controls = []` and `evals`;
   - `[[plots]]`;
   - `allow_paid` (needed if any backend is `openrouter:`);
   - `screen_n = "none"`, which gives each eval's 100.
2. On the pod: check out `lily` into `/root/kvc`, then run `scripts/pod_setup.sh` (agent J; not written yet). It runs `uv sync` ∥ `kvt weights --pipeline P` ∥ `kvt restore --pipeline P`, then the scorer envs, then `kvt run P`.
3. `kvt run P --plan` (CPU), then `kvt run P`.
4. Monitor with `kvt status P [--json]`, or with `scripts/watch.sh` locally.
5. The fixed DAG is `answers ∥ stats → fit → eval(screen) → score → plot(screen) → eval(full) → score → plot(full)`. Natives are independent and scheduled first, so the order differs from the user's "fit → natives". The phases cannot be configured.

**B. Pod dies mid-fit**
1. Start a new pod and run `pod_setup.sh`. `kvt restore --pipeline P` is supposed to bring back what the DAG needs.
2. `kvt run P --takeover`.
3. The fit resumes from `resume/<job_key>/<name>/{A,B}`. Stage 2 is pushed every ≤30 min (`push_resume_every_s`) and moments every ≤60 min. Held-out teachers are hot-only and get recomputed (hours on GLM).

**C. Add one eval to an existing study**
1. If the eval id already exists: add it to `configs/pairs/<pair>.toml` `[evals].add`. If the job's `evals` list is non-empty, also add it to `JobConfig.evals` in the pipeline TOML (two places).
2. If it is a new bench, you also have to touch:
   - `configs/evals/<group>.toml` (entry);
   - `kvt/evals/benches/<bench>.py` plus its registry;
   - possibly `kvt/scoring/<scorer>.py` plus `SCORERS` (`kvt/scoring/base.py`);
   - a new `data/<pin>/` with its MANIFEST;
   - BENCHMARKS.md.
3. `kvt run P --plan`, then `kvt run P`.

**D. Re-plot**
1. `kvt plot --pipeline P --phase full`. It writes to hot `runs/P/plots/`.
2. `kvt push runs/P/plots/...` by hand. Nothing pushes for you outside the runner.

## 2. Where the change leaks, or where it would break

### Blockers (the design does not work as written)

**L1. Mapped and control eval step keys can't be computed at plan time.**
- `step_key` hashes `out` = the primary output key (`kvt/config/keys.py:186`). For an eval that is `result_key`, which includes the **map digest** (SCHEMAS §2 `arm_fields.mapped.map`). That digest exists only after `fit` finishes. Controls have the same problem with the ckpt digest.
- Consequences:
  - `kvt run --plan` cannot list or count downstream nodes.
  - `kvt status` cannot show them.
  - `run_step` ("rebuild the DAG, find the step", `kvt/pipeline/steps.py:9`) cannot find them until fit is done.
  - Re-fitting the same `run_key` with nondeterministic GPU noise gives a new digest, so the node set changes under a running runner.

**L2. `kvt step <key>` has no pipeline argument** (`kvt/cli.py:128`, `steps.py:run_step(key)`).
- The subprocess cannot know which pipeline TOML to rebuild.
- If the TOML is edited while the runner is live (as in scenario C), the subprocess's DAG differs from the runner's.
- `kvt stop <glob>` has the same gap: no pipeline, and no stop-file path in `paths.py`, although `StopSignal` in `kvt/train/base.py:86` refers to "the runner's stop file".

**L3. Restore after pod death has no rule for partial outputs or resume state.**
- `Step.inputs()` covers only inputs (`kvt/pipeline/base.py:80`). A half-done eval RowLog is an *output*.
- Resume slots live at `resume/<job_key>`, where `job_key` is an opaque h16 that includes `{"base": digest}` (`keys.py:197`). Restore cannot select them by pair or run without knowing the digest.
- Possible result: the fit restarts from scratch, or worse, see L4.

**L4. Push can truncate durable files after a pod switch.**
- `_hot/push.sqlite` is hot-only, so it starts empty on pod B.
- Growing JSONL files are "re-copied whole" (SCHEMAS §11). Any durable file that pod B did not restore but writes again gets overwritten by a shorter one:
  - `runs/P/events.jsonl`;
  - `logs/<step>/<attempt>.log`, because attempt numbering restarts at 1;
  - a RowLog outside the restore scope.
- "Never deletes" does not mean "never truncates".

**L5. The WRITER takeover protocol is underspecified** (`kvt/store/writer.py`).
- No pod-id source. `paths.py` is the only env reader, and there is no `pod_id()`.
- Undefined whether a stale-heartbeat claim is auto-taken or always needs `--takeover`. The docstring says "live claim refused", while critic #15 says "manual".
- No heartbeat interval.
- No rule that the push thread re-checks WRITER before each copy. A pod that comes back after a geesefs stall would keep pushing.

### Leaks in the add-an-eval change (C)

**L6. Arms × evals is a full cross product.**
- `EvalSelection.arms` (`kvt/config/schema.py:1045`) applies to every eval.
- The 8B pair lists `map:task_*` (18 maps), `control:*` (dozens) and `native:qwen3-4b` (`configs/pairs/qwen3-1.7b__qwen3-8b.toml:624`). Adding `deveval_think` would schedule every task map and every control on it.
- There is no arm→eval scoping. Task maps were evaluated only on their own bench in the 1013 plot of record (my reading of the old setup; please confirm).
- Also unspecified: whether arms are intersected with `JobConfig.maps`. With `maps = ["sup1k"]`, `map:task_*` either drags in fits or produces blocked nodes.

**L7. The plot step never re-renders.**
- Plot `extent = {plot, phase}` (`keys.py:30`). Adding an eval changes neither the key nor `done()` (the PNG already exists), so the runner skips the re-plot.
- If `eval(full)` depends on `plot(screen)`, a ladder plot couples pairs: 8B full waits on the 32B screen.

**L8. Editing a suite fans out to every pair that uses it.**
- `configs/evals/suites.toml` is shared (the ladder covers 4 pairs, think_only covers GLM).
- Nothing tells the agent to use per-pair `add` instead.

**L9. A new bench's data pin is hidden in loader code.**
- `EvalSpec` (`schema.py:848`) has no `data`/pins field, so `kvt restore --pipeline` cannot know which `data/<pin>/` to copy.
- No CLI builds a pin, and `env.sh` sets `HF_DATASETS_OFFLINE=1`, so a new bench fails on the pod.

**L10. Prompt text (DECISIONS #16) is missing from eval configs.**
- `configs/evals/gen_off.toml` has no template or instruction fields, so a new eval's instruction text would live in `benches/<bench>.py`. This contradicts #16.
- In the same area, SCHEMAS §13 still says prompt sets are JSONL, while #16 says TOML.

### Other leaks

**L11. Standalone CLIs bypass Step.**
- `kvt fit` calls `fit(pair, map, speed=pair.speed)` (`cli.py:51-56`): it ignores pipeline speed, never claims WRITER and never pushes.
- `kvt eval` has `--phase` but no `--n`. `kvt score` has no `--phase`, `--n` or `--scorer`.
- Step kinds with no CLI at all: `stats`, `traces`, `control`, `scorer_env`. `native` is reachable only via `eval --arm native:`.
- That makes two code paths per step, and an agent rerunning "just the fit" gets different knobs and no push.

**L12. `--finalize` maps are indistinguishable from complete ones.**
- `kvt stop --finalize` writes a map under the same `run_key`, and `done()` is then true forever. A later pipeline silently reuses a truncated fit as "the" recipe.

**L13. One ledger per pod.**
- `_hot/ledger.sqlite` has `meta.pipeline` (SCHEMAS §11). Running a second pipeline on a pod (a plots-only pipeline, or a smoke during a run) collides. Undocumented.

**L14. Spec priority conflict on runner and storage layout.**
- AGENT_BRIEF ranks design.md (3) above SCHEMAS (4) and does not list DECISIONS.md at all (`AGENT_BRIEF.md:9-10`).
- design §4 still has `runs/<p>/WRITER`, `leases/<step_key>.json` and `stats/<pair>/<stats_key>.safetensors`. SCHEMAS has `<durable>/WRITER`, no leases and a stats dir.
- Critic #15 drops leases, but WRITER's location appears only in DECISIONS #3 and SCHEMAS. So agent J can legitimately follow design §4 and build leases plus a per-pipeline WRITER.

**L15. Hidden constants with no config home:**
- tick 5 s;
- heartbeat 30 s, stale 5 min;
- the starvation wait "T" (no value given);
- the WRITER heartbeat and stale threshold;
- the runner detachment: how `pod_setup.sh` keeps `kvt run` alive past ssh (nohup/setsid), and its log path.

**L16. Tests that would not catch these mistakes.**
- The phase-3 gate is a kill on the *same* pod. Nothing tests:
  - an empty hot + restore + takeover + fresh push ledger (L3, L4, L5);
  - plan stability across fit completion (L1);
  - add-an-eval only adding nodes and leaving existing files byte-identical (L6, L7).
- `tests/pipeline/` and `tests/e2e/` don't exist yet. That is expected, but the gate list in PLAN does not name these cases.

**L17. No single place documents the steps.**
- The DAG lives in design.md §7, which is in scratchpads and gets pruned in phase 5.
- The phase-5 docs plan (CLAUDE.md, METHODS, BENCHMARKS, README) has no step reference and no runbook.

## 3. Fixes that make each change local (file:line)

1. **Logical step ids** (fixes L1, L2, L11). Key steps by stable logical coordinates, and resolve the content keys inside `run()`.
   - `kvt/pipeline/base.py:26`: `StepKey` becomes readable, e.g. `eval/qwen3-1.7b__qwen3-8b/map:sup1k/quality_off/screen`, `fit/<pair>/<map>`, `native/qwen3-8b/quality_off/full`, `plot/<plot>/screen`.
   - Natives shared across pairs still collapse, because their id has no pair.
   - `keys.step_key` (`keys.py:186`) stays for ledger dedup of keyable steps only.
   - Add `Step.result_key()`, resolved lazily after its deps are done.
2. **A frozen plan file** (fixes L2). The runner writes `runs/<p>/plan.json`: each step's id, kind, args, deps, inputs, outputs, resume prefixes and resources.
   - `kvt step` becomes `kvt step --pipeline P <id>` and reads that plan.
   - Edits to the TOML take effect only on `kvt run P` restart, or with an explicit `--replan` that diffs and prints added/removed nodes.
   - Add the paths helper `paths.run_plan_rel`.
3. **One step registry plus one generic CLI** (fixes L11, L17).
   - `kvt/pipeline/steps.py`: `STEP_KINDS: dict[kind, StepSpec(builder, cli_args, doc, inputs_doc, outputs_doc, resume_doc)]`.
   - `kvt step <kind> --pipeline P --pair X [--map --arm --eval --phase]` builds the *same* Step object and runs it locally under the WRITER and push rules.
   - `kvt fit|eval|score|answers` become thin aliases (`cli.py:143-156`).
   - Adding a step kind = one registry entry.
4. **Resume addressing** (fixes L3).
   - `paths.resume_rel(owner_key, job_key)` → `resume/<owner_key>/<job_key>/` (`kvt/paths.py:194`).
   - Add `Step.resume_rels()` (`kvt/pipeline/base.py:80`).
   - Restore rule (Step docstring plus SCHEMAS §1): every step's `inputs ∪ outputs ∪ resume_rels` if not done; for done steps, the files `done()` reads. Also always restore `runs/<p>/` first.
5. **No-truncate push** (fixes L4). `kvt/store/sync.py`: before overwriting, require one of:
   - the durable sidecar sha equals the push ledger's last sha;
   - (RowLog/JSONL) the durable bytes are a prefix of hot;
   - otherwise refuse and log.
   Also make per-pod names: `runs/<p>/events.<pod>.jsonl` and `logs/<step>/<pod>-<attempt>.log` (`paths.py:211,219`).
6. **WRITER rules** (fixes L5).
   - `paths.pod_id()` reads `KVT_POD`, set by `env.sh` from `RUNPOD_POD_ID` or the hostname.
   - Put the heartbeat interval and stale threshold in `PipelineConfig`, or as module constants documented in SCHEMAS §12.
   - The push thread calls `writer.heartbeat()` before each batch and exits on `WriterHeld`.
   - State whether a stale claim auto-takes (see Q2 below).
7. **Arm scoping** (fixes L6).
   - Add `MapEntry.evals: tuple[str,...] | Literal["selection","own_task"]` (`schema.py:1022`) and the same for controls. A task preset defaults to `own_task`.
   - Document in the `JobConfig` docstring (`schema.py:1092`): arms evaluated = `pair.evals.arms ∩ (job.maps ∪ job.controls)`, plus natives/qonly.
8. **Plot key** (fixes L7).
   - Plot `out` = h16 of the sorted list of (result_key, score_name, n) it reads. `done()` compares it to the `inputs_sha` in `plots/<name>-<phase>.json`.
   - `eval(full)` depends on its own `score(screen)`, not on the plot. Plots are leaves.
9. **Explicit phases** (fixes the screen/full gate). Add `JobConfig.phases: tuple[Literal["screen","full"], ...] = ("screen","full")`. This is ifc_P1-configs #4c, which was not adopted. Setting `("screen",)` gives "stop after screen, look, then re-run".
10. **Eval data pins** (fixes L9). Add `EvalSpec.data: tuple[str, ...]` (`schema.py:848`), checked at `--plan` against `data/<pin>/MANIFEST.json`. Add a `kvt pin build|check <pin>` command.
11. **Finalize marker** (fixes L12). The record gets `stop: {"requested": "finalize", "at_step": n}`. The plot footer flags it, and `--plan` warns when a finalized map is reused.
12. **Ledger per pipeline** (fixes L13): `paths.ledger_path(pipeline)` → `_hot/ledger/<pipeline>.sqlite`, or document "one pipeline per pod".
13. **Spec priority** (fixes L14): `AGENT_BRIEF.md:9-10` puts DECISIONS.md and SCHEMAS.md/base.py above design.md. Strike `leases/` and `runs/<p>/WRITER` from design §4.
14. **Tests** (fixes L16). Add these to the PLAN phase-3 gate (`tests/e2e/`):
    - (a) migrate pods: kill mid-fit, wipe `$KVT_HOT`, restore, `run --takeover`. Assert an identical table, durable `events`/RowLogs never shorter, and resume used (step count less than a fresh run).
    - (b) add-eval: `--plan` diff equals exactly the new eval nodes plus the plot. Existing result files keep their shas.
    - (c) plan stability: the plan JSON is identical before and after fit.
    - (d) a docs test: every `STEP_KINDS` entry and every CLI subcommand appears in the README steps table.
15. **Docs** (fixes L17). In phase 5, add a README section "Pipeline steps", generated by `kvt steps --doc` from `STEP_KINDS`, with one row per kind:
    - kind, CLI, inputs (paths.* helpers), outputs, `done()` predicate, resume unit, GPUs, key.

    Also a CLAUDE.md "Runbook" with exact commands for: fresh pod, pod died mid-fit, add an eval, re-plot, stop/finalize, and a second pod (forbidden). With this, README and CLAUDE.md are the ONE place, and design.md §7 can be pruned.

## 4. Questions for the user

1. **Screen → full:** should the runner go to full automatically, or stop after screen for your review? (`JobConfig.phases`, fix 9.)
2. **Stale WRITER:** auto-takeover after N minutes with no heartbeat, or always a manual `--takeover`? (Critic #15 says manual; overnight that costs a human wake-up.)
3. **Task maps and controls:** evaluated only on their own bench (as in the 1013 plot of record, I believe), or on the pair's whole selection? This decides the default of fix 7.
4. **Adding an eval to the ladder:** per pair (`add`, 4 edits) or by changing the `ladder` suite (one edit, all 4 pairs)? Either works, but the docs should name one.
5. **Several pipelines on one pod** (for example a plot-only pipeline while the chain runs): allowed or forbidden?
6. **Is a `--finalize`d map acceptable as the recipe's map** in later plots, or should it be refit?
7. **Re-plot off-pod (on HPC):** if wanted, `kvt plot` needs a "results-only restore" doc path. Today it assumes `$KVT_HOT` holds the restored results and scores.