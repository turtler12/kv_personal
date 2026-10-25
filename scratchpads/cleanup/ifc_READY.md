# ifc_READY: blockers and gaps found while making the morning pipelines ready (agent READY, 2026-10-21)

All four pipelines (`configs/pipelines/{ladder-qwen1.7b,mistral,glm,qwen8b-task}.toml`) pass `kvt run <p> --plan` on
the H200 dev pod with 0 plan errors. The items below are what `--plan` does not catch but the real `kvt run` will hit,
in priority order. None of them was fixed in `kvt/` (not my files).

## 1. BLOCKER (glm): `kvt run configs/pipelines/glm.toml` refuses: "no step bodies for kinds ['parity']"
- **Symptom:** the GLM pair sets `[backends] parity_n = 20`, so the DAG builder adds two `parity` nodes
  (`parity-glm4.7-flash-venice-fp8/glm4.7-flash`, `parity-glm5.3-zai-fp8/glm5.3`). `parity` has no step body
  (`kvt/pipeline/steps.py:8-9, :76`), and the runner refuses the whole pipeline before running anything:
  `kvt/pipeline/runner.py:587-590` (`missing_bodies(...)` -> `EXIT_PLAN`). `--plan` passes because it returns at
  `runner.py:585-586`, before that check.
- **Also:** SPEC section 7 says parity "costs money, so ask first"; as a DAG node the runner would run it unasked.
- **Where it is built:** `kvt/pipeline/dag.py:511-512` (`if pair.backends.parity_n > 0: self.parity(pair, where)`),
  `dag.py:601-614`.
- **Proposed minimal fix:** do not add parity nodes to the DAG at all (delete `dag.py:511-512` and `_Builder.parity`,
  `COST` / `TIER` entries and the `parity` STEP_KINDS entry); parity stays a by-hand report (`kvt.gen.parity`), which is
  what steps.py:8-9 already says. Alternative if the node should stay visible: have `missing_bodies` ignore kinds that
  no node depends on and have the runner never schedule them.
- **Verify:** `tests/pipelines_ready/test_plans.py::test_every_step_kind_has_a_body[glm]` is `xfail(strict=True)` on
  this; after the fix it XPASSes (= fails), so drop the xfail mark. `.venv/bin/python -m kvt run
  configs/pipelines/glm.toml --plan | grep -c parity` -> 0.

## 2. BLOCKER (every pipeline, fresh pod): `kvt restore --pipeline P` crashes before copying anything; data pins are never restored
- **Symptom:** on a pod whose hot root has no `data/` yet, `restore_pipeline` (`kvt/pipeline/runner.py:520-528`)
  builds its relpath list from `n.inputs()` / `n.outputs()` of every node. Building a body reads the data pins from
  HOT: e.g. `AnswersBody.__post_init__` -> `kvt/data/prompts.py:77 prompt_set_of` -> `kvt/data/sources.py:74 read_pin`,
  and `FitBody.__post_init__` (`steps.py:258`) -> `kvt/fit.py:177` -> `sources.py:235` -> `read_pin`. Traceback seen
  on the dev pod (private empty hot root):
  ```
  File "kvt/pipeline/steps.py", line 201, in __post_init__
    self.pset = prompt_set_of(self.ctx.prompts[str(a["prompts"])])
  File "kvt/data/prompts.py", line 77, in prompt_set_of
    man, _sha, rows = read_pin(cfg.contexts.pin, cfg.contexts.file)
  File "kvt/data/sources.py", line 74, in read_pin
    man = read_json(paths.hot(paths.data_manifest_rel(pin)))
  FileNotFoundError: [Errno 2] No such file or directory: '/root/kvt-test/READY/data/generic-selfstudy-v1/MANIFEST.json'
  ```
  (same for `data/generic-mix-v1/MANIFEST.json` from stats / fit / eval bodies, and eval items need
  `data/eval-hf-datasets`). No body lists a `data/<pin>` relpath among its inputs, so nothing would restore them even
  if the list were built. `scripts/pod_setup.sh` step 4 therefore fails ("setup incomplete"), and plain `kvt run P`
  fails the same way (it restores first).
- **Proposed minimal fix:** in `restore_pipeline`, restore the pinned inputs first:
  `data = sync.restore_report(["data"])` (the whole `data/` tree, ~2.5 GB: pools,
  prompt contexts, eval HF datasets cache, raw benches, QMSum key facts) and add it to the returned report, before the
  loop over nodes. (Cleaner but larger: each body lists the `data_rel(pin)` it reads in `inputs()`.)
- **Workaround until fixed (in docs/RUN.md):** `source scripts/env.sh && python -m kvt restore data`, then re-run
  `scripts/pod_setup.sh <p>` (it skips what is already there).
- **Verify:** on an empty hot root with a durable tree that has `data/`: `kvt restore --pipeline
  configs/pipelines/mistral.toml` exits 0 and `ls $KVT_HOT/data` lists the pins; a unit test like
  `tests/sync/test_sync_restore.py::test_restore_pipeline_scope` with a body whose `inputs()` raises unless
  `hot/data/x` exists.

## 3. DECISION NEEDED (morning plan): the three pipelines cannot run at the same time on three pods
- `kvt/store/writer.py:64-77`: ONE `WRITER` claim per durable tree (`<durable>/WRITER`); a second pod's `kvt run`
  is refused (`WriterHeld`) unless `--takeover`, which stops the first pod's pushes. Two runners on ONE pod are no
  better: each `Scheduler` hands out GPU ids 0..gpus-1 independently (`kvt/pipeline/scheduler.py`), so they collide.
- So "Qwen ladder + Mistral + GLM in parallel" is only possible today by (a) running them one after another on the
  same durable tree, or (b) giving each pod its own `KVT_DURABLE` (each tree then needs its own migrated `data/`,
  answers and natives: `kvt migrate apply` per tree), or (c) one combined pipeline on one big pod (as
  `configs/pipelines/example.toml` does for GLM + ladder; the GLM 8-GPU fit then blocks every Qwen step for ~10 h).
- **Proposed fix (lead / user decision):** a per-pipeline claim `<durable>/WRITER.<pipeline>`, plus a plan-time check
  that refuses to claim when another live claim's frozen `plan.json` shares an output relpath with this plan
  (ladder / mistral / glm share none; ladder and qwen8b-task share the 8B sup1k map and the Qwen natives, so those two
  stay sequential). Pushes already never delete or truncate, so disjoint writers are safe on geesefs apart from load.
- docs/RUN.md documents (a) as the default and (b) as the fallback.

## 4. GAP: `kvt run --plan` shows no costs
- The deliverable asked for "DAG printed, costs shown". `plan_lines` (`kvt/pipeline/dag.py:756-765`) prints one line
  per step and the issues; nothing sums GPUs, steps per kind or paid calls (`COST` at `dag.py:84-90` is a relative
  critical-path weight, not a time).
- **Proposed minimal fix:** append a summary to `plan_lines`: steps per (kind, phase) with their GPUs, and the
  OpenRouter steps (answers / natives on an `openrouter:` backend, parity, judge scorers) with their row counts.
  `tests/pipelines_ready/plan_summary.py` is a 40-line version of exactly that (used for docs/RUN.md). Time and $
  estimates need measured rates per pair (`kvt perf`), so they live in docs/RUN.md for now.

## 5. GAP: A+FT (SFT) controls cannot run
- `kvt/pipeline/steps.py:318-321` (`control_ref`): SFT controls raise NotImplementedError ("need a target-example
  builder in kvt/data"). `configs/pipelines/qwen8b-task.toml` therefore lists only the A+LoRA controls (r3 / r32);
  the pair's `ft_distill_*` / `ft_gold_*` controls are left out (the migrated A+FT rows still plot from the legacy
  pipeline/plots). Known since INTEGRATE (integrate_report.md judgment 2).

## 6. GAP: LEGACY marking in plots is footer-only
- NIGHT_PLAN "Morning deliverable": legacy results must be "clearly marked LEGACY (labels in plots and tables)".
  Today `kvt/analysis/plot.py` marks them only in the footer (`_footer`, `:468-495`: "commit legacy", "GPU legacy",
  "<arm>: read from migrated files") and in a legacy map's caption ("(legacy rc-...)", `:527`); the bar labels and
  the plotted JSON table rows carry no LEGACY flag, and a native arm that mixes migrated and new rows only gets the
  generic "mixes code_commit" warning.
- **Proposed fix:** a bar whose rows are all migrated (`code_commit == "legacy"`) gets the suffix " (LEGACY)" on its
  label and `"legacy": true` in the JSON; a bar mixing both gets " (part LEGACY)". One helper in `plot.py`.

## 7. NOTE (pair config, not a code bug): the new 8B ladder fit needs a fresh cap-4096 answer set
- `configs/pairs/qwen3-1.7b__qwen3-8b.toml` `[maps.sup1k] override = { "stage2.data.answers_cap" = 4096 }` (to name
  the G2n8 legacy recipe). The legacy cap-4096 8B turns are NOT migrated (`kvt/migrate/legacy.toml` notes of
  `studies.maps.sup1k`), so the ladder plans `answers-qwen3-8b/generic-selfstudy-v1/cap4096/hf` (1380 rows, ~0.5-1
  GPU-h) while 4B / 14B / 32B reuse their migrated cap-1024 sets. ifc_K-migrate / integrate judgment 9 already ask to
  drop the override (cap 1024 = the same recipe as the other receivers). Pair owner's call.
