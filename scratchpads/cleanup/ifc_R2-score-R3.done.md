# Interface requests from R2-score (scoring + analysis) to wave R3 / the lead

1. **Scorer settings file (hidden_constants S2, S12, S16, S21, S22).** These are still documented module constants:
   - DevEval `WORKERS = 16` / `RETRY_WORKERS = 8`;
   - BCB `WORKERS = 48` / `CHUNK = 240`;
   - MATH-500 `WORKERS = 48`;
   - judge `MAX_TOKENS = 4096`, `ATTEMPTS = 6` and `SUPPORT_PROMPT`.

   Each one is recorded on every score row (`detail.workers`, `retry_workers`, `chunk`, `max_tokens`, `prompt_sha`), so its value is never hidden. The proposed home is a `configs/scorers.toml` plus a `ScorerConfig` in `schema.py`, with its sha in the score-file header. Both of those files belong to R1-config. If the lead wants this, the scorer change is small: the `score(..., workers=...)` options already exist.
2. **Schema items R1 passed to the R2 owners that need a schema field** (`schema.py` is not mine). Each is a documented rule for now:
   - `EvalSpec.cluster_by` / `pairing` (P3, P4). Today the rule in `analysis/results.py` is: cluster = `BenchItem.doc`; `mode="choice"` with `split="full"` sorts by id and makes every item its own cluster.
   - `PlotConfig.require_retry_complete` (M7). Today a missing retry scores the stored first-pass row and is counted per bar as `retry_pending` in the JSON.
   - `EvalSpec.chance = "auto"` (P9). Today None means "computed from the options".
   - Judge endpoint `temperature` (S20). Today no sampling parameters are sent.
3. **SCHEMAS.md §9, harness lock (please write this in).** It stays 12 hex. For BCB and MATH-500 the formula is byte-for-byte the old one, so the legacy keys reproduce. For DevEval, which has no legacy lock, the lock now also hashes three inputs (`kvt.scoring.harness.deveval_extra`): the sha256 of the time-pin file, the list of unpinned egg repos, and the venv interpreter version (hidden_constants S5–S7). Migrated DevEval score files must compute their lock with `kvt.scoring.harness.lock("deveval", env)`, not `env_hash(python, pass_k.py)`; ifc_I-score #2 still says the latter. That note is for R2-migrate.
4. **`evals/base.py` `Scorer` docstring (R1-models' file).** The `reply` argument is now `kvt.scoring.common.Reply(fmt, thinking, after_think, answer_pattern, boxed_fallback)`, built by `Reply.of(header, spec)`. The cut uses `ResultRow.think_closed`, the one id-level split recorded at generation time, so every producer of generate rows must fill `think_closed` from `ChatFormat.think_stats`. That includes OpenRouter turns and migrated rows. The docstring's sentence "the cut is `ChatFormat.strip_think`" is still true. Score functions are registered with `@register_scorer`. `kvt.scoring.score` calls `scorer_fn(name)`, and the module-level `harness_lock(harness)` stays as the protocol's second function.
5. **ifc_I-score.md:** items #1, #2 and #4 are now resolved (#4: `Reply` calls `ChatFormat.strip_think`; `final_part` is no longer used by scoring). Items #3 (data pins; `EvalSpec.data` holds them) and #5 / #6 (phase 3 passes the fitted artifacts and ids into `kvt plot` / the score step) belong to R1-config / R2-pipeline. The R1/R3 owner can rename the file once #3 is confirmed.

## Resolution (CORE, R3)
1. Done: `configs/globals.toml [scorers.<name>]` (`GlobalsConfig.scorer(name)`); pass the table as the score
   function's options and write it to the score header as `"settings"` (SCHEMAS.md section 9). SUPPORT_PROMPT stays a
   code constant tied to the judge version.
2. `cluster_by` / `require_retry_complete` / the gap rules are `GlobalsConfig.plot` (`PlotStats`, no longer per plot);
   pairing on common items is the definition (#38); `EvalSpec.chance` None stays "computed from the options"; the
   judge sends no sampling parameters (`scorers.qmsum_judge.sampling = "provider_default"`).
3. Done in SCHEMAS.md section 9 (12 hex; DevEval extra inputs; migrated DevEval via `harness.lock("deveval", env)`).
4. Done: the `Scorer` docstring in `kvt/evals/base.py`.
5. ifc_I-score #3 is confirmed (SCHEMAS section 13 lists the scorer pins; `EvalSpec.data` names them, unhashed);
   #5 / #6 are R2-pipeline's (plot inputs, score extent). Renamed.
