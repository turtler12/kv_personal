# Interface requests from agent I (scoring + analysis)

1. **`kvt.evals.base.Scorer.score` needs the reply rule.** A scorer cannot cut the answer out of a stored text without
   the decoding model's chat format and the eval's `score_after_think` (extensibility critic #7 says the same).
   - Proposed diff (evals/base.py, `Scorer`):
     `def score(self, rows, items, *, harness: Path | None, reply: "kvt.scoring.common.Reply", **options) -> Iterator[ScoreRow]`
     plus a module-level `harness_lock(harness: Path | None) -> str | None`.
   - Workaround in place: every `kvt/scoring/<s>.py` already has that signature; the step body
     `kvt.scoring.score.score_result(spec, base, items=..., harness=..., ids=..., **options)` builds `Reply` from the
     result header (arm identity -> chat format) and calls it. Phase 3 should call `score_result`, not modules.
2. **`harness_lock` is 12 hex, not "sha16".** It is the old `gen_bcb.env_hash` / `gen_math500.env_hash` formula
   (sorted dist-info names + sha256 of the worker file, first 12 hex), with the workers kept byte-equal, so a rebuilt
   environment reproduces the plotted legacy keys (`bcb-score-v1+env-31ee2bc7f098` -> lock `31ee2bc7f098`). SCHEMAS.md
   section 9 should say so. Agent K: migrated BCB / MATH score files take the `+env-<hash>` suffix as `harness_lock`
   (header and rows); migrated DevEval files have no legacy lock, so their `harness_lock` must be computed from the
   legacy DevEval env (`kvt.scoring.harness.env_hash(<venv>/bin/python, <harness>/pass_k.py)`) or new DevEval rows
   cannot be appended / plotted with them (score-file headers pin `(format, result_key, scorer, harness_lock)`).
3. **Data pins used by the scorers** (SCHEMAS.md section 13 list should name them):
   - `eval-raw/deveval/{gh-c1653455e0a1/, hf-16ff740d87f5/Source_Code.tar.gz, constraints-2024-06-20.txt, nltk/punkt.zip}`
   - `eval-raw/reason/bigcode__bigcodebench/b74c0d0bf70d/data/v0.1.4-00000-of-00001.parquet` (BCB tests)
   - `bcb-env/{bcb_venv_freeze.txt, KEYS.json}` (old `/workspace/lambda_OT/kvt/bcb_env`)
   - `qmsum-keyfacts/keyfacts_gemini-2.5-flash.json` (old `<reason root>/qmsum/keyfacts_gemini-2.5-flash.json`)
4. **`ChatFormat.strip_think` (DECISIONS #17) does not exist yet.** `kvt.scoring.common.Reply` uses
   `kvt.evals.benches.extract.final_part` (agent H). When `strip_think` / `split_turn` land, `Reply.final` / `answer`
   should call them (one place).
5. **`kvt plot` needs the artifacts.** `kvt.analysis.plot.plot(cfg, pipeline, *, phase, out, inputs=None)`; without
   `inputs` only legacy maps (`MapEntry.legacy_run_key`) are known and every other map / control shows "not fitted".
   Phase 3 (`pipeline/steps.py`) should pass `PlotInputs.default({pair: PairArtifacts(maps={name: ArtifactRef},
   controls={...})})`. `cli._plot` needs the same wiring.
6. **Score step extent.** `score_result(..., ids=...)` scores only those items (a screen's first n); `done()` =
   `ScoreSummary.pending == 0` over the step's ids.
