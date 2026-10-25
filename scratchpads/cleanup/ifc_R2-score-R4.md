# Interface notes from R2-score (R4) to the lead and other owners

No core change needed. These are follow-ups in files other agents own.

1. **`tests/guards/constants_allowlist.py` (R2-guards).** Add
   `"kvt/scoring/workers/math_verify_worker.py::OUTER_TIMEOUT_S": ("definition", "math_verify outer timeout, pinned by the harness lock; globals scorers.math500.timeout_s is checked equal (kvt.scoring.harness.check_pinned)")`.
   The worker is byte-equal to the old one (it is inside the math500 lock that reproduces the legacy key), so the
   constant cannot move. The matching BCB entry already exists. The scorer constants `WORKERS`, `RETRY_WORKERS`, `CHUNK`,
   `MAX_TOKENS` and `ATTEMPTS` are gone (they come from `[scorers.<name>]`).
2. **Score files now pin their settings (R2-migrate, R2-pipeline).** `kvt.analysis.results.SCORE_KEY_FIELDS` =
   `(format, result_key, scorer, harness_lock, settings)`; `settings` = `dict(rules.scorers.get(<scorer>, {}))`
   (`{}` for `letter`). `kvt/migrate/results.py:302-308` must write `"settings"` into the migrated score header, or the
   score step refuses to append to that file (RowLogError).
3. **New signatures (R2-migrate `driver.py:931`, `gate.py`; R2-pipeline's score / plot steps).**
   - `score_result(spec, base, *, items, rules, harness=None, ids=None, **options)`: `rules` is required; `options` are
     run-time objects only (the judge `client`), never settings (a duplicate setting is a TypeError).
   - `result_base(spec, arm, *, models, rules, bench_version, ...)` and `values(spec, arm, *, wanted, models, rules,
     bench_version, root)`.
   - `ArmValues` lost `first`, `clusters`, `path`, `exists` and `cover()` (no consumer); `ClusterBoot` lost
     `ratio_ci` / `balanced_accuracy`, `Stat` lost `fmt`.
   - `build_table` reads `GlobalsConfig.plot` / `.runner.screen_n` / `.items.filter_tokenizer` and `ModelSpec.label`;
     `Table.stats` is `rules.plot`.
