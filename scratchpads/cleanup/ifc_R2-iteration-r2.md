# Interface requests from R2-iteration (speedup round 2, iteration loop)

## 1. `kvt/cli.py`: `kvt perf --stage loop`
`kvt.perf.perf` now takes `stage="loop"` (the iteration loop's fixed CPU costs, `kvt.perf.loop`), but the CLI
hard-codes the choices. Proposed diff (line ~275):
```diff
-    sp.add_argument("--stage", required=True, choices=("stage1", "stage2", "answers", "eval", "all"))
+    sp.add_argument("--stage", required=True, choices=("stage1", "stage2", "answers", "eval", "loop", "all"))
```
Until then: `python -c 'import json; from kvt.perf import perf; print(json.dumps(perf("qwen3-1.7b__qwen3-8b", "loop", n=0), indent=1))'`.

## 2. `kvt/models/registry.py`: one tokenizer per process
`load_tokenizer` costs ~1.3 s per call on the pod (tokenizer.json parse). The pipeline now memoises it per
`PlanContext` (`ctx.tokenizer(name)`), but the adapters (`kvt/models/gqa.py:244`, `mla_dsa.py:271`), `kvt/evals/run.py`
(OpenRouter arm) and `kvt/gen/answers.plan_header` (tok=None) load it again in the same step process.
Proposed: `@functools.cache` on a private `_load_tokenizer(tokenizer_id, revision, cache_dir, local_files_only)` that
`load_tokenizer(spec, ...)` calls (ModelSpec itself is unhashable: dict fields). No code mutates a tokenizer (grep:
no attribute assignment on a tokenizer in `kvt/`). Then `PlanContext.tokenizer` becomes a one-line call.

## 3. `kvt/models/registry.py`: `tokenizer_fingerprint` is 1.4-1.5 s per tokenizer
It hashes the 151k-entry vocabulary through `keys.h16` -> `_plain` (8.5M recursive calls). `kvt run --plan` pays it
for both models of every pair whose tokenizer pins differ (the Qwen ladder: 13.7 s of `plan`). `kvt step` no longer
pays it (`kvt.pipeline.dag.nodes` skips the checks). Proposed: hash `json.dumps({"vocab": vocab, ...},
sort_keys=True, ensure_ascii=False)` with `hashlib.sha256` directly (same information, ~20x faster). This changes the
recorded `tokenizer_fingerprint` strings (map records, not keys), so the owner should decide.

## 4. `kvt/config/keys.py`: `stage1_key`
`kvt/fit.py` now owns the stage-1 resume unit (the base map + its record) by a stage-1 key instead of `run_key`, so a
stage-2-only edit (lr, loss terms, stoppers, data) restores the base instead of re-loading the moments, re-solving and
re-running the held-out NRMSE pass. Local definition (`kvt/fit.py` `_fit_inputs`):
```python
h16({"format": "kvt-stage1-v1", "stage1": method.stage1, "source": src.identity(), "receiver": tgt.identity(),
     "slot_schemes": schemes, "docs_sha": docs.sha, "stats_key": stats_key_or_None,
     "globals": rules.part("docs", "fit")})
```
Proposed: move it to `keys.py` as `stage1_key(*, stage1, source, receiver, docs_sha, stats_key, slot_schemes,
rules)` next to `stats_key` / `run_key` (with `_key`'s forbidden-field check), and import it in `fit.py`.
