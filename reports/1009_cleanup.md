# 2026-10-08/09 overnight cleanup: explicit configs, provenance, archive, speedups

Branch `lily`, commits `5a0275e8` … `2ec4e953` (10 rounds; each round reviewed by a subagent:
`audit_r0`, `review_r1/r2/r4/r7/r10`). Nothing was deleted; stale results were MOVED to `_archive/`.
The authoritative how-to is the rewritten **CLAUDE.md**; this report is the change log + state of the store.

## What you can do now (the new workflow in 4 lines)
```python
from kvt.runconfig import from_legacy_id; from kvt.sweeps import Sweep
base = from_legacy_id("kv_r16_d500_v2@fineweb-16k-s16")            # any campaign id -> typed config, same store key
sw = Sweep("kv-docs", base, "learned.n_train", [200, 500, 1000], couplings=("fixed_passes_per_doc",))
print(sw.table()); jobs = sw.jobs(["1.7B-8B"], ["n2", "long_longhealth"], examples=500, fit_device="cuda:0")
```
`sw.table()` lists every point's explicit slug (e.g. `kvlingo · fineweb n50+6 L16384 s16 scan160000 · base nu2
uncentered · distill n1000+25 L1024 steps800 (6.4 passes/doc) rank16 cont128 loss:kl1`) and the held-fixed
settings; `check()` refuses any point that changes more than the axis + declared couplings. Spec files:
`sweeps/*.json` (`python -m kvt.sweeps show|jobs <spec>`).

## Rounds
| round | what |
|---|---|
| 1 | `kvt/runconfig.py`: `RunConfig` = method + `BaseFit` + `CalibStage`/`DistillStage`, every field explicit; `from_legacy_id` reproduces all 158 campaign fits' store keys (pinned test). `kvt/index.py` (index of every mapper + result). Legacy id grammar moved to `kvt/legacy_ids.py`. |
| 2 | `kvt/basecache.py` (shared stage-1 base fits across learned-stage variants); evals never fit learned-stage mappers (`MissingMapperError`); store-collision guard; per-slot config records; `--run-config`. |
| 3 | `CalibrationSpec` doc fields REQUIRED (docs, held-out docs, tokens/doc, stride, scan window); presets spell out their values; CLI requires `--map-method` + `--calibration` (or `--run-config`); `rc-<hash>` registry usable in evals/arm labels. |
| 4 | `kvt.index archive` (move, never delete), `repair-records`; base-cache key hardening; guard fixes. |
| 5 | Speedups: mapper sha256 memo (18.6 s → 0.3 s per lookup), tokenizer-only loads, incremental index (44 s → 6 s), stored k decisions reused (no model loads on ridge reuse). |
| 6 | `kvt/sweeps.py` (typed one-knob sweeps); retired tools/modules → `archive/`; truthful index statuses; timing uses the evaluated mapper. |
| 7/8 | Base cache keyed by the exact selected token ids; in-run **teacher-logit memo** for KVLingo distillation (each doc's teacher pass once instead of ~6.4×; exact — teacher forward verified bitwise deterministic on an A5000); `kvt/analysis.py` (one implementation of cache reading + paired cluster-bootstrap stats); single `KVT_ROOT`; explicit `seed`. |
| 9 | Learned-stage corpus explicit; sweeps keep legacy slots; `rc-<hash>` names in analysis; no sweep defaults; select_k reuse checks rule + dtype. |
| 10 | Example sweep specs; final-review fixes (KVLingo source-model regression, sweeps reuse ANY identical stored run, explicit fit device); docs. |

## State of the store (`/workspace/lambda_OT/kvt/index/INDEX.md`, `python -m kvt.index build`)
* **163 mapper slots:** 111 `current`, 29 `legacy-v1-doc-order` (learned stage fitted before the 10-07 doc-order
  changes; same key would now draw different docs — kept live and labelled, never compare against current fits),
  10 `doc-order-uncertain`, 13 `archived`.
* **Config records:** every live slot has `<selection>.config.json` (148 backfilled from the exact queued commands +
  fit times; new fits write theirs at fit time with GPU / fit device / dtype / git commit).
* **Archived (moved):** 13 mappers → `<pair>/_archive/{methods-archive,smoke-test,unknown-config}/`; 14,148
  superseded eval rows (results of overwritten / archived mappers) → `cache/_archive/` (live result sets with a
  superseded digest: 0). Retired code → `archive/` (README lists what/why).

## Incidents found and fixed during the night
* Manifest rows with absolute Lambda paths made every Lambda-fitted mapper invisible on RunPod → evals silently
  refit (the 10-08 incident) — fixed in the afternoon; now also impossible by design (evals never fit).
* First backfill wrote old-doc-order records with the current-order run hash (guard bypass) — repaired.
* Round 9 broke distilled KVLingo fits (source model) — caught by the final review, fixed, tested.
* GPU training is NOT bitwise reproducible even seeded (backward kernels); compare runs statistically.

## Verified
* CPU: full `tests/kvt` suite (178 passed) incl. pinned legacy keys, base-cache sharing + source pins, sweeps,
  memo-equivalence of the distillation objective.
* GPU (A5000, scratch store `/root/smoke`, never the campaign store; removed afterwards):
  * HeteroFold typed sweep (Recolor, 6 vs 8 docs, 0.6B→1.7B) → `kvt.sweeps.Sweep.jobs()` → `kvt learn --run-config`
    (records with slug + `gpu: NVIDIA RTX A5000`) → `evaluate-benchmark --run-config` (arms `A->B@rc-<hash>`);
    re-running a finished fit reuses it in 6 s and writes no new record; `kvt.index build` lists both as `current`.
  * KVLingo typed config (`kvlingo · fineweb n6+2 L1024 s4 … · distill n6+2 L256 steps4 … · seed0`): base fit cached
    in `_base_cache/`, distillation trained (held-out KL 11.21 → 10.75), record + `@rc-` eval OK; a second variant
    (steps 6) **hit the shared base cache** (`ridge_distill base from cache`), then failed to save only because the
    pod's 30 GB container disk was full (scratch cleaned; note added to CLAUDE.md §2).
  * Teacher forward bitwise deterministic (1.7B, 256/1k/4k tokens) → the teacher memo is exact.

## Open follow-ups (from review_r10, prioritized)
1. `Sweep.dry_select()` — CPU feasibility check (enough eligible docs at each point) before queueing (M).
2. Lint gate (ruff F821) as a test; a few pre-existing undefined names in archived-method code paths (S).
3. H100 re-check of teacher-forward determinism at 16k/32k context (minutes of GPU).
4. Vectorise `tokens_digest`; `register()` refusing a differing existing `rc-<hash>`; `kvt timing --k` (S each).
5. Nested-sweep statistics caching (per-doc Recolor/ridge moments so 50→100→200-doc sweeps share work) (L).
