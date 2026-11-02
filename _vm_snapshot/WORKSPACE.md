# /workspace: what is on the volume

The RunPod network volume shared by every pod. It is geesefs (FUSE over S3):
- A single read can hang, so wrap reads in `timeout`.
- Keep one writer at a time.
- No bulk `/workspace → /workspace` copies.
- `df` shows 0 used; use `du`.

```
/workspace/
  WORKSPACE.md    this file
  kvt/            the durable root of the kv_cache code (branch lily reads ONLY this, as $KVT_DURABLE)
  experiments/    experiment artifacts outside lily's layout (scripts, notes, overlays, probes, logs)
  archive/        legacy evidence + provenance; nothing reads it
```

The canonical maps also live on the lead VM in `~/kv_cache/weights/` (one per pair, see its README.md). Their copies
in `kvt/maps` stay, because pods load maps from there for evals and stage 2.

## kvt/: the durable root (code-managed; don't hand-edit)
| path | what | recomputable? |
|---|---|---|
| `maps/<pair>/<run_key>/` | every finished map, canonical and experiment: `map.safetensors` + `record.json` (+ `.sha256`). `record.json` has the recipe (`map_name`), data pins and provenance | refit = GPU hours, not bitwise. Never delete |
| `results/<eval>/<arm>/<key>.jsonl` (+ score files) | every eval row ever run; plots, `kvt compare` and reports read them | GPU/API hours. Never delete |
| `policy/<receiver>/<key>/` | stage-2 teacher answers. 7 sets are paid OpenRouter (DSv4-Pro, Gemma-31B ×3, GLM-5.3 ×2, Hy3) | GPU or paid API. Never delete |
| `data/<pin>/` | data pins: eval sources, generic pools (`generic-mix-v4-*` = canonical), selfstudy sets | rebuildable, but keys hash the pin. Never delete |
| `runs/<pipeline>/` | runner plan/status/events, step logs, plots | logs no; plots from results |
| `stats/<pair>/<key>/record.json` | provenance of stage-1 statistics (+ ν-sweep tables) | the moments themselves are pod-local |
| `resume/` | empty after cleanup; holds in-progress fit state while a run is live | yes |
| `tokcache/` | eval length tables | CPU minutes (cache) |
| `envs/` | venv tarball for the current `uv.lock`, scorer envs, DeltaNet wheels | slow to rebuild on pods |
| `WRITERS/` | per-pipeline runner leases | n/a |

Canonical map per pair (docs/CANONICAL_RECIPE.md §1.3):

| pair | recipe | run key |
|---|---|---|
| gemma-4-e4b→31b | sup1k_tad_nu4_p128_tok | b8437603d47f1de5 |
| gemma-4-e2b→31b | sup1k_nu15_tok | 7bc35159ca2da669 |
| qwen3.5-4b→qwen3.8-27b | sup1k_s2_tok | bde6c40991a72115 |
| qwen3.5-2b→qwen3.8-27b | sup1k_s2_tok | b5d6f72aac1443e2 |
| qwen3-1.7b→8b | sup1k_tok | 24654e95301fd405 |
| qwen3-4b→32b | sup1k_tok | 322af2ec4ba5dbfc |
| glm4.7-flash→glm5.3 | sup1k_tok | 646d01f28a2fd5a7 |
| hy-1.8b→hy3 | sup1k_nu10_tok | c9d900754a5f0ece |

- Every other map is an experiment or ablation. Its `record.json` `map_name` says which knob changed.
- The biggest groups are gemma-4-e2b (9 maps) and qwen3-1.7b→8b (40 maps).
- The Qwen3.5-2B ladder maps (2B→4B, 2B→9B, 2B→Qwen3.8 `0c533bec`; older sup1k_s2 recipe, v1 pool) were merged in
  from a separate root, with their results, answers, runs and pool pin.
- The "improve" maps `22f7ae6e` (R4, NO-GO) and `f6338d59` (R5, tie) are in `maps/qwen3.5-4b__qwen3.8-27b/`.

## experiments/
| path | what |
|---|---|
| `fixmaps_20261030/` | 10-29/30 overnight map-fix experiments: `FINAL_CONCLUSIONS.md`, `notes/` (all notes + item lists), `qwen/` and `gemma/` eval rows. **`maps/gemma_r6n/` = R6n, the best generic Gemma map** (overlay on the canonical E4B map; code + docs on branch `fixmaps-gemma`, `docs/GEMMA4_R6N_MAP.md`). `maps/qwen_rmlp16g/` = the Qwen analogue (a null result) |
| `improve_1029/` | 10-29 "improve" rounds: chain scripts, answer refs + scores (the maps themselves are in `kvt/maps`) |
| `probes_1024/` | 10-24 MRCR/RULER/LoCoMo retrieval-gap probes (`mrcr-night/` = notes for reports/1024) |
| `session_logs_1021-1024/` | ad-hoc session scripts and logs |

## archive/ (nothing reads it)
| path | what |
|---|---|
| `glm5-1018-snapshot/` | GLM-4.7-Flash→GLM-5.3 artifacts of the 10-18 snapshot (map rc-0d2800dd, policy, plots, pod scripts), used by git branch `snapshot/glm5-1018-20261019` |
| `lambda_OT_evidence_1013-1020/` | the pre-kvt store, **evidence only**: eval rows, json results, logs, plots, run configs, scripts behind reports 1009–1018. The legacy maps, SFT checkpoints and caches were deleted; lily could not load them |
| `openrouter_raw_replies/` | raw OpenRouter replies (with usage/cost) behind 4 paid answer sets; the answers themselves are in `kvt/policy` |
| `kvt_migration_1021/` | provenance of the 10-21 legacy→kvt migration |
| `ws_cleanup.log`, `ws_reorg.log`, `lambda_drop.txt` | every path deleted or moved in the cleanup, with its size |

## Caches and recomputable state
- **Stage-1 statistics ("moments")** are pod-local (`globals [runner] push_stats = false`). A new fit on a fresh pod
  recaptures them: 6 min to 4 h per key.
- **`resume/`** holds checkpoints only while a fit runs.
- **`kvt gc`** cleans a pod's local disk, never `/workspace`. Durable leftovers (old moments, resume slots) pile up
  until someone removes them by hand.
- **Never delete** maps, results, policy or data pins (CLAUDE.md rule 7). Everything else here is cache, logs or
  provenance.

## Cleanup done (the user approved it after an audit)
Kept: every map (canonical + experiment), result, answer set and data pin. Removed only checkpoints, caches,
superseded copies and the legacy binaries:
- Stage-1 moments in `kvt/stats` (13 files) and in the ladder root: v1/v2 pools and Gemma variants, never read.
- All of `kvt/resume`: moments, stage-1 bases, stage-2 and held-out slots, all from finished or abandoned fits.
- The superseded headless fit `map.headless-20261025` under `qwen3.5-4b__qwen3.8-27b/bde6c40991a72115`.
- The pre-re-key eval rows (`kvt/_archive/rekey-eval-ids`), the unused v3 pools (`kvt/data_unused`), and an old venv
  tarball.
- R6n's per-layer training checkpoints (`mlp_ckpt`); the folded overlay is kept.
- `kvt-q38/`, a separate root:
  - its map is byte-identical to the headless fit, its data and answers are sha-identical, and its results are strict
    subsets of `kvt/results`;
  - its unique run logs were merged into `kvt/runs` first.
- `lambda_OT` binaries: legacy maps, SFT checkpoints, harness/venv tarballs, re-downloadable HF datasets, token and
  analysis caches.
- `kvt-mrcr-night/probe` (a duplicate of `kvt/probe`) and `kvenv-gpu.sh` (legacy).

**Result:** about 2.97 TB freed.
- Cleanup pass: 2,361 GB in 105 deletions.
- Reorg deletes: 304 GB.
- `lambda_OT` binaries: 309 GB in 353 files.

The volume now holds about 823 GiB: `kvt/` 810, `experiments/` 9.5, `archive/` 3.7.
