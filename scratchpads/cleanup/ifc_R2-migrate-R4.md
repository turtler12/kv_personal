# Interface request from R2-migrate (R4) to CORE (configs/pairs, kvt/config/load.py)

## 1. Pair entries must name the migrated maps they plot (SPEC 10: GLM map evaluable)

**What.** `kvt migrate` writes EVERY legacy map read-only to `maps/legacy/<pair>/<id>/` (SPEC 10). The plot
(`analysis/plot.py::_legacy_artifacts`) and the DAG (`pipeline/dag.py:400`) find a migrated map only through
`MapEntry.legacy_run_key`. Today only the two Mistral `legacy_sup1k*` entries set it, so for every other migrated map
(GLM `sup1k` included) the runner plans a fresh fit under the clean `run_key` and the plot's mapped bars stay pending:
the migrated rows are filed under `ArtifactRef(key=<legacy id>, digest)`, which nothing resolves from config.

**Entries that need `legacy_run_key = <id>`** (ids from `kvt/migrate/legacy.toml`, `id` = `cfg_on` unless given):
- `glm4.7-flash__glm5.3`: `sup1k` = `rc-0d2800dd76de` (`sup1k_nu16` = `rc-76cf888b3325` never ran: leave it clean).
- `qwen3-1.7b__qwen3-{4b,8b,14b,32b}`, `qwen3-4b__qwen3-{8b,14b,32b}`, `ernie-0.3b__ernie-21b`: `sup1k` =
  `rc-8660e1807241`.
- `ministral-3b__mistral-128b`: `sup1k_nu16` = `rc-fdbb2bdf6ef3`.
- `qwen3-1.7b__qwen3-8b`: the 26 task maps (`task_*`, `ridge_task_*`, `heterofold_task_*`), one id per task (see the
  `[studies.maps]` block of `legacy.toml`).

**Core change needed for the task maps.** They are templated entries (`[maps."task_{task}"] tasks = [...]`), and
`load.py::_entries` takes one `legacy_run_key` per entry. Proposed: accept a `{task: "rc-..."}` table there
(`legacy_run_key = { quality = "rc-15cdc8b30cb2", ... }`), resolved per expanded entry; a task missing from the table
= no legacy map (fitted cleanly).

**Alternative** (if the plotted entries should stay clean, re-fittable recipes): add separate `legacy_<name>` entries,
as Mistral does. That doubles the 8B pair's map list, so I did not propose it first.

**Workaround in migrate.** None needed: `kvt migrate results/scores/spot` resolve the migrated maps from
`migration/map_digests.json`, and `tests/migrate/test_migrate_manifest.py` accepts `legacy_run_key in (None, id)`. Once
the configs carry the ids, tighten that test to `== id` for every migrated map.

## 2. Eval data pins (ifc_K-migrate #6, still unassigned)
`kvt migrate data` now builds the prompt-set contexts pin (`data/generic-selfstudy-v1/`) from the legacy built file.
The plain-copy pins (`eval-raw` = old `$HF_HOME/kvt-raw`, `eval-hf-datasets` = the datasets cache, `taskdata`,
`qmsum-keyfacts`, `bcb-env`) and the `generic-mix-v1` pool are not converted by migrate: they need a pin writer
(MANIFEST.json with files + provenance) owned by data / pipeline (`kvt pin` or the pod setup).

## 3. The 8B answer set is cap 1024, not 4096 (configs/pairs/qwen3-4b__qwen3-8b.toml, qwen3-1.7b__qwen3-8b.toml)
`policy_answers/8B/cap1024/manifest.json` (the volume copy in `~/kvt_data_ref`) says: `"cap": 1024`, `"truncated_from":
null`, note "generated at cap 1024 (not truncated); G2n8-sup1k used G2n8 cap-4096 turns truncated to 1024 (same keys /
streams; distributionally equivalent, not bitwise)". Its store files are natural cap-1024 turns (`cont_len` 1015 / 1019 =
1024 - tail). So:
- `qwen3-4b__qwen3-8b` `[maps.sup1k] override = { "stage2.data.answers_cap" = 4096 }` is wrong: the 1017 ladder map
  trained on the cap-1024 set. Proposed: drop the override (canonical 1024).
- `qwen3-1.7b__qwen3-8b` `sup1k` (G2n8-sup1k) did train on cut cap-4096 turns, but that set is not on the volume copy,
  so it is not migrated; the header comment of that pair should say so. With `legacy_run_key` set (item 1) its recipe
  is documentation only.
Migrate no longer reads a recipe's `answers_cap`: a set's cap is the legacy one (store manifest `cap`, contract
`cont_len`), and the `[[answers]] map` field is gone. Checked on the reference copy: the 6 local sets (4B, 8B, 14B, 32B,
Mistral-128B, ERNIE-21B) reproduce their old store keys bit for bit under the new prompt assembly, and the GLM-5.3
contract converts (tail / stop ids checked; 1048 sail-research + 332 z-ai rows).

## Status after the CORE pass (R2-migrate re-check, 2026-10-20)
Items 1-3 are still open: no pair sets `legacy_run_key` except Mistral's two `legacy_*` entries (so the GLM `sup1k` map
is migrated to `maps/legacy/glm4.7-flash__glm5.3/rc-0d2800dd76de/` and loads / evaluates (tests/migrate/
test_migrate_glm_eval.py), but the plot and the DAG reach it only once the GLM pair names it), and
`qwen3-4b__qwen3-8b` still overrides `stage2.data.answers_cap = 4096`. Minimum to unblock SPEC 10 for GLM: add
`legacy_run_key = "rc-0d2800dd76de"` to `[maps.sup1k]` of `configs/pairs/glm4.7-flash__glm5.3.toml`.
`kvt migrate plan` over ~/kvt_data_ref runs clean against the new core (0 errors; maps / A+FT / GLM moments are
"missing" only because the copy has no weights).
