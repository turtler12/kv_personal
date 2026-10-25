**Inventory report: scripts, runners and modules in `/home/xiaoqingsun004/kv_cache` (branch `lily`, read-only pass)**

## 0. Headline findings

1. **The live pipeline is small, but almost every module imports every other.** An AST closure from the live entry points (`kvt.cli`, `kvt.reason`, `kvt.gen_*`, `kvt.index`, `kvt.tokcache`) reaches 80 of 87 `kvt/*.py`. That does not mean they are live. Live modules pull in dead research code for tiny helpers:
   - `kvt/reason.py:773-795` uses `reason_sft.merge_lora`, `sft_small.load_into` and `sft_small.read_record` for `+lora` / `+sft` arms.
   - `kvt/reason_benches.py` uses `zebra_synth` (:402), `evalmatched.LONGHEALTH_FOLDS` (:595), `qa_onpolicy.own_items` (:670) and `taskdata.task_items` (:694, :808).
   - `gen_deveval`, `gen_bcb` and `gen_math500` take `prefill_text`, `seeded_order`, `task_file`, `_tokenizer_count` and `SEED`/`TRAIN_CAP` from `kvt/taskdata.py`, which is 1013 task-map code.
   - `kvt/distill.py` imports `reason_distill.distill_traces` and `reason_sft.add_lora`.
   - `kvt/learn.py` calls `select_k.heldout_nrmse` / `load_pair` even on the `ridge_distill` path (`learn.py:650-653`).
   - `kvt/registry.py:101,223` carries `fusion.DUAL` ("8B&1.7B").
   - `kvt/evaluate_benchmark.py` imports `evaluate.py` (909 lines) for just `bootstrap_ci` and `compute_task_retention`.

   Cleaning up means moving these helpers out first, then deleting the modules.
2. **kvt imports from `tools/`** (the dependency runs the wrong way):
   - `kvt/analysis.py:117,217` does `from bench_plot import arm_label`.
   - `kvt/sft_small.py:189-307` imports `reason_ci` by putting `tools/` on `sys.path`.
   - `kvt/gen_bcb.py:80` and `kvt/gen_math500.py:75` run `tools/bcb_worker.py` and `tools/math_verify_worker.py` as subprocesses.
3. **The live plot and score path depends on 1006-era tools:**
   - `plot_1013_p1.py` imports `reason_ci`, `sweep1013_report`, `gen_analyze` and `chance_levels`.
   - `sweep1013_report.py:49` imports `sweep1006` (890 lines, the 1006 HeteroFold sweep helper).
   - `kvt.analysis` imports `bench_plot`.
   - `receiver_sweep_table` imports `reason_ci` and `plot_1013_p1`.
   - `plot_1018_mistral` and `plot_receiver_ladder` are thin wrappers over `plot_1013_p1` + `receiver_sweep_table`.
   - GLM plots call `plot_1013_p1.py --receiver-pair ...` directly (`scratchpads/glm_pod/plot_full.sh`).
4. **GLM-5 is a fork, not a plug-in:**
   - `learn.py:468-471` routes the whole fit to `glm5_map.learn` (`kvt/glm5_map.py`, 1036 lines, its own stage 1 + stage 2).
   - It has its own store key (`store.py:79-82`), its own base-cache kind (`basecache.py:31`), a `Glm5Map` branch when loading an artifact (`mapper.py:960`), and branches in `arm.py:59-219`, `decode.py:64-118`, `evaluate_benchmark.py:338` and `reason.py:399-402,847`.
   - Its policy-answer format is a single contract JSON (`KVT_GLM5_POLICY`). Qwen and Mistral instead use the `KVT_POLICY_STORE` per-group store that `distill.policy_store_path` writes.
   - It needs a second venv (`/opt/kv-venv5`, transformers 5.x). The other pairs run on transformers 4.57.3 (`research/kv-transfer/pyproject.toml`).
5. **Model-specific code is mixed into general modules:**
   - The general multi-GPU receiver split (`receiver_devices` and `receiver_device_map`) lives in `kvt/mistral3.py:198-240`; `glm5.py:409` and `glm.py:146` import it from there.
   - `glm5.py:167` imports the private `_pick`, `_Row` and `_uniforms` from `reason.py`.
   - Per-family RoPE conventions are split between `arch.py` (with `glm4` entries for an abandoned pair) and `chat.py` (GLM-5 special-cased at :314).
6. **Configuration sprawl:**
   - 84 distinct `KVT_*` env vars are read in `kvt/`.
   - Hard-coded defaults: `/workspace/lambda_OT/kvt` (8×), `/root/gen_raw`, `/root/deveval`, `/root/bcb`, `/root/b2`, `/root/r4`.
   - There are three near-identical pod kits (env + worker + sync + restore + autoscore), each with its own root: `/root/rs` (1017), `/root/m18` (1018 Mistral), `/root/kvt` (GLM).
7. **Pairs nobody mentioned:** ERNIE-4.5 0.3B→21B is in the registry, `reports/1018_nonqwen_generic.md` and `tests/kvt/test_{arch,reason}_ernie.py`. GLM-4-9B→GLM-4.7 is in `kvt/glm.py` (untracked!), `arch.py` `glm4` and `tests/kvt/test_arch_glm.py` (tracked).
8. **Mistral run configs are not in git.** `rc-f6d4a0544319` and `rc-fdbb2bdf6ef3` exist only as pod/`/workspace` JSON (`/root/m18/runconfigs/mistral_sup1k_*_L31500.json`). `tools/mistral1018_pod/mk_runconfigs.sh` derives them from a file that is not in git. Qwen (`sweeps/1017_receiver_sup1k.json`) and GLM (`sweeps/1018_glm5_sup1k*.json`) are in git.

## 1. The live pipeline, per pair (what actually ran)

| step | Qwen ladder (1017) | Ministral→Mistral (1018) | GLM-4.7-Flash→GLM-5.3 (1018) |
|---|---|---|---|
| policy answers | `tools/gen_policy_answers.py gen` (local, via `distill.mixed_thinking_turns`) + `tools/policy_answers_manifest.py`; store `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024` | same store format (`policy_answers/mistral-128B/cap1024`, restored by `restore.sh`) | `tools/or_native.py policy` + `policy-package` (OpenRouter) → `glm5.3_cap1024.json` (`KVT_GLM5_POLICY`) |
| fit | `python -m kvt learn --prefill 1.7B --decode M --run-config rc-8660e1807241.json` | `kvt learn ... --run-config mistral_sup1k_nu16_bos_L31500.json` (+`KVT_RECEIVER_GPUS`, `KVT_CAPTURE_STORE`) | `kvt --device cuda:0 learn ... sweeps/1018_glm5_sup1k.json` via `/opt/kv-venv5`, autorestart loop (`fit_glm5_autorestart.sh`) |
| natives | `tools/native_eval.py` (QA) + `kvt.reason --arms B` | `kvt evaluate-benchmark` / `kvt.reason --arms A B` (`full_evals.sh`) | `tools/or_native.py native` (OpenRouter, provider fp8) |
| mapped evals | `receiver1017_pod/map_eval_jobs.sh` (smoke/core/rest tiers) | `mistral1018_pod/full_evals.sh` | `evals_after_fit.sh`, `overnight.sh` (`kvt.reason --arms --examples 200 --batch 16`) |
| scoring | `autoscore.sh` → `kvt.gen_deveval score`, `score_gen.sh` (bcb/math500), `tools/qmsum_score.py judge` | `autoscore.sh`, `score_gen.sh` | `or_score_*.sh`, `score_after_evals.sh` |
| plot | `tools/plot_receiver_ladder.py` | `tools/plot_1018_mistral.py` (`core3_cmd.sh`) | `plot_1013_p1.py --receiver-pair ...` (`plot_full.sh`) |
| sync | `sync_ws.sh` (manual) | `sync_loop.sh` / `sync_once.sh` / `restore.sh` | `sync_ws.sh` loop (`--delete-after`!) |
| queue | per-GPU `worker.sh` (`/root/rs/q/gpu<G>.txt`) | named-queue `worker.sh` (`/root/m18/q/<Q>.txt`) | ad-hoc bash chains with `until grep` waiters |

Current recipe (all three pairs): `ridge_distill`, base `domain:generic-mix` n200+32, L≈32k, stride 16, `kv_nu` 8 or 16, uncentered. Stage 2 is `reasoning:generic-selfstudy`, n1280+100, L9216, 640 steps, rank 16, `cont1024:policy:natural`, early stop p4/every 5. So `fineweb`, `evalmatched`, `task:*`, HeteroFold, ridge-k and rwridge are all unused by the three pairs.

## 2. `kvt/*.py` (87 modules, 35k lines)

Tags: **L** = live, universal. **LM** = live, model-specific. **O** = one-off / older method. **D** = dead.

| module (lines) | class | recommended action |
|---|---|---|
| `__init__` (30), `__main__` (6), `cli` (579) | L | keep; trim `cli` to learn / eval / select subcommands. `__init__` docstring is stale ("same-family ridge mapper") |
| `registry` (278) | L+LM | split: pins → `models/registry`; loaders → per-model adapters; drop `DUAL`, ERNIE (?) |
| `modeling` (384), `rope` (138), `cache_adapter` (304), `decode` (242), `arm` (300), `device` (89), `map_fused` (357) | L | keep → `core/` (merge `device` into `arm`); take GLM branches out of `arm` / `decode` into an adapter interface |
| `arch` (157) | L+LM | per-family RoPE / geometry → `models/*`; drop `glm4` entries |
| `chat` (403) | L+LM | per-family chat markup → `models/*`; keep a generic `ChatFormat` |
| `mapper` (1554), `ridge` (280), `suffstats` (250), `layer_selection` (359) | L | keep → `map/`; remove the `moment_match` and Recolor paths from `mapper` if HeteroFold is dropped |
| `distill` (2251) | L | keep → `map/stage2`; strip `traces` data, LoRA, reverse KL, top-k / hidden / attn losses and mlp/full adapters if unused (see questions) |
| `learn` (893) | L | keep only `_learn_ridge_distill` and its helpers; drop the ridge / heterofold / rwridge branches |
| `calibration` (586), `data` (278), `tokcache` (693), `capstore` (282), `basecache` (116), `resume` (236), `early_stop` (76), `teachercache` (86), `store` (216), `artifacts` (439) | L | keep → `core/` + `data/` |
| `runconfig` (706), `sweeps` (318) | L | keep; drop `legacy_ids` coupling, CalibStage (HeteroFold) and `task:` corpus |
| `domain` (554), `generic_data` (1647), `reasoning_corpus` (778) | L | keep → `data/` (they build `generic-mix` and `generic-selfstudy`) |
| `reason` (1083), `reason_benches` (964), `evaluate_benchmark` (811), `cache` (159), `benchmarks/*` (1899) | L | keep → `evals/`; pull out the sft / lora / zebra_synth / qa_onpolicy / taskdata hooks |
| `gen_deveval` (1064), `gen_bcb` (576), `gen_math500` (529), `gen_qmsum` (343) | L | keep → `evals/gen/`; move `taskdata` helpers in; move tools workers in |
| `gen_{bcb,deveval,math500,qmsum}_think` (13-18 each) | L shims | delete; use one bench→scorer table |
| `analysis` (287) | L | keep → `analysis/`; remove the `bench_plot`, `legacy_ids` and `lora_native` imports |
| `evaluate` (909) | mostly D | merge `bootstrap_ci` and `compute_task_retention` into `analysis/stats`; delete the rest |
| `mistral3` (452) | LM | → `models/mistral3`; move `receiver_devices` / `receiver_device_map` / `dequantize_fp8` to `core/multigpu` |
| `glm5` (451), `glm5_absorb` (120), `fp8_grad` (277) | LM | → `models/glm5/` |
| `glm5_map` (1036) | LM fork | refactor into the generic stage1 / stage2 with a per-model "cache slot" spec (key / latent / indexer); keep only MLA-specific transforms |
| `index` (468), `legacy_ids` (116) | O (provenance) | delete, or keep index in a minimal form (question 3) |
| `attn_calib` (995), `moment_match` (218) | O (HeteroFold) | delete (question 1) |
| `rwridge` (374), `select_k` (330), `learn_stream` (192) | O (ridge-k) | delete; move `heldout_nrmse` / `load_pair` into stage 1 |
| `task_corpus` (85), `task_stage2` (595), `taskdata` (622), `task_configs` (363), `reason_distill` (570) | O (1013 task maps) | delete after extracting the `gen_*` helpers |
| `reason_sft` (571), `sft_small` (865), `lora_native` (80), `deveval_aug` (313), `gold_traces` (343) | O (1013/1015 controls) | delete (question 1); `+lora` / `+sft` arms in `reason` go too |
| `qa_onpolicy` (206), `zebra_synth` (301), `ctab_gen` (338), `reason_copytest` (147), `fusion` (87) | O | delete |
| `evalmatched` (253), `fineweb_long` (216) | O (corpus options) | delete or keep (question 5); move `LONGHEALTH_FOLDS` and `longhealth_test_patients` into `benchmarks/longhealth` |
| `evaluate_lm` (180), `frontier` (110), `plot` (90), `results` (101), `tables` (105), `runs` (29) | D (CLI extras) | delete |
| `timing` (320), `latency` (351) | O | keep only if speedup claims stay in scope (question 4) |
| `glm` (158, untracked) | D | delete (GLM-4-9B→4.7 pair abandoned) |

## 3. `tools/` (94 top-level files)

**LIVE, to fold into `kvt` or `scripts/`:**
- Policy answers:
  - `gen_policy_answers.py`, `policy_answers_manifest.py`, `truncate_policy_store.py` (provides `fit_inputs`) → `kvt/gen/policy.py` with a local backend.
  - `or_native.py` (607 lines, GLM-specific contract) → an OpenRouter backend for natives + policy, writing the SAME store format.
- Natives: `native_eval.py` → `kvt eval --arms native`.
- Scoring:
  - `qmsum_score.py`, `deveval_score.py` (alias), `gen_analyze.py` (scorer dispatch), `bcb_worker.py`, `math_verify_worker.py` → `kvt/evals/gen/`.
  - `bcb_harness.sh`, `deveval_harness.sh` → `scripts/harness_*.sh`.
- Analysis and plots:
  - `reason_ci.py` (718), `sweep1013_report.py` (530), `sweep1006.py` (890; only the pieces used), `bench_plot.py` (only `arm_label`), `chance_levels.py`, `plot_1013_p1.py` (1178), `receiver_sweep_table.py`, `plot_receiver_ladder.py`, `plot_1018_mistral.py`, `compare_maps_1018.py` → merge into ONE `kvt/analysis` package + one `kvt plot` command. Per-pair labels and header lines come from the pair config.
- Pod: `setup_pod.sh` → `scripts/pod_setup.sh` (merge with the 3 kits).
- Diagnostics that work for any pair (keep as `kvt diag ...`): `heldout_kl.py`, `map_diag.py`, `stage1_r2.py`.
- Smokes: `arch_smoke.py`, `mistral_smoke.py`, `glm5_smoke.py` (503), `stage2_smoke_receiver.py`, `receiver_compat_check.py`, `stage2_smoke.py`, `selfstudy_smoke.py` → ONE `kvt smoke --pair X` that goes through the model adapter.
- Prefill-cost measurement: `receiver_maptime.py` → merge with `timing` if kept.
- Queue: `qmulti.py` (superseded in practice by the kits' `worker.sh`) → one `scripts/worker.sh` (question 14).
- Dataset builders referenced in `reasoning_corpus` docs: `selfstudy_teacher.py`, `build_qa_selfstudy_1018.py`. Keep only if the corpora must be rebuildable. The corpora are pinned by sha.

**ONE-OFF / DIAGNOSTIC (move to archive or delete):**
- Analysis helpers: `adapter_step_scale`, `allscreen_jobs`, `allscreen_table`, `ckpt_eval`, `copy_probe`, `pair_reason_arms`, `plot_doc`, `reason_plot`, `trajectory`, `identity_mapper`, `generic_screen` (863), `gen_pilot` (432; its judge prompts are already frozen verbatim in `qmsum_score.py:65`), `chat_arena`.
- 1015 builder 2 (b2): `b2_pilot`, `b2_repro_es.sh`, `b2_spec_*.json`.
- Big→small, fusion and LoRA pilots: `bigsmall_1017`, `bigsmall_ctxsplit`, `bigsmall_diag`, `fusion_1017`, `self_control_1017`, `pilot_lora_1018`.
- GLM benches: `glm5_capture_bench`, `glm5_decode_bench`, `glm5_stage2_bench`.
- Older stage-2 / SFT experiments: `onpolicy_distill`, `profile_reason_sft`, `smoke_reason_sft`, `stage2_on_base`, `regen_policy_store`, `subset_policy_store`, `superset_policy_store`, `think_policy_store`.
- Round 5 and older summaries: `round5_diag`, `round5_tokclass`, `smoke_32b`, `suite32_stats`, `summary_1008`.
- Older refresh / env scripts: `refresh_plots.sh`, `runpod_env.sh` (1006 env).
- All `why_*` (8 files, about 6k lines), plus `why_scale.py` (901).

**DEAD:** `compare_qwen32_to_8b.py`, `compare_qwen32_to_8b_ui.py`, `qwen_compare_worker.py` (Aug, H100 host UI; only `tests/test_compare_*` use them).

**Pod kits:**
- `tools/receiver1017_pod/` (31 files): one-off for the 1017 study. Useful patterns: `rs_env.sh`, `worker.sh`, `map_eval_jobs.sh` (smoke/core/rest tiers), `autoscore.sh`, `sync_ws.sh`, `copy_inputs.sh`.
- `tools/mistral1018_pod/` (23 files): the cleanest kit; use it as the template. Its `setup_new.sh` runs venv ∥ weights ∥ single-reader restore, then `sync_loop.sh` + `restore.sh`.
- `scratchpads/glm_pod/` (50 files, untracked) is an older working copy of `pod_snapshots/glm1018/root/` on `snapshot/glm5-1018-20261019`. The snapshot adds `fit_glm5*.sh`, `root_dbg/` and `SNAPSHOT.md`. `lily` already contains `dd434e7e`, so the snapshot differs only by `pod_snapshots/`. Action: delete `scratchpads/glm_pod`; the snapshot branch is the record.
- `tools/ft1015/` (27 files: judge / scorer loops, specs, report): one-off for 1015 → archive.
- Untracked `.rs1017/`, `.rs1018/` (`pod_scripts`, `p2`, `sinkq`; watcher `pod.sh` / `pod_addr`) and `.ft1015_tmp/`: local working copies. `.rs1018/pod_scripts/worker.sh` differs from the tracked kit. Delete them.

## 4. Tests

- `pytest.ini`: `pythonpath = research`. `conftest.py` adds `research/` for the legacy `router` package. Neither is needed by kvt.
- **`tests/*.py` (12 files): all DEAD for kvt.** They test `research/router` or `tools/compare_qwen*`, or the `graphs/` PNG generators.
- **`tests/kvt` (74 files), tests of live code (keep):**
  - core / runconfig: `test_core`, `test_runconfig` (trim legacy), `test_sweeps`, `test_calib_draw_len`, `test_pair_shuffle`, `test_prefix_mix`, `test_doc_overlap`
  - stage 1 / resume: `test_basecache`, `test_resume`, `test_suffstats`, `test_stage1_stream`, `test_tokcache`
  - stage 2: `test_distill`, `test_distill_memory`, `test_distill_speed`, `test_early_stop`, `test_heldout_kl`, `test_full_adapter` / `test_mlp_adapter` (only if those adapters stay)
  - chat / reason: `test_chat_corpus`, `test_chat_family`, `test_chat_glm5`, `test_reason_generate`, `test_reason_mistral`, `test_reason_outcome`
  - gen benches: `test_gen_deveval`, `test_b2_gen`, `test_code_think`, `test_qmsum_gen`, `test_qmsum_val_bench`, `test_reason_ci`, `test_reason_ci_lora`, `test_zebralogic_cot`, `test_longhealth_split`, `test_doc_sampled`, `test_suite32`, `test_taskdata` (while the taskdata helpers live)
  - BOS: `test_bos_variant`, `test_base_bos`
  - policy / data: `test_or_native`, `test_gen_policy_answers`, `test_generic_data`, `test_domain`
  - model-specific: `test_mistral3`, `test_glm5`, `test_glm5_absorb`, `test_glm5_map`, `test_fp8_grad`
- **Tests of dead / older code (delete with their modules):**
  - HeteroFold: `test_attn_calib`, `test_attn_calib_memory`, `test_heterofold_memory`, `test_moment_match`
  - ridge-k / task maps / controls: `test_rwridge`, `test_task_stage2`, `test_reason_sft_task`, `test_sft1015`, `test_gold_traces`, `test_ctab_gen`, `test_zebra_synth`
  - why-series and old tools: `test_why_long_output`, `test_why_scale`, `test_longval`, `test_onpolicy_distill`, `test_trajectory_snapshots`, `test_generic_screen`, `test_chat_arena`
  - fusion / big→small: `test_distill_teacher` (imports `tools/fusion_1017`, `self_control_1017`)
  - corpus options: `test_evalmatched`, `test_fineweb_long`
  - abandoned pairs: `test_arch_glm` (GLM-4 pair); `test_arch_ernie`, `test_reason_ernie` (question 2)
- `tests/kvt/data/legacy_fits_1006.tsv` and `rc_*.json` are used by 7 tests (legacy id pinning). Delete them if `legacy_ids` goes.
- Several tests build reference copies (`kvt._runconfig_reference`, `_attn_calib_reference`, `_layer_selection_reference` via `spec_from_loader`) for exactness checks.

## 5. uv project, top-level dirs and docs

- **uv project:** `research/kv-transfer/pyproject.toml` (`trustrouter-kv-transfer-poc`, `package=false`, torch 2.9.1 cu128, transformers 4.57.3). kvt does not import `research/router`; the only references are docstrings in `timing.py:3` and `select_k.py:2`. Env scripts still export `PYTHONPATH=/opt/kv_cache/research`. Recommendation: a root `pyproject.toml` with optional extras (`glm5` = transformers 5.x), and delete `research/` (7.3 GB on disk incl. `.venv`; 356 tracked files) or move it to an archive branch.
- **Top-level dirs:**

| dir | status | action |
|---|---|---|
| `archive/` (9 files) | retired code | delete (git history keeps it) |
| `launch_1/` (29 PNGs, 3.9 MB), `graphs/`, `svg/`, `ops/` (qwen-safety-api), `demos/` (deepseek-compare), `subprompt_routing/` (143 files), `paper/`, top-level `benchmarks/` and `configs/` (pre-kvt YAML) | nothing live references them (`configs` only in a `registry.py:98` comment) | delete or move to an archive branch |
| `results/` (5.4 GB, 15,102 tracked files, Aug-Oct 2) | pre-kvt campaign outputs in git | delete from HEAD (question 10) |
| `docs/` (29), `instructions/` (9) | historical; kvt docstrings cite `instructions/*.md` 27× | keep as `docs/history/` or delete |
| `reports/` (15 tracked + 6 untracked), `scratchpads/` (8 tracked, about 70 untracked) | records | keep reports; prune scratchpads |
| `sweeps/` (64; 31×1013, 11×1015, plus domain/findver/kvlingo/marathon/recolor) | only `1017_receiver_sup1k.json`, `1018_glm5_sup1k*.json` live | keep live → `configs/runs/`; archive the rest |
| `plots/` (ignored), `texts/`, `investigations/` (295 MB), `papers/` (PDFs), `weights/G2n8sup1k.safetensors` (2.3 GB) | untracked local | user decision |

- **Top-level .md files:**
  - Live: `CLAUDE.md` (stale: says Qwen3-only, `kvenv-1006`, `qmulti`; rewrite), `METHODS.md` (live; §10 is GLM), `BENCHMARKS.md` (live).
  - Stale: `STARTUP.md` (Oct 8) and `README.md` (Aug 13, TrustRouter extraction). Rewrite both.
  - DEAD (Aug-Sep campaigns): `COMPLETE_KV_CACHE_TRANSFER_EXPERIMENTS`, `DEEPSEEK_V4_*` (4), `DFLASH_KV_CAMPAIGN`, `LARGE_MODEL_LATENCY_CAMPAIGN`, `OUTPUTS`, `PRODUCTION_FASTEST_MODEL_PLAN`, `PROGRESS`, `cross-model-…roadmap`, `kv-cache-transfer-overnight-research-blog`, `official-…blog-outline`, `qwen3-linear-…poc-plan`, `research_document`, `social-posts-…`, `twitter-…thread`. Delete or archive.
  - Docs point to `tools/needle_plot.py`, which was moved to `archive/`.

## 6. Other oddities

- `scratchpads/glm_pod/sync_ws.sh` uses `rsync --delete-after` to `/workspace`. The other kits never delete, and CLAUDE.md says never delete results.
- `mkdir -p /nonexistent_path` is a BCB test-state hack (`score_gen.sh`, `setup_new.sh`).
- The env scripts don't agree with each other:
  - Weights: `HF_HUB_CACHE=/dev/shm/hf-hub` for Qwen/Mistral, `/root/hf-hub` for GLM (717 GB receiver).
  - Different `OMP_NUM_THREADS`.
  - `KVT_TEACHER_STORE=off` only for Mistral.
- `KVT_GLM5_EFFORT`, `KVT_GLM5_POLICY`, `KVT_GLM5_MOMENTS_*`, `KVT_GLM5_TRAIN_BATCH` are per-model knobs passed as env vars, not config.
- "First N then finish" already exists: `kvt.reason --examples N` resumes from its own result file and only adds the missing items. `evaluate-benchmark` uses the per-question cache. Neither has an explicit "extend" UX.
- Policy answers via OpenRouter cannot pin a checkpoint revision. The record only captures provider and quantization (`z-ai/fp8`, `sail-research/fp8`) in `settings.api`.

## 7. Proposed layout

```
pyproject.toml                    # one uv project; extra "tf5" for GLM-5 (or one TF version, question 7)
kvt/
  core/      artifacts.py store.py resume.py cache.py paths.py(all roots/env in ONE place) multigpu.py(device maps, fp8 dequant)
             config.py(RunConfig, PairConfig) stats.py(bootstrap, from evaluate.py+analysis.py)
  models/    base.py(ModelAdapter: load, tokenizer, chat_format, cache_slots/rope, prefill, forward_on_cache, generate)
             registry.py(pins) qwen3.py mistral3.py glm5/{adapter.py,absorb.py,fp8_grad.py,mla_slots.py}
  map/       ridge.py suffstats.py relative_depth.py stage1.py stage2.py(distill core) adapters.py artifact.py(mapper)
  data/      calibration.py capstore.py tokcache.py basecache.py domain.py generic_data.py reasoning_corpus.py
  gen/       policy.py(local + openrouter backends -> one store format + manifest)
  evals/     engine.py(reason generate) benches/{mc/*, reason_benches.py} gen/{deveval,bcb,math500,qmsum}.py(+workers, judge)
             score.py(dispatch, autoscore) evaluate_benchmark.py
  analysis/  discover.py(reason_ci) tables.py plot.py(plot_1013_p1 generalized; labels from pair config) compare.py diag.py
  cli.py     answers | learn | eval [--first N | --finish] | score | plot | smoke | diag | status
configs/pairs/{qwen3-1.7B-to-{4B,8B,14B,32B}, ministral-3B-to-mistral-128B, glm4.7-flash-to-glm5.3}.toml
             (models, run config, GPU layout/receiver GPUs, venv, eval list + budgets, answer backend, plot labels)
configs/runs/*.json               # 1017_receiver_sup1k, mistral_sup1k_nu16_bos, 1018_glm5_sup1k(_nu16)
scripts/     pod_setup.sh env.sh(from pair toml) worker.sh sync.sh(one writer + restore) chain.sh(answers→fit→eval first N→score→plot→finish)
             harness_deveval.sh harness_bcb.sh
tests/       live tests only (CPU exactness per adapter + pipeline)
docs/        CLAUDE.md METHODS.md BENCHMARKS.md README.md
```

## OPEN QUESTIONS / AMBIGUITIES FOR THE USER

1. **Delete the older methods outright?** That means ridge-k (`select_k`, `rwridge`, `learn_stream`), HeteroFold (`attn_calib`, `moment_match`), task-specific stage 2 (`task_*`, `taskdata`, `reason_distill`), and the LoRA/SFT controls (`reason_sft`, `sft_small`, `lora_native`, `+lora` / `+sft` arms in `reason`). Deleting them means the 1006/1013/1015 results can no longer be reproduced from HEAD; the snapshot commit would be the only way.
2. **ERNIE-4.5 0.3B→21B** (registry, report, 2 tests) and **GLM-4-9B→GLM-4.7** (untracked `kvt/glm.py`, `arch.py` `glm4`, `test_arch_glm`): first-class pairs in the unified config, or deleted?
3. **Old naming and the index:** drop legacy preset names, `legacy_ids` and `index` backfill/archive? Existing `/workspace` result caches use `@<preset>` arm labels and legacy store tags.
4. **Out-of-pipeline commands:** keep `timing`/`latency`/`receiver_maptime` (speedup claims), `evaluate-lm`, `frontier` and the heatmap `plot`?
5. **Corpus options:** keep `fineweb`, `evalmatched`, `domain:<pool>` (other than `generic-mix`), `fineweb_long`, or only `generic-mix` + `generic-selfstudy`?
6. **Unused stage-2 knobs:** keep the mlp/full adapters, reverse KL, top-k teacher, hidden/attn losses, `continuation_mode` variants and `data="traces"`, or only the sup1k recipe's linear adapter?
7. **Transformers version:** one version (5.x for everything, which needs Qwen/Mistral re-validation) or two venvs?
8. **One policy-answer format:** which is canonical, the per-group `KVT_POLICY_STORE` or the GLM single contract JSON? For OpenRouter, the "exact same checkpoint" cannot be guaranteed (no revision pin, provider fp8 quantization). Is a provider/quantization record plus a few-item agreement check against local generation acceptable?
9. **Cache keys:** must existing mapper and eval caches on `/workspace` stay readable? If yes, `run_hash`, `calib_key`, store tags, result settings hashes and scorer versions must not change when modules or fields are renamed or removed. That limits how far `RunConfig` can be cleaned.
10. **Repo weight:** remove `results/` (5.4 GB tracked), `research/`, `launch_1/`, `graphs/`, `svg/`, `ops/`, `demos/`, `subprompt_routing/`, `paper/` and the Aug-Sep top-level .md files from HEAD? Are some of them other projects that should move rather than be deleted?
11. **Untracked local data** (`weights/G2n8sup1k.safetensors` 2.3 GB, `investigations/`, `texts/`, `papers/`, the 1013/1015/1017 scratchpads, `.rs1017/`, `.rs1018/`, `.ft1015_tmp/`, `scratchpads/glm_pod/`): delete, archive to `/workspace`, or commit?
12. **Mistral run configs:** commit them to `configs/runs/` (they're currently only on the pod and `/workspace`)?
13. **Sweep JSONs:** keep the 1013/1015/domain/findver sweeps as a record or move them out?
14. **Queue design:** per-GPU FIFO `worker.sh` (1017/1018 style) plus a chain script, or `qmulti.py` (deps/claims/gates)? Should multi-GPU receivers (Mistral 2×, GLM 7×) be first-class queue slots?
15. **Scope of "first 100 then finish":** a generic `--first N` / `--finish` on every eval command and in the plot (common-first-N items, as `plot_1013_p1 --bench-n` does now), or just a chain step?
16. **Plot:** one generic plot command driven by the pair config (labels, header lines, dropped benches, bench substitutions such as `deveval→deveval_think` for GLM). Is the per-pair styling in `plot_receiver_ladder` / `plot_1018_mistral` (ladder of 5 receivers, core-3 subset) a must-keep?