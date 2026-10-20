# Speed baseline: OLD kvt code (backup/pre-cleanup-20261019), Qwen3 1.7B -> 8B, 1x H200

Measured 2026-10-20 06:14-06:34 UTC on a RunPod H200 pod (1x H200 141 GB, driver 595.91.07, 192 CPUs, 2 TB RAM).
The code is tag `backup/pre-cleanup-20261019` (commit `dbe0a856`), cloned to `/root/kvt_old`. Its `kvt/*.py` md5 matches
`~/kvt_ref/kvt`. Venv: `research/kv-transfer/.venv` from `uv sync --frozen` (uv 0.12.21, cache `/root/uv-old`), with
Python 3.12.3, torch 2.9.1+cu128 and transformers 4.57.3. No other process used the GPU during any measurement:
`nvidia-smi` showed 0 MiB and no compute apps before each run.

Recipe: `sweeps/1017_receiver_sup1k.json` (rc-8660e1807241: ridge_distill, base domain:generic-mix 200+32 docs ×
32k at stride 16, nu 8; distill n1280+100, L9216, cont 1024 policy/natural, eff_batch 8, rank 16, lr 3e-4 constant,
eval_every 5, early stop p4). All old defaults were kept: `KVT_DISTILL_BATCH=1` and `KVT_DISTILL_EVAL_BATCH=1`,
`KVT_TEACHER_MEMO_GB=24`, `KVT_TEACHER_MEMO_GPU_GB=0`, `KVT_HELDOUT_SRC_CACHE_GB=0`, `KVT_DISTILL_RECOMPUTE=1`,
`KVT_STAGE1_MOMENTS=on`, and `KVT_POLICY_SLOTS` and `KVT_POLICY_COMPILE` unset.

## Results

| stage | metric | value | n | notes |
|---|---|---|---|---|
| 1 | source 1.7B capture, s per 32k-token doc (stride 16) | **0.78 s** | 8 docs (262,144 tok) | 6.22 s for 8 docs, excluding the 1.3 s model load. 1.9 GB per 8 docs in /dev/shm |
| 1 | receiver 8B capture, s per 32k doc (stride 16) | **1.99 s** | 8 docs | 15.93 s for 8 docs, excluding the 2.9 s load. 2.4 GB per 8 docs |
| 1 | moments accumulation (fp64 K+V on GPU) | **0.35 s/doc** (2.77 s / 16,384 rows) | 8 docs | 30.7 GB fp64 accumulators. Peak allocated 31.4 GiB |
| 1 | base solve (relative-depth ridge from moments, nu 8) | **4.5 s** | 1 solve | independent of the doc count |
| 1 | base held-out NRMSE (stride-1 captures, both models) | **4.44 s per selection doc** (0.66 s 1.7B + 1.95 s 8B capture + NRMSE) | 4 sel docs | 17.8 s total, plus about 4 s for two model loads. Peak 38.4 GiB |
| 1 | **extrapolated full stage 1** (200 + 32 docs) | **≈ 13 min** | — | 156 s + 398 s capture, 69 s moments, 4.5 s solve, 142 s NRMSE, about 20 s loads (matches the recorded "≈15 min") |
| 2 | train step (eff_batch 8, batch 1), pure | **5.70 s/step** (sd 0.84, range 4.6-7.3); 0.71 s/doc fwd+bwd | 24 steps (+8 in a rerun: 5.74) | Optimizer-step to optimizer-step time for steps not preceded by a check |
| 2 | held-out check, 100 docs | **26.0 s** (24.2-27.8); 0.26 s/doc | 7 checks × 100 docs (+3 in the rerun: 26.3) | All 100 measured directly, no scaling. Each check adds about 2.7 s more (snapshot + resume save): a step after a check takes 34.4 s, against 5.7 + 26.0 |
| 2 | effective s/step (the code's own print) | **11.3-11.6 s/step** | 30 steps | 5-step block = 5 × 5.7 + 26.0 + 2.7 ≈ 57 s. **Held-out checks are about 50 % of stage-2 time** |
| 2 | one-time start | prefill_heldout_teachers **34.4 s** (37.4 s in the rerun) + step-0 check 24.9 s + data/model setup about 15 s | 1 | Teacher logits for the 100 held-out docs (memo on host) |
| 2 | peak GPU memory (stage 2 alone) | **26.6 GiB allocated / 27.2 GiB reserved**; nvidia-smi max 28.6 GB | rerun with peak counters reset at distill start | Over the whole learn process (stage 1 + 2) the peak is 38.4 / 41.9 GiB, set by the stage-1 NRMSE pass |
| 2 | **extrapolated stage 2** | ≈ 75 s + steps × 11.4 s: **≈ 16 min at step 80, 20 min at step 100, 39 min at step 200, 2.0 h at the 640 cap** | — | Early stops in 1017 landed at steps 80-200 |
| 2 | policy answers | **store hit, 0.5 s** (no generation) | 1380 rows | The 8B store `policy_answers/8B/cap1024` (files `8B-c1019-stop-n552-…`, `8B-c1015-stop-n828-…`) matched the fit's keys |
| gen | 8B answer generation, cap 1024 (`tools/gen_policy_answers.py gen --limit 32`) | **520 tok/s overall** (55,540 tok in 106.8 s); 110 s wall with load | 64 rows (32 per thinking group) | Thinking-on group: 32 rows, 64 slots allowed (32 live), 32,198 tok in 24.5 s = **1,313 tok/s**. Thinking-off group: 32 rows but only **8 slots** (its longest prompt is about 7.5k tok), 23,342 tok in 82.3 s = **284 tok/s** at 22.2 ms/step. Eager decode. Peak 27.8 GiB |
| gen | extrapolated full 1,380 rows | ≈ 40 min (rough) | — | Thinking-off 828 rows at 8 slots ≈ 35 min, dominated by the slot heuristic. Thinking-on 552 rows ≈ 4-5 min |
| eval | `kvt.reason` zebralogic native 8B, max_new 4096 first pass, `--batch auto` | **0.37 items/s** (32 items in 86 s gen wall, 2 s prefill); **1,463 decode tok/s**; 20.4 ms/step average | 32 items, 32 slots | 4,095 steps. The first 1,024 steps averaged 44.9 ms/step (CUDA-graph warm-up), later ones 23-29 ms/step. Mean gen 3,829 tok, 21/32 out_of_budget, acc .344 (first pass only). Peak 38.9 GB. Process total 93.7 s |
| eval | native 8B quality_d50q10 letters (`tools/native_eval.py`, same `_native_result` path as evaluate-benchmark) | **0.091 s/item** (1.82 s / 20 items) | 20 items (2 documents) | Each document's first question carries the shared document prefill: 0.61 s (first doc, incl. warm-up) and 0.30 s. Other questions ≈ 0.05 s. Acc .85 |
| eval | `kvt evaluate-benchmark` all arms (A->A, B->B, A->B ctx), fresh cache | **0.41 s/question for all 3 arms** (8.2 s question loop); 14.5 s process total incl. loads | 20 items | B->B ≈ 1.9 s, A->A ≈ 1.0 s, A->B(ctx) ≈ 5.3 s by difference. The mapper is the reduced run's (8-doc base, 30 steps), so its speed is representative but its quality is not |

## Commands and env

All runs go through a timing wrapper, `/root/kvt_old/perf_driver.py`. It wraps module functions with
`cuda.synchronize`d timers: `capstore.cached_capture`, `calibration.capture_content_cache`,
`suffstats.accumulate_kv_moments`, `distill.fit_relative_depth_base`, `learn._base_heldout_nrmse`,
`distill.prefill_heldout_teachers`, `distill.heldout_kls`, `distill.policy_continuations`,
`evaluate_benchmark._native_result`, and `AdamW.step` (timestamps). It then calls the unmodified entry point. The
old code itself was not edited. Logs are timestamped by `ts.py`. Logs are in `/root/kvt_old/logs/*.log` on the pod,
with copies in `/tmp/kvtold_perf/logs/` on orcd.

Env (`/root/kvt_old/env_old.sh`). Every root points at a local copy in `/root/kvt_old_data`, copied once from
`/workspace/lambda_OT` (175 MB): the generic-mix domain pool, `generic-selfstudy-v1.jsonl` + meta,
`policy_answers/8B/cap1024`, the ZebraLogic parquet and the `tasksource___qu_ality` datasets cache.
```
KVT_ROOT=$D/kvt KVT_MAPPER_ROOT=$D/kvt/mappers KVT_CACHE_ROOT=$D/kvt/cache KVT_REASON_ROOT=$D/kvt/reason
KVT_RUN_ROOT=$D/kvt/runs KVT_PLOT_ROOT=$D/kvt/plots KVT_RUNCONFIG_ROOT=$D/kvt/runconfigs
KVT_POLICY_STORE=$D/kvt/policy_cont KVT_DOMAIN_DIR=$D/hf/kvt-raw/domain KVT_SELFSTUDY_DIR=$D/kvt/reasoning_corpus
KVT_RESUME_ROOT=$D/resume KVT_TOKCACHE_DIR=$D/tokcache KVT_SHA_CACHE=$D/sha256.json KVT_GEN_RAW=$D/gen_raw
KVT_CAPTURE_STORE=/dev/shm/kvt-old-cap KVT_TEACHER_STORE=off HF_HOME=$D/hf HF_HUB_CACHE=/root/hf-hub
HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=32 TOKENIZERS_PARALLELISM=false        (D=/root/kvt_old_data)
```
`HF_HUB_OFFLINE=1` cannot be used with this transformers version: `_patch_mistral_regex` calls `model_info` and
raises `OfflineModeIsEnabled` while loading the Qwen tokenizer. The runs therefore leave hub-offline off. Weights
come from the local `HF_HUB_CACHE` at the pinned revisions.

Prefix every command below with `uv run -q --frozen --project research/kv-transfer python -u perf_driver.py`.
1. Stage 1 + 2: `kvt --device cuda:0 learn --prefill 1.7B --decode 8B --run-config rc_reduced.json --fit-device cuda:0`.
   `rc_reduced.json` is the sup1k config with `base.n_train=8` and `base.n_select=4`. The learned stage is unchanged,
   so the policy-store keys match (rc-996df8ffcb90). The run was stopped with `KVT_DISTILL_STOP_FILE` at step 30.
2. Stage-2 peak rerun: the same command with `rc_peak.json` (`learned.steps=645`, `store_tag=perf-peak-s645`, so it
   uses a new slot; the base came from the base cache) and `PERF_RESET_PEAK_DISTILL=1`. Stopped at step 10.
3. Answer generation: `KVT_POLICY_STORE=$D/policy_gen_scratch … tools/gen_policy_answers.py gen --rc rc_reduced.json --model 8B --prefill 1.7B --device cuda:0 --limit 32`
4. Zebralogic: `reason --bench zebralogic --prefill 1.7B --decode 8B --arms B --examples 32 --batch auto --seed 0 --max-new 4096 --device cuda:0`
5. QuALITY native: `tools/native_eval.py --models 8B --benchmarks quality_d50q10 --option-format letters --examples 20 --device cuda:0`
6. evaluate-benchmark: `KVT_CACHE_ROOT=$D/kvt/cache_eb2 … kvt --device cuda:0 evaluate-benchmark --prefill 1.7B --decode 8B --benchmarks quality_d50q10 --option-format letters --transfer-split ctx --examples 20 --run-config rc_reduced.json --gpus 1`

## Caveats

* **Stage 1 was run at 8 base docs + 4 selection docs, not 200 + 32.** Capture and moments costs are per doc and
  extrapolated linearly. The first doc's warm-up is included in the per-doc average, so the estimate is slightly
  pessimistic. A full 200-doc run needs about 47 + 60 GB of captures in `/dev/shm`. This pod's `/dev/shm` is only
  117 GB and the store keeps 32 GB free, so a full run here would fall back to in-memory captures (an untested path
  on this pod).
* Stage 2 ran 30 + 10 steps, not to early stop. The total-time estimates use measured per-step and per-check costs.
  The base map came from 8 docs. This changes the KL values but not the per-step cost (same shapes and docs).
* The held-out check was measured on all 100 docs; nothing was scaled from 10. After the first check the teacher
  logits come from the in-run host memo (24 GB). The 34 s `prefill_heldout_teachers` is paid once.
* Batch knobs have no effect: every sup1k doc has its own length and supervised length, so batch 1 is effectively
  the only mode in the old code.
* Answer generation was measured at 64 rows. The thinking-off group runs at 8 slots because of the
  longest-prompt slot heuristic. That heuristic dominates the full-store cost, and the full extrapolation is rough.
  The thinking-on group's slot count in the full 552-row run is not known from this sample.
* The zebralogic number is the first pass at max_new 4096 only (no `--retry-oob-from` second pass). 32 items fill
  exactly one wave of 32 slots, so the tail effects differ at 100 items. CUDA-graph warm-up is included in the 86 s.
* The QuALITY per-item time depends on doc/question grouping. 20 items = 2 documents × 10 questions, each document
  prefilled once.
* There was no GPU contention: the GPU was idle before every run, with no other agent's processes seen. All
  processes this job started have exited, and the capture store `/dev/shm/kvt-old-cap` was deleted.
