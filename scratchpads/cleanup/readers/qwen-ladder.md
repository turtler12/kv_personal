## Qwen ladder (1017) reader report: 1.7B → 4B / 8B / 14B / 32B

Read-only pass. Nothing was edited and no state-changing git commands were run. All paths below are relative to `/home/xiaoqingsun004/kv_cache`.

### 1. What the study is and where its pieces live

- **Recipe file.** `sweeps/1017_receiver_sup1k.json` is a single serialized `RunConfig` (run_hash `8660e1807241`), not a `kvt.sweeps.Sweep` spec. Every other file in `sweeps/` is a Sweep spec, so the directory name misleads here.
  - Stage 1: `domain:generic-mix`, n_train 200, n_select 32, L 32768, stride 16, scan 160000, `kv_nu 8`, uncentered, λ 0.01. `k_candidates [1,2,4]` is unused by ridge_distill.
  - Stage 2 (`DistillStage`): `reasoning:generic-selfstudy`, n_train 1280, n_heldout 100, context 9216, continuation 1024 natural:policy, rank 16, eff_batch 8, lr 3e-4 constant, steps 640 cap, early_stop (eval_every 5, patience 4), `doc_overlap allow`, store_tag `kv-n1280-L9k-st640-f3fba713`.
- **Report and state.**
  - Report: `reports/1017_receiver_size.md` (449 lines; §0 protocol, §1 natives, §2 fits and maps, §2.3 maptime, §3 scaling, §4 4B source, §5 ZebraLogic task maps, §6 reasoning-on code).
  - State and resume: `scratchpads/1017_receiver_state.md`.
  - Plan: `/home/xiaoqingsun004/.claude/plans/snug-imagining-nautilus.md`.
  - Not ladder material: `scratchpads/1017_critic_round*.md` (generic map vs long outputs) and `1017_bigsmall_*` (the 8B→1.7B reverse-direction study).
- **Pod kit, two copies.**
  - `tools/receiver1017_pod/` is tracked: 31 files, roughly 600 lines of bash and Python.
  - `.rs1017/` is untracked and identical, plus two extra files: `stop_workers.sh` and `think_code_map.py`.
- **Scripts that were run on the pod but are in neither copy:**
  - `/root/rs/score_gen.sh` (the 1018 Mistral kit has an equivalent, `tools/mistral1018_pod/score_gen.sh`)
  - `/root/rs/build_scorers.sh`
  - `/root/rs/smoke_32B.sh`
  - `/root/rs/autoscore4.sh`
  - `/root/rs/rs_env_extra.sh`
  - the fit and gen job lines themselves (`fit_4B`, `fit_14B`, `gen_32B`, `fit_32B`, `fit_4Bsrc_*`, `fresh_*`). These were enqueued by hand, so there is no script to re-run the fits.
- **Durable data is spread over four `/workspace` roots plus the HF/datasets caches:**
  - `/workspace/lambda_OT/kvt/receiver1017/{reason,cache,mappers,runconfigs,q_logs}`: new 1017 results, the self-contained copy written by `sync_ws.sh`.
  - `/workspace/lambda_OT/kvt/{reason,cache}/native/{1.7B,8B}`: the reused natives. `sync_ws.sh:565` excludes `native/1.7B/` and `native/8B/`.
  - `/workspace/lambda_OT/kvt/v2_sup1k/`: the 8B map (`mappers/G2n8sup1k.safetensors` plus `cache/transfer/1.7B-to-8B` rows). Copied in by `copy_8bmap.sh`.
  - `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024/` (and `task-zebralogic/`): receiver answers.
  - Plots: `/workspace/lambda_OT/kvt/plots/1013_p1_accuracy_{4B,14B,32B}.png` and `1017_receiver_ladder.png`.

### 2. End-to-end pipeline as actually run (4×H200 pod, 2026-10-17/18)

**Environment.** `tools/receiver1017_pod/rs_env.sh` sources `/workspace/kvenv-gpu.sh`, then repoints every root to local disk `/root/rs`:
- `KVT_REASON_ROOT`, `KVT_CACHE_ROOT`, `KVT_MAPPER_ROOT`, `KVT_RUNCONFIG_ROOT`, `KVT_RUN_ROOT`, `KVT_PLOT_ROOT`
- `KVT_POLICY_STORE=/root/rs/policy_cont`
- `KVT_DOMAIN_DIR`, `KVT_SELFSTUDY_DIR`
- `KVT_DEVEVAL_ROOT`, `KVT_DEVEVAL_SCORER_VERSION=deveval-score-v2-clean`, `KVT_DEVEVAL_HARNESS=/root/deveval`, `KVT_DEVEVAL_VENV`
- `KVT_QUEUE_DIR=/root/q`, `KVT_SHARED_LOCK`
- `OMP_NUM_THREADS` / `MKL_NUM_THREADS = 20`
- then `cd /opt/kv_cache`

Weights go to `/dev/shm/hf-hub` at pinned revisions (`dl_weights.sh`, which repeats the SHAs already in `kvt/registry.py`). The venv is `/opt/kv-venv`. The PyPI/fastly stall was worked around with `fetch_wheels.sh`, `finish_venv.sh` and `rebuild_venv.sh`; `rebuild_venv.sh` hard-codes PIDs 735/741.

**Phase 0: copy inputs to local disk once** (`copy_inputs.sh`, `copy_rest.sh`, `copy_8bmap.sh`, each a serial `rsync -rl --no-perms … --omit-dir-times`).
- generic-mix-v1 pool, generic-selfstudy-v1 (sha 41ee9cde…), `rc-8660e1807241.json`, QMSum key facts.
- Existing natives under `reason/<bench>/native/<M>` and `cache/native/<M>/<bench>_abcd.json`.
- The 8B map's eval rows.

**Queue.** A per-GPU file queue: `worker.sh <G>` pops `name<TAB>cmd` from `/root/rs/q/gpu<G>.txt` under flock and runs it with `CUDA_VISIBLE_DEVICES=G`. A `STOP<G>` file stops it. This is a third queue design next to `tools/qmulti.py` (CLAUDE.md §7) and the Mistral kit's `worker.sh`.
- Chaining helpers poll the worker log for "end <job> rc=0", then enqueue the next jobs: `after_fit.sh`, `after_fit32.sh`.
- `rebalance32.sh` hand-moves lines between GPU files.

**Step 1: natives** (`jobs_phase1.sh`, `jobs_rest_natives.sh`).
- Thinking off, letter QA: `tools/native_eval.py --models M --benchmarks quality_d50q10 longbench2_28k --option-format letters --examples 500`. Long QA also covers contractnli_d50q10, bamboo_paperqa_16k and longhealth_test; short QA (hellaswag, piqa, arc_challenge) uses `--option-format text`.
- Everything generated: `python -m kvt.reason --prefill 1.7B --decode M --arms B --bench <b> --examples N --batch auto --retry-oob-from F --max-new X`, with these budgets:

| bench | examples | first pass (`--retry-oob-from`) | `--max-new` |
|---|---|---|---|
| zebralogic | 200 | 4096 | 8192 |
| `*_think` long QA | 500 | 4096 | 8192 |
| deveval | 500 | 1024 | 4096 |
| qmsum | 274 | 512 | 1024 |
| math500, bcb | 500 | 4096 | 16384 |

- The 32B think natives used explicit `--batch 17/18/11` to hit existing result keys (see §5.1).
- The 1.7B native for the think benches runs as `--prefill 1.7B --decode 8B --arms A`, which needs a dummy `--decode`.

**Step 2: policy answers** (receiver samples its own stage-2 turns). The command is the docstring at `tools/gen_policy_answers.py:4-7`:
```
KVT_POLICY_STORE=/root/rs/policy_cont python tools/gen_policy_answers.py gen --rc rc-8660e1807241.json --model 32B --prefill 1.7B --device cuda:0
python tools/policy_answers_manifest.py --rc ... --prefill 1.7B --sampler 32B --out /root/rs/answers/32B/cap1024
bash sync_ws.sh answers 32B   # -> /workspace/.../policy_answers/32B/cap1024
```
- `gen` calls `kvt.distill.mixed_thinking_turns` (`kvt/distill.py:1972`), which calls `policy_continuations` (`:2065`). That is exactly the fit's code path.
  - Per-row seeds: `item_seed(0, str(fit_index))`.
  - Thinking on uses `SAMPLING` (0.6/0.95/20); thinking off uses `SAMPLING_NOTHINK` (0.7/0.8/20).
  - Cap = 1024 − len(tail).
  - Store key: `policy_store_path` (`:2034`) = sha of {decode, prefixes, cont, sampling, seed, stop, item_keys}, file `<M>-c<cap>-stop-n<rows>-<hash>.json`.
- The prefixes are token ids from the **prefill** tokenizer, so the key is only pair-independent because every Qwen3 tokenizer is identical.
- Slots: `KVT_POLICY_SLOTS`, else `max(4, min(64, 65536 // max_prefix_len))`. CUDA graphs only with `KVT_POLICY_COMPILE=1`.
- **Not resumable inside a group.** Each thinking group is written once, at the end (`:2149-2152`). A crash loses the whole group.
- Two manifest formats exist with different schemas:
  - `gen-<M>.json`, written by `gen_policy_answers.manifest()` (`:73`).
  - `manifest.json`, written by `policy_answers_manifest.py` (`:87`).
  - Both depend on `fit_inputs()`, which lives in `tools/truncate_policy_store.py:31`, an odd home.
- Related store tools with the same lookup logic: `regen_`, `subset_`, `superset_`, `think_`, `truncate_policy_store.py`.
- The 8B reference used 8B's cap-4096 turns truncated to 1024 (`truncate_policy_store.py`). The other receivers sampled at cap 1024 directly.

**Step 3: fit.** `KVT_TEACHER_STORE=off python -m kvt learn --prefill 1.7B --decode M --run-config <rc>.json --fit-device cuda:0`.
- The exact line is reconstructed from `jobs_task.sh:325` and the state file (lines 78-79); the real fit lines are not in the repo.
- `KVT_CAPTURE_STORE` was left at its default `/dev/shm/kvt-cap`. Three concurrent fits plus the capture store used 381 of 469 GB of `/dev/shm`.
- Defaults used: `KVT_DISTILL_BATCH=1`, so each optimizer step is 8 sequential single-doc forwards (eff_batch 8). `KVT_TEACHER_MEMO_GB` was 24.
- Path:
  1. `learn.py:432 _learn_ridge_distill`
  2. basecache (`learn.py:500-527`, `_base_cache/` under the mapper root)
  3. relative-depth stage 1 (`:572`)
  4. `distill.distill_artifact` (`distill.py:1565`), which resumes via `kvt/resume.py` at every held-out check
- Both models sit on one GPU. Post-fit checks: `postfit.py` (map shape 2·L matrices, 8 heads per layer, KL curve parsed from the log).

| receiver | best held-out KL (step) | stopped at | s/step | other |
|---|---|---|---|---|
| 4B | .1396 (60) | 80 | 10.7 | smoke: 18.7 GiB, 15.5 s/step |
| 14B | .0998 (175) | 195 | 14.4 | |
| 32B | .1122 (145) | 165 | 27.8 | peak 93 GiB allocated; 1 h 54 min including the 107 GB 32B capture; smoke: 75.4 GiB, 20 s/step |

The first 14B attempt crashed because of a `git pull` during the run; the re-run used the base cache.

**Step 4: map evals** (`map_eval_jobs.sh <M> <gpu> smoke|core|rest [SRC]`).
- Thinking off: `python -m kvt evaluate-benchmark --prefill SRC --decode M --run-config <rc> --transfer-split ctx --gpus all --benchmarks … --option-format letters --examples 500`.
  - Under the worker, `--gpus all` means one GPU.
  - Short QA omits `--transfer-split`, so it runs with the CLI default `both`.
- Everything generated: `python -m kvt.reason --prefill SRC --decode M --cfg rc-8660e1807241 --batch auto` with the same budgets as the natives.
- Order:
  - smoke = zebra 10 + QuALITY 50; `smoke_cmp.py` compares first-N against the natives and the 8B map.
  - core = QuALITY-off, LB2-off, zebra 200, deveval 500, qmsum 274.
  - rest = the remaining 13 evals.
- The 8B map is the `file:G2n8sup1k` arm with `KVT_REASON_MAPPER_ROOT=/root/rs/maps8B`.
- "First 100 then finish" is already supported: `--examples` takes a prefix of a fixed order, rows are append-only and only missing items are generated, and `--items-from` exists. There is no wrapper that does "100 now, rest later".

**Step 5: scoring (CPU)** via the `autoscore.sh` loop: every 5 minutes it scores files that have been quiet for at least 3 minutes; `STOPSCORE4` stops it.
- DevEval: `python -m kvt.gen_deveval score F --workers 12 --retry-workers 6`.
- BCB and MATH-500: `SCORE_WORKERS=16 bash /root/rs/score_gen.sh bcb|math500` (calls `kvt.gen_bcb` / `kvt.gen_math500`). BCB needs `mkdir /nonexistent_path`. Scorer key `bcb-score-v1+env-31ee2bc7f098`, hard-coded at `plot_1013_p1.py:127`.
- QMSum: `tools/qmsum_score.py judge --file F --workers 8`. Judge `google/gemini-2.5-flash` via OpenRouter (`:56-63`), key `/root/.openrouter_key`, scorer version `qmsum-score-v1`.
- Scorer environments: `/root/b2/mvenv` (MATH), `/root/bcb`, `/root/deveval-venv`.

**Step 6: tables and plots** (CPU).
- Table: `tools/receiver_sweep_table.py --models 1.7B 4B 8B 14B 32B --map 4B=rc-8660e1807241 --map "8B=rc-8660e1807241|file:G2n8sup1k" --map 14B=… --map 32B=… [--map "4B>32B=…"]`.
- Per-receiver plot: `tools/plot_1013_p1.py --receiver M [--receiver-task zebralogic=rc-d20f4e599ee7] --out …`. Its default cfg is rc-8660e1807241, name "G2n8-sup1k".
- Ladder plot: `tools/plot_receiver_ladder.py [--with-think-code]`. It has its own hard-coded `MAPS` dict (`:27-28`).
- Speedup: `tools/receiver_maptime.py`, measured with fused map apply (`KVT_MAP_FUSED=1`).
- Ad-hoc analysis scripts: `task_zebra.py`, `think_code.py`, `fresh274.py`, `zebra_halves.py`, `src_axis_md.py`. They write to `/root/rs/*.json`.

**Step 7: sync to `/workspace`.** `sync_ws.sh` is a single flock-ed writer. It rsyncs `reason`, `cache`, `mappers`, `runconfigs` and the queue logs, excluding `_resume/` and the native 1.7B/8B directories, then writes `SYNCED_AT`.

**GPU split.**
- First wave: GPU0 natives; GPU1 fit_4B; GPU2 fit_14B; GPU3 gen_32B then fit_32B.
- After fit_32B: GPU3 runs 32B smoke and core; GPU2 runs the rest, with some evals rebalanced to GPU0/1.
- Then the 4B-source fits ran on GPU0/1/2 (8B, 14B, 32B receivers).
- Every Qwen pair, including 32B plus the 1.7B source plus a 1.07B-parameter map, fits on one H200. That gives one job per GPU and no device_map.
- The limiting resource is `/dev/shm`, not GPU memory.

**Timeline.** Natives took about 1 h. Fits were done at 21:04 (4B), 21:54 (14B) and 22:51 (32B). All 18 evals × 3 receivers were done by about 00:10 (roughly 1.3 h after fit_32B).

### 3. Model-specific vs universal in the Qwen code path

**Qwen-specific constants spread across files:**
- `kvt/registry.py`: `REGISTRY` entries with expected_layers 28/36/36/40/64, 8 KV heads, head_dim 128.
- `kvt/reason.py:548-565`: `MODEL_BYTES`, `KV_BYTES_PER_TOKEN` and `MODEL_GPUS`, with Qwen, ERNIE, Mistral and GLM appended in one place.
- `kvt/reason.py:526`: `CONTEXT_CAP=32768`, commented "Qwen3 native context" but applied to every model.
- `reason.py:59-62,164`: `HEAD`/`TAIL`/`NO_THINK` and `SAMPLING`/`SAMPLING_NOTHINK`.
  - `settings["chat"]` is added only when the chat format is not QWEN3 (`:820`).
  - Qwen result keys omit it to stay backwards-compatible with old keys.
- Hard-coded SHAs in `dl_weights.sh`.

**RoPE.**
- `kvt/modeling.py:93 QwenRotaryAdapter` is now family-generic: half-split, interleaved via `kvt/arch.py:55 rope_convention`, and partial rotary for GLM. The name is historical, and `kvt.map_fused` dispatches on it.
- It is instantiated unconditionally in `reason.run` (`:780`) and in `distill.policy_continuations` student mode (`:2114-2118`).
- Keys are stored RoPE-free (post-`k_norm`, pre-RoPE). The target's RoPE is re-applied.

**k_norm.** `--key-renorm` and `arch.has_k_norm`/`require_k_norm` (`arch.py:147-153`) re-impose B's per-head key RMSNorm. Off by default in the ladder.

**Cache layout.**
- Legacy tuple `[B, kv_heads, T, head_dim]` per layer, with DynamicCache conversion in `kvt/cache_adapter.py`.
- `reason._check_prefix_geometry` (`:336`) asserts (layers, kv heads, head dim).
- Decode uses StaticCache with continuous batching (`reason.generate`, `:381`) and CUDA graphs (`_step_fn`, `:313`). MoE models fall back to eager.

**GQA.** `reason._gqa_attention` (`:282`) is registered as attention implementation `kvt_gqa_decode`, so masked attention runs without repeating K/V across query heads. It is generic across GQA models.

**Relative-depth band.** `c(t) = t·(Ls−1)/(Lt−1)` with 8 source layers per target. The map is L_target × 2 matrices of 8192 → 1024 (8 heads × 128 × nu 8). That works out to 0.60B / 0.67B / 1.07B parameters for 4B / 14B / 32B.

**Tokenizer.** `kvt.reason` refuses pairs with different vocabularies (`:803-806`). The policy store keys on prefill-tokenizer ids. `receiver_compat_check.py` checks tokenizer and RoPE identity, but it is Qwen-only: it uses `Qwen3RotaryEmbedding` and Qwen field names.

**Universal pieces (reusable as is):** `generate`, `item_seed`, `auto_batch`, `merge_retry`, `read_results`, the outcome classes, `policy_continuations`, `mixed_thinking_requests` (already chat-family aware through `kvt.chat`), basecache, resume, early_stop, and the store, run-config and slug machinery.

**Already duplicated per family, for the unifying agents:**
- device_map "GPU0 share" logic appears in both `kvt/mistral3.py:199-222` and `kvt/glm.py:69-74`, through `KVT_RECEIVER_GPUS` and `KVT_RECEIVER_GPU0_SHARE`.
- Loaders are dispatched through `CUSTOM_LOADERS`.
- The GLM bridge refuses knobs inside `reason.run` (`:847-852`), a family check embedded in generic code.
- `kvt/glm.py` is untracked (`git status ??`).

### 4. KVT_* environment variables on the ladder path

| var | where read | effect |
|---|---|---|
| `KVT_ROOT` | cache.py:32, runs.py:12, reason.py:512 | fallback base for every root (`/workspace/lambda_OT/kvt`) |
| `KVT_REASON_ROOT` / `KVT_CACHE_ROOT` / `KVT_MAPPER_ROOT` / `KVT_RUNCONFIG_ROOT` / `KVT_RUN_ROOT` / `KVT_PLOT_ROOT` | module import time | result, mapper and config roots. Read as **module constants**, which is why `plot_1013_p1.py` shells out to a subprocess (`--v2-env`, `--rev-env`) to read another root |
| `KVT_REASON_MAPPER_ROOT` | reason.py:646 | where `file:<name>` maps live (the 8B G2n8sup1k) |
| `KVT_POLICY_STORE` | distill.py:2060 | policy-answer store directory |
| `KVT_POLICY_SLOTS` / `KVT_POLICY_COMPILE` | distill.py:2106/2137 | answer-generation batch size / CUDA graphs |
| `KVT_DOMAIN_DIR` / `KVT_SELFSTUDY_DIR` | corpus loaders | stage-1 pool / stage-2 prompts |
| `KVT_TEACHER_STORE` | teachercache.py:23 | shared held-out teacher logits (default `/dev/shm/kvt-teacher`; set `off` for these fits) |
| `KVT_CAPTURE_STORE` (+`_MIN_FREE_GB` 32) | capstore.py:45 | stage-1 capture store (default `/dev/shm/kvt-cap`) |
| `KVT_TEACHER_MEMO_GB` (24) / `KVT_TEACHER_MEMO_GPU_GB` (0) | distill.py:892/905 | in-run teacher-logit memo |
| `KVT_DISTILL_BATCH` (1) / `KVT_DISTILL_EVAL_BATCH` | distill.py:1537 | docs per train / held-out forward; **left at 1** in the ladder |
| `KVT_DISTILL_RECOMPUTE` (1) / `KVT_HELDOUT_SRC_CACHE_GB` (0) | distill.py:911/907 | stage-2 memory/speed trade-offs |
| `KVT_DISTILL_STOP_FILE` | distill.py:1831 | wall-clock stop (1018) |
| `KVT_RESUME` / `KVT_RESUME_ROOT` | resume.py | crash-resume |
| `KVT_BASE_CACHE`, `KVT_STAGE1_MOMENTS` | basecache, learn.py:56 | shared base / fp64 moments |
| `KVT_PREFILL_DEVICE` | select_k.py:48 only | the plan wanted it in `distill_artifact`; not needed |
| `KVT_MAP_FUSED` / `KVT_MAP_FP32` | reason.py:843-846 | change the result key (`map_fused`, `map_fp32`) |
| `KVT_REASON_TRANSFER_SPLIT` | reason.py:834 | `full` = protocol B (own key) |
| `KVT_SAMPLING_TEMPERATURE`, `KVT_REASON_SAVE_IDS` | reason.py | diagnostics / SFT targets |
| `KVT_MODEL_GPUS` | reason.py:569 | overrides `MODEL_GPUS` (is in the key) |
| `KVT_FLUSH_EVERY_S` (60) | reason.py:762 | result flush cadence |
| `KVT_DEVEVAL_{ROOT,HARNESS,VENV,SCORER_VERSION,TMPDIR}` | gen_deveval | DevEval scorer |
| `KVT_QUEUE_DIR` / `KVT_SHARED_LOCK` | qmulti / locks | local-disk queue and lock |

The repo reads roughly 90 distinct `KVT_*` names in total. GLM, Mistral, SFT and LoRA add many more.

### 5. Weird things, dead code, duplication

1. **Batch size is part of the native result key.** `reason.native_settings` (`:529-537`, its docstring says so) and `path_for` (`:887-891`).
   - `auto_batch` depends on the GPU's total memory (`:786`), so H100 and H200 produce different native result files for the same protocol.
   - `keycheck.py` exists only to predict which file `--batch auto` will write. The `--batch 17/18/11` lines exist only to match old keys.
   - Transfer arms do not include batch in the key, so the two arm types are inconsistent. The docstring admits that the continuous sampler's tokens do not depend on batch.
   - There is also a legacy migration path at `:896-903` (pair-keyed natives, "former default batch 16").
2. **The 8B column is a different kind of artifact** from 4B, 14B and 32B.
   - It is `file:G2n8sup1k` in a reason_mappers root, with thinking-off rows from `v2_sup1k`, so every consumer needs `"rc-…|file:G2n8sup1k"` and `KVT_REASON_MAPPER_ROOT` gymnastics.
   - The run config is the same but the fit is not the store slot of 1.7B-to-8B. It also came from different answer data: cap-4096 turns truncated, versus cap-1024 sampled directly.
3. **The ladder plot and tables rest on a chain of tools importing tools.** `plot_receiver_ladder` imports `plot_1013_p1`, `receiver_sweep_table`, `reason_ci`, `sweep1013_report` and `sweep1006` (`R._s1006().qa_rows`), plus `gen_analyze`.
   - `plot_1013_p1.py` is 1178 lines with about 50 flags: v2, v2b, rev, rev2, receiver, receiver-pair, bench-sub and others.
   - Item and arm discovery lives in `tools/`, not in `kvt/`.
4. **Hard-coded paths and ids in the kit:** `/root/rs`, `/opt/kv_cache`, the pod IP and port in `push.sh:460`, PIDs in `rebuild_venv.sh`, `rc-8660e1807241` in about 10 files, the receiver list in `autoscore.sh:99`, and the 1.7B-source assumption (`map_eval_jobs.sh:373`, `postfit.py:437`).
5. **Policy answers are copied three times:** `/root/rs/policy_cont` (store), `/root/rs/answers/<M>/cap1024` (manifest copy), and `/workspace/.../policy_answers` (durable). There are also two manifest schemas and five `*_policy_store.py` tools.
6. **`kvt learn` CLI cruft.** About 20 `--distill-*` / `--attn-*` override flags (`cli.py:47-94`) contradict the "everything comes from `--run-config`" rule; `cli.py:354` refuses them alongside a run config anyway. `--k-candidates` defaults to `1..20`, a value used only by `--stream`.
7. **`evaluate-benchmark` and `tools/native_eval.py`** are two entry points to the same native cache. The latter imports private names from `evaluate_benchmark` (`_AMORTIZED`, `_native_result`, `_PrefixCache`).
8. **No single "pair" config exists.** Pair facts are spread over registry, reason.py constants, chat.py, `CUSTOM_LOADERS`, `DUAL`, `MODEL_GPUS` and the shell kits. `receiver_compat_check.py` is Qwen-only.
9. **Answer generation has no checkpointing:** one file per thinking group, written at the end.
10. **Fit wall time is dominated by single-doc micro-batches** (`KVT_DISTILL_BATCH=1`) and sequential held-out checks over 100 docs every 5 steps. `eval_batch` follows `train_batch`. Nobody has tested whether larger batches fit; the 4B smoke peaked at only 18.7 GiB of the H200's 141.
11. **The `kvt/learn.py:456` comment** says ridge_distill "always calibrates on FineWeb", but this config's stage 1 is `domain:generic-mix`. The comment, or the guard behind it, is stale.
12. **Each pod kit has its own copy** of worker, queue, sync, autoscore and env scripts: `tools/receiver1017_pod`, `.rs1017`, `tools/mistral1018_pod`, `.rs1018/pod_scripts`, and the GLM `pod_snapshots` / `scratchpads/glm_pod`. Each is slightly different.

### OPEN QUESTIONS / AMBIGUITIES FOR THE USER

1. **Native result keys.** Should the cleanup drop `batch` (and the GPU-memory dependence) from native keys? Doing so means existing native files must be migrated or re-keyed. Leaving it keeps the H100/H200 key-split trap.
2. **The 8B map.** Should the 8B map be refit as a normal store slot (1.7B-to-8B with rc-8660e1807241 and cap-1024 sampled answers, the same as 4B/14B/32B)? Or should `file:` maps stay a first-class arm type? Refitting makes the ladder uniform but changes the published 8B column.
3. **Canonical durable layout.** Should everything be consolidated into one `/workspace` tree per pair or study, merging `receiver1017/`, `v2_sup1k/`, the main `reason/` and `cache/`, and `policy_answers/`? Or should the four roots stay and be indexed? Moving data on geesefs is expensive and risky. Is a copy pass acceptable, or only new runs going forward?
4. **Policy-answer identity across backends.** For "local OR OpenRouter" generation: should OpenRouter answers share the local store key, i.e. be treated as the same distribution? Sampling seeds can't be reproduced through OpenRouter (the GLM pair already uses an all-thinking-on OpenRouter file, not per-row flags). Should the backend be in the key or in the manifest only?
5. **Prefill-tokenizer key.** The policy store key includes prefill-tokenizer token ids, so answers are pair-dependent across tokenizer families. Should the cache be keyed by (receiver, corpus rows, cap, sampling) instead, so one receiver's answers serve any source?
6. **Which env vars become config fields** (`KVT_DISTILL_BATCH`, `KVT_TEACHER_STORE`, `KVT_CAPTURE_STORE`, `KVT_MAP_FUSED`, `KVT_POLICY_SLOTS`, …) and which stay environment? `KVT_MAP_FUSED` and `KVT_REASON_TRANSFER_SPLIT` currently change result keys through the environment.
7. **The plotting stack.** Rewrite `plot_1013_p1.py` as a small "pair plot" (natives plus N maps per eval from a declarative spec), or keep its 1013-specific modes (v2, rev, FT and task arms) for re-rendering old figures?
8. **The 18-eval suite and its budgets.** Should the eval list, examples and budgets (zebra 200 at 4096/8192, deveval 1024/4096, qmsum 512/1024, math/bcb 4096/16384, think QA 4096/8192) become one canonical eval-suite config shared by every pair? Mistral uses variants: `_bos`, `zebralogic_cot`, first-N.
9. **Side studies.** Should the §5 task-map and §6 think-code side studies (`jobs_task.sh`, `jobs_think.sh`, `task_zebra.py`, `think_code*.py`, `fresh274.py`) survive the cleanup, or be archived? Parked jobs are listed in `/root/rs/q/PARKED_think_4B_14B.txt` on the pod.
10. **Queue and scheduler.** Unify on `tools/qmulti.py` or on the simpler per-GPU file worker (`worker.sh`)? Should dependency chaining be built in, replacing the `after_fit*.sh` log polling?
11. **Untracked files.** Should `kvt/glm.py` and `.rs1017` / `.rs1018` be committed, folded in, or deleted?
12. **Default fit-time knobs.** Is it acceptable to change them, for example `KVT_DISTILL_BATCH>1`, given CLAUDE.md's rule that a change in fit device or kernels must be declared? The user said float noise is fine, but existing maps would then come from a slightly different numeric path.