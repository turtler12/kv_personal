# 1013 — Code agent: DONE (read this before queueing the sweep)

Commits on `lily` (in order): `dcefe75f` stage 1 from sufficient statistics + capture store + per-doc select_k,
`3e6d6fe4` reasoning generation / retry / natives by model / queue options, `fdf76d47` shared teacher logits +
calibration copies + `capstore warm`, `c23fae8c` float64 re-solve fallback in `ridge_from_moments`, `25027325`
`decode_boundary` takes over a list cache (select_k at 32k: no second cache copy), and the commit that adds this file. Tests: the touched test files pass with the pinned env on the
pod (`pytest tests/kvt/{test_suffstats,test_stage1_stream,test_basecache,test_heterofold_memory,test_moment_match,
test_attn_calib,test_attn_calib_memory,test_early_stop,test_distill,test_distill_memory,test_reason_outcome,test_core,
test_runconfig,test_sweeps}.py` → 132 passed). GPU smokes ran on a 2×H100-80GB pod (not H200): numbers below say so.

Testing depth (user's call, 2026-10-14): CPU checks are small sanity tests; the evidence is GPU few-example
"close to the old path" comparisons. Where results are not bitwise equal, the comparison against a float64 reference
is given.

---------------------------------------------------------------------------------------------------------------------
## What changed (and what it means for the sweep)

### P0.1 Stage 1 on the GPU from streamed float64 sufficient statistics  — DONE
* `kvt/suffstats.py` `MomentAccumulator` (per kind K/V, float64, first-chunk mean shift): full source Gram over all
  source layers, cross moments with every target layer, block-diagonal target moments, sums, N. Read-offs:
  `layer_selection.score_layer_matrix_from_moments` (same per-head probes, λ=1e-6, fp32 solve, SSE from moments),
  `ridge.ridge_from_moments`, `mapper.fit_transfer_map_from_moments` (every k; same λ=0.01, fp32 solve, same
  `select_top_k_source_layers` order), `mapper.fit_heterofold_map_from_moments` (Recolor), `distill.fit_relative_depth_base(moments=...)`
  (KVLingo base, centered or uncentered).
* Wiring (`kvt/learn.py`): whenever the fit device is an accelerator (`--fit-device cuda:N`; for HeteroFold as
  before only with an explicit accelerator `--fit-device`), ridge / Recolor / the KVLingo base take the train captures
  from the capture store, accumulate the statistics on the fit GPU, read the fit off, free the statistics, then load
  BOTH models once for the per-doc held-out NRMSE (diagnostic) and (ridge) the canonical k selection.
  `KVT_STAGE1_MOMENTS=off` restores the former full-tensor fit on the fit device; `force` uses moments on a CPU fit
  device too (tests). CPU fits (`--fit-device cpu`) are unchanged apart from the capture store.
* Memory: statistics K+V float64 = 30.7 GB (1.7B→8B), ~61 GB (8B→32B) on the fit GPU, plus 4,096-row chunks
  (`KVT_SUFFSTATS_CHUNK_ROWS`). No model is resident while they exist. The held-out pass needs A and B resident on
  one GPU (8B+32B = 82 GB: fine on H200); `KVT_PREFILL_DEVICE=cuda:M` puts A on another GPU (used for the H100 smoke).
* Provenance: mapper metadata `stage1_stats=suffstats-fp64-v1`; base-cache key knob `stage1_stats`;
  `basecache.SCHEME` bumped to `relative-depth-v3` / `recolor-radius4-v3`; run-config record extra
  `stage1_stats` (+ `ridge_scorer` for ridge).
* GPU smoke (H100, 1.7B→8B, 50 FineWeb docs × 1k, stride 4 = 12,800 rows, 4 selection docs), new vs the former
  full-tensor GPU fit on identical captures:
  * ridge: same selected k (2); held-out NRMSE k=1/2/4 0.47328/0.47075/0.51083 (old) vs 0.47328/0.47075/0.51082
    (new); selection NLL 7.994/6.938/7.423 vs 8.005/6.962/7.389. Statistics accumulation: 2 s.
  * against a float64-solved reference map from the same data (max per-head weight error / prediction MSE ÷ target
    variance): ridge k=2 old 1.2% / 7.8e-9, new 0.17% / 1.8e-9; ridge k=4 old 2.5% / 1.2e-7, new 0.9% / 4.1e-8;
    KVLingo base old 250% / 3.3e-5, new 2.1% / 2.3e-7 (the old fp32 raw-Gram fit was the inaccurate one);
    Recolor old 270% / 1.4%, new 279% / 1.4% (Recolor's fp32 eigen/Procrustes solve is itself ill-conditioned in
    near-null directions — identical quality both ways; held-out NRMSE 0.5715 vs 0.5718). No bug; the new path is never
    less accurate.
  * the Recolor read-off equals the existing streamed path (`stats_device=`) to 1e-6 relative (CPU test).
* Expected time at sweep scale (extrapolated from the smoke, not measured at scale): 409,600 rows → ~1 min of
  statistics for 1.7B→8B, ~2–3 min for 8B→32B (+ host→GPU of the captures), versus hours for CPU fits and an OOM for the
  former full-tensor GPU fit.

### P0.2 Ridge scorer precision (DECLARED SCHEME CHANGE) — DONE
`layer_selection._r_squared` now forms SSE and SST in float (≥ fp32) instead of the capture dtype (bf16): float
captures are bitwise unchanged, bf16 captures now score like the float scorer (test). This can change ridge's selected
source layers vs runs scored before 2026-10-14. Recorded as `ridge_scorer: r2-float-sst-v2` in the ridge selection
JSON and the run-config record. The moment scorer (float64) agrees with the fixed CPU scorer to <1e-6 in R².

### P0.3 Chunked finiteness checks — DONE
`ridge._check_design`, `layer_selection._validate_cache_pair` / `score_source_target_layer_matrix` use
`mapper._all_finite_chunked` (exact, 64 MiB temporaries); the moment path checks each streamed chunk.

### P0.4 `logits_to_keep=1` in `capture_content_cache` — DONE (exact; only the cache is used).

### P0.5 Thinking-on generation (`kvt/reason.py`) — DONE
(a) `generate_batch` builds each row lazily: prefill (or bridge) one row, copy its cache into the StaticCache, free
it — at most one row's prefix cache beside the StaticCache. Token-identical to the old code on 4 QuALITY items
(eager and compiled); peak at batch 4 × ~7k prompts on 8B: 25.0/26.1 GB → 22.9 GB (the saving grows with batch × length).
(b) `--batch auto` (`kvt.reason.auto_batch`): deterministic function of (generating model, prefill model for transfer
arms, the benchmark's FULL item set's max prompt, budget, GPU size) — never of momentary free memory — so a
benchmark's batch is the same for its n=100 run and its extension. Each arm now keeps only its own models resident
(the formula assumes exactly those). **The batch size and the seed determine the sampled tokens (RNG = seed + batch
offset): a benchmark's batch must not change between its n=100 and n=500 runs.** Pair-keyed result files record their
batch in the header and refuse to be extended at another batch; native files have the batch in their key.
(c) `--retry-oob-from 4096 --max-new 8192`: re-runs ONLY the items whose outcome at max_new=4096 (that run's own
settings + batch) was `out_of_budget`, at per-item budgets `min(8192, 32768 − prompt tokens)`, stored as a separate
result set (settings `retry_of_max_new`, `context_cap`), and prints first-pass / after-retry outcome breakdowns;
`kvt.reason.merge_retry(first, retry)` gives per item the retry row when the first attempt ran out of budget (rows
carry `retried`, `first_outcome`). Works for every arm (native or transfer). Smoke: 2 items at 64 → retry at 128 → merged.

**Batch sizes for the sweep (H200, 150.7e9 B; first pass 4096 / retry 8192; `--batch auto` reproduces these on an
H200, or pass them explicitly):**

| benchmark (max prompt tokens) | P1 A = 1.7B native | 8B native (P1 B = P2 A, shared) | P1 A→B (gen 8B, prefill 1.7B) | P2 B = 32B native | P2 A→B (gen 32B, prefill 8B) |
|---|---|---|---|---|---|
| `zebralogic` (556) | 32 / 32 | 32 / 32 | 32 / 32 | 32 / 28 | 32 / 20 |
| `quality_d50q10_think` (8,323) | 32 / 32 | 32 / 32 | 32 / 32 | 17 / 13 | 12 / 9 |
| `contractnli_d50q10_think` (7,896) | 32 / 32 | 32 / 32 | 32 / 32 | 18 / 13 | 13 / 9 |
| `bamboo_paperqa_16k_think` (12,331) | 32 / 32 | 32 / 32 | 32 / 32 | 12 / 10 | 8 / 6 |
| `longhealth_test_think` (≤13,649) | 32 / 32 | 32 / 32 | 32 / 31 | 11 / 9 | 7 / 6 |
| `longbench2_28k_think` (≤28,500) | 31 / 27 | 21 / 18 | 19 / 17 | 4 / 4 | 2 / 2 |

Max prompt tokens measured on all items with the Qwen3 tokenizer (thinking format); `longhealth_test_think` uses the
max over all 20 patients' `longhealth_think` items (an upper bound), `longbench2_28k_think` the max `longbench2_28k`
context (27,465) + question margin. `Bq`/`Aq` (question only) prompts are short: batch 32 everywhere. If an arm OOMs,
lower that arm's batch for the WHOLE benchmark and rerun its finished rows (sweep §7).

### P0.6 select_k one selection doc at a time — DONE
Per doc: A's stride-1 content cache of the doc, map with every candidate, B's native attention over tokens[:-1], boundary
decode, NLL / cosine; freed before the next doc. Identical per-(k, doc) computation: NLL and cosine are bit-equal to the
old select_k (CPU test vs the pre-change module from git). Docs may now differ in length (task val docs). Held-out NRMSE
uses the same per-doc pattern (`select_k.heldout_nrmse`; equal to the former concatenated NRMSE, 1e-6 rel).

### P0.7 32B readiness — code DONE; max-length smokes partly verified (H100 pod, see table)
* `tools/setup_pod.sh 1.7B 8B 32B`: model-generic; the 32B download step was run on this pod (pinned revision,
  62 GB into `/dev/shm`, 26 s). `/dev/shm` must hold 1.7B+8B+32B ≈ 85 GB + the capture store (below).
* Pairs explicit: `kvt/reason_distill.py --prefill/--decode` and `tools/reason_plot.py --pair`, `tools/sweep1006.py
  --pair` are now REQUIRED (no 1.7B/8B defaults). `reason_plot` also reads the model-keyed native results.

**32B smokes at maximum length — run on 2×H100-80GB (NOT H200); peak = torch max allocated:**

| step | result on H100-80GB |
|---|---|
| 32k-token capture of 32B (stride 16) | OK — peak 75.0 GiB, 27 s |
| 8B→32B stage-1 fit through the moment path (61.5 GB float64 statistics on one GPU; 8B on the 2nd GPU for the held-out pass via `KVT_PREFILL_DEVICE`) | OK — peak 63.5 GiB (+15.6 GiB on GPU 1), ~1 min (small doc set) |
| `select_k` boundary NLL at 32k (and at 24,576) on 32B | **OOM on 80 GB** (32B weights 61 GiB + mapped cache + DynamicCache's copy of it) — NOT verified at full length |
| `reason_distill` student fwd+bwd over a 28,000-token mapped prefix + 1,024 trace tokens on 32B | **OOM on 80 GB** — NOT verified |
| thinking-on generation, ~28k prompt + 8,192 budget, 32B native, `--batch auto` (→ 1 on H100) | first item OK (peak 82.4 GB), second item **OOM** (CUDA-graph pools / fragmentation) — NOT verified |

These are H100 capacity limits (an H200 has ~60 GB more per GPU), but they are UNVERIFIED: **before queueing any
32B job, the sweep agent must smoke on an H200, one by one: `select_k` at 32k on 32B, a `reason_distill`
fwd+bwd at ~28k on 32B, and a LongBench-v2-length (28k + 8,192) generation at the batch in the table (CLAUDE.md
rule 7); on OOM, lower that benchmark's generation batch (sweep §7).** Estimated need on H200: `select_k` 32k ≈ 100 GiB
with A and B on one GPU (else set `KVT_PREFILL_DEVICE` to put A on a second GPU). The DynamicCache copy in
`select_k` (transformers `from_legacy_cache` concatenates every layer) is a possible future memory saving (not done).
The 8B→32B fit smoke also exercised the float64 re-solve fallback (`c23fae8c`) on a deliberately degenerate toy
(2,048 rows = 2,048 features): finite maps instead of NaN; real runs (409,600 rows ≫ 4,096 features) never take it.

### P1.8 Shared capture store — DONE
`kvt/capstore.py` `cached_capture(model, docs, stride, dtype, device)`: keyed by model + revision, dtype, stride,
exact token ids, GPU model, torch/transformers versions; bf16 raw files under `$KVT_CAPTURE_STORE` (default
`/dev/shm/kvt-cap`), memory-mapped read-only (concurrent fits share pages), written straight from the capture under a
per-key lock (a concurrent caller waits, then hits), atomic publish, `posix_fallocate` reservation, refused (plain
capture) if it would leave < `KVT_CAPTURE_STORE_MIN_FREE_GB` (32) free. Used by every stage-1 path (ridge, Recolor,
KVLingo base; CPU and GPU). The 8B capture of the generic docs is shared by both pairs. `torch.equal` vs a fresh GPU
capture: True. Sizes per 409,600 rows: 1.7B 47 GB, 8B 60 GB, 32B 107 GB (both pairs' generic captures: 214 GB). No
eviction: `python -m kvt.capstore ls` / `rm <key|all>` — delete the task-specific captures (stride 1, up to ~0.4 TB
for QuALITY) once a benchmark's three stage-1 fits are done.
`python -m kvt.capstore warm --model M --run-config J [--device cuda:N]` fills one model's capture as its own job.

### P1.9 Natives once — DONE
* thinking off: `ResultCache.get_fresh` re-reads the native cache file (at most every 30 s) on a miss before computing;
  `evaluate-benchmark` (A→A / B→B) and `tools/native_eval.py` use it — run natives first (queue `after=`), the mapped
  evals then reuse them.
* thinking on: native arms (B/A/Bq/Aq) are keyed by model: `reason/<bench>/native/<model>/<full|qonly>-<hash>.jsonl`
  (hash of the settings with the arm replaced by what it is + the batch). 8B's native traces are generated once and
  read as B of 1.7B→8B and A of 8B→32B. Old pair-keyed native files are migrated (copied) on first use when the batch
  is the former default 16.

### P1.10 Queue dependencies and host-RAM gating (`tools/qmulti.py`) — DONE
Optional 4th column `after=<id,...> mem=<GB>` (3-column lines unchanged). `after=`: waits for rc 0 of each listed
job; a failed dependency → `skipped-dep`. `mem=`: a job starts only while the running jobs' budgets + its own fit
`run --mem-gb` (default 90% of MemTotal); alone, a job may exceed it (no deadlock); other eligible jobs (that fit) are
claimed meanwhile so GPUs do not idle. Claims + accounting are under one lock. The job's `mem=` is exported as
`KVT_JOB_MEM_GB`; HeteroFold calibration's host budget defaults to 75% of it (else `KVT_CALIB_HOST_GB`, else the
former implicit min(cap, MemAvailable/2), now printed).

### P1.11 Training traces only as long as used — DONE (with a required flag)
Generate traces with `--max-new 1088 --alloc-new 4096` (StaticCache sized as a 4,096 run, stop at 1,088). GPU check on
2 QuALITY items, 8B, seed 0, batch 2: first 1,024 tokens equal to the 4,096-budget run: **True/True with
`--alloc-new 4096`, False/False without** (a smaller StaticCache changes kernel numerics → the sample diverges).

### P1.12 Shared teacher logits — DONE
`kvt/teachercache.py`: B's held-out continuation logits (the identical forward HeteroFold's early stopping and
KVLingo's held-out KL use) stored per (model revision, token digest, continuation, dtype, GPU, versions) under
`$KVT_TEACHER_STORE` (default `/dev/shm/kvt-teacher`, 3.9 GB per 100 docs × 128). Small saving (≈100 forward passes of
B per fit).

### P1.13 HeteroFold calibration H2D — DONE
Each layer's per-doc tensors are moved to the GPU once per layer (stored dtype, if they fit in half the free memory),
same per-step ops. With the sweep's `epochs=1` + early stopping the saving is small (each tensor was used ~once per
layer anyway). Host budget explicit per job (P1.10).

### P2.14 Continuous batching — NOT DONE (optional; would change sampled tokens).

---------------------------------------------------------------------------------------------------------------------
## Recommended GPU allocation (7 × H200, `tools/qmulti.py run --gpus 0,1,2,3,4,5,6`)

Keep every GPU busy by giving the queue independent work in parallel and expressing the real dependencies:
1. `natives_*` (thinking-off `tools/native_eval.py`, thinking-on `kvt.reason --arms B A Bq` per benchmark,
   `--batch auto`), and the first-pass → retry chain per arm (`after=<first-pass job>`).
2. `cap_A__<pair>`, `cap_B__<pair>`: `python -m kvt.capstore warm --model <A|B> --run-config <generic ridge rc>`
   (two GPUs in parallel; the three methods share base docs, so one rc of them suffices).
3. `<method>__fit__<pair>` × 3 with `after=cap_A__<pair>,cap_B__<pair> mem=<GB>` (ridge ~20, HeteroFold
   KVT_CALIB captures + 20, KVLingo 24 teacher memo + 20).
4. task traces (8B) `after=natives` only if you want the GPU for natives first; task fits `after=` their traces.
5. mapped evals `after=<fit>,<natives of that benchmark>`.
8B→32B stage-1 fits need A+B resident on one GPU for the held-out passes (82 GB, fine on H200).

---------------------------------------------------------------------------------------------------------------------
## Not done / caveats
* P2 continuous batching (optional).
* Stage-1 speed at full scale (200 × 32k) was not measured on this pod (no long-doc pool and /dev/shm too small for
  both pairs' captures here); times above are extrapolated from the 12,800-row smoke.
* GPU smokes ran on H100-80GB; the 8B→32B two-model steps used `KVT_PREFILL_DEVICE` (A on the second GPU). Three 32B
  max-length smokes (select_k 32k, reason_distill 28k, 28k+8,192 generation) OOM on 80 GB and are NOT verified — run
  them on H200 first (P0.7 table).
* `longhealth_test_think`, `longbench2_28k_think` are the sweep agent's to register; their batch rows above use upper
  bounds of the prompt length.
