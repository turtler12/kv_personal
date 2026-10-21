# kvt speedups log

**Baseline:** the pre-cleanup code on 1×H200, Qwen3 1.7B→8B sup1k recipe (`docs/perf_baseline_old.md`).
**Measurement:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage all --n 8` on the same H200 class. The raw JSON is in `docs/perf_logs/`.
**Correctness:** every change keeps outputs equal up to float precision. A CPU equivalence test (`tests/perf_eq/`) checks each one.

## Directives for every speedup round (user, 2026-10-20)
1. **Go straight to the FASTEST way.** Do not port or revert to the old code's approach. The old numbers (`docs/perf_baseline_old.md`) are only a yardstick: every stage must at least beat them.
2. **Work the fastest way out from first principles, per stage:**
   - roofline: FLOPs and bytes vs H200 limits;
   - what must be computed at all vs what can be cached or skipped;
   - batching, padding waste, kernel choice (SDPA / flash), CUDA graphs, host↔device syncs, Python overhead.
3. **Implement only that fastest way.** Replace the slow path; do not add an option next to it. Delete what it supersedes.
4. **Outputs equal up to float precision.** Each change has an equivalence test and a measured before/after (`kvt perf` on the H200).
5. **Portable, not H200-tuned (user, 2026-10-21).** Mistral / GLM will run on B200 / B300 (more memory) and on several GPUs. No constant tuned to 141 GB or to sm_90: batch sizes, slots, chunk sizes, memo sizes and recompute choices derive at runtime from the device's free memory and capability (one shared helper, not per-module guesses). Every kernel path must work on any recent CUDA GPU (Ada / Hopper / Blackwell) and on CPU for tests; capability-specific paths (FP8, flash variants, flex, CUDA graphs) only behind a capability check with a clean fallback. Batch work well on whatever is present: pack / bucket by length, fill the memory that exists, keep multi-GPU placement working. Measure on the H200, but do not win by overfitting to it.
6. **Long context is a first-class target (user, 2026-10-21).** Runs may extend to each model's full context (> 32k tokens: 64k, 128k and beyond for Mistral / GLM). Stage 1 capture + moments, stage-2 training (teacher, student, held-out checks) and evals / generation must scale about linearly in tokens with bounded memory: chunked prefill, no O(L^2) score materialization, streaming moments, recompute / offload chosen from free memory, prefix reuse. Profile at 64k+ (e.g. Qwen3 with a scaled-up RoPE window or synthetic long docs on the 1.7B / 0.6B), not only at 32k.

## Round 0: new code after integration (2026-10-20 14:40), before any speedup round

| stage | old baseline | new (round 0) | ratio |
|---|---|---|---|
| Stage 1 capture + moments, per 32k doc | 3.1 s | 8.58 s | 0.36× (regression) |
| Stage 1 solve + select | 13.4 s | 14.7 s | 0.9× |
| Stage 2 train step (eff_batch 8) | 5.70 s | 7.57 s | 0.75× (regression) |
| Held-out check (100 docs) | 26.0 s | 23.2 s | 1.1× |
| Answers (8B, cap 1024 vs 4096) | 520 tok/s | 215 tok/s | 0.41× (regression; caps differ) |
| Choice eval | 0.091 s/item | 0.11 s/item | 0.8× |
| Generate decode | 1463 tok/s (32 items) | 105 tok/s (8 items) | 0.07× (regression; items differ) |

The first rounds target the regressions, then go beyond the baseline.

## Round 1

### Results (`docs/perf_logs/perf_r1.json`, H200 dev pod, GPU idle, 2026-10-20 21:01)

| stage | old baseline | round 0 | round 1 | vs old |
|---|---|---|---|---|
| Stage 1 capture + moments, per 32k doc | 3.1 s | 8.58 s | **2.82 s** | 1.10× |
| Stage 1 solve + select | 13.4 s | 14.7 s | 14.97 s | 0.90× (untouched) |
| Stage 2 train step (eff_batch 8) | 5.70 s | 7.57 s | **5.02 s** | 1.14× |
| Held-out check (100 docs) | 26.0 s | 23.2 s | **12.3 s** | 2.11× |
| Answers (8B, cap 1024 vs 4096) | 520 tok/s | 215 tok/s | **669 tok/s** | 1.29× (caps differ) |
| Choice eval | 0.091 s/item | 0.11 s/item | 0.11 s/item | 0.8× (untouched; `perf` times letters, not option_nll) |
| Generate decode | 1463 tok/s (32 items) | 105 tok/s (8 items) | **420 tok/s** (8 items) | 0.29× (items differ) |

- The gen numbers are with a warm Inductor cache on the pod's /tmp (the gen-eval agent compiled these shapes earlier); a cold pod pays about 30 s per new static shape once.
- Peak memory: stage 2 49.5 → 62.7 GiB (recompute off), answers 29.2 → 36.3 GiB (more slots); stage 1 unchanged at 66.9 GiB.

### Changes (one line each; details below)
- **S1-1** background moment checkpoints, none after the last doc. `kvt/stats/capture.py`. Exact: only I/O timing changes; snapshot is a bitwise copy after `add`. Test: `tests/perf_eq/stage1_r1_ckpt_test.py`.
- **S1-2** cached moments load onto the moments device. `kvt/fit.py`, `kvt/stats/moments.py`. Exact: fp32 solve on either device. Test: `test_cached_moments_on_device_solve_like_in_memory` (rtol 1e-4). Review fix: the models load before `moments_device` sizes the moments, and the moments are released (`cache.clear()`, `free_device_memory()`) before stage 2.
- **S1-3** `capture_docs_per_forward = "auto"` is 1. `kvt/stats/capture.py`. Exact: same per-doc sums. Test: `test_batched_equal_length_docs_match_single`.
- **S2-1** frozen base product as a split bf16 GEMM; only the trainable part has autograd. `kvt/maps/trainable.py`, `kvt/methods/kl_distill.py`. Exact: about 5e-6 relative vs fp64. Test: `tests/perf_eq/stage2_r1_map_test.py` (+ GPU check `stage2_r1_gpu_check.py`).
- **S2-2** unpadded per-example teachers, device-side pack, pinned host memo. `kvt/train/batching.py`, `kvt/train/teacher.py`. Exact: per-example is the definition. Test: `tests/perf_eq/stage2_r1_teacher_test.py`. Review fix: one `host_copy` helper (`kvt/models/placement.py`) replaces the two pinned-copy copies.
- **S2-3** recompute auto with `ACT_SLOTS=32`, `RECOMPUTE_MARGIN=2`. `kvt/train/batching.py`. Exact: checkpointing is exact. Test: `test_recompute_off_equals_on`.
- **G1** flex decode over live KV blocks, SDPA over live columns in extend. `kvt/models/gqa.py`. Exact: same key set per query. Test: `tests/perf_eq/gen-eval_r1_decode_test.py`. Review fix: `_compiled_flex` is a `functools.cache`, `eager` renamed `inline`, `CACHE_ALIGN` allowlist reason corrected.
- **G2** `dynamic=False` + capacity/slot rounding. `kvt/engine/ring.py`, `kvt/engine/padded.py`. Exact: shapes only. Test: `tests/gen/test_gen_engine.py`.
- **G3** bucket merging, `AUTO_MAX_SLOTS=128`. `kvt/engine/padded.py`. Exact: rows independent. Test: `test_plan_buckets`, `test_streams_independent_of_slots_and_order`.
- **G4** batched choice scoring. `kvt/evals/choice.py`. Exact: same causal conditionals. Test: `tests/perf_eq/gen-eval_r1_choice_test.py` (GLM-5.3 DSA with right padding is untested).
- `tests/perf_eq/conftest.py` gives each perf test private KVT roots, so the folder runs outside `podtest.sh`.
- Whole suite on the pod after the review fixes: 1150 passed, 109 skipped, 4 xfailed, 0 failed (226 s).

### Stage 1 (capture, moments, solves)

**1. Background moment checkpoints, none after the last doc.**
- **What:** each checkpoint copies the moments (28 GiB fp64 on the canonical pair) into a pinned host buffer that is allocated once and reused. A one-thread writer then runs `Checkpoint.save` (safetensors write + sha256) while capture continues. Before the next save, and before `capture_moments` returns, the code waits for the writer, so a failed save raises. No save happens at `j == len(train)`: the caller writes the durable stats file next. `perf --stage stage1` used to pay that save (about 46 s over 8 docs ≈ 5.7 s/doc).
- **Files:** `kvt/stats/capture.py`.
- **Why exact:** only I/O timing changes. The snapshot is taken after the doc's `add` and is a bitwise copy. `SLOT.json` is still written last, so an unfinished background save is never trusted on resume.
- **CPU equivalence test:** `tests/perf_eq/stage1_r1_ckpt_test.py`. It checks (1) the newest slot (docs 4) and the older slot (docs 2, written from the reused buffer) against a manual accumulation with `torch.equal`; (2) a crash in doc 5, right after the background save, resumes bitwise; (3) a failing save raises; (4) a 5-doc run leaves no doc-5 slot.
- **Expected gain:** perf stage-1 capture drops from 8.58 to about 2.85 s/doc. On a real 200-doc run, 9 saves of about 46 s each mostly overlap capture (about 1.5 s pinned copy each), which saves about 400 s.
- **Measured:** on the H200 dev pod (`docs/perf_logs/perf_r1_stage1.json`), capture + moments went from 8.58 to **2.83 s/doc** (old baseline 3.1). Solve + select went from 14.69 to 14.64 s. The lead should re-measure without other pod load.

**2. Cached moments load onto the moments device.**
- **What:** `kvt/fit.py` `moments()` now loads an existing stats file with `moments_device(speed, file size)` instead of always on the CPU. Every later stage-1 run on the same stats key (a ν variant, a stage-1 re-run, another stage-1 method) then runs its solves on the GPU: the scout measured 72 solves at about 4 s on the GPU vs about 52 s on the CPU.
- **Files:** `kvt/fit.py`, `kvt/stats/moments.py` (`load_moments` accepts a `torch.device`).
- **Why exact:** the solve is float32 on either device, so only float/GPU noise changes.
- **CPU equivalence test:** `test_cached_moments_on_device_solve_like_in_memory` saves the stats file, reloads it on each available device (CPU here; CPU and CUDA on the pod) and compares all three `ridge_from_moments` modes against the in-memory solve (rtol 1e-4).
- **Expected gain:** about 45 s per stage-1 cache hit. `perf --stage stage1` does not exercise this path.
- **Measured:** not timed (`kvt perf` has no stats cache hit); the scout measured about 4 s vs 52 s for the solves.

**3. `capture_docs_per_forward = "auto"` is 1.**
- **What:** auto-sizing to 2 docs per forward is removed (free-memory probe deleted). The scout measured batch 2 at exactly 2× batch 1, because the 32k prefill is compute-bound, and it raised the peak to 66.9 GiB. An explicit integer still batches.
- **Files:** `kvt/stats/capture.py`.
- **Why exact:** the sums are unchanged (rows are still added per doc, in order); `test_batched_equal_length_docs_match_single` still covers explicit batching.
- **Expected gain:** speed-neutral. Less capture memory.
- **Measured:** `peak_gib` is unchanged at 66.9, because the stage-1 peak comes from the held-out pass. The likely cause is the per-head `SlotLayerMap.apply`, which materializes `[B, H, T, d_in]`. That code is in `kvt/maps/artifact.py`, outside the stage-1 area.

### Stage 2 (train step, held-out check)

Measured together on the H200 dev pod (`docs/perf_logs/perf_r1_stage2.json`; "before" = the round-0 files of this area in the same tree, GPU otherwise idle):

| `kvt perf --stage stage2` | before | after |
|---|---|---|
| `--n 8` (teacher memo hits from step 3): s/step | 7.84 | **5.05** (old baseline 5.70) |
| `--n 8`: held-out check, 8 docs / at recipe n=100 | 2.37 s / 29.7 s | **1.15 s / 14.4 s** (old baseline 26.0 s) |
| `--n 64` (every train teacher a miss, as in real epoch-1 runs): s/step | 9.55 | **6.38** |
| `--n 64`: held-out check, 32 docs / at n=100 | 8.46 s / 26.5 s | **4.91 s / 15.4 s** |

Peak memory rose from 54 to 63 GiB (n=8) because receiver recompute is now off.

**1. The map's frozen base product runs as a split bf16 tensor-core GEMM, and only the trainable part has autograd.**
- **What:** for lowrank and mlp adapters `W = W0` is frozen, so `x_c @ W0` runs under `no_grad` as `x_hi @ W_hi + (x_hi @ W_lo + x_lo @ W_hi)`. Each operand is a bf16 hi part plus a bf16 lo part, and the product accumulates in fp32 (`torch.mm(..., out_dtype=float32)`). A bf16 source has `x_lo = 0`, so it needs 2 GEMMs and no fp32 copy. The trainable part (the residual, or the whole product for `full`) always runs under `checkpoint`, so backward keeps the bf16 source slots and not their fp32 copies. The `TrainableMap.recompute` flag and its whole-layer checkpoint are deleted. The per-head einsum is replaced by one blocked `matmul`/`bmm` helper (`_blocked`).
- **Files:** `kvt/maps/trainable.py`, `kvt/methods/kl_distill.py`.
- **Why exact:** the split's relative error against fp64 is about 5e-6 at d_in = 8192 (the fp32 SGEMM is about 4e-7). The bf16 rounding of the receiver cache that follows is about 2e-3. Real-pair GPU check (`tests/perf_eq/stage2_r1_gpu_check.py`, a 16-doc base): split vs fp32 differs by a held-out KL relative 0.77% and a median grad relative 0.74%. Multiplying the fp32 product by (1 + 4e-6·N(0,1)) gives 0.68% and 0.91%, so the difference is at the float-noise floor.
- **CPU equivalence test:** `tests/perf_eq/stage2_r1_map_test.py`:
  - outputs, no-grad outputs and every parameter gradient vs the fp32 product, for lowrank/mlp/full × GQA/MLA × uncentered / centered / per-head means with `train_means`;
  - split vs fp64 at d_in 8192, for bf16 and fp32 inputs.
  - CPU runs the same split code: `_mm32` emulates the tensor-core product in fp32.
  - Tolerance changes from the split: `tests/stage2/test_trainable.py` base/fold checks went from 1e-5 to 1e-4. `test_golden_parity.py` parameters after two AdamW steps went from 1e-4 to 1e-3, because AdamW's m/√v amplifies the noise on tiny gradients; the step-0 gradients still pass at 1e-4.
- **Expected gain:** map forward is 0.186 → 0.050 s per 6k-token example (measured), and it is no longer re-run in backward.

**2. Teachers run one unpadded example at a time; memo entries move to the device before the row gather; the host memo tier is pinned.**
- **What:** `PairObjective.teachers` runs each miss as its own forward with no mask (causal flash, no pad FLOPs). The traced (per-layer loss) path keeps the left-padded batch. `_pack_teacher` copies an entry to the train device (`non_blocking`) and gathers rows there, with no gather when every row is supervised. Before, a pageable CPU fancy-index copy ran at every check. `TeacherCache` keeps host-tier entries in page-locked memory when training on CUDA.
- **Files:** `kvt/train/batching.py`, `kvt/train/teacher.py`.
- **Why exact:** per-example is the definition that batching only approximates, and the rest is only where copies happen.
- **CPU equivalence test:** `tests/perf_eq/stage2_r1_teacher_test.py`:
  - unpadded teachers vs the left-padded batch (logits and top-K, GQA and MLA);
  - a memo-hit pack is `torch.equal` to `v[mask_rows]` with partial masks.
- **Expected gain:** teacher 0.43 → 0.26 s per example (measured at B=2 vs B=1, 6k tokens). That is about 1.4 s/step in epoch 1, which is where real runs spend most steps.

**3. Receiver recompute `auto` uses a realistic activation estimate.**
- **What:** the estimate is now 32 cache-slot bytes per continuation token (`ACT_SLOTS`; frozen linears save no inputs, about 4.7 MB/token on the 8B), down from 64. The margin is 2× (`RECOMPUTE_MARGIN`), down from 4×. On the canonical pair recompute is now off (one receiver forward less per micro-batch). On OOM the runner still forces `recompute = True`.
- **Files:** `kvt/train/batching.py` (and `tests/guards/constants_allowlist.py` lists the two constants).
- **Why exact:** checkpointing is exact.
- **CPU equivalence test:** `test_recompute_off_equals_on` checks loss and grads with `recompute` False vs True.
- **Expected gain:** about 0.08 s per micro-batch (scout's estimate).

**Next (not done):** a pinned-host tier for the held-out source-slot cache. Real held-out prefixes take about 40 GB of slots against a 10%-of-free GPU cache, so about 70% re-prefill at every check. `--n 8/64` does not exercise it.

### Generation and evals (gen-eval)

Raw numbers: `docs/perf_logs/perf_r1_gen-eval.json`. GPU check: `tests/perf_eq/gen-eval_r1_gpu_check.py`, on 8B bf16.

**1. Length-aware decode attention: flex decoding over each slot's live KV blocks.**
- **What:** `GqaDecodeState.step` used to run the masked fp32 matmul/softmax over all C columns of every slot, so a step cost the same at 1k filled as at 8k. It now passes a fixed-shape flex `BlockMask`, built once per state on the `_len` / block-count buffers and updated in place each step. Slot b lists `len // 128 + 1` key blocks and attends to columns `<= len[b]`. `flex_attention(enable_gqa=True)` runs inside the CUDA graph, and the KV bytes read per step scale with the filled length.
- **Extend:** prompt tails run SDPA over the slot's live columns only, instead of the old `[1, 1, n, C]` fp32 scores. This also removes the about-32 GB scores tensor of a 7k tail at C = 36k.
- **Removed:** the old `_gqa_attention` kernel and the `[S, 1, 1, C]` bool step mask. `CACHE_ALIGN` goes from 64 to 128, the flex block.
- **Eager GPU decode** (MoE, multi-device) calls a standalone `torch.compile(flex_attention)`. The CPU path stays eager.
- **Files:** `kvt/models/gqa.py` (decode state and attention only), plus the capacity numbers in `tests/models_gqa/test_gqa_adapter.py`.
- **Why exact:** every query attends to exactly the same key set as before (prefix plus the current column). Only the accumulation changes: fp32 online softmax instead of bf16-rounded scores followed by `.float()`.
- **CPU equivalence test:** `tests/perf_eq/gen-eval_r1_decode_test.py`. It uses fp32 qwen3 (half-split RoPE) and ernie4_5 (interleaved RoPE). Three slots straddle the 128-column blocks, with a 31-token tail, a refill, an idle slot and a finished slot. Every extend and step logit is checked against (a) goldens written by the old kernel and (b) a full HF forward, at rel 1e-5. `tests/models_gqa` `test_fp32_decode_state_matches_full_forwards` still passes for all 4 GQA families.
- **GPU closeness:** against a native full forward at 300, 2.1k and 9k tokens, eager and graphed, max rel err is 0.8–5% (bf16 noise) and greedy argmax agrees 100%.
- **Measured step, 8B, graphed:**

  | slots × capacity (filled) | old | new |
  |---|---|---|
  | 32 × 8192 (1000) | 16.5 ms | **7.35 ms** |
  | 32 × 8192 (4000) | 16.5 ms | **10.6 ms** |
  | 32 × 4096 (2000) | 12.0 ms | **8.5 ms** |
  | 8 × 8192 (4000) | 13.2 ms (raw graph) | **7.6 ms** |
  | 16 × 36k (20k) | 39.8 ms (raw graph) | **19.5 ms** |
  | 64 × 4600 (2000) | 25.8 ms (raw graph) | **11.5 ms** |

  The old numbers are from the scout run. Extend went from 0.214 to **0.111 s** (300 tokens after 30k), from 0.083 to **0.044 s** (300 after 8k) and from 1.71 to **0.452 s** (7000 after 500).

**2. Static compiles only, on shapes that repeat.**
- **What:** the ring engine compiles with `dynamic=False`. Before, the second shape triggered an automatic-dynamic recompile (48 s measured), and its kernels were much slower: 16 × 36k took 86 ms dynamic vs 19.5 ms static, 64 × 4600 took 40 vs 11.5 ms.
- **Planner rounding:** capacities are rounded up to a multiple of 1024. "auto" slots are the bucket's request count rounded up to a power of two, capped by the memory room. Shapes therefore repeat across buckets, passes and processes, and each new static shape costs about 30 s cold or **about 8 s** when the on-disk Inductor FX cache (torch default, under /tmp) already holds it.
- **Files:** `kvt/engine/ring.py`, `kvt/engine/padded.py`.
- **Why exact:** compilation and shapes only. Idle slots and spare columns are never attended (rows are independent; the extra columns lie beyond every `len`).
- **CPU test:** `tests/gen/test_gen_engine.py::test_plan_buckets` and `::test_decode_states_sized_from_this_pass`. The greedy-equals-HF and stream-independence tests pass unchanged.

**3. Fewer, fuller buckets (merge) and up to 128 auto slots.**
- **What:** a length class joins the longer bucket before it when that bucket, at its larger capacity, still runs at least as many rows at once as the class would alone. With fix #1, capacity costs memory, not step time, so the merge only removes a drain tail. With a fixed `ring_slots`, a pass is one bucket.
- **Auto slot cap:** `AUTO_MAX_SLOTS` goes from 64 to 128 (128 × 4600 runs at 15.7 ms per step vs 11.5 ms at 64 slots, which is 1.46× the tokens per second). Requests keep their input order inside a bucket, so prefix reuse is unchanged.
- **Files:** `kvt/engine/padded.py`.
- **Why exact:** a row's tokens depend only on its seed and its logits. Batch composition changes only GEMM tiling (float noise).
- **CPU test:** `test_plan_buckets` (merge and no-merge cases). `test_streams_independent_of_slots_and_order` covers identical sampled rows for every slot count and order.

**4. Choice scoring as one batched forward.**
- **What:** option_nll options were teacher-forced one token at a time through eager `DecodeState.step` (about 25 ms per token at 8B). Now each option is one row, `rest of prompt + option[:-1]`, right-padded on its own `clone_cache` copy of the prefix. `option_batch` sets the rows per forward ("auto" = all). The logits from the last prompt token onward score every option token. Letters (single-token options) use one row, as before.
- **Removed:** the decode-state loop in choice.
- **Files:** `kvt/evals/choice.py`, plus `ToyCache.batch_repeat_interleave` in `tests/fakes/fake_adapter.py` (the fake now supports the `clone_cache(n)` contract).
- **Why exact:** the same causal conditionals. The padding sits after every real token, so it never reaches a scored position.
- **CPU equivalence test:** `tests/perf_eq/gen-eval_r1_choice_test.py`. It uses fp32 qwen3 and glm4_moe_lite (MLA), with option lengths 1–6, a 7-token tail, letters mass, and `option_batch` None and 2. Mean NLLs and mass are compared against goldens from the old loop at rtol 1e-5, with the same argmin.
- **GPU (HellaSwag shape, 4 × 20–40-token endings, 8B):** **1.061 → 0.029 s/item (37×)**. Argmin agrees on 20/20 items; the max mean-NLL difference is 0.018 (bf16). `kvt perf` does not time option_nll; its choice stage is quality_off letters.

**Measured with `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --n 8`** (H200 dev pod, load average 8–17 from other agents):

| stage | round 0 | round 1, cold compile cache | round 1, warm |
|---|---|---|---|
| answers (8 rows, cap 4096, 32,712 tok) | 152.1 s (215 tok/s) | 73.4 s (446 tok/s) | **48.4 s (676 tok/s)**; old baseline 520 tok/s |
| generate, zebralogic 8 items | 72.85 s (105 tok/s) | 61.95 s (177 tok/s) | **39.1 s (280 tok/s)** |
| choice, quality_off 8 items | 0.90 s | 0.84 s | 0.83 s |

- **Cold vs warm:** the Inductor cache on the pod's /tmp is now warm for these shapes, so the lead's re-measure on this pod will show the warm column. A fresh pod pays the cold compile once per shape.
- **Generate token counts:** the generate rows' token count differs from round 0 (10,947 vs 7,683 decode tokens). This is the expected float-noise change in sampled rows and loop ends; the answers token count is identical.

## Round 2

### Results (H200 dev pod, GPU idle, 2026-10-21 09:41-10:05 UTC)

Like-for-like with round 1 (`--n 8`; answers / eval are the second, warm-compile run): `docs/perf_logs/perf_r2_stage1_n8.json`, `perf_r2_stage2_n8.json`, `perf_r2_answers_n8_b.json`, `perf_r2_eval_n8_b.json`. The requested `--stage all --n 4` run is `perf_r2.json` (cold compile cache) and `perf_r2_warm.json` (rerun).

| stage | old baseline | round 1 | round 2 | vs old |
|---|---|---|---|---|
| Stage 1 capture + moments, per 32k doc | 3.1 s | 2.82 s | **2.15 s** | 1.44× |
| Stage 1 solve + select (2 select docs) | 13.4 s | 14.97 s | **11.64 s** | 1.15× |
| Stage 2 train step (eff_batch 8) | 5.70 s | 5.02 s | **3.97 s** | 1.44× |
| Held-out check (100 docs) | 26.0 s | 12.3 s | **11.1 s** | 2.34× |
| Answers (8B, cap 1024 vs 4096) | 520 tok/s | 669 tok/s | **742 tok/s** | 1.43× (caps differ) |
| Choice eval | 0.091 s/item | 0.11 s/item | **0.089 s/item** | 1.02× |
| Generate decode | 1463 tok/s (32 items) | 420 tok/s (8 items) | 391 tok/s (8 items) | 0.27× (items differ; 0.93× vs round 1, see below) |

- `--n 4` (perf_r2_warm.json): capture + moments 2.27 s/doc, solve + select 10.1 s (1 select doc), 3.88 s/step, held-out 9.1 s at n=100, answers 439 tok/s (4 rows), generate 232 tok/s (4 items), choice 0.135 s/item. With a cold compile cache (perf_r2.json) answers are 260 tok/s and generate 122 tok/s: the new decode-state shapes (capacity + LOOKAHEAD) compile once per pod.
- Peak memory: stage 1 66.9 → 61.7 GiB, stage 2 62.7 → 53.7 GiB, answers 36.3 → 32.9 GiB.
- Generate: three warm runs give 390-392 tok/s on 9,264 decode tokens, vs 420 tok/s on 7,288 in round 1. The sampled zebralogic rows differ by float noise and run longer, so each step reads more KV; with 8 rows each in its own slot this scenario has no refills, so the batched-fill gain (G2) does not show. Not diagnosed further: per-token rate at 8 slots is about flat; the 64/128-row gains are in the gen-eval table below.
- Whole suite on the pod after the review fixes: 1239 passed, 61 skipped, 5 xfailed, 0 failed (rc 0; counted from the progress characters, pytest's summary line was lost again).

### Changes: before / after / measured

**S1-1 cuDNN-first SDPA for stage-1 prefills** (`kvt/stats/capture.py`; GPU check `tests/perf_eq/stage1_r2_gpu_check.py`)
- BEFORE: stage-1 prefills ran the default SDPA dispatch (flash).
- AFTER: `doc_slots` runs under `sdpa_kernel([cuDNN, flash, efficient, math], set_priority=True)`.
- MEASURED SPEEDUP: `doc_slots` per 32k doc 0.643 → 0.485 s on the 1.7B (1.33×), 1.916 → 1.502 s on the 8B (1.28×). With S1-2: capture + moments 2.82 → 2.15 s/doc (1.31×).

**S1-2 moments as bf16 tensor-core GEMMs into float64 sums** (`kvt/stats/moments.py`, `kvt/gemm.py`; test `tests/perf_eq/stage1_r2_test.py`)
- BEFORE: features cast to float64, fp64 GEMMs per chunk, 4 finiteness syncs per chunk.
- AFTER: bf16 features, `mm32` fp32-accumulated GEMM per 4096-row chunk added into the float64 sums, one finiteness check per doc.
- MEASURED SPEEDUP: `add` 0.246 → 0.046 s/doc (5.3×); in kvt perf it is part of 2.82 → 2.15 s/doc.

**S1-3 held-out NRMSE as one split GEMM per map layer** (`kvt/methods/nrmse.py`; test `test_heldout_sums_equal_per_head_apply`)
- BEFORE: `SlotLayerMap.apply` per head on a materialised `[1, 8, T, d_in]` fp32 copy, 2 syncs per map layer.
- AFTER: `split_mm(x, W)` + float64 folded bias, device-side sums, one sync per doc, strided source prefill when no NLL is needed.
- MEASURED SPEEDUP: `_accumulate` per select doc 1.37 → 0.21 s (6.5×); solve + select 14.97 → 11.64 s (1.29×); stage-1 peak 66.9 → 61.7 GiB.

**S2-1 one unpadded example per forward, lower-right causal flash (`kvt_causal`)** (`kvt/train/batching.py`, `kvt/models/gqa.py`, `kvt/methods/kl_distill.py`; test `tests/perf_eq/stage2_r2_unpadded_test.py`)
- BEFORE: left/right-padded batches with HF's bool mask, so SDPA fell back to the memory-efficient kernel on 4× repeated KV heads.
- AFTER: B=1 with no mask; Q > 1 on a cache runs `causal_lower_right` (flash, grouped KV); padded / decode feeds still go to HF sdpa.
- MEASURED SPEEDUP: loss fwd + bwd 0.477 → 0.336 s/example (1.42×), held-out 0.241 → 0.214 s/example (1.13×); with S2-2/S2-3, s/step 5.02 → 3.97 (1.26×) and the held-out check at n=100 12.3 → 11.1 s (1.11×).

**S2-2 pinned-arena teacher memo, async puts, background disk writes** (`kvt/train/teacher.py`, `kvt/train/base.py`; test `test_cuda_memo_round_trips`)
- BEFORE: a fresh `cudaHostAlloc` per host-tier entry (155 ms per 311 MB entry, rounded to 512 MB, stalling launches); inline held-out disk writes.
- AFTER: views of 4 GiB slabs faulted and `cudaHostRegister`-ed one slab ahead on a thread (now lazily, from the first take); side-stream copies; one writer thread; `flush()` after every training loop.
- MEASURED SPEEDUP: host-tier put 0.148 → 0.0001 s host time (about −1.2 s per epoch-1 step in real runs); inside the 5.02 → 3.97 s/step number, not isolated by kvt perf.

**S2-3 host↔device syncs off the step** (`kvt/train/*`, `kvt/models/rope.py`, `kvt/models/gqa.py`; golden test above + `tests/stage2`)
- BEFORE: 96 host syncs per train example (per-call `inv_freq` uploads, default positions, `bincount`, per-term `float()`, per-group KL reads).
- AFTER: 4 syncs per example (pinned non-blocking index uploads via the one `on_device` helper, cached `inv_freq`, one KL read per check).
- MEASURED SPEEDUP: about 4 ms/example (micro-benchmark); inside the s/step number.

**G1 device-side sampling, one step ahead of the host** (`kvt/engine/base.py`, `padded.py`, `ring.py`, `kvt/models/gqa.py`; test `tests/perf_eq/gen-eval_r2_engine_test.py`, `tests/engine/test_engine_sampler.py`)
- BEFORE: per-step host `pick` with `.tolist()`, per-step H2D of `active` / `feed`, a 78 MB logits clone per ring step.
- AFTER: per-row tensors drawn by `sample()` on the device; the host reads step t while step t+1 runs; 0 host syncs per warm step apart from the event.
- MEASURED SPEEDUP: with G2, answers 669 → 742 tok/s (1.11×, 8 rows, warm); generate 420 → 391 tok/s (0.93×, longer sampled rows, see above); GPU check 128 sampled rows 4.10 → 1.84 s (1.7B, 2.2×), 6.05 → 3.82 s (8B, 1.6×).

**G2 batched refills written straight into the slots (`GqaDecodeState.fill`)** (`kvt/engine/padded.py`, `kvt/models/gqa.py`; test `test_fill_equals_full_forward`)
- BEFORE: one batch-1 `adapter.prefill` + `NativeCache` + `insert` copy per refilled row (about 16.5 ms host launch each).
- AFTER: k prompts (or tails after one shared prefix) in one right-padded forward, refilled once 1/16 of the slots are free.
- MEASURED SPEEDUP: GPU check 64 rows on 8 shared 2000-token prefixes 2.84 → 1.46 s (1.7B, 1.9×), 4.52 → 2.58 s (8B, 1.75×); choice eval 0.11 → 0.089 s/item (1.24×). kvt perf `--n 8` has no refills.

**G3 mapped arms: map placed and cast once, one GEMM per layer map** (`kvt/evals/run.py`, `kvt/evals/arms.py`, `kvt/maps/artifact.py`; test `tests/perf_eq/gen-eval_r2_map_test.py`)
- BEFORE: every prefix build re-uploaded and re-cast the 2.4 GB map; `apply` ran 8 per-head GEMMs on a `[B, 8, T, d_in]` centred copy.
- AFTER: `SlotMap.to(device, dtype)` once in `load_arm`; `(x - x_mean) @ W` as one GEMM when the mean is shared.
- MEASURED SPEEDUP: about 0.15-0.2 s per mapped prefix build (scout measurement); kvt perf's eval stage does not build mapped prefixes.

**I1 inputs resolved once per process; doc set cached on hot disk** (`kvt/fit.py`, `kvt/pipeline/dag.py`, `kvt/pipeline/steps.py`; tests `test_doc_set_cache_equals_selection`, `test_reconcile_resolves_each_input_once`)
- BEFORE: every node re-resolved fit inputs, tokenizers and items; every step process re-encoded the pool (10-25 s) and re-hashed 8.7M tokens (about 12 s).
- AFTER: `PlanContext` memo; `_hot/tokcache/docset-<key>.npz` keyed by config, tokenizer, data identity and selection-code sha.
- MEASURED SPEEDUP: not measured (`kvt perf --stage loop` needs data pins and the `cli.py` choice); expected about 15-25 s per mapped step process.

**I2 `kvt step` builds the DAG without the plan checks** (`kvt/pipeline/dag.py`, `kvt/pipeline/runner.py`; test `test_reconcile_resolves_each_input_once`)
- BEFORE: each step process ran `plan` with the cross-file checks (tokenizer fingerprints).
- AFTER: step processes and `kvt status` use `nodes`; `kvt run` still checks, frozen-plan digests still refuse edits.
- MEASURED SPEEDUP: 13.66 → 0.11 s per step process on the ladder (124×).

**I3 stage 1 owned by `stage1_key`** (`kvt/fit.py`; test `test_stage2_knob_reuses_stage1`)
- BEFORE: a stage-2-only edit re-keyed the whole fit: moments reload (26-28 GiB, about 15 s), solve (about 4.5 s), held-out NRMSE pass.
- AFTER: the stage-1 resume unit is keyed by the stage-1 inputs only; a base restore needs the base digest to match (one-time refit for in-flight runs).
- MEASURED SPEEDUP: not measured; expected about 1 min per stage-2-knob iteration.

**I4 one process per arm** (`kvt/pipeline/runner.py`, `kvt/pipeline/steps.py`; tests `test_runner_batches_one_arm_in_one_process`, `test_batched_step_process_writes_the_same_rows`, `test_restarted_runner_adopts_a_batch`, `test_batch_oom_halves_only_that_node`)
- BEFORE: one cold process per eval node (imports, two model loads, map load, compile warm-up: about 22 s each); a fixed 5 s runner tick.
- AFTER: ready eval nodes no free GPU can take join a running process of the same arm; the runner wakes on a child exit.
- MEASURED SPEEDUP: not measured; expected about 7 min per 8B iteration (20 screen evals).

### Review fixes applied by the measurer
- `kvt/methods/nrmse.py`: `_predict` uses `W.double().reshape(...)` (a non-contiguous W raised with `.view`).
- `kvt/stats/moments.py`: the module doc no longer claims the chunk rounding is below every solve's float32 cast; it states the (mean/std)² amplification in a centered solve and that it stays float-level over 200+ docs.
- `kvt/methods/attn_calib.py` (`_select`), `kvt/controls/finetune.py` (`train_lora_kl`, `train_sft`): `ctx.teacher.flush()` after the held-out / training loops, as `kl_distill`.
- `kvt/train/teacher.py`: `PinnedArena` allocates nothing before the first `take` (test asserts no slab after construction).
- `on_device` moved to `kvt/models/placement.py` (the one pinned host-to-device helper); `kvt/train/batching.py`, `GqaDecodeState.fill` (`kvt/models/gqa.py`) and `_SlotDraws.load` / `_extend` (`kvt/engine/padded.py`) use it instead of pageable `non_blocking` copies.
- `kvt/engine/padded.py`: `LOOKAHEAD` and module doc step 3 say a finished row runs up to 2 extra steps, the second absorbed by the scratch column.
- `kvt/pipeline/runner.py` `_adopt`: a live pid is adopted only if its command line is `step <owner key>` (owner = the node itself, or the `with` of its last `start` event); otherwise only a fresh heartbeat keeps it.
- OOM per node: `run_step` writes `OOM_ERROR` into the ledger error of the node that ran out of memory; for a batch process the runner halves only that node's auto knobs (`_failure(..., oom=)`); `tests/pipeline/fake_step.py` mimics it; new test `test_batch_oom_halves_only_that_node`.
- `kvt/evals/run.py::wanted_items(eval_id, all_items, n, shard=, n_shards=)` takes the loaded items and is the one implementation; `EvalBody.wanted` calls it (with its shard validation).

**Not fixed (need a decision or a GPU run):**
- `FILL_TOKENS` / `FILL_KEYS` stay fixed speed-only constants (directive 5 would derive `FILL_KEYS` from `free_bytes`).
- Padded engine on MLA now prefills fresh prompts by `evict` + `extend` in `prefill_chunk` pieces instead of native `adapter.prefill` + `insert`: compare first-token logits on GLM-4.7-Flash on the pod before the GLM runs.
- Lead actions: delete `SpeedConfig.train_batch` / `heldout_batch` / `eval_batch` (`ifc_R2-stage2-r2.md`); `kvt perf --stage loop` in `cli.py` (`ifc_R2-iteration-r2.md`); accept the single-GEMM map apply (reverses critic #7, float-level only).


### Stage 1 (capture, moments, held-out NRMSE)

Measured with `tests/perf_eq/stage1_r2_gpu_check.py` on the H200 dev pod: real Qwen3 1.7B→8B, one real-text 32k doc, torch 2.9.1, cuDNN 9.10. `kvt perf` numbers are still TBD.

**1. Stage-1 prefills run SDPA cuDNN-first.**
- **What:** `doc_slots` runs `capture_slots` under `sdpa_kernel(SDPA_ORDER, set_priority=True)`, with the order cuDNN, flash, efficient, math. This covers the train-doc capture and both held-out prefills. When cuDNN refuses a shape or mask, the call falls through the list.
- **Files:** `kvt/stats/capture.py`.
- **Not in `GqaAdapter.forward` yet:** another round-2 agent was rewriting `kvt/models/gqa.py` attention at the same time. `scratchpads/cleanup/ifc_R2-stage1-r2-sdpa.md` proposes moving the order into `forward` for stage 2 and eval, and lists what to check first (stage-2 gradients, left-padded rows).
- **Why exact:** it is the same causal softmax with another tiling.
  - Kernel distance to a float64 reference: flash 2.107e-3, cuDNN 2.114e-3 (32k, 32q/8kv). On the GLM-shaped masked chunk (d 256): 2.272e-3 for both.
  - Model slots against the same model in fp32 (8B, 9k tokens): k mean relative error is 0.0192 with flash and 0.0181 with cuDNN; logits 0.0296 vs 0.0275.
  - At 300 tokens the 1.7B and 8B are the same. The two runs agree 100% on argmax, except 98.4% on the 1.7B at 9k.
- **CPU test:** none; on CPU the context changes nothing. The GPU check above covers it.
- **Measured:** `doc_slots` per 32k doc went 0.643 → **0.485 s** (1.7B) and 1.916 → **1.502 s** (8B). That is about 0.57 s per doc, × (200 train + 32 select) ≈ 130 s per canonical stage-1 fit.

**2. Moments as bf16 tensor-core GEMMs with fp32 partials, added into the float64 sums.**
- **What:**
  - `features` returns the bf16-rounded features; the float64 copy is gone.
  - `MomentAccumulator.add` adds `mm32(x.T, x)`, `mm32(x.T, y)` and `mm32(yb, ybᵀ)` (target_cov) per `CHUNK_ROWS` = 4096 chunk into the float64 G, C and yy_block. These products run on the accumulator's GPU, or on the slots' GPU when the sums live on the host (GLM).
  - `xs`, `ys` and `yy_diag` are float64 reductions of the exact values.
  - One finiteness check per doc, on the accumulated diagonals, replaces 4 syncs per chunk.
  - `mm32` / `split_bf16` / `split_mm` live in the new `kvt/gemm.py`. `kvt/maps/trainable.py` now imports them; its private copies are deleted.
- **Files:** `kvt/stats/moments.py`, `kvt/gemm.py` (new), `kvt/maps/trainable.py` (imports only), `kvt/methods/rwridge.py` (`.double()` on its features).
- **Why exact:** a bf16×bf16 product is exact in fp32, so only the fp32 sum over at most 4096 rows rounds.
  - On the real doc: G relative error 2.4–2.8e-6, max diagonal 9e-6, C 2.3–2.7e-6. These average down over docs, below the float32 cast every solve makes.
  - `MOMENTS_SCHEME` is unchanged, so stats keys and the migrated GLM moments stay valid. This is a judgment call.
- **CPU equivalence test:** `tests/perf_eq/stage1_r2_test.py`:
  - G, C, yy_block against a float64 accumulation at a norm-relative 1e-6; xs, ys, yy_diag at 1e-12;
  - ridge W in all three modes against the float64 full-tensor fit at 1e-4;
  - NaN and inf raise.
  - `tests/stage1` tolerances on G, C and yy_block moved from 1e-12 to a norm-relative 1e-6, the fp32-partial level. The resume test is still bitwise.
- **Measured:** `add` went 0.246 → **0.046 s per doc** (stride 16, both groups). On the canonical recipe that is about 40 s per fit. Stride-1 task maps, about 16× the rows, save about 600 s per map.

**3. Held-out NRMSE: one split GEMM per map layer, sums on the device.**
- **What:** `nrmse._accumulate` computes `x @ W + (y_mean - x_mean_g @ W_g)` with `split_mm`, the bias in float64. This replaces `SlotLayerMap.apply`, which materialized a per-head `[1, 8, T, d_in]` fp32 copy (8.6 GB at 32k). The `[err², ref²]` sums stay float64 device tensors, with one sync per doc instead of 2 per map layer. The source prefill is strided when no boundary NLL is needed.
- **Files:** `kvt/methods/nrmse.py`.
- **Why exact:** it is the same affine map; the split costs about 1e-5 relative. On the real doc the err² sums differ by 1.3–1.6e-5 relative (NRMSE about 7e-6) and the ref² sums are equal. Per-head means (rwridge) are handled per output block.
- **CPU equivalence test:** `test_heldout_sums_equal_per_head_apply` covers uncentered, intercept, one shared mean and per-head means. Sums agree with the old per-head apply at rel 1e-5 and `nrmse()` at rel 1e-6.
- **Measured:** `_accumulate` per select doc (stride 1, 72 layer maps) went 1.37 → **0.21 s**, about 37 s per fit over 32 select docs. The 8.6 GB per-layer temporary is gone. That temporary was the probable stage-1 peak of 66.9 GiB, so the peak should drop; not measured.

**How to measure:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage stage1 --n 8`. Expect capture plus moments of about 2.82 → 2.03 s/doc; the held-out pass is inside solve + select. Also check `peak_gib`.

### Stage 2 (train step, held-out check)

Measured with `tests/perf_eq/stage2_r2_gpu_check.py` on the H200 dev pod (real Qwen3 1.7B→8B, a 16-doc base, one 6000 + 1024-token example). `kvt perf` numbers are TBD.

**1. One unpadded example per forward, and lower-right causal flash attention on a cached feed.**
- **What:**
  - Every stage-2 forward (source prefill, student, teacher, held-out) now runs ONE example with no mask. The padded machinery is deleted: `make_batch`, `plan_batches`, `left_aligned`, `teacher_inputs`, `Batch`, the `train_batch` / `heldout_batch` / `*_tokens` knobs of `Stage2Speed`, and the per-group weight tensor in `kl_distill`. Per-layer (traced) terms run B=1 too, so `_pack_traces` reduces to row indexing: both forwards see the keys `0..p+c-1` in sequence order.
  - `GqaAdapter.from_model` switches an sdpa model to `CAUSAL_IMPL` (`kvt_causal`):
    - Its mask function returns None only when the mask would be the plain causal one aligned to the last key: no padding, no extra mask function, and a cache of exactly `q_offset` columns. Otherwise it builds sdpa's mask as before.
    - Its attention runs a Q > 1 feed on a longer cache with `causal_lower_right(Q, KV)`. On CUDA that dispatches to flash with grouped KV heads; off flash, to the mask-free efficient kernel on repeated heads; on CPU, to math.
    - Everything else (prefill Q == KV, decode, padded feeds) goes to HF's `sdpa_attention_forward` unchanged.
  - Before: the student's 1024 queries on a 7k-key cache made HF build a bool mask, so `use_gqa_in_sdpa` was false. K/V were repeated 4× and SDPA fell back to the memory-efficient kernel, whose backward was half of all kernel time.
- **Files:** `kvt/train/batching.py`, `kvt/train/base.py` (`Batch` deleted, `TeacherMemo.flush`), `kvt/train/loss_terms.py`, `kvt/methods/kl_distill.py`, `kvt/models/gqa.py` (the `kvt_causal` mask and attention, registered in `from_model`). Callers adapted: `kvt/controls/finetune.py` (`_NO_SPEED`, `teacher_out`) and `kvt/methods/attn_calib.py` (`resolve_speed` arguments).
- **Why exact:**
  - Each query attends to exactly the keys it attended before. Padding only ever added masked columns, and per-example is the definition that batching approximated.
  - **Real pair, bf16:**
    - Loss: the new kernel vs the bool-mask sdpa differ by 0.33% relative. Grads differ by 1.4% (median), against a 0.2% same-kernel run-to-run floor.
    - Both kernels are about 2% from an fp32 receiver: `kvt_causal` 2.07%, sdpa 1.75%. So the kernel difference sits well inside the bf16 noise.
- **CPU equivalence test:** `tests/perf_eq/stage2_r2_unpadded_test.py`:
  - **Golden check:** losses, grads of their mean, and held-out KLs (training and eval path) are compared with `tests/golden/stage2_r2/padded.pt` at 1e-5. That file was written by the round-1 PADDED batch: all 4 examples in one left/right-padded forward with HF's bool-mask sdpa.
  - **Cases:** FakeAdapter GQA and MLA; reverse KL; top-K; per-layer terms; tiny fp32 Qwen3 on `kvt_causal`, with and without per-layer terms.
  - **Masks:** `test_causal_impl_keeps_masks_where_needed` checks that `kvt_causal` builds sdpa's mask for padded feeds and equals plain sdpa on a padded prefill and a cached feed.
  - `tests/stage2/test_batching.py` was rewritten for the per-example API (eval path == training path, memo / source-cache exactness, memo pack == row gather, recompute off == on). `tests/perf_eq/stage2_r1_teacher_test.py` was deleted; its unpadded-vs-padded check is superseded by the golden test.
- **Expected gain:** per train example with a memo hit, loss forward + backward goes from 0.477 to **0.336 s**. That is −0.14 s/example, about −1.1 s/step at eff_batch 8 (round-1 perf n8: 5.05 s/step). Held-out goes from 0.241 to **0.214 s/example**, about −2.7 s per 100-doc check. On top of that, no padding: round 1 ran B=2 at 5.05 s/step against 8 × 0.45 s one at a time.
- **Measured:** TBD (`kvt perf`).

**2. The teacher memo's host tier no longer page-locks on the critical path.**
- **What:**
  - A host-tier put used to allocate a fresh pinned buffer per entry: 155 ms for one 1024 × 152k bf16 entry (311 MB). `cudaHostAlloc` faults the pages in while holding the driver lock, stalling every kernel launch, so moving it to a thread does not help (measured: a background 4 GiB pin stalled a launch by 1.19 s). The pinned allocator also rounds to a power of two, so each 311 MB entry took 512 MB.
  - Now `PinnedArena` hands out aligned views of 4 GiB slabs (`SLAB_BYTES`). Each slab is allocated and faulted in on a background thread (no CUDA call, 0.27 s/4 GiB), then registered with `cudaHostRegister` (0.28 s/4 GiB, about 20 ms per entry; flag `Portable` for multi-GPU). This happens one slab ahead of use.
  - A put copies on a side stream (`record_stream` keeps the GPU tensor safe) and returns. A get waits only for that entry's copy event. The GPU tier stores the teacher tensors themselves (no copy).
  - Held-out disk writes run on one writer thread (at most `MAX_WRITES` in flight). A failed write raises at the next put / get or at `flush()`; `kl_distill` flushes after training.
  - The slabs are unregistered when the arena is collected.
- **Files:** `kvt/train/teacher.py`, `kvt/train/base.py` (`TeacherMemo.flush`).
- **Why exact:** byte copies only.
- **Test:** `test_cuda_memo_round_trips` (CUDA only; runs on the pod):
  - Arena carving over three slabs; a slab is skipped when an entry does not fit.
  - GPU / host / no-tier placement, and `torch.equal` round trips from a pinned host tier.
  - Disk entries read back by a fresh memo.
  - The CPU path is unchanged: `tests/stage2/test_teacher.py`.
- **Expected gain:** a host-tier put went 0.148 s → **0.0001 s** host time (measured). That is about −1.2 s/step on every epoch-1 step of a real run. `kvt perf --n 64` never puts a train teacher (48 visits < 64 examples), so it cannot show this; a run with steps × eff_batch > n_train can. The pinned host memory now equals the logical budget instead of 1.7× it. The step-0 held-out check no longer pays its disk writes inline.
- **Measured:** TBD.

**3. Host↔device syncs off the step.**
- **What:**
  - Ids, positions and row indices go to the device without a host wait: they are built on the device (`arange`) or sent from pinned memory, non-blocking. Supervised row indices are built once per example.
  - `StudentOut.example` stays on the host (pinned), so `n_examples_of` and the segment sums never wait on the GPU. `bincount` is replaced by an `index_add` count.
  - The dead per-term `float()` in `compute_loss` (`last_terms`) is gone; it now returns the loss tensor.
  - `kl_distill` multiplies by Python weights.
  - A held-out check reads its KLs once at the end, not once per group.
  - **Model files:** `RotaryCodec` caches `inv_freq` per device. Before, each strip / apply copied it from the host (64 syncs per example). `GqaAdapter.to_slots` builds its default positions on the cache device (28 syncs per example).
  - Measured with `set_sync_debug_mode`: 96 syncs per train example went to 4. The remaining 4 are the `shifted_feed` / `from_slots` checks in the adapters.
- **Files:** `kvt/train/batching.py`, `kvt/train/loss_terms.py`, `kvt/methods/kl_distill.py`, `kvt/models/rope.py`, `kvt/models/gqa.py`.
- **Why exact:** identical math.
- **Test:** the golden test above and `tests/stage2` (`compute_loss` now returns the tensor only, so `test_losses.py` was adapted).
- **Gain:** small on top of #1, since the GPU is now about 95% busy: about 4 ms/example measured.

**Profile after these (one example, memo hit, 0.33 s wall):**
- GEMMs 109 ms.
- flash backward 35 ms, flash forward 28 ms.
- About 50 ms of dtype copies and elementwise work, mostly the map: fp32 casts of the [T, d_in] sources, centering, and the hi/lo split, each repeated in the checkpointed recompute.
- fp32 SGEMMs of the residual 22 ms; cat 17 ms.

**Next:** the scout's item 4, one bf16 split GEMM per layer-slot for base + `x@A`, with a custom autograd function that recomputes the split from the bf16 source. That is about −45 ms/example.

**How to measure:**
- `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage stage2 --n 8` and `--n 64`.
- Expect s/step about 5.05 → about 3.9 (n8) and 6.38 → about 4.9 (n64), with the held-out check per doc down about 10%.
- To see the memo fix, use a run where steps × eff_batch > n_train. Example: `--n 16` with the default 6 steps gives 48 visits > 16, so train puts happen.

### Generation and evals (gen-eval)

Measured with `tests/perf_eq/gen-eval_r2_gpu_check.py` on the H200 dev pod: real Qwen3 1.7B and 8B, bf16, through `LocalGenerator`. Each scenario is the second run in the process, so every shape is already compiled. "Before" is the round-1 engine in the same tree. `kvt perf` numbers are TBD.

| scenario (warm) | 1.7B before | 1.7B after | 8B before | 8B after |
|---|---|---|---|---|
| 128 sampled rows, 300-token prompts × 256 new | 4.10 s | **1.84 s** (2.2×) | 6.05 s | **3.82 s** (1.6×) |
| 64 rows on 8 shared 2000-token prefixes, 40-token tails × 128 new | 2.84 s | **1.46 s** (1.9×) | 4.52 s | **2.58 s** (1.75×) |
| 32 greedy rows, 100–1250-token prompts × 64 new | 1.21 s | **0.71 s** (1.7×) | 2.18 s | **1.64 s** (1.3×) |
| first run in the process (compile included), 128 × 256 | 35.3 s | 9.3 s | 42.8 s | 11.5 s |

The cold row also includes compile-cache effects between the two runs, so treat it only as a sign of direction.

**1. The decode loop runs on the device, one step ahead of the host.**
- **What:**
  - Each slot has device-side state (`_SlotDraws`):
    - its feed token and active flag;
    - its row's uniform stream (`uniforms(seed, max_new)`, fp32 as the sampler compares it);
    - its sampling parameters.
  - `sample(logits, u, temperature, top_p, top_k, k_max)` takes per-row tensors, so every slot draws in one call with no host sync. It replaces `pick` and `UniformStream`.
  - Each iteration:
    1. copies the step's input tokens to pinned host memory asynchronously;
    2. launches the step and the draw;
    3. processes the previous step's tokens on the host (row ends, loop checks, refills) while this step runs.
  - A finished row runs one more step before the host sees its end. That step writes only the slot's next column: decode states are `capacity + LOOKAHEAD` (1).
  - A refill's first token is drawn on the device and reaches the host with the next step's inputs.
  - Scalar assignments into CUDA tensors (`t[i] = x` syncs) became `fill_` / `index_fill_`. A warm pass now has **0 host syncs** apart from the per-step event (checked with `torch.cuda.set_sync_debug_mode`).
- **Removed:**
  - the eager per-sampling-group `_pick` with its `.tolist()` per step;
  - the per-step H2D copies of `active` / `feed`;
  - the `RingEngine._step` 78 MB logits clone (the draw consumes the graph output before the next replay);
  - `UniformStream`.
- **Files:** `kvt/engine/base.py`, `kvt/engine/padded.py`, `kvt/engine/ring.py`, `kvt/models/gqa.py` (decode state only).
- **Why exact:**
  - The same fp32 top-k / softmax / cumsum / inverse-CDF ops run on the same logits with the same uniforms. Rows stay independent.
  - On CPU the draws are bitwise: the old `reason` goldens still pass, and so do new goldens of the round-1 engine.
  - The GPU differs only by float noise: CUDA divides a tensor by a Python scalar as a multiply by its reciprocal, and now it divides by a per-row tensor.
  - When rows of different `top_k` share one call (k_max = the largest), exactly tied logits can leave topk in another order. The globals profiles both use top_k 20, so this does not arise in real runs.
- **CPU equivalence test:** `tests/perf_eq/gen-eval_r2_engine_test.py::test_engine_tokens_match_round1`.
  - Models: fp32 tiny Qwen3 (ring engine) and the fake MLA adapter (padded engine).
  - Rows: sampled rows of two profiles (top_k 20 / 12) mixed with greedy rows, stop ids, budgets 1–40, refills, and document-prefix requests.
  - It runs with slots 3, 1 and 8 and with the reversed order. Every case reproduces the round-1 engine's ids and finish reasons exactly (`tests/golden/gen-eval_r2/engine.json`, written before the change).
  - `tests/engine/test_engine_sampler.py` checks `sample` against the old `reason._pick` goldens (fp32 and bf16), a larger k_max on untied rows, and rows of several profiles in one call.
- **Expected gain:** the GPU step is no longer followed by about 1 ms of host work (pick, `.tolist()`, H2D). Measured on the 1.7B at 128 slots: step plus draw is 4.65 ms on the GPU and 2.9 ms of host launch time, so steady-state decode is GPU-bound. The draw itself is 0.53 ms; folding it into the CUDA graph is left for a later round.
- **Measured:** TBD with `kvt perf` (the table above combines #1 and #2).

**2. Refills are batched and written straight into the slots.**
- **What:**
  - `GqaDecodeState.fill(slots, prompts, start)` writes k prompts in ONE right-padded forward:
    - fresh prompts (`start = 0`), or the tails after one document prefix that was `insert`-ed into each slot (`start = P`);
    - token q of row b goes to column `start + q` of its slot, and pads write the scratch column;
    - attention is SDPA lower-right causal over the slot's columns (one row), or over the shared prefix plus the batch's new keys (`SlotLayer.shared`, several rows). There is no mask tensor and no repeated KV heads (flash where available).
  - Logits come from `get_decoder()` plus `get_output_embeddings()` at each row's last real token.
  - `extend` is now `fill` of one row. Its start length is known on the host after `insert` / `evict` / `fill`, so it does not sync.
  - The engine refills once `n_slots // REFILL_SHARE` (16) slots are free, or when the queue fits or no row is left. Measured cost of one eager forward: about 16.5 ms of host launch time on the 1.7B for 30 or 300 tokens alike, vs 1.5 ms of compute, so one refill costs about 4 decode steps.
  - `fill_groups` packs prompts shortest first, with at most `FILL_TOKENS` (8192) padded new tokens and `FILL_KEYS` (65536) rows × keys per forward. A longer prompt runs alone.
  - The batch-1 `adapter.prefill`, its `NativeCache` and the `insert` copy are gone for prompts without a prefix.
  - States without `fill` (MLA, fakes) `evict` and `extend` slot by slot, in `prefill_chunk` pieces. `scratchpads/cleanup/ifc_gen-eval-r2.md` asks to add `fill` to the frozen `DecodeState` protocol and remove that `getattr` branch.
- **Files:** `kvt/engine/padded.py`, `kvt/models/gqa.py` (`SlotLayer`, `GqaDecodeState`, the extend branch of `_slot_attention`).
- **Why exact:**
  - Every real token attends to exactly the same keys as in a full forward of its own sequence, and pads come after every real token. Rows are independent, so refill timing does not change any row.
  - CPU test `test_fill_equals_full_forward` (fp32 qwen3 and ernie4_5) covers fresh prompts written over a used slot, tails after one prefix in 3 slots, a one-row extend and the following step. All match a full HF forward at rel 1e-5.
  - GPU (`fill_closeness` in the GPU check), 16 fresh prompts in one fill vs a batch-1 prefill each: max rel 1.3% (1.7B) and 1.1% (8B), which is bf16 GEMM-shape noise (round 1 measured 0.8–5% for its paths). Argmax agrees on 15/16 and 16/16.
  - 8 tails after a 3000-token prefix: max rel < 5e-5, argmax 8/8.
  - Greedy 64-token rows match the round-1 engine on 27/32 (1.7B) and 28/32 (8B) rows. The others diverge at a bf16 near-tie.
- **Expected gain:** see the table: the 128-row pass is 2.2× (1.7B) and 1.6× (8B); prefix tails are 1.75–1.9×. The gain is largest for short prompts (answer sets, math500, zebralogic, traces) and for the 10 questions of each long-context document.

**3. Mapped arms: the map is placed once and applied as one GEMM.**
- **What:**
  - `load_arm` checks the digest, then calls `SlotMap.to(device of each layer map's first source layer, map dtype)` once. Before, every prefix build re-uploaded and re-cast the 2.4 GB sup1k map (0.15–0.2 s measured by the scout), which also stalled decode.
  - `SlotLayerMap.apply` with one shared mean (G = 1) or uncentred is ONE `(x - x_mean) @ W` GEMM over all head blocks. Before, it was 8 per-head GEMMs on a materialised [B, 8, T, d_in] centred copy (about 1 GB per layer-slot at 8k). Per-head means (rwridge) keep the per-head path.
  - `SlotMap.to` gained `dtype` and a per-layer device callable.
- **Files:** `kvt/evals/run.py`, `kvt/evals/arms.py` (`MAP_DTYPES`), `kvt/maps/artifact.py`.
- **Why exact:**
  - The cast-once map is the same cast, done once (bitwise).
  - Block g of `x @ W` is head g's product. Only GEMM tiling differs: fp32 within 1e-5, bf16 within 2e-2 of the per-head einsum.
  - This drops the old "bitwise as the old per-head bf16 eval" choice in favour of float-precision equality (judgment call). `tests/maps/test_slotmap_artifact.py::test_per_head_vs_g1_x_mean` moved from `torch.equal` to that tolerance; the old-golden test still passes.
- **CPU equivalence test:** `tests/perf_eq/gen-eval_r2_map_test.py`:
  - one GEMM vs the old per-head einsum for H 1 / 8, centred and uncentred, with and without y_mean and the MLP residual;
  - `SlotMap.to(dev, bf16 | fp32)` applies `torch.equal` to the fp32 map.
- **Expected gain:** about 0.2 s per mapped prefix build (× about 5,000 per mapped arm, about 15–20 min per arm), plus the per-head copy. `kvt perf` does not exercise this: its eval stage builds its own map objects.

**Also:**
- Deleted `kvt/gen/base.py::make_generator`: it was broken (it called `LocalGenerator` without `loop=`) and nothing called it.
- `SpeedConfig.eval_batch` is still unused (choice batching uses `option_batch`). The schema is frozen, so the lead should delete that field.
- Whole suite on the pod: **1230 passed, 66 skipped, 5 xfailed** (290 s).

**How to measure:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage answers --n 8` and `--stage eval --n 8`.
- With n = 8 every row has its own slot and refills happen once, so these show mainly #1. Use `--n 64` or more to see #2.
- `tests/perf_eq/gen-eval_r2_gpu_check.py <tag>` times all three refill shapes and compares greedy ids against an earlier tag.

### Iteration loop (edit one recipe knob, then `kvt run`: fit, screen evals, scores, plot)

The loop costed here: change one stage-2 knob of the 1.7B→8B sup1k map, then `kvt run`. The run reconciles every node, fits, runs the mapped screen evals (20 evals × 100 items) and their scores, then plots; the native arms are cache hits. Before these changes the scout estimated 1 h 45 min to 2 h per round. Of that, about 30–45 min was fixed overhead:
- re-encoding the stage-1 pool for every mapped node;
- refitting stage 1 for a stage-2 edit;
- one cold process per eval;
- a 15 s plan check in every step process.

Measured on the H200 dev pod (load average about 60 from other agents):
- `plan` (with the config checks) took **13.7 s** on the ladder pipeline (1,466 nodes); `nodes` (without them) took **0.11 s**.
- Importing torch and transformers takes 1.75 s.
- Each tokenizer takes 1.3 s to load and 1.45 s to fingerprint.

**1. Inputs are resolved once per process, and the doc set once per content (`PlanContext.cached`, `kvt.fit.doc_set`).**
- **What:**
  - `PlanContext` holds a memo. `fit_inputs(ctx, pair, map)`, `ctx.tokenizer(model)`, `ctx.prompt_set(name)`, the cache specs and each eval's items (`steps.eval_items_of`) are each resolved once per context. Every eval, score and plot node of a map or eval shares them; before, each node re-resolved them, so the runner's reconcile did it about 64 times for the 8B pair and about 4× that for the ladder.
  - The stage-1 `DocSet` is also cached on hot disk, in `_hot/tokcache/docset-<key>.npz` (int32 ids, doc ends, and ids / families / n_train / sha as JSON). A new process (`kvt step`, the next `kvt run`) therefore neither encodes the pool nor re-hashes its 8.7M tokens with `tokens_sha`. That hashing alone took about 12 s through `_plain`; the encoding took 10–25 s.
  - The key covers: the DocSetConfig, globals `docs`, the tokenizer digest, both models' `seq_prefix`, the receiver's chat, the source data's identity (the pool pin's manifest sha256, the task file's sha256, or an hf source's immutable revision) and the sha256 of the selection code (`kvt.data.{base,corpora,sources}`, `kvt.models.chat`). A code edit is therefore a miss, never a stale hit.
  - `EvalBody` lost its private `_wanted` and its tokenizer loads. `PlotBody` reads items through the same memo.
- **Files:** `kvt/fit.py`, `kvt/pipeline/dag.py` (`PlanContext.memo`, `cached`, `tokenizer`, `prompt_set`), `kvt/pipeline/steps.py`.
- **Why exact:**
  - The memo holds what configs and immutable pins decide.
  - The disk entry stores the selected ids and the sha that `stage1_docs` returned, and is written atomically.
  - `memo` is an `init=False` field, so `dataclasses.replace(ctx, …)` starts with an empty one.
- **CPU equivalence tests** (`tests/perf_eq/iteration_r2_test.py`):
  - `test_doc_set_cache_equals_selection`: on a cache hit the DocSet equals `stage1_docs` (ids, families, split, sha) with zero encodes; a changed pool is a miss.
  - `test_reconcile_resolves_each_input_once`: `done()` and `outputs()` of every node select each pair's docs once and load each eval's items at most once per (eval, item set); `fit_inputs` returns the same object.
- **Expected gain:**
  - About 15–30 s per mapped node in the reconcile, so about 15 min per 8B iteration and about 1 h for the ladder.
  - About 15–25 s per mapped eval / score / fit step process.
  - Memory: the runner kept one 8.7M-token DocSet of Python ints (about 300 MB) per fit body. Now there is one per content.
- **Measured:** TBD.

**2. `kvt step` builds the DAG without the plan checks (`kvt.pipeline.dag.nodes`, `runner.Planned`).**
- **What:**
  - `plan(ctx)` = the cross-file config checks + `nodes(ctx)`. The checks fingerprint every pinned tokenizer: 2 loads plus 2 fingerprints per pair, 13.7 s on the ladder.
  - Each `kvt step` process (`runner.planned`) and `kvt status` now build with `nodes`. `kvt run` already checked the same configs, and the frozen plan's per-node digests still refuse an edit made since.
  - `planned_node(pipeline, key)` becomes `planned(pipeline).node(key)`, so a process can run several nodes of one DAG.
- **Files:** `kvt/pipeline/dag.py`, `kvt/pipeline/runner.py`, and `tests/pipeline/test_pipeline_runner.py` (adapted).
- **Why exact:** same nodes and digests. `test_reconcile_resolves_each_input_once` asserts digest and deps equality between `plan` and `nodes`.
- **Expected gain:** 13.7 → 0.11 s per step process on the ladder (about 3.5 s on a one-pair pipeline). The ladder launch has about 1,100 GPU and score steps.
- **Measured:** `nodes` 0.11 s vs `plan` 13.66 s (ladder, pod).

**3. Stage 1 is owned by a stage-1 key, so a stage-2 edit reuses the base (`FitInputs.stage1_key`).**
- **What:**
  - The stage-1 resume unit holds the finished base map and its record, plus select_k / NRMSE progress. Its owner is now `h16(stage1 config, both identities, slot schemes, docs sha, stats_key, globals docs+fit)` instead of `run_key`.
  - An lr / loss / stopper / stage-2-data edit therefore logs "stage 1 restored". It no longer reloads 26–28 GiB of moments (about 15 s), re-solves (about 4.5 s) or re-runs the 32-doc held-out NRMSE pass.
  - The base record now carries the base digest. A restore requires the record and the map to match, which covers two sibling fits (an lr sweep) racing to write the same base.
- **Files:** `kvt/fit.py`.
- **Why exact:** stage 1 is a deterministic closed-form fit of exactly these inputs; no stage-1 plug-in reads a stage-2 field.
- **CPU equivalence test:** `test_stage2_knob_reuses_stage1`:
  - lr variants share `stage1_key` but get different run keys; a ν variant gets another `stage1_key` but the same `stats_key`.
  - Fitting `kvl`, then `kvl_lr`, restores stage 1.
  - The `kvl_lr` map equals a from-scratch fit of `kvl_lr` in a fresh tree (rtol 1e-5).
- **Expected gain:** about 3 min per stage-2-knob iteration on the canonical pair. The scout estimated the held-out pass at about 160 s; round-2 stage 1 cut it, so it is now about 40 s + 15 s + 5 s.
- **Interface request:** move the key to `keys.py` (`scratchpads/cleanup/ifc_R2-iteration-r2.md` #4).
- **Measured:** TBD.

**4. One process per arm: ready eval nodes that no GPU can take now join a running process of the same arm.**
- **What:**
  - When the runner launches a local GPU eval / native / traces node, it hands the ready nodes that no free GPU takes this tick to the least-loaded process launched now with the same `arm_signature` (kind, pair, arm, model, backend, GPU count). It marks their ledger rows `running` with that pid.
  - `run_step` runs its own node, then each of its rows in priority order, on the arm it already loaded. `EvalBody.loaded` keeps `(ArmId, SpeedConfig) → Loaded` and adds a generator when a choice-loaded arm meets a generate eval. Each node is marked `done` as it finishes, so its score launches at once.
  - A failing node is reported (traceback in the log) and the next one runs, after the held arm is released.
  - On exit the runner treats each unfinished node as a failure of that node: it is retried on its own, and an OOM exit code halves its "auto" knobs.
  - A restarted runner adopts the whole process (the first row becomes the owner, the rest its batch).
  - Parallelism is unchanged: only nodes that would otherwise wait for a GPU join a process.
  - Within one process, this saves per node: imports (about 2 s), both model loads and the map load (about 12 s), and the compile / CUDA-graph warm-up (about 8 s per shape warm, 30 s cold).
- **Runner wake-up:** the runner also wakes as soon as a child exits (`_wait`, polled every 0.1 s) instead of sleeping the fixed 5 s tick.
- **Files:** `kvt/pipeline/runner.py` (`arm_signature`, `_batches`, `_launch`, `_poll`, `_exited`, `_adopt`, `_wait`), `kvt/pipeline/steps.py` (`run_step`, `EvalBody.loaded`, `release_arm`), `tests/pipeline/fake_step.py` (runs its batch like `kvt step`), `tests/guards/constants_allowlist.py` (`EXIT_POLL_S`).
- **Why exact:** the same code runs on the same weights. A row depends only on its item, seed and logits, and `test_streams_independent_of_slots_and_order` covers slot count and order.
- **CPU equivalence tests:**
  - `test_batched_step_process_writes_the_same_rows`: two native evals of one model (choice + generate) in one `kvt step` load the model once and write exactly the rows that two separate processes write.
  - `test_runner_batches_one_arm_in_one_process`:
    - 3 evals share one pid;
    - a crashing member is retried alone;
    - a fit never batches;
    - a dependent score starts before the batch process ends.
  - `test_restarted_runner_adopts_a_batch`.
  - `test_runner_launches_dependent_on_exit`: with a 30 s tick, 3 chained steps finish in under 20 s.
- **Expected gain:**
  - 20 mapped screen evals on one H200: about 19 × 22 s ≈ 7 min per iteration.
  - The scores (CPU) overlap the remaining evals instead of waiting for them.
  - The tick wake-up saves about 2.5 s per launch, about 2 min per iteration.
- **Caveat:** `kvt stop --pause` on one member kills its whole process; the other members are retried.
- **Measured:** TBD.

**Not done:**
- Scout #3 (cache the teacher's final hidden states instead of its logits) is in the stage-2 / models areas.
- Scout #5 (held-out NRMSE from select-doc moments) is in the methods area.
- The step-0 held-out KL cache is in `kl_distill`.
- A stage-2 example cache would save about 15 s once per fit.

**Interface requests** (`scratchpads/cleanup/ifc_R2-iteration-r2.md`):
1. `kvt perf --stage loop` in `cli.py`.
2. `functools.cache` for `registry.load_tokenizer`. The adapters and `answers.plan_header` still reload it (1.3 s each).
3. A 20× faster `tokenizer_fingerprint`.
4. `stage1_key` in `keys.py`.

**Tests:** the whole suite on the pod: **1234 passed, 65 skipped, 5 xfailed**, 0 failed (5 min 21 s).

**Net lines:** kvt +295 (fit +88, pipeline/dag +36, runner +69, steps +55, perf +47); tests +313 (`iteration_r2_test.py` 297, `fake_step.py` +16).

**How to measure:**
- **Fixed CPU costs:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage loop` on a pod with the data pins restored. Until the `cli.py` choice lands, use `python -c 'import json; from kvt.perf import perf; print(json.dumps(perf("qwen3-1.7b__qwen3-8b", "loop", n=0), indent=1))'`. It reports:
  - `plan_s` vs `nodes_s`;
  - `fit_inputs_first_s` (cold in a new tree: the doc set is selected and written);
  - `select_docs_uncached_s` (the old per-node cost);
  - `fit_inputs_new_process_s` (hot doc-set file);
  - `fit_inputs_memo_s`;
  - `reconcile_s` (`done()` of every node).

  Expect `fit_inputs_new_process_s` ≪ `select_docs_uncached_s`, `fit_inputs_memo_s` ≈ 0 and `nodes_s` ≪ `plan_s`.
- **The whole loop:** on a pipeline with only the 8B pair's `sup1k` job:
  1. Run `kvt run` once.
  2. Change `stage2.optim.lr` in the pair's override and run `kvt run --replan`.
  3. Read `runs/<p>/events.<pod>.jsonl`: the fit log should say "stage 1 restored", the eval "start" events should carry `"with"` (batched), and the wall time is from the runner start to the plot.

## Pre-round 3 fixes (PRE-r3, 2026-10-21): launch blockers and round-2 interface requests

No speed numbers change here except the refill sizing; whole suite on the pod 1248 passed, 61 skipped, 4 xfailed.
- **Launch:** parity is no longer a DAG node (by-hand `kvt.gen.parity`); `kvt restore --pipeline P` restores all of `data/` first; claims are per pipeline (`<durable>/WRITERS/<p>.json` with the plan's output keys; overlapping running pipelines are refused; released at runner exit), so ladder / mistral / glm run at once on three pods; `kvt run --plan` ends with steps per kind and the paid steps; plot bars of migrated rows say " (LEGACY)" / " (part LEGACY)" (`"legacy"` in the JSON).
- **`kvt perf --stage loop`** in the CLI.
- **cuDNN-first SDPA** is `kvt.models.base.sdpa_first()`, entered by `GqaAdapter.forward` and `MlaDsaAdapter.forward` (the capture.py copy is gone, so MLA stage 1 keeps it). GPU check `tests/perf_eq/pre-r3_gpu_check.py`: causal GQA 4k and MLA (d 192/128) out + grads vs fp64 match the flash order to bf16 noise; a left-padded mask with fully masked pad queries gives other dq/dk/dv only when the pad rows carry a loss gradient (with no pad loss, as in training, they match).
- **Dead `SpeedConfig.train_batch` / `heldout_batch` / `eval_batch` deleted.**
- **`DecodeState.fill`** is in the protocol; `MlaDecodeState.fill` (one right-padded forward; rows read their own slot columns; `extend` = a one-row fill) and `FakeDecodeState.fill`; the engine's `getattr` / per-slot branch is gone. GLM-4.7-Flash on the H200 (bf16, max |diff| / max |ref| of the first-token logits vs native `prefill`): fresh prompts 0.005-0.034, tails after a 2000-token prefix 0.015-0.039, same argmax on all; the native-vs-native floor (prefix + tail forward vs one prefill) is 0.007-0.037; a further 25-token `extend` 0.063; `decode_selfcheck` 0.008. CPU test `test_mla_fill_equals_native_prefill` (fp32, 1e-4).
- **Directive 5:** `FILL_TOKENS` / `FILL_KEYS` are replaced by `fill_limits(adapter)`: `FILL_SHARE` (0.5) of the free memory at a refill (`placement.free_bytes`, smallest layer device), half for new-token activations (`CacheSpec.bytes_per_token` each) and half for the per-row key windows (`KEY_COPIES` = 4 copies of one layer's KV per key), new tokens capped at the model's `prefill_chunk`. Not re-timed.

## Round 3

### Results (measurer, `docs/perf_logs/perf_r3.json` + `perf_r3_nu.json`, H200 dev pod, GPU idle, 2026-10-21 17:12 UTC)

`kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage all --n 4`, ONE run in a fresh `KVT_HOT`, so the Inductor / Triton cache on hot disk was empty (every first compile is inside the numbers). "Round 2" is the round-2 `--n 4` row (`perf_r2_warm.json`). **The perf harness changed after round 2** (stage 2 now draws prompts up to `prompt_cap` with the recipe's 1024 continuation rows; answers use the recipe's cap, 1024 on this pair): the round-2 CODE on today's harness, timed by the skeptic (`git archive HEAD`, n = 8, GPU idle), is given in brackets.

| stage | old baseline | round 2 [r2 code, today's harness] | round 3 | vs old |
|---|---|---|---|---|
| Stage 1 capture + moments, per 32k doc | 3.1 s | 2.27 s [2.15 s] | **2.30 s** cold compile; **2.11 s** warm (nu run) | 1.35× / 1.47× |
| Stage 1 solve + select (1 select doc) | 13.4 s | 10.07 s [11.7 s, n = 8] | **8.07 s** | 1.66× |
| Stage 2 train step (eff_batch 8) | 5.70 s | 3.88 s (old harness) [6.31 s] | **5.18 s** steady (steps 4-6; 6.31 s mean incl. the cold grad-mode compile) | 1.10× |
| Held-out check (100 docs) | 26.0 s | 9.1 s [11.1 s] | **6.7 s** (0.067 s/example) | 3.88× |
| Answers (8B) | 520 tok/s (64 rows, cap 1024) | 439 tok/s (4 rows, cap 4096) [916 tok/s warm, 8 rows] | **278 tok/s** (4 rows, cap 1024, cold process) | 0.53× (4 rows vs 64; skeptic warm n = 32: 2245 tok/s = 4.3×) |
| Choice eval | 0.091 s/item | 0.135 s/item [0.078 warm] | **0.93 s/item** cold (3.7 s / 4 items) | 0.10× cold (REGRESSION, first call per process); warm 0.050 s/item = 1.8× |
| Generate decode | 1463 tok/s (32 items) | 232 tok/s (4 items) | **312 tok/s** (4 items) | 0.21× (items differ; skeptic n = 32 warm 2245 tok/s = 1.53×) |
| Iteration: nu sweep, 3 nus (2, 4, 8), 1 select doc | 3 fits, each reloading 26-28 GiB of moments | 3 × (solve + held-out) ≈ 17.7 s from the moments in memory | **11.9 s** `sweep_s` | ≥ 1.5× (3.3× at 8 select docs, 4 nus: 160.6 → 48.5 s) |

- Peak memory: stage 1 61.7 GiB (unchanged), stage 2 52.1 → 46.0 GiB, answers / generate 26 → 122.6 GiB: the paged KV pool takes `FREE_FRACTION` 0.9 of free memory per call (by design; `LocalGenerator.close` now returns it, fix 5 below).
- Cold vs warm: the fused element-wise compile costs about 1.4 s per process with an empty compile cache (about 0.35 s/doc at n = 4); the choice eval's first call pays the Triton decode / paged-fill compile (about 1-3 s). Both are once per process, and once per pod with the hot-disk compile cache (iteration item 4).
- Fused decode fix (fix 2), timed with the skeptic's decode script (`/tmp/skeptic_r3/dec.py` on the lead VM, 256 / 256 / 128 new tokens), warm ms/step at 1 / 8 / 64 rows: GLM-4.7-Flash 95.9 / 98.2 / 107.6 (fused, before) → **77.5 / 83.0 / 87.3** (round-2 HEAD 74.2 / 76.1 / 84.8); Qwen3-8B graphed decode unchanged at 5.82 / 6.15 / 10.5.

### Measurer fixes (attacks acted on)
1. **BROKEN, fixed:** `kl_distill.step0_key` now hashes each held-out example's `source_ids` (the tokens the source prefills) and the format is `kvt-step0-kl-v2`, so a `pair_shuffle = "cross_doc"` null-map run no longer reads the normal run's step-0 KL. Test: `attack_r3_cpu_test.py::test_step0_key_changes_with_the_source_prefix` (passes).
2. **REGRESSION, fixed:** `kvt.models.fuse.eager()` scope; the fused closures and the RoPE wrapper run the original eager code inside it, and `PaddedEngine._decode` enters it for every non-graphed step (MLA, MoE `graphs=False`, multi-GPU). Graphed decode and every prefill keep fusion. Test: `tests/perf_eq/measurer_r3_gpu_test.py` (under `eager()` every fused module and RoPE equals its original forward bitwise; the scope is restored after an exception).
3. **Teacher memo cap:** `fit._teacher` sizes `need_bytes` from the output head's in-features (hidden size), not the vocabulary (was 37× too large on the 8B).
4. **Example cache code key:** `EXAMPLES_CODE` adds `kvt.fit` (`_build_stage2_data`) and `kvt.store.rowlog` (answer-row parsing).
5. **KV pool after a call:** `LocalGenerator.close` always runs `gc.collect()` + `empty_cache()` when its engine was live (the `owns` flag is gone), so a closed generator gives the pool back to the device.
6. **Docs:** stage-1 item 2's gain is on the `stats` step (sync 23.5 s → about 7.1 s on the critical path) and on each moments hit of a fit (about −12 s overlapped read); `fit()`'s `wait=False` capture runs only in the nu sweep. The stale "select-moments cache" comment at `fit.py` `join_writes()` is fixed.
- **Not fixed (not small):** the nu sweep keeps every candidate map on the GPU at once (76 GiB at 4 nus; a long nu list or GLM with two `auto` slots can OOM a smaller GPU): split the candidates into groups that fit free memory. The cold first choice call (+1-3 s per process). `AUTO_MAX_SLOTS = 128` and `DEVICE_RESERVE` (4 GiB) are still fixed constants.

### Per change: BEFORE / AFTER / MEASURED SPEEDUP

**S1-1 fused element-wise ops** (`kvt/models/fuse.py`, `gqa.py`, `mla_dsa.py`, `kvt/engine/padded.py`; tests `stage1_r3_gpu_check.py`, `attack_r3_gpu_test.py::test_fused_forward_is_repeatable_and_close_to_eager`, `measurer_r3_gpu_test.py`)
- BEFORE: eager RMSNorm (fp32 round trip), RoPE `rotate_half` copies and `silu(gate) * up` as separate kernels in every forward.
- AFTER: those pieces compiled once per process (`torch.compile(dynamic=True)`) on CUDA, eager on CPU and inside non-graphed decode steps.
- MEASURED SPEEDUP: 32k prefill 8B 1.48 → 1.28 s (1.16×), 1.7B 0.48 → 0.38 s (1.26×); stage-1 capture + moments 2.15 → 1.94 s/doc (1.11×, n = 8 skeptic) [this run 2.30 cold / 2.11 warm]; real-mix packed stage-2 step 1243 → 1033 ms (1.20×); GLM eager decode 1.24× slower before fix 2, 77.5 vs 78.8 ms/step without fusion after it.

**S1-2 background stats write, cached file read while the models load** (`kvt/stats/capture.py`, `kvt/stats/moments.py`, `kvt/fit.py`; test `tests/perf_eq/stage1_r3_*`)
- BEFORE: the 28 GiB stats file written synchronously (23.5 s) on the critical path; a cached file parsed after the models loaded.
- AFTER: snapshot into the reused pinned checkpoint buffer (0.54 s) + background write (6.6 s); the file is read on a thread while the models load.
- MEASURED SPEEDUP: `stats` step about 23.5 → 7.1 s on its critical path (3.3×); cached load 20.7 → 3.6 s after the pre-read (−12 s per moments hit). Not inside `kvt perf` (no stats file write / hit there).

**S1-3 map digests once** (`kvt/fit.py`, `kvt/methods/nrmse.py`, `kvt/methods/select_k.py`; test `tests/stage1`, breaker review)
- BEFORE: `SlotMap.digest()` (4.2 s, 2.25 GiB through sha256) computed four times per fit, on the critical path.
- AFTER: once per fit, hashed from host copies on a thread while the held-out docs prefill.
- MEASURED SPEEDUP: solve + select 10.07 → **8.07 s** (1.25×, n = 4, with S1-1); skeptic n = 8: 11.7 → 8.47 s (1.38×), about −2.8 s from the digests alone.

**S2-1 teacher memo of final hidden states, GPU + hot disk** (`kvt/train/teacher.py`, `kvt/train/base.py`, `kvt/train/batching.py`, `kvt/config/keys.py`; test `tests/perf_eq/stage2_r3_teacher_test.py`)
- BEFORE: memo of logits (297 MB per 1024-row example) in a pinned host tier; train teachers recomputed by every fit.
- AFTER: [c, d] bf16 hidden rows (8 MB) on the device and on `_hot/teacher/`; logits recomputed by one head GEMM per visit (`torch.equal`).
- MEASURED SPEEDUP: inside the held-out 11.1 → 6.7 s and step numbers; the cross-fit gain (about −173 s per refit) is not exercised by `kvt perf` (memo disk off).

**S2-2 fused bf16 map product, one autograd group per slot** (`kvt/maps/trainable.py`, `adapters.py`, `bridge.py`; test `tests/perf_eq/stage2_r3_map_test.py`)
- BEFORE: per-map fp32 centered copies, a cat of the source features, a checkpointed residual, about 2,000 kernels per example.
- AFTER: one split bf16 `[hi | lo]` GEMM per map on strided source views, adapter-only backward, about 200 kernels per example.
- MEASURED SPEEDUP: map fwd + bwd 107 → 48 ms at 7.5k (2.2×), 46 → 14.6 ms at 146 tokens (3.2×).

**S2-3 short examples packed into one forward (flash varlen)** (`kvt/train/batching.py`, `kvt/methods/kl_distill.py`, `kvt/maps/bridge.py`, `kvt/models/gqa.py`; tests `stage2_r3_pack_test.py`, `attack_r3_gpu_test.py`)
- BEFORE: one example per source prefill, map and student forward.
- AFTER: first-fit packs within `pack_bytes` (from free memory), one forward per pack with per-segment attention.
- MEASURED SPEEDUP: real-mix step 1251 → 1033 ms (1.21×), held-out 736 → 604 ms (1.22×); `kvt perf` stage 2 (all four stage-2 items + S1-1): 6.31 → **5.18 s/step** (1.22×), held-out 0.111 → **0.067 s/example** (1.66×).

**S2-4 step-0 held-out KL on hot disk; held-out source slots on the GPU** (`kvt/methods/kl_distill.py`, `kvt/train/loop.py`, `kvt/train/batching.py`; tests `test_step0_kl_cache`, `attack_r3_cpu_test.py::test_step0_key_changes_with_the_source_prefix`)
- BEFORE: every fit recomputed the step-0 check; held-out source cache 0.10 of free memory.
- AFTER: step-0 KL keyed by `step0_key` (now including `source_ids`) and read back; source cache 0.35 of free memory.
- MEASURED SPEEDUP: not isolated (the step-0 check, about −11 s per stage-2-knob iteration, is served only on a repeat in the same `KVT_HOT`); held-out re-prefills gone (about −3 s per check).

**G1 paged KV pool + split-KV Triton decode kernel** (`kvt/models/gqa_decode.py`, `kvt/models/paged.py`, `kvt/engine/padded.py`; tests `attack_r3_gpu_test.py`, `tests/gen`)
- BEFORE: fixed-capacity buckets per length, flex decode, a compile per decode shape (8-30 s cold).
- AFTER: pages follow each row's tokens, one state per call, shared document prefixes, preempt-and-replay when memory runs out.
- MEASURED SPEEDUP: attention 128 slots × 2000 tokens 1.98 → 0.25 ms (7.9×); generate warm per token 1.26 → 1.11 ms (n = 8, 1.14×), 0.754 → 0.475 ms (n = 32, 1.59×); this run 232 → 312 tok/s (1.35×, 4 items).

**G2 whole step in one CUDA graph, fused q/k/v** (`kvt/engine/padded.py`, `kvt/models/gqa.py`; test `tests/gen`)
- BEFORE: Inductor-compiled decode ring (`kvt/engine/ring.py`), sampling outside the graph.
- AFTER: forward + sampling captured as one raw CUDA graph per width; `ring.py` deleted.
- MEASURED SPEEDUP: Qwen3-8B decode warm 6.65 / 7.24 / 13.7 → 5.75 / 6.15 / 10.5 ms/step (1 / 8 / 64 rows, 1.16-1.30×); cold 41 → 10.9 ms/step (3.8×).

**G3 one decode stream per arm** (`kvt/pipeline/steps.py`, `kvt/engine/padded.py`; test `tests/gen`, breaker review)
- BEFORE: one engine call per eval, out-of-budget retries as a second pass.
- AFTER: every generate eval of an arm in one call; retries join the stream as their first pass ends.
- MEASURED SPEEDUP: not measurable here (no data pins); 64 rows with long-tailed budgets 16.80 → 14.03 s (1.20×).

**G4 choice letters per document on shared prefix pages** (`kvt/evals/choice.py`, `kvt/engine/padded.py`; test `gen-eval_r1_choice_test.py`)
- BEFORE: one forward per question batch, the document prefilled per question group.
- AFTER: all questions of a document through one forward on the shared prefix pages.
- MEASURED SPEEDUP: warm 0.078 → 0.050 s/item (1.56×); cold first call per process 0.135 → 0.93 s/item in this run (REGRESSION, paid once per process).

**G5 shared-prefix (cascade) decode attention** (`kvt/models/gqa_decode.py`; test `attack_r3_gpu_test.py` cascade on/off/full forward)
- BEFORE: each question re-read its document's KV every step.
- AFTER: a document's prefix read once per step for all its questions, when the saved reads exceed 4× the device's L2.
- MEASURED SPEEDUP: kernel 13 docs × 10 questions at 7k tokens 0.56 → 0.28 ms/layer (2.0×); engine 8.90 → 6.18 s (1.44×); 64 questions on 8 docs 2.74 → 1.76 s (1.56×).

**I1 one-command nu sweep** (`kvt/methods/reldepth_ridge.py`, `kvt/fit.py`, `kvt/cli.py`, `kvt/perf.py`; test `tests/perf_eq/iteration_r3_nu_sweep_test.py`)
- BEFORE: one full fit per nu (moments reload, solve, NRMSE pass, separate NLL pass).
- AFTER: one moments read, every nu solved, one held-out pass (2 prefills per select doc) scoring all candidates; each nu's base map saved as its stage-1 resume unit.
- MEASURED SPEEDUP: `kvt perf --stage nu --nu 2,4,8 --n 4`: 11.9 s vs about 17.7 s (≥ 1.5×, before the 26-28 GiB moments reload per nu the old way also paid); GPU check at 8 select docs, 4 nus: 160.6 → 48.5 s (3.3×).

**I2 stage-2 examples cached by content; I3 tokenizer fingerprint memo; I4 compile cache on hot disk** (`kvt/fit.py`, `kvt/pipeline/dag.py`, `kvt/cli.py`; tests `iteration_r3_cache_test.py`, `test_compile_cache_on_hot_disk`)
- BEFORE: examples re-tokenized and re-hashed per fit (sha alone 3.76 s); tokenizers fingerprinted per pair per `kvt run` (1.8 s each); compile cache in `/tmp`.
- AFTER: `_hot/tokcache/examples-<key>.npz` (read 0.37 s), `fingerprint-<key>.json` (0.0 s), `TORCHINDUCTOR_CACHE_DIR=<hot>/_hot/inductor`.
- MEASURED SPEEDUP: CPU micro-benchmarks only: examples about 3.4 s+ per fit (10×+ on the sha), plan check about −3.5 s per Qwen pair; compile cache now about 1-3 s per cold process (no per-shape decode compiles any more).

### Suite (pod, 2026-10-21 ~17:40 UTC, after the measurer fixes)
1343 passed, 7 failed, 67 skipped, 4 xfailed (counted from the progress characters). After fixing the measurer's own new GPU test, the round-3 areas (`tests/perf_eq/attack_r3_*`, `measurer_r3_gpu_test.py`, `tests/gen`, `iteration_r3_cache_test.py`) are green. The 6 remaining failures are not round-3 perf changes and are in files of another agent's work in progress: `kvt/data/pool.py` (untracked, new) trips `test_no_hidden_constants`, `test_no_model_names_outside_models` and `test_no_old_code_imports`, and the edited eval suites / answer caps in `configs/` (`core13`, `screen6`, `answers_cap` 1024 on qwen3-1.7b__qwen3-8b) trip `tests/config/test_presets.py::{test_eval_registry, test_eval_selections_are_what_ran, test_answer_caps}`.

### Stage 2 (stage2-r3: teacher memo, map, packing, step-0 cache)

Timed with `tests/perf_eq/stage2_r3_gpu_check.py` on the H200 pod, GPU idle. Real Qwen3 1.7B -> 8B, a 2-doc stage-1 base, 1024-row continuations, memo hit. The prefix lengths are the self-study family medians. BEFORE = the same tree with the round-2 stage-2 files (`kvt/train/*`, `kl_distill.py`, `maps/{trainable,bridge,adapters}.py`, the old `teacher_key`), so the stage-1 fused-compile change of this round (`kvt/models/fuse.py`) is in both.

| per example, ms | 7.5k prefix | 5.7k | 1.5k | 146 |
|---|---|---|---|---|
| map fwd + bwd | 107 -> **48** | 83 -> **38** | 46 -> **14** | 46 -> **14** |
| train loss fwd + bwd (one example per forward) | 357 -> **297** | 302 -> **257** | 248 -> **214** | 250 -> **214** |
| held-out example | 113 -> **89** | 96 -> **75** | 56 -> **48** | 51 -> **46** |

One 8-example step at the real family mix (7.5k, 5.7k, 1.5k, 146, 80, 146, 1.5k, 80; packs `[0] [1,2] [3,4,5] [6,7]`), new code, one example per forward vs packed: step **1260 -> 987 ms** (-22%), its held-out check **739 -> 580 ms** (-22%).

**1. Teacher memo of final hidden states, on the device and on hot disk, for train and held-out examples.**
- **What:** a memo entry is the receiver's final hidden states at every continuation row ([c, d] bf16: 8 MB per 1024-row example on the 8B, vs 297 MB of logits). It is captured by a pre-hook on the output embedding, so the forward is unchanged. Each visit applies the output embedding to the supervised rows only (one [rows, d] x [d, V] GEMM, about 2 ms), then takes the top-K when the loss uses it. Every put is kept on the training device (budget `teacher_memo_gpu_gb`, or `teacher_memo_gb` when training on CPU) and written once to `_hot/teacher/<receiver>/<key>.safetensors` on a writer thread. That covers train teachers too, so every later fit of the same receiver on the same data pays no teacher pass: about -173 s per fit, and it is shared across source models of one receiver. `teacher_key` = format + receiver identity + example id + its prefix / continuation tokens; top-K and loss rows left the key, so one entry serves exact, top-K and any mask. `kl_distill` memoises every train teacher. The first teacher forward checks that the output embedding of the hidden rows equals the forward's logits (it raises for a receiver with a logit transform). Deleted: `PinnedArena`, the pinned host tier, the side-stream copies, `memo_budgets`.
- **Files:** `kvt/train/teacher.py`, `kvt/train/base.py` (`TeacherMemo` stores hidden states), `kvt/train/batching.py` (`output_head`, `logits`, `teacher_hidden`, `_teacher_pack`), `kvt/methods/kl_distill.py`, `kvt/config/keys.py` (`teacher_key`).
- **Why exact:** the same bf16 rows go through the same output-embedding GEMM the forward applies. On the pod, memo-hit logits are `torch.equal` to the forward's own logits (max abs diff 0.0).
- **Test:** `tests/perf_eq/stage2_r3_teacher_test.py`:
  - memory, disk and miss give `torch.equal` logits and top-K vs the forward, GQA and MLA, with partial masks;
  - one key per tokens;
  - `tests/stage2/test_teacher.py` (rewritten), `tests/stage2/test_batching.py`.
- **Expected gain:** -173 s on every fit after the first one on the same (receiver, data). In-run hits no longer copy 297 MB from the host (about -1 s per check), and up to ~30 GB of GPU memory is freed for item 3.
- **Measured:** TBD (`kvt perf` builds a fresh memo with disk off, so it cannot show the cross-fit gain).

**2. The map as one fused bf16 product per map, maps grouped into one autograd function per slot.**
- **What:**
  - `x @ [W0 | P]` (P = lowrank A, mlp U, full W) runs as ONE tensor-core GEMM of the bf16 source features against a split bf16 `[hi | lo]` buffer, with fp32 accumulation.
  - The source features are never copied: `bridge.source_slots` stacks each slot's layers into one buffer (`bridge.stacked`), and a band is a strided view of it. W0's rows are permuted once into ascending layer order, because reldepth bands are nearest-first.
  - Centering is linear (`x @ M - x_mean @ M`), so there is no fp32 copy of x.
  - Backward computes `dP = x^T @ dz` only, with `dz` in three bf16 parts (about fp32 accuracy). It saves only the source views.
  - All maps of one slot run in one `_GroupProduct`: per map only its two GEMMs. The P split, the centering, the residual (batched GEMMs) and the means run once per group, so the host issues about 200 kernels per example instead of about 2,000.
  - Deleted: the per-map checkpointed residual, the fp32 `_centered` copies, the per-map `_inputs` cat, the fp32 W0 device copies, `_blocked`.
- **Files:** `kvt/maps/trainable.py`, `kvt/maps/adapters.py` (adapters now expose `proj` + `residual(z)` on a map group), `kvt/maps/bridge.py`.
- **Why exact:** the same products in another summation order. On the pod, real-map outputs vs float64 are 1.45e-5 relative and adapter grads 1.7e-4.
- **Test:** `tests/perf_eq/stage2_r3_map_test.py`:
  - outputs and every parameter grad vs a float64 map, for lowrank / mlp / full x GQA / MLA x uncentered / centered / per-head means (with `train_means`), on stacked, unstacked and nearest-first bands;
  - a stacked band is one strided view (no copy);
  - the split at d_in 8192 with a large shared mean.
  - The round-2 golden `stage2_r2_unpadded_test.py` still passes at 1e-5.
- **Measured:** map fwd + bwd 107 -> 48 ms (7.5k), 46 -> 14 ms (146); train example 357 -> 297 ms (7.5k), 250 -> 214 ms (146) (table above).

**3. Short examples packed into one forward (source prefill, map, student), flash varlen.**
- **What:**
  - `PairObjective.packs` groups a step's examples (and the held-out set) first fit while their estimated bytes (`example_bytes`) stay within `Stage2Speed.pack_bytes`. That bound is the per-forward bound the recompute rule already uses (`GPU_SHARE * free / RECOMPUTE_MARGIN`), so it is sized from free memory and is 0 with recompute.
  - A pack runs as ONE packed source prefill (`bridge.packed_source_slots`), ONE map application, ONE `from_slots` and ONE student forward. The keys are laid out `[prefix_1, cont_1, prefix_2, ...]` (`GqaAdapter.pack_prefix` / `PackedPrefixLayer`), and the logits are kept only at the supervised rows.
  - The loss is the per-example losses (`StudentOut.example`), with one backward per pack.
  - `GqaAdapter.pack` makes the attention of every forward inside it per segment: `torch.ops.aten._flash_attention_forward` varlen with grouped KV heads on CUDA (lower-right causal per segment), and one `_causal_attention` call per segment elsewhere (CPU, non-flash dtypes or head dims).
  - Adapters without `pack` (MLA), traced (per-layer) terms and recompute run one example per forward.
- **Files:** `kvt/train/batching.py`, `kvt/methods/kl_distill.py` (one backward per pack), `kvt/maps/bridge.py`, `kvt/models/gqa.py` (`_Packing`, `_packed_attention`, `PackedPrefixLayer`, `GqaAdapter.pack` / `pack_prefix`).
- **Why exact:** each example attends to exactly its own keys. The loss is the same weighted sum. On the pod (conditioned 16-doc base, the 8-example mix):
  - packed vs one-at-a-time: loss 2.1%, grad median 2.3%, held-out max 4.9%;
  - the per-example path with its attention on flash instead of cuDNN-first: 2.2%, 3.0%, 4.9%.
  - So packing is at the bf16 kernel-swap floor (this random-token base amplifies bf16 noise).
  - The varlen kernel alone vs per-segment fp32 SDPA: out 1.7e-3, grads 3e-3 (bf16).
- **Test:** `tests/perf_eq/stage2_r3_pack_test.py` (tiny fp32 Qwen3, CPU fallback):
  - packed source slots == each sequence alone;
  - packed losses, grads and held-out KLs (train and eval path) == one example per forward at 1e-5, for lowrank / mlp, top-K and reverse KL, partial masks;
  - first-fit packing respects the budget and is off with recompute.
- **Measured:** step at the real mix 1260 -> 987 ms, held-out 739 -> 580 ms (above). `kvt perf --stage stage2` draws prompts of 1/4 .. 1 x `prompt_cap` (no short prompts), so it shows little of this.

**4. Step-0 held-out KL on hot disk; all held-out source slots on the GPU.**
- **What:**
  - The untrained adapter is exactly the base map (B = 0 / V = 0 give a zero residual; full W = W0). So the step-0 check is keyed by `kl_distill.step0_key` (base digest, held-out examples, check path, adapter config, top-K, both model identities, globals `stage2`) and stored at `_hot/teacher/<receiver>/step0-<key>.json` (with `heldout_teacher_disk`). A run that changes only lr / steps / loss weights / stopper reads it. `train_loop` takes `heldout_kl0`.
  - The auto held-out source cache is `SRC_CACHE_SHARE` = 0.35 of free memory (was 0.10; the memo no longer holds logits), so all ~35 GB of real held-out slots stay on the GPU on an H200.
- **Files:** `kvt/methods/kl_distill.py`, `kvt/train/loop.py`, `kvt/train/batching.py`.
- **Why exact:** the same deterministic forwards; the frozen source.
- **Test:** `test_step0_kl_cache`: a second run and a run with another lr read the file, with the same curve as the recomputing run; disk off recomputes.
- **Expected gain:** about -11 s per stage-2-knob iteration, and about -3 s per check (about -125 s per real fit) from no held-out re-prefills.
- **Measured:** TBD.

**`kvt perf --stage stage2 --n 8`** (16 train / 8 held-out examples, prompts of 1/4 .. 1 x `prompt_cap`, 6 steps; H200 pod, 2026-10-21):
- At session start (round-2 stage-2 code, before this round's other changes): 6.48 s/step, held-out 0.111 s/example (11.1 s at n = 100).
- After, GPU idle at launch: **5.54 s/step**, held-out **0.081 s/example (8.1 s at n = 100)**; `recompute` off, `pack_bytes` 31 GB, peak 48.6 GiB.
- The A/B tree (round-2 stage-2 files on today's tree) ran while another process held GPU memory (both runs fell back to recompute), so it is not comparable: 7.18 vs 6.95 s/step, held-out 0.129 vs 0.082 s/example.
- On a repeated run in the same `KVT_HOT`, `kvt perf`'s step-0 check is served by the step-0 cache (item 4). Its first timed check also includes the held-out teacher misses, because `kvt perf` turns the memo's disk off.
- Auto knobs now size from `available_bytes` (free + allocator-cached), so a stage-1 pass earlier in the same process (as in `kvt perf`) no longer forces recompute.

**Note for the stage-1 owner (`kvt/models/fuse.py`), measured on the same tree with and without `fuse_elementwise`:**
- short examples (146-token prefix), train fwd + bwd: 176 ms without, 215 ms with (+22%; host-bound, per-call compiled overhead);
- 7.5k: 340 ms without, 297 ms with;
- held-out and teacher / source prefills are faster with it.

**How to measure:**
- `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage stage2 --n 8` (s/step and the held-out check; items 2 and 3 for the long prompts it draws).
- `tests/perf_eq/stage2_r3_gpu_check.py` for the per-length table and the real-mix step (packing).
- The memo / step-0 gains appear on a second `kvt fit` of the same pair and data (teachers and step 0 from `_hot/teacher`).

### Stage 1 (stage1-r3: fused prefill ops, background stats write, digests)

Sanity numbers from the shared H200 dev pod (other agents' jobs ran at times, so `kvt perf` repeats spread by up to
0.5 s/doc; the micro-benchmarks below are steadier). Raw lines: `tests/perf_eq/stage1_r3_gpu_check.py`.

**1. Fused element-wise ops in every CUDA forward.**
- **What:** `kvt/models/fuse.py` `fuse_elementwise(model)`, called at the end of `GqaAdapter.from_model` and
  `MlaDsaAdapter.load`. On CUDA models it compiles, with `torch.compile(dynamic=True)` once per original function per
  process, every `*RMSNorm` module (layer norms, Qwen3 `q_norm` / `k_norm`, final norm, MLA latent norms), every
  `*MLP` module (dense MLPs and MoE shared experts; routed `*Experts` stay eager; modules with FP8 weights stay
  eager) and the modeling module's `apply_rotary_pos_emb` / `apply_rotary_pos_emb_interleave` (a wrapper takes the
  compiled path for CUDA tensors only). CPU models are untouched. Whole decoder layers are not compiled (measured
  slower). A module's `forward` is a closure that passes the module explicitly: the decode ring's
  `torch.compile(fullgraph=True)` traces through it (a compiled function bound as a method failed to trace). The
  recompile limit is raised to 8 per visible GPU (graphs are keyed on device and grad mode).
- **Files:** `kvt/models/fuse.py` (new, 77 lines), `kvt/models/gqa.py` (+3), `kvt/models/mla_dsa.py` (+3).
- **Why exact:** the same float32 / bf16 ops in the same order, fused. Against the same model in float32 (4k tokens of
  real text), the fused model is no further than eager:

  | model | eager k / v / logits rel. error | fused k / v / logits rel. error |
  |---|---|---|
  | Qwen3 1.7B | 0.0115 / 0.0217 / 0.0169 | 0.0092 / 0.0169 / 0.0135 |
  | Qwen3 8B | 0.0134 / 0.0227 / 0.0157 | 0.0123 / 0.0214 / 0.0167 |
  | ERNIE 0.3B | 0.0064 / 0.0138 / 0.0155 | 0.0062 / 0.0132 / 0.0135 |
  | Ministral 3B | 0.0138 / 0.0238 / 0.0072 | 0.0128 / 0.0223 / 0.0069 |

  Stage-2 path (train-mode receiver over a grad-carrying frozen prefix, 1.7B): prefix-gradient rel. error vs float32
  0.0548 eager, 0.0448 fused. GLM-4.7-Flash (no float32 copy fits): fused vs eager logits 0.135, latent max 0.194,
  against a floor of 0.087 / 0.174 for the same eager prefill run in 512-token chunks (exact math; MoE routing
  amplifies any rounding change). Graphed decode (`gen-eval_r1_gpu_check.py`, round-2 decode code): closeness and
  argmax agreement unchanged, step times as in round 1. `kvt smoke --model` passes for qwen3-1.7b / 8b and
  ministral-3b (KL 3e-4 / 1e-4 / 6e-5, greedy agreement 1.0).
- **Equivalence test:** GPU: `stage1_r3_gpu_check.py fuse grad mla`; CPU: `stage1_r3_test.py`
  `test_fusion_leaves_cpu_models_eager`. The CPU suites cover the eager path unchanged.
- **Measured:** see the round-4 results and per-change lines above. **Sanity:** `doc_slots` per 32k doc 1.7B 0.486 -> **0.388 s**, 8B 1.492 -> **1.288 s**; GLM-4.7-Flash 8k
  0.556 -> 0.536 s (MoE-bound, no gain). The 8B fused prefill is now attention 541 ms (42.5%, cuDNN at about 585
  TFLOPS), GEMMs 623 ms (49%, about 730 TFLOPS) and element-wise work 110 ms (9%; was 26%). First fused forward of a
  process: 1.0 s (1.7B) / 0.6 s (8B) with a warm Inductor cache. `kvt perf --stage stage1 --n 8` (no-fusion copy of the
  same tree, back to back): capture + moments 2.15 -> **1.91 s/doc** (1.93-1.94 on later runs). `kvt perf --stage
  stage2 --n 8`: 5.74 -> 5.52 s/step, held-out 0.091 -> 0.081 s/example, peak 52.1 -> 48.6 GiB.
- **Open:** gen-eval's round-3 paged decode (`kvt/models/gqa_decode.py`, `paged.py`) was not GPU-checked with the
  fused modules here (its CPU tests pass).

**2. The durable stats file is written in the background; a cached file is read while the models load.**
- **What:** `capture_moments(..., save=fn)` hands the durable write to the one stage-1 background writer
  (`kvt.stats.capture.write_behind`, one thread, writes in order) with a host snapshot taken in the reused pinned
  checkpoint buffer (`kvt.stats.moments.with_tensors`); `kvt.fit.moments(..., wait=False)` returns at once and `fit()`
  joins (`join_writes`, a failed write raises) before it writes the map record. `fit.moments` called with the default
  `wait=True` (the `stats` step) behaves as before. On a hit, `fit.moments` reads the file on a thread while the models
  load, then parses it onto the moments device (`load_moments(..., data=)`). A crash in the moment loop now waits for the
  checkpoint already handed to the writer.
- **Files:** `kvt/stats/capture.py`, `kvt/stats/moments.py`, `kvt/fit.py`.
- **Why exact:** byte copies; the snapshot is taken after the last `add`.
- **Equivalence test:** `stage1_r3_test.py`: the written host moments `torch.equal` the returned ones (and are a
  copy), a failed background write raises once at `join_writes`, a pre-read file loads equal to the path load.
  `stage1_r1_ckpt_test.py` still passes (checkpoint snapshots, crash resume, failed save).
- **Measured:** see the round-4 results and per-change lines above. **Sanity (28 GiB canonical geometry, `stage1_r3_gpu_check.py save`):** time on the critical path for the
  final save 24.5 s -> **0.55 s** (snapshot into the reused checkpoint buffer; 11.7 s when the run had no checkpoint
  yet, i.e. fewer than `moments_checkpoint_docs` docs); the write itself takes 7.4 s from pinned host memory, behind the
  solves. Cached load 24.9 s, of which the file read is about 21 s and is now hidden behind the ~12 s model load; the
  parse onto the GPU is 3.8 s. So about -24 s per fit that captures its own moments and about -12 s per moments hit.
  In the pipeline the `stats` step still waits for its own file; with same-process chaining (iteration) it can pass
  `wait=False` and join before the step reports done.

**3. Map digests: once per fit, hashed off the critical path in the held-out pass.**
- **What:** `SlotMap.digest()` (sha256 of fp32 bytes) of the canonical 72-layer map (2.25 GiB) takes **4.2 s** (sha256
  runs at about 0.7 GB/s on the pod). `fit()` hashed the base map 4 times; it now hashes it once (record, log, stage-2
  checkpoint fields and, without a stage 2, the final record reuse it). `heldout_pass` copies the maps to the host and
  hashes them on a thread while the docs are prefilled; it checkpoints from the first doc after the digests are in
  (and always after the last doc), and hands them to `select_k` (`Heldout.digest`), which no longer hashes each
  candidate twice more.
- **Files:** `kvt/fit.py`, `kvt/methods/nrmse.py`, `kvt/methods/select_k.py`.
- **Why exact:** the same digest values; the held-out sums are unchanged.
- **Equivalence test:** `tests/stage1` (resume after a crash still resumes from the doc-2 checkpoint, run 6 times;
  select_k records unchanged).
- **Measured:** see the round-4 results and per-change lines above. **Sanity (`kvt perf --stage stage1 --n 8`, 2 select docs):** held-out pass 8.1 -> **5.3 s**, solve +
  select 11.4 -> **8.5 s**. Per real fit: about -12 s in `fit()` and about -4 s per map in each held-out pass.
- **Interface request:** `scratchpads/cleanup/ifc_R3-stage1.md`: memoize `SlotMap.digest()` per object (and set it on
  `load` after the check): `SlotMap.save` still hashes the stage-1 map and the final map again (about 8 s per fit), and
  every eval process hashes the map in `load` (about 4 s each).

**Rejected after measuring (code reverted):**
- **Closed-form held-out NRMSE from cached select-doc moments (auditor stage-1 #2).** Tensor-core bf16 GEMMs accumulate
  long K with a magnitude-dependent truncation: a one-sign Gram measured -8.5e-6 relative at K = 4096, -1.25e-6 at 1024,
  -4.2e-7 at 512, -1.3e-7 at 256 (fp64 sums of the same products: 7e-13). The closed form `tr(W^T G W) - 2 tr(W^T C) +
  sum y^2` amplifies moment errors about 50x on the collinear band features of a ridge map. Measured on one real
  select doc and maps fit on 16 docs, err^2 vs float64: raw or mean-shifted moments at K = 4096: 2-5e-4 (the shift does
  not help: the bias is the accumulation, not the mean); shifted with hi/lo split and K = 512 tiles: 1.3-3.1e-5 at
  1.96 s/doc; K = 256 tiles: 0.5-1.3e-5 at 2.55 s/doc. The current direct pass: 4.4-4.6e-6 at 0.2 s/doc plus the
  prefills. A float-level select-moment cache therefore costs about 2.5 s/doc (vs 1.7 s for the prefills it would
  save), a 28 GiB file, and a ~20 s load: +80 s on the first fit and about -40 s per later fit. Not worth it.
  An exact alternative (int8 slices with int32 accumulation, Ozaki style) is possible but is a large numeric module.
  The same bias sits in the train moments' fp32 chunk partials (2048 rows at stride 16: about -3e-6 on correlated
  entries, the round-2 tolerance); it is far below the float32 solves' noise.
- **Band-factor reuse in the ridge solves (auditor #4).** Consecutive target layers rarely share an ORDERED band (the
  band is listed nearest-first, so the same layer set comes in another order), so the factor cache hit almost never
  (fit_layers 3.24 -> 3.12 s). The solve time is 18 ms per Cholesky target and 52 ms per LU-fallback target (8-doc
  moments in `perf` fall back often). Canonical-order factoring would change W bitwise for about 0.7 s per fit.

**How to measure:** on an idle GPU, `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage stage1 --n 8`
(`capture_moments_s_per_doc` includes the process's ~1.5 s of first-call compiles; `solve_and_select_s` includes the
held-out digests) and `--stage stage2 --n 8`. `kvt perf` does not time the final stats write or a moments hit: use
`.venv/bin/python tests/perf_eq/stage1_r3_gpu_check.py save` (and `fuse`, `grad`, `mla` for the closeness lines).

### Iteration loop (iteration-r3: stage-1 nu sweep, example cache, plan-check memo, compile cache)

Sanity numbers come from the shared H200 pod (other agents' jobs ran at times) and CPU micro-benchmarks
(`tests/perf_eq/iteration_r3_gpu_check.py`, `tests/perf_eq/iteration_r3_cpu_bench.py`). The pod has no data pins, so
nothing here ran on real docs or the real answer set.

**1. One-command stage-1 nu sweep (user request): `kvt fit --pair P --map M --stage1-only --nu 2,4,8,16,28`.**
- **What:**
  - `kvt.methods.reldepth_ridge.sweep(cfg, nus, ctx)` solves every nu from ONE set of ν-free moments. It then drops
    the moments and scores every candidate map in ONE `heldout_pass(nll=True)` over the select docs: one source and
    one receiver prefill per doc for every band, then per map only its mapped cache and a one-token receiver decode.
  - Each nu is scored by the canonical stage-1 held-out loss (the k rule's mean boundary NLL) and the pooled NRMSE.
  - Intercept `auto` (GLM index) keeps the single-fit rule. The sweep scores every mixed choice, so the chosen map's
    NLL is in the same pass.
  - `ReldepthRidge.fit` is now `_solve` + one `heldout_pass` + `_choose`, the same code the sweep runs. Its held-out
    pass is tagged `base`.
  - `kvt.fit.nu_sweep` refuses a non-`reldepth_ridge` map and any nu outside [1, source layers], and prints every fixed
    field. It restores the durable `stats/<pair>/<stats_key>/` from durable when hot lacks it, else loads it from hot or
    captures and saves it.
  - It writes `table.json` / `table.md` / `knee.png` (`kvt.analysis.plot.render_nu_sweep`: NLL and NRMSE panels on a
    log2 nu axis) to `stats/<pair>/<stats_key>/nu-sweep-<key>/`.
  - It also stores each nu's base map as the stage-1 resume unit of that nu's recipe (`stage1_key`), so the fit with
    the chosen nu logs "stage 1 restored".
  - The sweep resumes per select doc (checkpoint `heldout-nu-sweep`).
  - `kvt perf --stage nu --nu ...` times the part after the moments. The command is in `docs/RUN.md`.
- **Files:** `kvt/methods/reldepth_ridge.py` (a methods file, edited for this user request), `kvt/fit.py`
  (`nu_sweep`, `stage1_key`, `_stage1_context` and `_save_base`, which `fit()` now uses too), `kvt/cli.py`,
  `kvt/perf.py`, `kvt/analysis/plot.py`, `docs/RUN.md`.
- **Why exact:** the same moments, solves and held-out code. Per doc, every map reads the same prefills that a
  single-map pass would compute.
- **Equivalence tests** (`tests/perf_eq/iteration_r3_nu_sweep_test.py`, CPU):
  - **Plug-in level:** fake GQA / MLA with intercept none, one `auto` slot, and two `auto` slots. Each nu's map is
    `torch.equal` to a single-nu fit. The intercept choice, bands and NRMSE match (rel 1e-9). The NLLs and digest
    equal a held-out pass of that map alone.
  - **Command level:** tiny e2e Qwen3 and GLM pairs, GLM with index `auto`. The rows equal from-scratch stage-1 fits
    of `kvl` / `kvl_nu1` in another tree (map, intercept, NRMSE, NLL). The resume units are written with matching
    digests, and an out-of-range nu is refused.
  - `tests/stage1` passes unchanged.
- **GPU check** (`iteration_r3_gpu_check.py`, real Qwen3 1.7B → 8B, synthetic 32k docs): maps and NRMSE are equal to
  the per-nu way (rel diff 0.0). The NLL differs only at the GPU run-to-run floor of the same map scored twice; see the
  table below.
- **Expected gain:**
  - Choosing a band used to take one full fit per nu: moments load, solve, the NRMSE pass, no NLL and a stage 2. The
    sweep reads the moments once and makes 2 prefills per select doc in total instead of 2 per nu.
  - At the canonical 32 select docs (about 1.7 s per doc of prefills on 1.7B + 8B), 5 nu values cost about 1 min of
    prefills instead of about 5 min. The moments load (about 25 s) is paid once instead of 5 times.
  - The chosen nu's fit then skips stage 1: about −40-60 s.
- **Measured:** see the round-4 results and per-change lines above. Sanity numbers below.

Sanity (`iteration_r3_gpu_check.py qwen3-1.7b__qwen3-8b 32 2,4,8,16`: 32 synthetic 32k train docs, 8 select docs,
GPU moments; "per-nu way" = for each nu a single-nu fit with its NRMSE pass plus an NLL pass, all from moments
already in memory, so it is generous to the old way, which also reloaded 26-28 GiB of moments per nu):

| | sweep | per-nu way |
|---|---|---|
| solves + held-out passes, nu = 2, 4, 8, 16 | **48.5 s** | 160.6 s (3.3x) |
| solve s per nu | 0.28 / 0.43 / 2.32 / 12.41 | same solves |

| nu | map rel diff | NRMSE rel diff | NLL rel diff, sweep vs alone | NLL rel diff, same map in two passes (floor) |
|---|---|---|---|---|
| 2 | 0.0 | 0.0 | 4.6e-5 | 1.6e-4 |
| 4 | 0.0 | 0.0 | 1.8e-4 | 8.4e-5 |
| 8 | 0.0 | 0.0 | 9.0e-5 | 1.1e-6 |
| 16 | 0.0 | 0.0 | 4.5e-5 | 8.1e-5 |

- Peak memory was 76.3 GiB with every candidate map on the GPU.
- `kvt perf --stage nu --nu 2,4,8 --n 8` (2 select docs) gives `sweep_s` 13.6 s.
- An earlier 8-doc run had ill-conditioned maps (NLL above the uniform 11.9 nats). There, one nu=4 map scored in two
  separate single-map passes moved by 2.4e-3, so the boundary NLL's GPU floor grows with how bad the map is. The
  sweep is never further from a single pass than that floor.

**2. Stage-2 examples cached on hot disk by content (`kvt.fit.stage2_data`).**
- **What:**
  - Selfstudy and corpus `Stage2Data` are kept in `_hot/tokcache/examples-<key>.npz`: flat int32 token arrays, the
    loss-row mask, and JSON meta (ids, thinking, groups, sha, notes).
  - The key covers:
    - the data and cont configs and the upstream keys;
    - the sha256 of the stored answer rows file, so an answer set extended under the same key is a miss;
    - the receiver identity and chat format;
    - the tokenizer digest and the globals;
    - the sha256 of the builder modules.
  - A stage-2-knob edit (lr, loss, stopper, adapter) or a restart reads the file instead of re-tokenizing 1380 prompts,
    re-reading the answer rows and re-hashing about 7M tokens.
  - Traces data is not cached, because its result files are resumable and sharded.
- **Files:** `kvt/fit.py`.
- **Why exact:** a content-and-code-keyed derived cache that stores every `Example` field and the build's own sha.
- **Equivalence test:** `iteration_r3_cache_test.py::test_stage2_examples_cached_by_content`.
  - A hit in the same and in a new plan context runs no builder and returns equal examples, sha, kind, inputs key and
    notes.
  - An lr edit keeps the key. A data field or changed answer rows change it.
- **Expected gain:** about 5-12 s per fit; not measured on real data. The canonical shape (1380 examples, 6.6M tokens,
  `iteration_r3_cpu_bench.py`) measures the build's sha alone at 3.76 s, writing the cache at 0.34 s (27 MB) and
  reading it at 0.37 s. Tokenizing the prompts and reading the answer rows come on top of the sha.
- **Measured:** TBD.

**3. Plan-check tokenizer fingerprints memoised (`kvt.pipeline.dag.tokenizer_fingerprint`).**
- **What:** `kvt run`'s config checks fingerprint the pinned tokenizers of every pair whose two models pin different
  tokenizer repos (all Qwen pairs). A commit-pinned revision (40 hex) cannot change, so its fingerprint is kept in
  `_hot/tokcache/fingerprint-<key>.json`. The key covers the id, the revision and the fingerprint code. Within a
  process the plan context memoises it too: the ladder's shared 1.7B source is fingerprinted once, not 4 times.
- **Files:** `kvt/pipeline/dag.py`.
- **Why exact:** the same value, from the same immutable pinned files and the same code.
- **Equivalence test:** `test_tokenizer_fingerprint_memo` (runs where the Qwen3 tokenizer is cached, e.g. on the pod):
  the memo equals a direct fingerprint, and the second call loads no tokenizer.
- **Expected gain:** a load plus fingerprint takes 1.8 s per tokenizer on the pod (3.7 s on the first call of a
  process); the memo read takes 0.0 s. That is about 3.5 s per `kvt run` on one Qwen pair and about 13 s on the ladder
  (round 2 measured the whole plan check at 13.7 s).
- **Measured:** TBD (`kvt perf --stage loop`: `plan_s` on the second run).

**4. Inductor / Triton compile cache on hot disk (`kvt.cli._compile_cache`).**
- **What:** every `kvt` process sets `TORCHINDUCTOR_CACHE_DIR=<hot>/_hot/inductor` before anything compiles. The step
  processes the runner launches inherit it. Triton's cache lives under it. kvt reads no knob here: it only sets where
  torch stores compiled code.
- **Files:** `kvt/cli.py`.
- **Why exact:** only the cache location changes.
- **Test:** `test_compile_cache_on_hot_disk`.
- **Expected gain:**
  - The default `/tmp/torchinductor_root` is lost whenever /tmp is wiped. A cold shape costs about 30 s, against about
    9 s with a warm on-disk cache (scout measurement).
  - With about 20-40 decode shapes per screen-eval phase, that is 10-20 min on the first iteration after /tmp is lost.
    It helps only if the pod keeps `/root` (hot) when it loses /tmp. Whether a RunPod restart keeps the container disk
    was not checked.
- **Measured:** TBD.

**Not done (and why):**
- **Same-process chaining** (stats → its fit, and fit → its own mapped screen evals; auditor iteration #3):
  - It needs `run_step`, `EvalBody` and `StatsBody` in `kvt/pipeline/steps.py`. The gen-eval agent was rewriting those
    (merged per-arm eval stream) during this round.
  - It is also only about 20-25 s per fresh stage 1, or about 20 s per iteration. The stats and fit models differ
    (`train=` flag), so the receiver load would not be shared without an adapter change.
- **A cheaper `kvt run` restore:** every run re-reads one durable sidecar per already-restored file over geesefs. This
  pod has no geesefs volume, so it was not measured.
- **The whole-loop profile:** the pod has no data pins, answer sets or stats artifacts, so `kvt perf --stage loop` and
  a real `kvt run` iteration could not run here.

**How to measure:**
- **nu sweep:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage nu --nu 2,4,8,16 --n 32` reports per-nu
  solve s, NRMSE and NLL, and `sweep_s`. For the baseline, add one `--stage stage1` run per nu with the map's nu
  overridden, or use `.venv/bin/python tests/perf_eq/iteration_r3_gpu_check.py qwen3-1.7b__qwen3-8b 32 2,4,8,16`
  (`sweep_s` vs `per_nu_fits_s`).
- **On real data:** `kvt fit --pair qwen3-1.7b__qwen3-8b --map sup1k --stage1-only --nu 2,4,8,16,28` with the stats
  artifact present. Its wall time covers the moments load plus `sweep_s`. Then fit the chosen nu: the log should say
  "stage 1 restored".
- **Example cache and fingerprints:** `kvt perf --stage loop` twice in the same `KVT_HOT` (`plan_s` drops). For the
  examples, time `kvt.fit.stage2_data` on a second fit of a stage-2-knob edit.

**Tests:** `tests/perf_eq/iteration_r3_nu_sweep_test.py`, `tests/perf_eq/iteration_r3_cache_test.py`; whole suite on
the pod (14:00 UTC, tree with the other round-3 agents' edits): **1310 passed, 67 skipped, 4 xfailed, 0 failed**
(counted from the progress characters; pytest's summary line was lost).

**Net lines:** kvt +444 (reldepth_ridge +86, fit +207, cli +51, perf +30, dag +33, plot +37); tests +399 (two test files, a GPU check and a CPU bench).

### Generation and evals (gen-eval-r3: paged KV pool, one stream per arm, whole-step CUDA graphs)

Sanity timings on the H200 pod, each run after the GPU was idle (other agents share it), 8B bf16, warm = second run in
the process. BEFORE = the tree at the start of this round (round-2 engine). `tests/perf_eq/gen-eval_r3_gpu_check.py`
through `LocalGenerator`:

| scenario | before, first run in process | after | before, warm | after, warm |
|---|---|---|---|---|
| 1 greedy row, 300-token prompt x 512 | 11.07 s | **3.37 s** | 3.47 s (6.76 ms/step) | **2.88 s (5.60 ms/step)** |
| 8 sampled rows x 512 | 12.26 s | **4.20 s** | 3.62 s | **3.06 s** |
| 128 sampled rows x 256 | 12.05 s | **3.25 s** | 3.95 s | **3.21 s** |
| 64 rows on 8 shared 2000-token docs, 40-token tails x 128 | 10.94 s | **2.26 s** | 2.74 s | **1.76 s** |
| 64 rows, long-tailed budgets (32 x 64 .. 8 x 2048): one pass's drain | 16.95 s | **14.10 s** | 16.80 s | **14.03 s** |
| 4 rows on one 28k-token doc x 128 | 42.13 s | **2.58 s** | 2.85 s | **2.08 s** |
| 32 greedy rows, 100-1250 tokens x 64 | 9.55 s | **1.35 s** | 1.83 s | **1.37 s** |

`kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --n 8` (`tests/perf_eq/gen-eval_r3_perf.py`: each stage twice in one
process; rep 0 / rep 1):

| stage | before | after |
|---|---|---|
| answers (8 rows, cap 4096, 32,712 tok) | 679 / 931 tok/s | **924 / 982 tok/s** |
| choice, quality_off 8 items | 2.13 / 0.63 s (0.079 s/item) | 2.58 / **0.43 s (0.054 s/item)** |
| generate, zebralogic 8 items | 408 / 803 tok/s (19.55 / 9.95 s, 7,986 tok) | **729 / 903 tok/s** (8.52 / 6.88 s, 6,210 tok) |

- Generate's sampled zebralogic rows differ by float noise (6,210 vs 7,986 decode tokens; 1,144 vs 1,469 decode steps,
  the longest row): with 8 rows the time is the longest row's steps, so tok/s over different rows is not a
  like-for-like number. Per decode step (wall / steps, everything included) it is 6.73 -> 6.01 ms warm, 12.80 -> 7.45 ms
  cold. The rows also change with the fused pieces' compiled variants (float noise between processes).
- Answers run 4096 steps at 8 rows with prompts up to 7.5k tokens: about 8 ms per step, at the roofline of this
  shape (profiled: attention 3.9 TB/s, weights 77% of bandwidth in cuBLAS GEMV).
- Rep 0 no longer pays a per-shape Inductor compile (about 8-10 s per new decode shape before; 30 s on a cold cache).

**1. Paged KV pool, one decode state per call, a split-KV Triton decode kernel.**
- **What:**
  - `GqaDecodeState` (new `kvt/models/gqa_decode.py`) is a pool of 128-token pages per layer, sized from free memory
    (`kv_budget_bytes`); slot s lists its pages in a page table. Pages are taken as a row grows (the host knows each
    row's length one step ahead, so `reserve` needs no sync) and returned when it ends.
  - The step's attention is `kvt/models/paged.py::decode_attention`: program (slot, kv head, split) reads its share
    of the slot's LIVE chunks, the chunks split evenly at run time (flex decoding sized its splits from the static
    buffer length, so a short row in a long buffer, or a long row with few slots, left most splits idle), all query
    heads of the KV head at once, fp32 online softmax, a log-sum-exp merge kernel. Split count from the device's SM
    count and the slot count. Measured alone: 128 slots x 2000 tokens 0.25 ms vs 1.98 ms (flex, round 2), 8 x 4000
    0.05 vs 0.25 ms, 1 x 28k 0.05 vs 0.09 ms (`tests/perf_eq/gen-eval_r3_kernel_check.py`). A one-kernel K/V write
    replaces the two `index_put`s per layer.
  - A document prefix is written into pages once and shared by reference by every question of that document (its
    partial last page copied per slot); it stays cached (LRU) after its last slot ends, so a retry or a `_think` /
    `_off` sibling of the same document reuses it.
  - No length buckets: one state holds rows of every length. Admission: a slot is free and the pool keeps a page per
    live row after the prompt. Growth that finds no page preempts the youngest row (back to the queue front, redrawn
    from u[0] of its own stream: the same tokens).
  - The step runs on the first `w` slots; `"auto"` slots: `w` = the power of two at or above live + queued rows, rows
    compacted into the first slots when it halves, so drain tails run narrow steps (a new width costs one capture,
    about 0.08 s).
- **Removed:** the per-slot `[slots, n_kv, C, D]` buffers, `SlotLayer`, `_live_block_mask`, `_compiled_flex`,
  `CACHE_ALIGN`, the bucket loop for GQA (`plan_buckets` stays for MLA's fixed-capacity state, via `_Fixed`).
- **Files:** `kvt/models/gqa_decode.py` (new), `kvt/models/paged.py` (new), `kvt/models/gqa.py` (decode section
  removed, `paged_decode`), `kvt/engine/padded.py`.
- **Why exact:** every query attends to exactly the tokens of its own sequence through fp32 online softmax, the
  probabilities rounded to bf16 before the value product (as flex / flash decoding do). Preempted rows are recomputed
  from their own stream.
- **Tests:** `tests/perf_eq/gen-eval_r3_engine_test.py` (fp32 tiny Qwen3 on CPU, the gathered-keys reference path):
  the round-2 golden rows (round-1 engine ids + finish reasons) with auto widths; a 7-page pool that preempts ==
  an ample pool; shared prefix pages (one build, page accounting, LRU reclaim). The round-1 / round-2 goldens
  (`gen-eval_r1_decode_test`, `gen-eval_r2_engine_test` incl. `test_fill_equals_full_forward`) and
  `tests/models_gqa` (adapted to pages) pass unchanged. GPU: kernel vs fp32 attention on the same pages, rel 2.6e-3 to
  3.4e-3 (bf16 output rounding); fill + 4 greedy steps at 300 / 2100 / 9000 tokens vs a full prefill: max rel 0.0122
  (before 0.0123), argmax 14/15 (before 15/15: a bf16 near-tie); 32 greedy rows x 64 vs the round-2 engine: 20/32
  identical rows, 1553/2048 identical leading tokens (bf16 near-ties).

**2. The whole step in one raw CUDA graph, no Inductor compile; fused q/k/v projections.**
- **What:** the engine captures step prep + model forward + the device draw (`_SlotDraws.draw`) as one
  `torch.cuda.CUDAGraph` per width (warm-up on inactive slots first; graphs share one memory pool). The forward runs
  the model's own modules eagerly with the stage-1 `fuse_elementwise` pieces; no whole-model `torch.compile`, so no
  per-shape compile (8-30 s each before) and no cudagraph-tree CPU overhead. Each decoder layer's q/k/v weights are
  concatenated once (`fuse_qkv`: the three Linear weights become views of one tensor; q_proj runs the fused GEMM in
  no-grad forwards and hands k / v their parts). A freed pool stays in the caching allocator for the next call
  (`room()` counts it; one KV block per layer, so it fits the gaps other blocks leave; an OOM empties the cache and
  sizes again once). `kvt/engine/ring.py` deleted: one engine for every adapter.
- **Files:** `kvt/engine/padded.py`, `kvt/models/gqa_decode.py` (`fuse_qkv`), `kvt/gen/local.py`; deleted
  `kvt/engine/ring.py`. A decode state raises the dynamo recompile limit to 64 (`RECOMPILE_LIMIT`, the value the
  ring engine set): past `fuse.py`'s 8 per device the fused norms run eager in a process that prefills, trains and
  decodes, about +1.5 ms per step (ifc item 6).
- **Why exact:** the same ops on the same logits; fused projections are the same dot products in another tiling (CPU
  models are not fused, so the CPU goldens are bitwise).
- **Measured:** projection chain of 36 layers at one row 4.42 -> 4.09 ms (8 rows 4.67 -> 4.24); captured step at one
  row 5.55 ms on the GPU (1000-token row); engine 6.76 -> 5.58 ms/step at one live row (table above).

**3. One decode stream per call: retries queued from the first pass; every generate eval of an arm process in one call.**
- **What:** `GenPlan.on_result` returns an out-of-budget first pass's retry to the generator at once (the local engine
  puts it at the queue front; OpenRouter submits it to its pool), so first passes and retries share one stream instead
  of a second, draining pass. `run_plans` puts every generate / traces eval of a step process (`run_works`;
  `run_step` groups the runner's batch nodes of one arm and speed knobs, `EvalBody.streams_with`) into ONE generator
  call, larger budgets first, with row-id tags per eval. Each eval's RowLog is closed and its node marked done as its
  last row lands (`on_done`), so its score starts while the others decode.
- **Files:** `kvt/evals/generate.py` (`GenPlan`, `run_plans`; `run_generate` deleted), `kvt/evals/run.py`
  (`run_works`, `EvalWork`), `kvt/pipeline/steps.py` (`EvalBody.run_group` / `streams_with`, `_stream_mates`,
  `run_step`), `kvt/gen/openrouter.py`, `kvt/gen/base.py` (sink may return follow-ups), `kvt/engine/base.py`.
- **Why exact:** a row depends only on its seed, salt, prompt and logits.
- **Tests:** `tests/evals/test_generate.py::test_retries_run_in_the_first_pass_call`,
  `::test_evals_of_one_arm_share_one_call` (two evals in one call write the rows each writes alone, the larger budget
  first, each done when its last row lands); `gen-eval_r3_engine_test.py::test_follow_ups_join_the_stream`,
  `::test_batch_process_streams_its_generate_evals` (two generate eval nodes of one arm in one `kvt step` process: one
  generator call, both done, rows == one process per node).
- **Expected gain:** the auditor's model of the iteration loop's eval phase, about 23-26 -> 10-14 min (every pass and
  eval of an arm drained separately before). Not measurable on this pod (no data pins / stats artifacts).

**4. Choice letters scored many questions per forward on shared prefix pages.**
- **What:** single-token-option items (the long-context `_off` letters evals) go through
  `PaddedEngine.next_logprobs`: prompts written into a decode state as refills are (every question of a document in
  one right-padded forward, the prefix built once and shared), the letter log-probs read, the slots evicted. The pool
  is capped at what the prompts hold. Multi-token options keep `option_scores` per item.
- **Files:** `kvt/evals/choice.py`, `kvt/engine/padded.py`.
- **Why exact:** the same causal conditionals; padding sits after every real token.
- **Test:** `gen-eval_r3_engine_test.py::test_letters_scored_together_equal_one_by_one` (fp32 tiny Qwen3 pages and the
  fake MLA fixed state: mass rel 1e-5 and the same prediction as `option_scores`, one prefix build per document).
- **Measured:** `kvt perf` choice 0.63 -> 0.45 s for 8 items (warm).

**5. Shared-prefix (cascade) decode attention: a document read once per step for all its questions.**
- **What:** slots that start with the same cached document prefix form groups (up to `group_slots` = 64 query rows
  per KV head: 16 slots on the 8B); per step a group kernel reads each FULL prefix page once for the queries of every
  slot of the group, each grouped slot's own-pages kernel skips those pages, and the merge kernel combines the partial
  results by log-sum-exp (as split-KV decoding merges its splits). The state rebuilds the group rows of its metadata
  only when slots start or end. Groups are used only when the re-reads they save per layer exceed `CASCADE_L2` (4) L2
  caches of the device (`L2_cache_size`): below that the plain kernel's concurrent re-reads hit L2 and it is faster
  (measured crossover on the H200: 243 MB saved slower, 327 MB faster). Captured graphs are keyed by (width, groups
  on).
- **Files:** `kvt/models/paged.py` (`group_kernel`, the skip in `own_kernel`, the merge), `kvt/models/gqa_decode.py`
  (`_upload_groups`, `mode`), `kvt/engine/padded.py` (graph key).
- **Why exact:** the same sum over the same keys, split in two parts and merged in fp32.
- **Tests:** GPU kernel check (`gen-eval_r3_kernel_check.py`): grouped vs ungrouped on the same pages rel 4.8e-3 to
  6.5e-3 (two bf16 output roundings), each vs fp32 2.5e-3 to 3.6e-3. Engine, greedy rows grouped vs ungrouped (same
  pages and prompts): 54/64, 98/120, 27/32, 10/10 identical rows (86-100% identical leading tokens; random-token
  documents give many bf16 near-ties). CPU: the reference path ignores the groups (the engine tests above run with them
  built).
- **Measured (warm, kernel alone per layer):** 13 documents x 10 questions, 7000 + 1000 tokens 0.56 -> 0.28 ms; 4 x 8 at
  28000 + 500 0.47 -> 0.20 ms; 8 x 16 at 2000 + 300 0.17 -> 0.11 ms. Engine, greedy x 256 new tokens incl. prefix builds
  and fills: 12 docs x 10 q at 7000 tokens 8.90 -> 6.18 s; 4 x 8 at 28000 10.47 -> 7.91 s; 8 x 8 at 4000 3.90 -> 3.31 s.

**Interface requests:** `scratchpads/cleanup/ifc_gen-eval-r3.md` (drop `DecodeState.compile_step` and
`ModelAdapter.engine`; optional paged calls in the protocol; `placement.free_bytes` counting cached memory).

**Tests:** whole suite on the pod (15:40 UTC, tree with the other round-3 agents' edits): **1312 passed, 67 skipped, 4
xfailed, 0 failed**. The e2e pipeline test caught one bug on the way: sharing a cached prefix could reclaim that same
prefix to make room for the slot's own tail page (fixed: the reference is taken first, held prefixes are shared before
new ones are built, and the choice pool counts prefix pages).

**Net lines:** kvt +975 (`gqa_decode.py` +542 and `paged.py` +284 new, `padded.py` +275, `run.py` +60, `steps.py` +52,
`generate.py` +40, `choice.py` +28; `gqa.py` -244, `ring.py` -71 deleted); tests: `gen-eval_r3_engine_test.py`, two
tests in `tests/evals/test_generate.py`, GPU checks `gen-eval_r3_{gpu,kernel}_check.py`, `gen-eval_r3_perf.py`,
`gen-eval_r3_profile.py`; `gen-eval_r1_gpu_check.py` deleted (it drove the deleted compile path).

**How to measure:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage answers --n 8` and `--stage eval --n 8`
(run each twice in one process for the warm number, or once for the cold one: no per-shape compile now). Generate's
tok/s varies with the sampled row lengths at 8 rows; `tests/perf_eq/gen-eval_r3_gpu_check.py <tag>` times fixed-length
scenarios (and compares greedy ids with a `before` tag). `--n 64` or more shows the width shrink and prefix sharing.

## Round 4

### Results (measurer, `docs/perf_logs/perf_r4.json`, H200 dev pod, GPU idle, 2026-10-21 21:58 UTC)

`kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage all --n 4`. ONE run in a fresh `KVT_HOT`: the slot cache, Inductor cache, teacher memo and example cache were all empty. So stage 1 is the miss path, which every first fit takes, and every first compile is inside the numbers. "Round 3" is `perf_r3.json` (the same command and harness). Numbers in brackets come from the round-4 skeptic's runs on the pod: recipe shape or the same items, GPU idle, HEAD = round-3 code.

| stage | old baseline | round 3 | round 4 | vs old |
|---|---|---|---|---|
| Stage 1 capture + moments, per 32k doc | 3.1 s | 2.30 s (cold compile) | **2.35 s** miss path, cold compile [slot-cache hit: **0.108 s**, skeptic n = 32] | 1.32× miss / 28.7× hit |
| Stage 1 solve + select (1 select doc) | 13.4 s | 8.07 s | **6.57 s** | 2.04× |
| Stage 2 train step (eff_batch 8) | 5.70 s | 5.18 s steady (6.31 s mean) | **3.47 s** steady (steps 4-6); 5.48 s mean incl. the cold grad-mode compile [recipe n = 200: 10.67 → 8.59 s/step, 1.24×] | 1.64× steady / 1.04× mean |
| Held-out check (100 docs) | 26.0 s | 6.7 s (0.067 s/example) | **6.6 s** (0.066 s/example); first check 6.77 → 5.67 s [recipe: 9.1 → 7.3 s per 100] | 3.94× |
| Answers (8B) | 520 tok/s (64 rows, cap 1024) | 278 tok/s (4 rows, cold), peak 122.6 GiB | **265 tok/s** (4 rows, cap 1024, cold process), **peak 40.0 GiB** [gen-eval n = 32: 2007 tok/s] | 0.51× at 4 vs 64 rows (n = 32: 3.9×) |
| Choice eval | 0.091 s/item | 0.93 s/item cold | **0.93 s/item** cold (3.72 s / 4 items; the first call per process pays the decode / fill compile) | 0.10× cold; warm 0.050 s/item = 1.8× |
| Generate decode | 1463 tok/s (32 items) | 312 tok/s (4 items), peak 123.0 GiB | **309 tok/s** (4 items, cold), **peak 39.1 GiB** [the SAME 32 ZebraLogic@on items, budget 4096: **2284** cold / **3372** warm tok/s] | 1.56× cold / 2.30× warm on the same items |
| Iteration: nu sweep | 3 fits, each reloading 26-28 GiB of moments | 11.9 s (3 nus, 1 select doc) | [skeptic `--stage nu --nu 2,4,8,16 --n 32`, slot-cache hits: 46.1 → **36.3 s** `sweep_s`, peak 67.9 → 52.8 GiB] | ≥ 1.5× (r3) × 1.27× |

- Peak memory: stage 1 61.7 → 66.1 GiB (fresh slots stay alive until their host copies are made: miss path only); stage 2 46.0 → 76.3 GiB (the plan fills the room: bigger packs and the held-out source cache); answers / generate 122.6 / 123.0 → 40.0 / 39.1 GiB (the pool stops at what the call's slots can use).
- Stage 2 `speed` this run: no recompute, no map chunk, pack bound 57.1 GB (was 31.1), memo 0.2 GB (the plan's share, fix M2).
- Round-4 numbers do not cover the round's main wins on the hit path (ladder, refits, nu sweeps), long context (128k stage-2 train: OOM → 6.27 s; 128k fill 18.7 → 12.5 s) or wide decode (512 rows 12.5 → 9.65 s). See the per-change lines below.
- Target 5 is closed: on the SAME 32 items (ZebraLogic@on, budget 4096) the new engine decodes at 2284 tok/s cold and 3372 warm, against the old code's 1463. The 391 / 309 tok/s in `kvt perf` comes from 4 rows, not from a slower engine.
- NOT ADDRESSED this round: target 1 (cascade attention for long-context thinking decode). On a real thinking long-doc eval (40 items, 4 docs) the cost is the drain tail (the last long rows run alone), not prefix attention. Target 2 (stage-2 example about 1.4× above its roofline).

### Measurer fixes (attacks acted on)
1. **BROKEN, fixed: slot-cache entry evicted between pieces.**
   - Cause: `Lookup._read` only caught `OSError` on the first piece.
   - Fix: if a later piece's read fails, the pass now captures the doc again (`_capture`, which rewrites the entry) and skips the pieces already yielded.
   - Test: `attack_r4b_stage1_test.py::test_entry_evicted_between_pieces_is_a_miss`, xfail removed, passes. File: `kvt/stats/capture.py`.
2. **BROKEN, fixed: an "auto" teacher memo could take the room planned for the forward.**
   - `resolve_speed` now sets the memo's entries aside only up to the room minus the longest forward with recompute and a `MIN_MAP_CHUNK` map chunk.
   - It returns that share as `Stage2Speed.memo_bytes`, and `PairObjective` caps an "auto" `TeacherCache` to it. Entries beyond the cap go to disk or are recomputed. An explicit memo size gives `None`, so the explicit value wins.
   - Test: `attack_r4_stage2_test.py::test_auto_teacher_memo_leaves_room_for_the_forward`, xfail removed, now goes through `PairObjective`, passes. Files: `kvt/train/batching.py`.
3. **REGRESSION, fixed: a fresh fit waited for its slot-cache writes.**
   - Before, slot entries went to the single stage-1 writer, so the durable stats write queued behind them, and `fit` / `kvt fit --stage1-only` / the nu sweep blocked on them in `join_writes()`. The skeptic measured a 3.75 s tail at 8 select docs, growing with the number of docs.
   - Entries now have their own writer thread. The three `fit.py` joins call `join_writes(slots=False)`, which waits only for the stats file. A read of an entry still being written waits for it, and the interpreter joins the writer at exit.
   - Files: `kvt/stats/capture.py`, `kvt/fit.py`.
4. **REGRESSION, fixed: miss-path host copies pinned memory per doc on the copier thread.**
   - Pinning stalls the compute thread's CUDA calls: +0.375 s per select doc in the skeptic's held-out pass.
   - The copies now go into pageable buffers that are faulted in first, as the nu sweep's `_Spill` does, and run synchronously on the side stream inside the copier thread.
   - Tests: `attack_r4b_gpu_test.py` (entries equal a recomputation with the fresh slots dropped and their memory reused) and `tests/perf_eq/stage1_r4_test.py`.
   - This run: solve + select 8.07 → 6.57 s with misses. Peak is unchanged at 66.1 GiB.
- **Not fixed (not small, noted):**
  - Disk budget: the canonical 200 + 32 docs need about 380 GB of entries per pair, more than 0.5 × free disk on the pod, so select entries can evict the train entries the ladder needs. A separate select budget is needed.
  - The gen-eval pool is capped at `slots × context_max` pages rather than the call's summed need. Real ZebraLogic, 32 rows, peaks at 127.1 GiB, so the "lower peak for small calls" claim holds only at ≤ 16 rows.
  - Memory with NLL on: `capture_chunk` does not bound the source's stride-1 `kept` slots plus the `_cat` copy at 128k+.
  - The base `capture_bytes()` returns 0, so an MLA adapter without `prefill_chunk` captures unchunked.
  - `READ_THREADS = 8` and `PIECE = 64 MB` are tuned to the pod's disk.
  - The engine imports `room_bytes` from `kvt.train.batching`.

### Per change: BEFORE / AFTER / MEASURED SPEEDUP

**S1-1 per-model slot cache on hot disk** (`kvt/stats/slot_cache.py`, `kvt/stats/capture.py`, `kvt/methods/nrmse.py`; tests `stage1_r4_test.py`, `attack_r4b_stage1_test.py`, `attack_r4b_gpu_test.py`)
- BEFORE: every pair, refit, nu sweep and k selection prefilled each model's train and select docs again.
- AFTER: each model's slots per (doc, stride) are stored once under `_hot/slots/<model key>/`. A hit reads them bitwise with parallel `preadv` and prefetches the next doc. A miss writes the entry best effort on its own thread.
- MEASURED SPEEDUP:
  - Hit (skeptic, n = 32): capture + moments 1.785 → 0.108 s/doc (16.5×); held-out pass 2.0 → 1.1 s per select doc (1.8×).
  - Miss (this run): 2.30 → 2.35 s/doc (neutral); solve + select 8.07 → 6.57 s (1.23×, with fixes M3 and M4 and I1).

**S1-2 long-context capture sized from free memory, lockstep held-out pass** (`kvt/stats/capture.py`, `kvt/methods/nrmse.py`, `kvt/models/base.py`, `kvt/models/gqa.py`; test `stage1_r4_test.py`)
- BEFORE: one unbounded prefill per doc; the held-out pass held both models' stride-1 slots of the whole doc.
- AFTER: chunks are sized from free memory (`capture_chunk`), and the held-out pass streams source and receiver in lockstep.
- MEASURED SPEEDUP: neutral at 32k (one piece). 8B at 64k: 18.8 → 11.5 GiB peak. 128k 12.03 s/doc, at the O(L²) ideal.

**S2-1 one memory plan from free memory, measured activations** (`kvt/train/batching.py`, `kvt/train/teacher.py`; tests `stage2_r4_test.py`, `attack_r4_stage2_test.py`)
- BEFORE: `GPU_SHARE` / `ACT_SLOTS` / `SRC_CACHE_SHARE` / `AUTO_SHARE`, fixed shares tuned to the H200; pack bound 31 GB.
- AFTER: one priority plan of the room (memo share, forward, map chunk, source cache, packs), with activations counted by a grad-mode probe. Pack bound 57 GB.
- MEASURED SPEEDUP:
  - This run: 6.31 → 5.48 s/step mean (1.15×), 5.18 → 3.47 s/step steady (1.49×); held-out first check 6.77 → 5.67 s.
  - Skeptic, recipe n = 200: 10.67 → 8.59 s/step (1.24×), held-out 9.1 → 7.3 s (1.25×), peak +23 GiB.

**S2-2 the map in token chunks, trained columns in their own buffer** (`kvt/maps/bridge.py`, `kvt/maps/trainable.py`; tests `stage2_r4_test.py`, `tests/maps/test_bridge.py`)
- BEFORE: whole-prefix fp32 map intermediates; a lowrank residual kept the whole fp32 product (9.6 GB at 32k); 128k OOM.
- AFTER: the map runs `map_chunk` tokens at a time with a chunked backward. RoPE-free slots are cast as they are made.
- MEASURED SPEEDUP: same ms at the same length (32k 938 → 937 ms). 128k train OOM → 6.27 s (skeptic 6.29 s at 62.8 GiB). About 830 → 440 KB peak per prefix token.

**G1 decode-state sizes from free memory** (`kvt/engine/padded.py`; test `gen-eval_r4_engine_test.py`)
- BEFORE: `AUTO_MAX_SLOTS` 128, `DEVICE_RESERVE` 4 GiB, `PREFILL_COPIES`, `FREE_FRACTION` 0.9: every call took 0.9 of the device.
- AFTER: slots and pool come from the room at the call's mean need, with no slot cap.
- MEASURED SPEEDUP:
  - `wide` (512 rows): 12.52 → 9.65 s (1.30×, skeptic).
  - This run: answers peak 122.6 → 40.0 GiB at 265 vs 278 tok/s (same within cold noise). Generate 312 → 309 tok/s, peak 123.0 → 39.1 GiB.

**G2 prefixes built straight into pages** (`kvt/evals/arms.py`, `kvt/models/gqa_decode.py`; tests `gen-eval_r4_engine_test.py`, `attack_r4b_gen_test.py`)
- BEFORE: a whole `DynamicCache` was copied into pages, with 2× the prefix KV in flight (`PREFILL_COPIES`).
- AFTER: `pieces` are written into a free slot, then `adopt`ed as the shared prefix.
- MEASURED SPEEDUP: `long64k` peak 94.2 → 41.1 GiB at equal time. Real thinking long-doc eval 40.87 → 40.77 s (neutral).

**G3 long fills in pieces under SDPA-first** (`kvt/engine/padded.py`; test `gen-eval_r4_engine_test.py`)
- BEFORE: a single prompt ran in one unbounded forward outside `sdpa_first()`.
- AFTER: pieces of `fill_limits`, on cuDNN attention.
- MEASURED SPEEDUP: `long128k` 18.68 → 12.48 s (1.50×, skeptic), peak 63.3 → 28.1 GiB.

**I1 memory-portable nu sweep** (`kvt/methods/reldepth_ridge.py`, `kvt/perf.py`; tests `iteration_r4_nu_sweep_test.py`, `attack_r4_iteration_test.py`)
- BEFORE: every candidate map stayed on the GPU through one held-out pass; maps were copied to the host synchronously for digest and save.
- AFTER: maps spill to pageable host memory while solving, and passes are grouped by free memory.
- MEASURED SPEEDUP: skeptic `--nu 2,4,8,16 --n 32`: 46.1 → 36.3 s (1.27×; about 2.7 s from the spill, the rest from S1-1 hits), peak 67.9 → 52.8 GiB.

### Suite (pod, 2026-10-21 ~22:10 UTC, after the measurer fixes)
1437 passed, 83 skipped, 5 xfailed, 0 failed (pytest exit 0; counted from the progress characters because the summary line was not printed). Every `attack_r4*` / `attack_r4b*` file is included; the two BROKEN tests' strict xfails are removed and pass. The breaker's two EvalSpec-refactor failures (`test_plot.py::test_pair_plot_full`, `test_config_keys.py::test_result_key_stability`) no longer fail.


### Stage 1 (stage1-r4: per-model slot cache on hot disk, memory-sized capture chunks, lockstep held-out pass)

Sanity numbers come from the shared H200 dev pod: `tests/perf_eq/stage1_r4_gpu_check.py` (`long`, `cache`, `chunks`) and `kvt perf --stage stage1`. The "before" tree is the round-3 working tree with this area's four files.

**1. Per-model captured-slot cache on hot disk.**
- **What:** each model's `capture_slots` output for one doc at one stride is stored in `<hot>/_hot/slots/<model key>/<doc key>-s<stride>.safetensors`. It holds the exact tensors in the cache dtype, before the bf16 feature rounding.
  - **Model key:** the model identity, `SLOT_SCHEME`, dtype, a sha256 of the code that computes slots (the adapter module plus `kvt.models.base`, `rope`, `fuse` and `fp8_dequant`), and the torch and transformers versions. A change to any of them is a miss, never a stale hit.
  - **Doc key:** the token ids.
  - **Who reads it:** `capture_moments` (train docs at their stride) and the held-out pass (select docs at the select stride) both go through `kvt.stats.capture.Lookup`.
  - **Hit:** `READ_THREADS` = 8 parallel `preadv` calls into per-tensor pinned buffers, which the caching host allocator reuses across docs. The next doc (or the next piece) is prefetched on a reader thread.
  - **Miss:** the doc is prefilled. Host copies are made on a copy thread through a per-GPU side stream, so the compute thread never waits for pinning. The entry is written atomically by the existing stage-1 background writer (`write_behind`). Writes are best effort: an `OSError` logs and leaves no entry. Writes in flight are bounded by `HOST_SHARE` = 0.25 of free host memory. A read of a doc that this process is still writing waits for that write instead of prefilling again.
  - **Budget:** `DISK_SHARE` = 0.5 of (free hot disk + the bytes the cache already holds). Least recently used entries go first (mtime, touched on every hit). An entry larger than the whole budget is not written. A missing, torn or mismatched entry counts as a miss.
- **Files:** `kvt/stats/slot_cache.py` (new: key, read, write, eviction), `kvt/stats/capture.py` (`Lookup`, prefetch, host copies, `capture_moments`), `kvt/methods/nrmse.py` (`_run`).
- **Why exact:** a hit returns the same bytes the prefill produced, and the moments and held-out sums run the same code on them.
- **Equivalence test:** `tests/perf_eq/stage1_r4_test.py` (CPU, FakeAdapter GQA and MLA pairs):
  - cached moments are `torch.equal` to uncached ones (and to a run in an empty cache), with no prefill call on the warm run;
  - a second pair sharing the receiver reads its entries;
  - held-out sums, NLLs and digests are `==` cached vs uncached, for `nll` False and True;
  - eviction keeps the newest entries within the budget, and an over-budget entry is not written;
  - a torn entry is a miss;
  - stride and model key apart.
  - GPU (`cache` mode, real Qwen3 32k docs): every hit is `torch.equal` to the prefill that wrote it.
  - `tests/stage1/conftest.py` gives each stage-1 test private roots. The four crash-injection tests switch to an empty hot root before the crash run, because a warm cache would otherwise skip the prefill they patch.
- **Sanity (H200, one 32k doc, seconds):**

  | model, stride | entry | prefill | miss (prefill + copies queued) | background write | hit, cold | hit, prefetched |
  |---|---|---|---|---|---|---|
  | 1.7B, 16 | 0.23 GB | 0.376 | 0.404 | 0.14 | 0.045 | 0.017 |
  | 1.7B, 1 | 3.76 GB | 0.399 | 0.417 | 1.56 | 0.18 | 0.078 |
  | 8B, 16 | 0.30 GB | 1.276 | 1.290 | 0.08 | 0.032 | 0.017 |
  | 8B, 1 | 4.83 GB | 1.307 | 1.325 | 1.04 | 0.228 | 0.097 |

  The first version pinned host memory on the compute thread (+0.78 s per 1.7B select doc) and read into one power-of-two-rounded pinned buffer (2.6 s cold 8B hit). Both were fixed before these numbers.
- **Expected gain:**
  - **Ladder:** every pair after the first that shares a model reads that model's 200 train docs instead of prefilling them. For example, 4B→8B after 1.7B→8B saves the 8B's 1.29 s per doc. The scout estimates ladder stage-1 capture at about 4580 → 2035 s.
  - **Stage-1 refit, nu sweep, topk select_k on the same docs:** both models' select docs are read (about 0.1 s per doc prefetched) instead of prefilled (1.7 s per doc). On the canonical 32 select docs that is about 61 → 10 s per held-out pass.
  - **A fresh canonical fit:** no gain. Its cost is the background writes (about 2.6 s of writer time per select doc, overlapped) and about 60 GB (8B) + 47 GB (1.7B) of train entries + about 275 GB of select entries, within the budget.
- **Sanity, `kvt perf --stage stage1 --n 8` (8 train + 2 select docs, 32k; the GPU was shared at times, so the two "before" runs of the same tree spread widely):**

  | run | capture + moments, s/doc | solve + select, s | held-out pass (log), s | peak GiB |
  |---|---|---|---|---|
  | before (round-3 tree), two runs | 2.54 / 1.91 | 15.21 / 8.64 | 8 / 4 | 61.7 |
  | after, empty cache (all misses, entries written) | 2.12 | 14.94 | 6 | 66.1 |
  | after, same `KVT_HOT` again (all hits) | **0.156** | 10.79 | 6 | 58.1 |

  - Held-out NRMSE is identical to every printed digit in all four runs, so the real-model results are exact.
  - The hit run's held-out pass (2 docs) is bounded by two one-off costs:
    - pinning the first two docs' read buffers in a fresh process, about 1.3 s per 4.8 GB, free afterwards (the caching host allocator reuses them);
    - the map digests, which the pass waits for before its checkpoint (about 4 s for a 72-layer map; they used to hide behind the prefills; the digest memo in `ifc_R3-stage1.md` would remove this).

    On 32 select docs, expect about 5 s + 32 × 0.1 s instead of about 61 s.
  - A miss run's peak is +4.4 GiB: fresh slots stay alive until their side-stream copy to the host is done.
- **Measured:** see the round-4 results and per-change lines above.

**2. Long context: capture prefills chunked by free memory; lockstep chunked held-out pass.**
- **What:**
  - `kvt.stats.capture.capture_chunk(adapters, [B, T], stride)` gives the query tokens per forward. It is T (one forward, as today) when the KV caches, their slots and the largest forward's activations of every model prefilling side by side fit in `CAPTURE_SHARE` = 0.8 of the free memory. Otherwise it is as many tokens as fit, a multiple of the stride, and never above a `prefill_chunk`. Free memory means `free_bytes` plus the allocator's reserved-but-unused memory, on the adapters' devices.
  - Costs per token come from the new `ModelAdapter.capture_bytes()`. GQA uses 3 × intermediate + 6 × hidden activations (measured 82 / 41 KB per token for the 8B / 1.7B against the estimate's 123 / 61). The default reports unknown activations, so MLA keeps chunking by `prefill_chunk` only.
  - `doc_slots` uses this chunk, through `capture_slots(..., chunk=)` and `prefill(..., chunk=)`.
  - The held-out pass sizes one chunk for both models over the longest select doc. It then runs source and receiver in lockstep, one piece at a time: the new `ModelAdapter.capture_chunks` (GqaAdapter strips only each forward's new columns; the default slices one capture) or slot-cache reads of the same row ranges. Each piece's NRMSE sums are added before the next piece is prefilled or read. The whole doc's stride-1 slots are therefore never held at once, except the source's for the boundary NLL, which maps the full prefix (inherent).
  - On the H200 at ≤ 128k everything still fits, so one piece runs, exactly as before.
- **Files:** `kvt/stats/capture.py`, `kvt/methods/nrmse.py`, `kvt/models/base.py` (capture part: `prefill`/`capture_slots` `chunk`, `capture_chunks`, `capture_bytes`), `kvt/models/gqa.py` (`_strip`, `capture_chunks`, `capture_bytes`). Interface note: `scratchpads/cleanup/ifc_R4-stage1.md`.
- **Why exact:** a chunked prefill is the same causal attention on the growing cache (float noise only). A piece's sums cover the same rows; only the float64 summation order changes.
- **Equivalence test:** `stage1_r4_test.py`:
  - `capture_chunk` sizing;
  - on a tiny real Qwen3 (CPU, float32), the streamed pieces are `torch.equal` to the chunked `capture_slots`, and close (1e-4) to one forward;
  - the lockstep chunked held-out pass (16-token pieces) matches the one-piece pass at rel 1e-5 (sums and NLLs), prefills only when cold (2 docs × 2 models × 4 pieces), and its cached rerun reads the pieces back bitwise.
  - GPU (`chunks 65536 16384`, 8B): pieces vs one capture worst per-layer relative error k 0.010, v 0.020 (bf16 noise across attention paths).
- **Re-measured long context on an idle GPU (`long`; seconds per doc, peak GiB over the weights):**

  | | 32k | 64k | 128k |
  |---|---|---|---|
  | 1.7B, stride 16 | 0.39 s / 4.8 | 1.16 s / 9.5 | 4.21 s / 19.1 |
  | 8B, stride 16 | 1.29 s / 7.0 | 3.61 s / 14.0 | 12.03 s / 28.1 |
  | 8B, stride 1 | 1.33 s / 9.4 | 3.68 s / 18.9 | 12.44 s / 37.7 |

  - 8B attention is 549 → 2167 → 8968 ms (3.95× and 16.3× for 2× and 4× the length, which is the O(L²) ideal, about 570 TFLOPS at 128k). GEMMs are 632 → 1228 → 2635 ms (linear). The 128k total is within 1.03× of the FLOP scaling from 32k.
  - The scout's 1.4–1.5× excess at 128k came from a shared GPU. No kernel fix is needed.
- **Memory (`chunks`, 8B, 64k, stride 1):** a 16k-chunked prefill peaks at 10.3 GiB (one forward: 14.0). Consuming the streamed pieces peaks at **11.5 GiB**, against 18.8 GiB for one capture that holds the doc's slots (KV cache 9.0 GiB, inherent). The first version kept the previous cache tensors and the last piece alive across the generator's `yield` (17.0 GiB); that was fixed. At 128k this saves about 19 GiB per model in the held-out pass on a GPU that has to chunk.
- **Measured:** see the round-4 results and per-change lines above.

**How to measure:**
- `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage stage1 --n 8`, twice in the same `KVT_HOT`.
  - The first run misses and writes the entries; `capture_moments_s_per_doc` should match round 3.
  - The second run hits: capture plus moments drops to the moments add, and the held-out part of `solve_and_select_s` drops to the reads.
  - The log lines `slot cache hits: source N, receiver N` show which.
- Delete `<KVT_HOT>/_hot/slots` to time a cold run.
- `tests/perf_eq/stage1_r4_gpu_check.py cache` / `chunks 65536 16384` / `long qwen3-1.7b,qwen3-8b 32768,65536,131072` give the per-doc lines above.

### Stage 2 (stage2-r4: one memory plan from free memory, memory-bounded long context)

Timed on the H200 pod with only this stage running (`kvt perf` gated on no other `kvt perf`). Real Qwen3 1.7B -> 8B, `sup1k` recipe, 2-doc stage-1 base, 1024-row continuations, teacher memo hit. BEFORE = the same tree with the round-3 stage-2 files (`/root/kvc-test/s2r4-base`).

**1. One memory plan (`resolve_speed`) from the room on the device; the receiver's activations measured, not assumed (directive 5).**
- **What:**
  - Deleted the hand-tuned `GPU_SHARE` 0.5, `HOST_SHARE` 0.25, `SRC_CACHE_SHARE` 0.35, `ACT_SLOTS` 32, `RECOMPUTE_MARGIN` 2 (`batching.py`) and `AUTO_SHARE` 0.15 (`teacher.py`).
  - Every stage-2 size now comes from `room_bytes` = the available memory (free + allocator-cached) less `HEADROOM` (0.1), split in priority order: the teacher memo's real entries (rows x hidden x dtype); the longest train example without recompute (recompute is only the fallback); the map chunk (item 2); the held-out source cache (up to every held-out prefix); packs (the longest example's bytes plus half of what is left).
  - The bytes per token come from a `Footprint`: the source / receiver slot widths of the pair, and `saved_bytes_per_token`, which COUNTS the unique storages autograd saves in two small grad-mode forwards of the receiver (64 and 128 tokens over a one-token grad-carrying prefix, differenced, weights excluded). So it holds for any architecture (MoE routing, MLA latents, fused ops) and any GPU. It measures 3.5 MB per continuation token on Qwen3-8B (the old fixed guess was 32 slot widths, 4.7 MB).
  - The teacher memo's "auto" budget = its need, within the room (`resolve_speed` sets those bytes aside).
- **Files:** `kvt/train/batching.py` (`room_bytes`, `saved_bytes_per_token`, `Footprint`, `footprint`, `Stage2Speed` with `map_chunk` / `prefix_bytes` / `cont_bytes`, `resolve_speed`), `kvt/train/teacher.py` (`memo_for`), `tests/guards/constants_allowlist.py` (the deleted constants out; `HEADROOM`, `MIN_MAP_CHUNK` in).
- **Why exact:** every knob it sets (recompute, packing, the source cache, the map chunk) is exact; only sizes change.
- **Equivalence test:** `tests/perf_eq/stage2_r4_test.py::test_resolve_speed_plan` (recompute only when the longest example cannot fit; the chunk only when the longest prefix cannot be mapped in one piece; the forwards before the source cache; explicit values win) and `::test_saved_bytes_per_token_counts_autograd` (positive with grad, 0 for an eval-mode adapter under `no_grad`). `tests/stage2/test_teacher.py::test_budgets`, `tests/perf_eq/stage2_r3_pack_test.py::test_packs_first_fit_within_the_budget` adapted.
- **Expected gain:** no H200 numbers in the code. On the H200 the packs bound is about 56 GB (was 31 GB), so a step's examples share fewer forwards. A first try that let packs fill all of the rest (101 GB, 95 GB peak) made a held-out check 1.7x slower (allocator retries near capacity), hence "half of the rest". The probe costs about 0.16-0.3 s per fit (warm), plus the grad-mode compile of the fused ops that the first step would otherwise pay.
- **Measured** (`kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage stage2 --n 2`, 2 runs each, GPU otherwise idle):

  | | before | after |
  |---|---|---|
  | s/step | 6.21, 5.46 | **4.93, 5.05** |
  | held-out s/example | 0.081, 0.081 | 0.079, 0.079 |
  | first check (teacher misses) | 9.27, 9.24 s | 6.39, 6.41 s |
  | pack bound / peak | 31 GB / 48.6 GiB | 56 GB / 78.9 GiB |

**2. Long context (directive 6): the map in token chunks; the trained columns in their own buffer; slots without RoPE cast as they are made.**
- **What:**
  - `bridge.map_chunked` applies the map `Stage2Speed.map_chunk` prefix tokens at a time and joins the pieces per layer (one layer's copy at a time). Its fp32 intermediates (the product, centred, mean and residual terms) exist for one chunk only, and under autograd every chunk is its own graph, so the backward is chunked too. `resolve_speed` picks the chunk: the whole prefix when it fits (no change at 32k on an H200), else as many tokens as fit, at least `MIN_MAP_CHUNK` (1024).
  - `_GroupProduct` returns the trained columns (k = rank) as their own tensor. Before, a lowrank residual on an UNCENTRED map (the canonical `intercept none` recipe) saved a view of the whole fp32 `x @ [W0 | P]` product for backward: 2 receiver caches per prefix token kept through the student forward and backward (9.6 GB at 32k).
  - `bridge.mapped_cache` casts the slots without RoPE (GQA `v`, MLA `latent`) to the cache dtype chunk by chunk. That cast is the first thing `from_slots` does with them, so the fp32 copy never exists for the whole prefix.
  - The teacher and source prefills follow the adapters' `prefill_chunk` (stage-1's memory-sized chunk). The student is a continuation of at most `cont.length` rows, so it is bounded.
- **Files:** `kvt/maps/bridge.py` (`map_chunked`, `mapped_cache(chunk=)`), `kvt/maps/trainable.py` (`_GroupProduct.forward`), `kvt/train/batching.py` (`student` passes the chunk), `tests/maps/test_bridge.py` (stub receiver has a cache spec; new cast test).
- **Why exact:** the map is row-wise, so the pieces are the same rows (only GEMM tiling changes); a contiguous copy of the same values; the same cast `from_slots` applies.
- **Equivalence test:** `tests/perf_eq/stage2_r4_test.py`:
  - `test_map_chunked_equals_one_application`: lowrank / mlp / full, chunk 1 / 5 / 7, training map and folded SlotMap, at 1e-5;
  - `test_chunked_map_losses_grads_and_heldout_equal_one_chunk`: tiny fp32 Qwen3 packed and one example per forward, fake GQA, fake MLA (its RoPE slot stays fp32), with chunk boundaries inside examples; losses, adapter grads, held-out KLs on the training and eval paths;
  - `tests/maps/test_bridge.py::test_rope_free_slots_reach_from_slots_in_the_cache_dtype`.
  - GPU closeness (`tests/perf_eq/stage2_r4_gpu_check.py --close`, real 8B, 16k, chunk 4096 vs one piece): loss 4.4e-7, adapter grads max 2.1e-4 (bf16 GEMM tiling), held-out KL 1.1e-7 relative.
- **Expected gain:** memory linear in the prefix at about s + 2.2 t per token, where s / t are the source / receiver cache bytes per token: 438 KB/token on 1.7B -> 8B. 128k prompts train on one H200 with room left; recompute stays off.
- **Measured** (`tests/perf_eq/stage2_r4_gpu_check.py`, one example, recompute off, peak GiB above the loaded models, ms):

  | prefix | train before | train after (plan with 88 GB free: chunk only at 128k) | train after (plan with 64 GB free: chunk 15.6k) | held-out before / after (one piece) / after (chunked) |
  |---|---|---|---|---|
  | 7.5k | 240 ms, 10.9 | 239 ms, 8.8 | 8.8 (no chunk) | 149 ms, 5.3 / 149 ms, 5.3 / 5.3 |
  | 32k | 938 ms, 27.2 | 937 ms, 22.1 | 17.2 | 683 ms, 21.9 / 683 ms, 22.0 / 15.7 |
  | 64k | 2222 ms, 54.1 | 2225 ms, 43.8 | 30.5 | 1738 ms, 43.5 / 1738 ms, 43.6 / 29.8 |
  | 128k | **OOM** | **6268 ms, 63.5** | 60.3 | 5325 ms, 86.6 / 5335 ms, 63.0 / 59.3 |

  Time is unchanged at the same length. 128k now trains, and peak memory per prefix token falls from about 830 KB to 440 KB.
- **What remains at long context** (not in this round's scope): the source prefill is O(p^2) and dominates. At 64k it is about 1.2 s of the 1.7 s held-out example, and a check re-prefills every source that does not fit the GPU cache. A pinned host tier for held-out source slots (scout item 3) would make long-context checks several times faster. The receiver prefix copy that `FrozenPrefixLayer.update` makes per layer is `ifc_stage2-r4.md` item 2.

**How to measure:**
- `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage stage2 --n 2` (or `--n 8`), on an idle GPU: s/step, held-out s/example, and the resolved `speed` (`pack_bytes`, `map_chunk`, `prefix_bytes`, `cont_bytes`). `kvt perf` cannot draw > 8k prompts (`ifc_stage2-r4.md` item 4).
- Long context: `tests/perf_eq/stage2_r4_gpu_check.py 7500,16384,32768,65536,131072 [--close]` (prints the plan, then train and held-out ms and peak GiB per length; `--close` adds the chunked vs one-piece closeness at 16k). The plan, and so the chunk, depends on the free memory at launch.
- Suite on the pod: 1364 passed, 78 skipped, 4 xfailed. Deselected: `test_no_hidden_constants`, which only fails on stage-1-r4's in-progress constants in `kvt/stats/`.

### Iteration loop (iteration-r4: memory-portable stage-1 nu sweep)

**1. The nu sweep no longer keeps every candidate map on the GPU (directive 5). Each solved map goes to the host as it is solved, and the maps are scored in as few held-out passes as the device has room for.**
- **What:**
  - **Host copies while solving.** `_solve` (`kvt/methods/reldepth_ridge.py`) routes each (target layer, slot) result through `_Spill`.
    - A worker thread copies the tensor into pageable host memory through a side stream of its GPU, after the work already queued, so the solve never waits for a copy.
    - The worker faults the pages in first, so the copy into touched memory runs at full speed.
    - `_solve` waits for its own copies before it returns, so a solve never holds an earlier nu's map on the device.
    - Pinned buffers are not used: pinning on a second thread stalled the solving thread's CUDA calls by 1.4x in a pod micro-benchmark, while pageable copies with faulted pages cost the solve loop 0%.
    - The single-nu `ReldepthRidge.fit` takes the same path. Its base map is therefore on the host when `kvt.fit.fit` hashes and saves it, so those two calls no longer make device-to-host copies.
    - Unused tensors are dropped: `with_icpt` keeps only the `auto` slots' re-solved layers, and every other entry points at the base layer.
  - **Held-out passes sized from free memory.** `sweep` cuts the candidate maps, in order, into groups (`_groups`) of at most `_map_room(ctx)` tensor bytes; a map larger than that goes alone. Each group gets one `heldout_pass` (checkpoint `heldout-nu-sweep-<i>`, resumable per group).
    - `_map_room` is the available memory on the source's device (`kvt.stats.capture.available_bytes`) less what the pass needs to score the longest select doc in one piece, divided by `CAPTURE_SHARE` (as `capture_chunk` sizes a capture). That need covers both KV caches, the receiver's strided slots, the source's stride-1 slots, the mapped receiver cache, and the larger forward's activations (`ModelAdapter.capture_bytes`).
    - On the H200 at 32k the room is about 62 GiB, so the canonical sweep stays one pass.
    - On a small GPU, the passes after the first read the select docs from the per-model slot cache (stage1-r4) instead of prefilling them.
  - **`kvt perf --stage nu` drops the moments before the pass**, as `kvt fit --stage1-only` does. Its peak used to include the 28 GiB of moments.
- **Files:** `kvt/methods/reldepth_ridge.py`, `kvt/perf.py`. Tests: `tests/perf_eq/iteration_r4_nu_sweep_test.py` (new) and `tests/perf_eq/iteration_r4_gpu_check.py` (new). `tests/perf_eq/iteration_r3_gpu_check.py` is kept for the round-3 measurer and adapted to the new `_stage1_context` tuple and the `sup1k` map lookup.
- **Why exact:** a host copy is a copy, and grouping only changes which maps share a pass. Every map's sums, NLLs and digest come from the same per-map code on the same doc slots.
- **Equivalence tests** (`tests/perf_eq/iteration_r4_nu_sweep_test.py`; CPU, and the spill test needs CUDA):
  - **One pass per map vs one pass for all**, with the room forced to 0. Maps (`torch.equal`, on the host), records, held-out sums, NLLs, invalid reasons and digests are all `==`. Covered for intercept `none`, two `auto` slots (8 maps) and the MLA index `auto`.
  - **Resume:** a re-run restores every group from its checkpoint and scores no doc again.
  - **Sizing:** `_groups` keeps the order and the room, and puts an oversized map alone. `_map_room` follows its formula.
  - **Spill:** `_Spill` copies equal the device tensors while the GPU keeps computing.
  - `tests/perf_eq/iteration_r3_nu_sweep_test.py` (sweep == single-nu fits) and `tests/stage1` pass unchanged.
- **GPU check** (`iteration_r4_gpu_check.py qwen3-1.7b__qwen3-8b 8 2,4,8,16`: real models, 8 synthetic 32k docs, 2 select docs):
  - One pass vs one pass per map: maps, NRMSE and digests are identical (relative difference 0.0).
  - NLL is identical except nu=8, which differs by 4.4e-3. That is the boundary-NLL GPU floor of these ill-conditioned 8-doc maps: the same map scored twice moved by 4.5e-3 in a separate probe.
  - Peak above the models and moments: 18.8 GiB (one pass) vs 14.9 GiB (one pass per map). Map sizes: nu 2/4/8/16 = 0.56 / 1.12 / 2.25 / 4.5 GiB.
  - A same-process probe: a solve with the spill is bitwise equal to one without it, and to one made with an earlier nu's map still on the device.
- **Sanity, `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage nu --nu 2,4,8,16 --n 8`** (H200 pod, GPU otherwise idle; "before" = the same tree with the round-3 `reldepth_ridge.py` and `perf.py`; two runs each, the second with slot-cache hits):

  | | before | after |
  |---|---|---|
  | `sweep_s` | 34.86 / 35.06 | **31.63 / 31.69** (1.10x) |
  | `peak_gib` | 73.3 / 65.3 (moments held through the pass) | **53.7 / 52.8** |
  | sum of `solve_s` | 18.3 | 19.4 (now includes waiting for the last host copies) |

  - The time saved is the synchronous pageable device-to-host copy that `heldout_pass` made of every map (about 0.6 s/GiB on the pod) before hashing. The maps now arrive already on the host.
  - What the change adds: the upload of the maps in `_run` (pageable, about 8 GiB/s), and the small nus solving faster than the copy thread drains.
  - The two trees' first runs printed different NRMSE / NLL at nu >= 4, because each first run prefilled its own slot cache and these 8-doc maps amplify prefill noise. The before code on the after tree's slot cache prints the after numbers to every digit (NRMSE 0.31977638683 / 0.36519476378 / 0.74889508452 / 202.75113787; NLL equal up to the floor above).
- **Expected gain:**
  - **Memory:** the sweep's peak is now that of the largest single-nu fit, independent of how many nus are listed. On the canonical 5-nu list (2, 4, 8, 16, 28) that is about 17 GiB of maps no longer held during the solves and the pass, plus the moments no longer held in `perf`.
  - **Time:** about 3 s per sweep at 4 nus and about 0.6 s per GiB of maps in general. A fresh stage-1 fit saves about 3 copies of its map (the held-out pass, `digest`, `save`), about 4 s on the 2.25 GiB canonical map.
  - On a GPU too small for one pass, each extra pass costs only the slot-cache reads (about 0.1 s per select doc) plus the upload of its maps.
- **Measured:** see the round-4 results and per-change lines above.

**How to measure:**
- `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage nu --nu 2,4,8,16 --n 8`, twice in the same `KVT_HOT` (the second run hits the slot cache): `sweep_s` and `peak_gib`.
  - Compare against the round-3 tree run with the SAME `KVT_HOT`, because the NRMSE of these ill-conditioned toy maps depends on which run wrote the slot cache.
  - On an H200 the log says `held-out pass (nu-sweep-0)`. A smaller room logs `nu sweep: N candidate maps in G held-out passes`.
- Grouping on a big GPU: `.venv/bin/python tests/perf_eq/iteration_r4_gpu_check.py qwen3-1.7b__qwen3-8b 8 2,4,8,16`. It prints `room_gib`, each layout's seconds and peak, and the per-nu differences.
- Tests: `tests/perf_eq/iteration_r4_nu_sweep_test.py`.
- Whole suite on the pod (2026-10-21 ~20:20 UTC, the tree with the other round-4 agents' edits in progress): **1377 passed, 78 skipped, 4 xfailed, 0 failed** (counted from the progress characters).
- Net lines: kvt +91 (`reldepth_ridge.py` +87, `perf.py` +4); tests +180 (two new files).

### Generation and evals (gen-eval-r4: decode-state sizes from free memory, prefixes built straight into pages, long fills in pieces)

Sanity timings on the H200 pod with the GPU otherwise idle (each run gated on `nvidia-smi` showing no other process), 8B bf16, warm = the second run in the process. BEFORE = the round-3 working tree (`/root/kvc-test/gen-eval-r4-before`). Through `LocalGenerator` with the real eval prefix providers (`tests/perf_eq/gen-eval_r4_gpu_check.py`):

| scenario (warm) | before: wall, slots / KV pages, peak GiB | after: wall, slots / KV pages, peak GiB |
|---|---|---|
| `docs`: 40 rows on 4 native 24k-token documents x 256 new | 7.18-7.25 s, 128 / 5536, 102.5 | 7.11-7.41 s, 64 / **6322 (+14%)**, 113.0 |
| `mapped`: 16 rows on 2 mapped 24k documents x 64 new | 2.75-3.08 s, 128 / 5534, 105.6 | 2.83 s, 16 / **6136 (+11%)**, 118.5 |
| `long64k`: 2 rows on one native 64k document x 64 new | 4.29-4.33 s, 128 / 4559, **94.2** | 4.32 s, 2 / 2050, **41.1** |
| `long128k`: one plain 128k prompt x 32 new | 18.70-18.74 s, peak **63.2** | **12.52 s (1.49x)**, peak **28.1** |
| `wide`: 512 rows, 300-token prompts x 256 new | 12.52-12.60 s (128 slots, 1028 steps) | **9.63 s (1.30x)** (512 slots, 257 steps) |

`kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k` (`tests/perf_eq/gen-eval_r3_perf.py`, answers + eval twice in one process; rep 1):

| | before | after |
|---|---|---|
| `--n 8` answers (8 rows, cap 1024) | 9.21 s, 883 tok/s, peak 122.5 GiB | 9.44 s, 862 tok/s, **peak 59.6 GiB** |
| `--n 8` choice quality_off / generate zebralogic | 0.43 s / 7.17 s (866 tok/s), peak 123.1 GiB | 0.43 s / 7.10 s (874 tok/s), **peak 55.1 GiB** |
| `--n 32` answers (32 rows) | 16.31 s, 1996 tok/s | 16.22 s, 2007 tok/s |
| `--n 32` choice / generate (32 items, 29,040 decode tokens) | 1.60 s / 14.14 s (2053 tok/s) | 1.58 s / 14.19 s (2047 tok/s) |

- The n = 8 / 32 perf stages run few rows, so they show the memory bound (the pool now stops at what the call's slots can use) and no speed change; the gain is in wide streams (`wide`), long single prompts (`long128k`) and pool width at long context (`docs`, `mapped`: +11-14% pages on the H200; the pool is now `0.9 x room` less the step's logits and a mapped build's source cache, so at 128k it no longer loses 3 x 19 GB).
- Target 5 (the old code's 1463 tok/s on 32 items vs 391 on 8): on the SAME 32 items `kvt perf --stage eval --n 32` decodes zebralogic at 2047-2053 tok/s on both trees (14.1 s for 29,040 tokens), so the round-3 engine already beats the old 1463; the 391 compared 8 rows with 32.

**1. Decode-state sizes from free memory: no slot cap, no absolute reserve, no prefix copies (directive 5).**
- **What:**
  - Deleted `AUTO_MAX_SLOTS` (128), `DEVICE_RESERVE` (4 GiB), `PREFILL_COPIES` (3 x the longest prompt's KV), `FREE_FRACTION` and `FILL_SHARE`, and the engine's own `room` copy.
  - The pool (`kv_budget_bytes(adapter, reqs, slots)`) is the shared `room_bytes` (available memory less the shared 10% headroom) less what the call computes next to it: the step's logits at the slot count (logits, their fp32 copy, the sampler's copy: `slots x vocab x (dtype + 8)` bytes) and the largest prefix build's memory outside the pages (`PrefixProvider.build_bytes`: a mapped prefix's source cache; a fixed-capacity MLA state also keeps the built cache and its copy). Per device, over the layer share, as before.
  - `"auto"` slots (`PaddedEngine._pool`): the largest power of two whose rows at the call's mean need (prompt + budget, a shared prefix's pages counted once per document) fit the pool, at most the request count rounded up. An H200 runs about what the 128 cap gave on 5k-token rows; a B200 / B300 (or shorter rows) runs wider steps automatically; a small call no longer reserves a 128-slot pool. Fixed-capacity (MLA) buckets lose the 128 cap too (`plan_buckets` slots = budget / capacity).
  - Refill forwards (`fill_limits`) size from the room left after the pool: half for the new tokens at `ModelAdapter.capture_bytes()` activation bytes per token (the KV bytes when unknown), half for the key windows.
- **Files:** `kvt/engine/padded.py`; `tests/guards/constants_allowlist.py` (the five constants out).
- **Why exact:** only sizes change; every row is drawn from its own stream (seed, salt, prompt, logits), whatever the slots, width or pool.
- **Equivalence test:** `tests/perf_eq/gen-eval_r4_engine_test.py::test_pool_and_slots_follow_the_room` (twice the room -> twice the pages and slots; the step's logits and a mapped build's source cache come out of the pool); the round-1/2/3 goldens and the preemption / follow-up / stream-independence tests pass unchanged (`gen-eval_r3_engine_test.py`, `gen-eval_r2_engine_test.py` with `fill_limits` patched through `room_bytes`, `tests/gen`).
- **Expected gain:** H200 +11-14% pool at 24k documents, about 2x at 128k (19 GB per copy no longer reserved 3 times); wide streams as wide as memory allows (`wide` 1.30x); B200 / B300 about 1.5-2x wider than the old 128 cap. Measured: TBD (measurer).

**2. Document prefixes built straight into pages, piece by piece (directive 6).**
- **What:**
  - `PrefixProvider.pieces(receiver, chunk)`: `NativePrefix` yields its ids in `chunk`-token pieces; `MappedPrefix` runs the source on as many tokens per forward as fit (one forward when the prefix fits, as `build`; else ranges on its own growing cache via `capture_chunks`), then maps and re-applies RoPE on sub-ranges of those slots.
  - `GqaDecodeState.build_prefix(slot, prefix, chunk)` writes the pieces into a free slot (ids: `fill` on top of the pages so far; caches: written at their positions), then `adopt` keeps the slot's pages as the cached prefix. `add_prefix` (a whole `DynamicCache` copied into pages: 2x the prefix KV in flight, which `PREFILL_COPIES` reserved) is deleted; `insert` writes through the same `_put`. MLA's fixed states keep `build` (`_Fixed.build_prefix`).
  - `fill` runs under `sdpa_first()` (cuDNN attention, as every adapter forward): a 128k one-shot fill 18.7 -> 12.5 s, and a native prefix built by `fill` costs what the old `prefill` did (24k: 0.841 vs 0.844 s).
- **Files:** `kvt/evals/arms.py` (`pieces`, `build_bytes`), `kvt/models/gqa_decode.py` (`build_prefix`, `adopt`, `_put`, `_clear`; `add_prefix` deleted), `kvt/engine/padded.py` (`_fill`, `_Fixed`). Interface note: `scratchpads/cleanup/ifc_gen-eval-r4.md`.
- **Why exact:** the same keys at the same positions: a chunked causal prefill on the growing cache (float noise only), and the map is row-wise (a prefix that fits one source forward gives bitwise the old slots).
- **Equivalence test:** `gen-eval_r4_engine_test.py` (fp32 tiny Qwen3, CPU): native and mapped prefixes built in 7 / 64 / all-token pieces == the whole cache copied in (the questions' fill and 3 greedy steps, rel 1e-5); an identity-mapped prefix == the native one; a built prefix holds exactly its own pages; the engine never calls `mapped_prefix` (whole build) and its rows equal the plain prompts'. GPU (`gen-eval_r4_gpu_check.py`, `close`, 8B bf16, 20k document in 4096-token pieces vs one prefill copied in, both fed the same tokens): native rel 0.0108, mapped 0.009, argmax 14/15 each (bf16 near-ties; round 3's fill-vs-prefill check gave 0.0122).
- **Expected gain:** memory: at most the source cache plus one piece outside the pool (`long64k` peak 94 -> 41 GiB, `long128k` 63 -> 28 GiB), which item 1 turns into pool width. Speed equal at <= 59k-token documents on the H200 (one piece); longer or memory-short builds pay flash instead of cuDNN on the later pieces (torch dispatches lower-right causal to flash: 8k after 16k costs about 1.9x per FLOP). Measured: TBD.

**3. Long single prompts fill in pieces of the forward limit.**
- **What:** a prompt (or tail) longer than one forward may hold `extend`s in pieces of `fill_limits(...)[0]` (at most `prefill_chunk`); before, Qwen3 (`prefill_chunk = none`) ran any length in one unbounded forward.
- **Files:** `kvt/engine/padded.py` (`_fill`, `_extend`).
- **Why exact:** chunked causal prefill on the growing cache.
- **Equivalence test:** `gen-eval_r4_engine_test.py::test_engine_builds_mapped_prefixes_in_pieces` (fill limit patched to 24 tokens: a 140-token prompt extends in pieces of <= 24, greedy rows == one forward).
- **Expected gain:** bounded memory at 128k+ (one piece on an H200 at 128k, since the room after a small pool holds it); speed neutral. Measured: TBD.

**How to measure:**
- `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage eval --n 32` and `--stage answers --n 32` (twice in one process for warm numbers; `tests/perf_eq/gen-eval_r3_perf.py <tag> 32` does that): equal speed, lower peak. Target 5: compare `generate.decode_tok_per_s` at `--n 32` with the old 1463 tok/s.
- `tests/perf_eq/gen-eval_r4_gpu_check.py <tag> [docs mapped long64k long128k wide]` (`REPS=3` for more runs): wall, the engine's `slots / KV pages` line, peak GiB, allocator retries, and the `close` check. The plan depends on the free memory at launch: run it with nothing else on the GPU.
- Tests: `tests/perf_eq/gen-eval_r4_engine_test.py`; whole suite on the pod (2026-10-21 ~20:50 UTC, the tree with other round-4 agents' edits in progress): 1368 passed, 78 skipped, 4 xfailed, 14 failed, 3 collection errors, all in `tests/analysis/test_plot.py`, `tests/migrate/test_migrate_results.py`, the e2e test's plot step, `tests/evals/test_traces.py` and `tests/scoring` (`EvalSpec.input` / `quality_think` / `thinking`: the concurrent eval-config refactor, not this change). Every gen-eval test passes.
- Net lines: kvt +75 (`arms.py` +43, `gqa_decode.py` +19, `padded.py` +13); tests: `gen-eval_r4_engine_test.py` (177), `gen-eval_r4_gpu_check.py` (169); other test edits -6 (test prefix fakes subclass `NativePrefix`).
