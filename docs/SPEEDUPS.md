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
