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
