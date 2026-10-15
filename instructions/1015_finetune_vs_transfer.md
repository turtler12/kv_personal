# 1015 — Fine-tune the small model vs KV-cache transfer (DevEval, QMSum)

**Question.** Why would anyone use KV-cache transfer (1.7B prefills → map → 8B decodes) instead of just fine-tuning the
1.7B (fast prefill AND fast decode)? Is there a case where 8B's decoding is worth paying for? This plan compares the
STRONGEST reasonable fine-tuned 1.7B against task-specific KV transfer, on quality and on latency, for the two
generation benchmarks: DevEval (code) and QMSum (summarization).

**Why these two.** Gold targets already exist, no generation needed (DevEval: reference function bodies, all passing
their own tests; QMSum: human reference summaries); thinking is off (no reasoning traces to create); and they are the
realistic transfer use case — long context (DevEval file context p50 914 / p90 4,840 tokens; QMSum transcripts up to
28k) with a medium-length written output (DevEval ~450 tokens; QMSum ~70 words).

Status: PLAN. Nothing below is built or run yet. Owner go-ahead needed before building.

## 1. What exists already (2026-10-15, 1.7B → 8B, H200, all items)

| arm | DevEval pass@1 (500 items / 76 repos) | QMSum key-fact recall (274 / 34 meetings) |
|---|---|---|
| 1.7B native | .274 | .322 |
| 8B native | .380 | .395 |
| 8B without context | .156 | .110 |
| task KVLingo map (8B responses, KL) | .306 (+.032 [−.006, +.070] vs 1.7B) | .344 (+.022 [−.007, +.050]) |
| task HeteroFold map | .306 | .244 |
| task ridge map | .160 | .164 |
| 1.7B + matched LoRA r3 / r32 (8B responses, KL; 1013 recipe) | .264 / .260 (−.010 / −.014, ties) | .343 / .346 |
| best generic map | .224 (reasoning chat) | .312 (FineWeb 1k/1k) |

The matched LoRA is a weak fine-tuning baseline by design (parameter-matched to the map, KL to 8B, ≈1 pass, early stop
on val KL). Its val KL to 8B fell 0.48 → 0.18 on DevEval but pass@1 did not move.

## 2. Arms

| # | arm | trained on | params trained | decoded by | purpose |
|---|---|---|---|---|---|
| A | 1.7B native | — | — | 1.7B | floor |
| B | 8B native | — | — | 8B | ceiling |
| F1 | **1.7B full fine-tune, gold** | gold answers, SFT cross-entropy | all 1.7B weights | 1.7B | strongest "just fine-tune" |
| F2 | **1.7B LoRA (r 64), gold** | gold, SFT | LoRA on all linear layers | 1.7B | what most customers / hosted services run |
| F3 | 1.7B full fine-tune (F1/F2 winner's recipe), 8B answers | full-length 8B responses, k = 4 samples per train item; DevEval: keep the shortest one that PASSES its tests (rejection sampling; fall back to the shortest finished if none passes); QMSum: one sample (no checkable correctness) | as winner | 1.7B | same teacher as the map (fairest "fine-tune small" arm); separates "better targets" from "better training" |
| L | existing matched LoRA r3 / r32 | 8B responses, KL | 3.3M / 35M | 1.7B | (already have) |
| T | existing task KVLingo map | 8B responses, KL to 8B | 3.5M (rank-16 correction on ridge) | 8B | (already have) |
| **T-gold** | **task KVLingo map on gold text (variant a)** | context + GOLD answer through native 8B = teacher; map trained so 8B on the mapped context matches native 8B's next-token distributions on the gold tokens (KL) | as T | 8B | matched to F1/F2's data: same gold text, transfer side |
| (T-ce) | task KVLingo map, cross-entropy on gold (variant b, optional) | gold answer tokens, CE through the mapped cache (no KL anchor to native 8B) | as T | 8B | "strongest transfer": the map as a task adapter; can push 8B beyond its native behaviour |

T-gold vs T isolates the target text (gold vs 8B's own answers) on the transfer side; F1/F2 vs T-gold is the headline
"fine-tune small vs transfer" comparison on identical data. T-ce is reported separately (it partly fine-tunes 8B's
behaviour through the cache, a different claim).

## 3. Data (identical for every trained arm)

| | DevEval | QMSum |
|---|---|---|
| train items | 454 (32 repos; repos disjoint from the 76 eval repos) | 1,280 used of 1,388 (178 meetings; disjoint from the 34 test meetings) |
| val items | 66 (2 repos) | 100 (13 meetings) |
| prompt | the eval's own prompt (`kvt.reason.build_ids`, thinking off): fenced file context above the target function + "Please complete …" question | transcript `speaker: content` lines + "Answer the following query … in about 80 words. Query: …" |
| gold target | reference function body (DevEval Source_Code at `body_position`), emitted as a fenced ```python block containing the function (what the extractor parses) + `<|im_end|>` | the human reference answer (median 66 words, p90 112) + `<|im_end|>` |
| 8B target | 8B's thinking-off responses already generated for the task maps (DevEval 442/454 finished; QMSum 1,280) | same |

- Item split, order and val selection are exactly the task maps' (`kvt/taskdata.py`, task files `deveval-v1` /
  `qmsum-v1`). No eval item, repo or meeting is used anywhere in training or selection.
- DevEval val is only 2 repos / 66 items: selection is noisy; report it.

## 4. Fine-tuning recipe (F1–F3) — standard SFT, run locally (equivalent to hosted Qwen fine-tuning services)

Refined by `scratchpads/1015_canonical_finetune_baseline.md` (research report: TRL SFTTrainer defaults, "LoRA Without
Regret", "LoRA Learns Less and Forgets Less", Qwen3 / Megatron-Bridge recipes).

| knob | full fine-tune (F1, F3) — main | LoRA (F2) |
|---|---|---|
| objective | next-token cross-entropy on the answer tokens only (prompt masked; "completion-only") | same |
| trainable | all parameters | rank 64, alpha 128, dropout 0.05, ALL linear layers (attention + MLP) |
| lr | sweep {5e-6, 1e-5, 2e-5} | sweep {1e-4, 3e-4} (LoRA's best lr ≈ 10× full FT's) |
| schedule | cosine, 5% warmup | same |
| epochs | 3; checkpoint each epoch | 3; checkpoint each epoch |
| batch | 8–16 sequences effective (grad accumulation) | same |
| optimizer | AdamW, weight decay 0.01, grad clip 1.0 | AdamW, wd 0 |
| precision / memory | bf16, gradient checkpointing, flash/SDPA attention; full untruncated items (QMSum up to 28k tokens); logits computed only on answer rows (full-vocab fp32 logits over 28k positions would be ~17 GB); one sequence per micro-batch, no packing | same |
| selection | best val TASK METRIC over (lr × epoch) ≈ 15 selectable points per bench: DevEval val pass@1 (harness on the 66 val items); QMSum val ROUGE-L (key facts exist only for eval references; optional: extract key facts for the 100 val references with the frozen judge prompt and select on val recall) | same |
| seeds | selected config re-run with 3 seeds on the full eval set (report mean and spread) | same |
| oracle | also report the config that is best ON EVAL, labelled "oracle upper bound" (never used for the headline) | same |

Secondary (only if time): CE + KL-to-8B logits (the Qwen3 small-model recipe); full task pool instead of the
1,280 scan cap where a bench has more items (not DevEval: 454 is the whole pool). Forgetting check of the selected
models on HellaSwag / PIQA / ARC-C (500 each). Hosted services are weaker by default (Together: LoRA, 1 epoch,
lr 1e-5; Fireworks: LoRA rank ≤ 32, 1 epoch, 32k truncation), so this local recipe is at least as strong as what a
customer would get there.

Eval of every fine-tuned arm: the 1.7B ALONE generates with the identical eval protocol (thinking-off sampling
t 0.7 / top-p 0.8 / top-k 20, seed 0, `--batch auto`; DevEval `--retry-oob-from 1024 --max-new 4096`, 500 items;
QMSum `--retry-oob-from 512 --max-new 1024`, 274 items), then the same scorers (DevEval harness pass@1; QMSum Gemini
2.5 Flash key-fact recall against the frozen key facts).

## 5. Transfer arms on gold (T-gold, T-ce)

- T-gold: the thinking-off task stage 2 (`kvt/task_stage2.py`, `build_trace_items(thinking=False)`) with the trace
  files replaced by a gold-target file in the same format (one row per train / val item: the gold answer text). Teacher
  = native 8B on prompt + gold answer; student = 8B on the mapped context + question + gold answer; KL over the first T
  answer tokens (T = 1,024 DevEval / 512 QMSum, or the answer length). Everything else = the task KVLingo recipe
  (rank 16, 160 × 8 item-views, lr 3e-4 constant, early stop on val trace KL every 5 steps, patience 4, seed 0).
  New run config = the existing task config with one field changed (target source = gold), hashed only when set.
- T-ce (optional): same items and map, loss = cross-entropy of the gold answer tokens under 8B-on-mapped-cache (no
  teacher); early stopping on val CE. Needs a small objective switch in the stage-2 code.
- Both: GPU smoke (2 items) before queueing; eval and scoring exactly as T.

## 6. Latency (every arm, same eval items)

Per item, measured on one H200 with batch size 1 (the latency a single request sees), plus throughput at batch 16:
- TTFT: prefill of context + question (1.7B for A / F / L; 8B for B; 1.7B prefill + map + 8B prefill of the question
  for transfer arms; `kvt/latency.py` / `kvt time` path, which times exactly the scored prompts and the evaluated
  mapper);
- decode time: wall time for the arm's own generated length (tokens/s of the decoding model × output tokens);
- total = TTFT + decode. Report medians and p90 over the eval items.
Plot `plots/1015_finetune_vs_transfer_{deveval,qmsum}.png`: x = median total latency per item, y = score with 95% CI;
one point per arm.

## 7. Analysis and decision rules

Paired differences on identical items, 95% cluster bootstrap (DevEval: repos; QMSum: meetings), 10,000 resamples;
"win" = CI excludes 0, else tie.
- **Headline:** T (or T-gold) − best fine-tuned 1.7B (max over F1–F3 chosen on val, not on eval).
  - Transfer > best FT, and transfer latency clearly below 8B → a case where 8B decoding is worth it (expected
    candidate: DevEval, where knowledge of libraries/APIs matters and the matched LoRA did not help).
  - Tie or FT ahead → fine-tuning the small model is the better deal on that task (expected candidate: QMSum, where the
    matched LoRA already equals the task map).
- T-gold − T: does gold text help the map? F1/F2 (gold) − F3 (8B answers): does gold help fine-tuning?
- Report gap closed (arm − A)/(B − A) and latency ratio vs 8B for every arm.

## 8. Compute estimate (H200)

| step | DevEval | QMSum |
|---|---|---|
| F1 full FT, 2 lr × 3 epochs | ~1 GPU-h | ~3 GPU-h (long sequences) |
| F2 LoRA, 2 lr × 4 epochs | ~0.7 GPU-h | ~2 GPU-h |
| F3 (winner recipe, 8B answers) | ~0.5 GPU-h | ~1.5 GPU-h |
| val selection evals (≤ 14 checkpoints × val set) | ~1 GPU-h + harness CPU | ~1 GPU-h + ROUGE |
| final evals (F1, F2, F3 + 2nd seed) | ~1 GPU-h + harness | ~1 GPU-h + judge (~$1) |
| T-gold (+ T-ce) fit + eval | ~0.5 (+0.5) GPU-h | ~1 (+1) GPU-h |
| latency runs (all arms) | ~0.5 GPU-h | ~1 GPU-h |
| **total** | **~5–6 GPU-h** | **~11–12 GPU-h** |
≈ 4–5 hours wall on 4 × H200.

## 9. Code needed

1. `kvt/sft_small.py` (new): HF/TRL-style SFT for the 1.7B (full + LoRA), prompt masking, gold / 8B targets from the
   task files, per-epoch checkpoints to LOCAL disk, val selection hook (DevEval harness; QMSum ROUGE-L). Saves the
   selected model; registers an eval arm (`A@sft:<name>`) so `kvt.reason` evaluates the 1.7B alone with the standard
   generation path, and the scorers / `gen_analyze` / plot pick it up like the LoRA arms.
2. Gold-target files for DevEval (reference bodies as fenced code) and QMSum (references), in the trace-file format
   that `task_stage2.build_trace_items` reads; a `target source` config field for T-gold (hashed only when set).
3. (T-ce) objective switch in stage 2.
4. Latency runner for all arm types + the quality-vs-latency plot.
5. CPU tests for masking / target building; a 2-item GPU smoke per new path.

## 10. Risks / caveats

- Overfitting with 454 DevEval items (2 val repos → noisy selection); report both seeds.
- Gold DevEval bodies are terse compared with 8B's answers; SFT on gold may shorten outputs (fine, if pass@1 rises).
- QMSum references vary in length; training may shift answer length, which changes recall (report mean words).
- Full fine-tuning a 1.7B on 28k-token sequences: memory; fall back to LoRA-only for QMSum if needed and say so.
- Latency depends on implementation (static cache, batch); measure all arms with the same code path and hardware.
- The 1013 references (natives, maps) were evaluated on H100; all new arms and latency on H200 — re-run 1.7B / 8B /
  T on H200 for the final comparison table if the GPU-type difference matters.

## 11. Design-review amendments (2026-10-15, supersede the sections above where they conflict)

1. **Qwen3-4B native is a reference arm** (DevEval .356, QMSum .380): on the Pareto plot with measured latency
   (same engine); 4B fine-tuned with the winning recipe if cheap. The verdict must face 4B and state transfer's niche
   (e.g. the 8B is already deployed / the 1.7B cache is reused).
2. **F-KD is a main arm:** 1.7B full FT (or LoRA r64), CE + KL to 8B logits on the 8B answers, same lr × epoch sweep.
   T vs F-KD is the headline contrast (same teacher, loss family and items; only where the parameters live differs).
3. **Pairing:** F1/F2 (CE on gold) ↔ **T-ce (now main)**; T vs T-gold = the data contrast only; F3 (rejection-filtered
   8B answers) ↔ **T refit on the same filtered set** (else label F3 − T "data + method"); F-KD ↔ T.
4. **Selection symmetry:** T gets an lr sweep {1e-4, 3e-4, 1e-3} selected by val KL and 3 seeds (like FT). DevEval
   lr × epoch chosen by **repo-grouped 4-fold CV** over the train+val pool, then refit on train (val = early stop only);
   k = 4 samples per val item. QMSum selection on **val key-fact recall** (key facts extracted for the 100 val
   references with the frozen judge prompt); report mean words and judge precision per arm.
5. **Power:** k = 4 samples per test item for every final arm (score = per-item mean); pre-registered non-inferiority
   margin **±.03** ("FT within the margin and faster → FT wins").
6. **Latency:** one compiled static-cache / CUDA-graph decode path for every arm (or vLLM with a matched-engine note);
   report decode tok/s per model vs the parameter-bandwidth ratio; batch-16 throughput per GPU and memory; retries
   counted consistently; map application + cache move inside TTFT.
7. **Hygiene:** A, B and T re-run under the k = 4 protocol on H200; gold DevEval targets checked with the extractor on
   all 454 items; forgetting check reported, not headline.
