# DFlash + cross-model KV transfer: ten-hour experiment design

**Date:** 2026-08-31

**Scope:** CPU-only code/result inspection. No GPU work was performed.

**Machine-readable queue:** `configs/kv-transfer/dflash-hybrid-experiment-queue.json`

**Ranking command:** `python research/kv-transfer/rank_dflash_hybrid_experiments.py`

## Executive recommendation

The highest-value ten-hour branch is **public Qwen3-8B DFlash block drafting over the exact shared-trunk runtime**, followed, if the fixed-width smoke passes, by confidence-based truncation among widths 4, 8, and 16. It attacks the demonstrated shared-trunk bottleneck directly: the current proposer runs 35 target layers autoregressively for each draft token, while only the final layer verifies the block. DFlash can propose all 16 positions in one five-layer pass, then the exact 35-layer trunk and final layer verify them in parallel. The output remains target-authoritative.

The best approximate branch is **public Qwen3-4B DFlash plus the existing direct 4B→32B mapped verifier with 32-token prompt repair**. Run the native 4B context refresh on GPU 0 in parallel with mapped-32B block verification on GPU 1. This has a reasonable chance to improve latency or throughput, but only a 30% prior of beating the full approximate speed-quality frontier because a changed proposer can erase the current task/NLL point.

Do not spend the first ten-hour window training a new DFlash model or stacking the mapped and exact verifiers. Public checkpoints cover the two most useful same-model context producers. The existing exact-revalidation path necessarily performs a native target prefill and duplicate verification, and the learned target-KV path already showed that small acceptance gains can lose to Python and synchronization overhead.

## The frontiers that must not be conflated

| Scope | Current result | Promotion target |
|---|---|---|
| Exact Qwen3-32B serving | Optimized vLLM 8B→32B speculative decoding: 1.2352× median paired speedup, 1.2067× geometric mean, exact 4/4 (`OUTPUTS.md:3-13`, `PROGRESS.md:383-395`) | Exact native-32B tokens and >1.235× median on the same prompts/runtime |
| Exact Qwen3-8B shared trunk | k=4: 204/224 accepted, exact 8/8, 1.031-1.033× on two easy prompts, but 0.961× four-prompt geometric mean (`OUTPUTS.md:200-208`, `PROGRESS.md:576-582`) | Exact all runs and >1.0× aggregate. Report any >1.235× result only as a same-native speedup reference, not as a 32B comparison |
| Approximate Qwen3-4B→32B | Direct map, repair=32, adaptive 4→24: 28.21 tok/s, 1.177× total and 2.636× TTFT speedup versus native 32B, target NLL 0.5097, task accuracy 96/128, native-32B exact 0/8 (`results/.../final-report/RESULTS.md`) | Improve latency/TPS and retain NLL/task quality. Exactness is not expected |

The older B1 8B→32B approximate point reached 28.46 end-to-end tok/s and 90.61% mapped-verifier agreement, but it used policy-selected prompts and did not match native 32B. The B2 4B result is the stronger confirmed approximate frontier because it includes held-out timing, NLL, and strict task checks.

## Why DFlash changes this repository's cost balance

DFlash is a five-layer block-diffusion drafter that predicts a 16-token block in one forward pass. For Qwen3-8B, the public checkpoint conditions every draft layer on concatenated hidden features from target layers `[1, 9, 17, 25, 33]`, injects the projected feature into draft K/V, and reuses the target embedding and LM head. Its target remains authoritative.

That matches two repository findings unusually well:

1. The shared-trunk target already computes exact layers 1, 9, 17, 25, and 33 on GPU 0. DFlash therefore needs no approximate cross-model feature map in the exact 8B hybrid.
2. In B1, median draft proposal work was 1,222 ms versus 178 ms of target block verification. Parallel drafting attacks the largest decode component (`results/.../high-tps-b2/PROGRESS.md:28-41`).

The public checkpoints remove the training critical path:

| Context/target model | Public draft | Revision | BF16 parameters | Training needed for proposed use |
|---|---|---|---:|---|
| `Qwen/Qwen3-8B` | `z-lab/Qwen3-8B-DFlash-b16` | `9b41424b7109f9c5413454f481b09a82b85333f4` | 1,048,626,432 | No |
| `Qwen/Qwen3-4B` | `z-lab/Qwen3-4B-DFlash-b16` | `b74e3a329c4d963783143b1e970d95b002be72bd` | 537,427,200 | No |
| `Qwen/Qwen3-32B` | None found in the official DFlash collection | n/a | n/a | Yes, or use an 8B context producer and accept cross-model proposal loss |

The official ICML 2026 paper trained the released style of model on about 800K target-generated Nemotron/CodeAlpaca samples for six epochs. It uses five target hidden features, five draft layers, block size 16, and sequence length 3072. That is not a credible from-scratch task inside this experiment's ten-hour wall-clock budget. The public repository and model collection were inspected at their 2026-08-31 state.

## Ranked experiments

Probabilities below are subjective engineering priors that include implementation and screen risk. They are not confidence intervals. Times exclude queueing for GPUs but include a small measured screen.

| Rank | Hybrid | Mechanisms covered | Implementation + screen | P(beat scoped frontier within 10 h) | Checkpoint vs. training |
|---:|---|---|---:|---:|---|
| 1 | Shared-trunk DFlash, exact 8B | DFlash, shared trunk, exact verifier | 4-6 h + 2 h | **85%** | Public 8B checkpoint |
| 2 | Confidence-truncated shared-trunk DFlash | DFlash, shared trunk, exact verifier, adaptive scheduling | 6-8 h from scratch, or +1-2 h after rank 1, +2 h screen | **80%** against current shared-trunk frontier; 65% incremental over fixed DFlash | Public 8B checkpoint |
| 3 | DFlash-8B context + exact 32B verifier | Parallel draft, exact verifier, cross-model proposal | 5-7 h + 2 h | **50%** | Public 8B checkpoint |
| 4 | DFlash-4B context + mapped 32B verifier | Parallel draft, cross-model KV transfer, mapped verifier, repair, adaptive scheduling | 5-7 h + 2 h | **55%** latency/TPS only; **30%** joint speed-quality frontier | Public 4B checkpoint |
| 5 | DDTree over the exact shared trunk | DFlash distributions, parallel draft tree, shared-trunk exact verifier | 7-9 h + 2 h | **30%** | Public 8B checkpoint, no training; worst-case misses budget |
| 6 | Mapped confidence screen + DFlash + exact 32B | Mapped verifier, exact verifier, DFlash, adaptive routing | 7-9 h + 2 h | **15%** | Public 8B checkpoint; worst-case misses budget |
| 7 | Exact-32B target-KV-conditioned DFlash | DFlash, target-KV conditioning, exact verifier | 7-10 h + 4-8 h training + 2 h | **10%** | New training required; outside budget |

### Required control, not a claimed hybrid

First run the unmodified public Qwen3-8B DFlash checkpoint on the exact four-prompt shared-trunk matrix. This takes roughly 0.5-1 hour to wire and one hour to screen. It verifies checkpoint/runtime compatibility, fixes the attainable upper bound, and distinguishes a DFlash integration problem from a split-target problem. Do not claim this control as KV-transfer novelty.

## 1. Shared-trunk DFlash with exact verification

### Change

Refactor `benchmark_shared_trunk_speculative.py` so that proposal and verification are separate:

1. Prefill exact target layers 0-34 on GPU 0 and the final layer on GPU 1.
2. Capture exact trunk hidden states at DFlash target layers 1, 9, 17, 25, and 33.
3. Let the public five-layer DFlash model propose up to 16 future tokens in one GPU-0 pass.
4. Verify the proposed block through exact trunk layers 0-34 in one causal block pass, transfer only layer-35 input hidden states, and verify the final target layer on GPU 1.
5. Crop both target caches at the accepted prefix and replay only the exact correction. Only target tokens are committed.

The current implementation instead loops over `draft_step` once per proposed token (`benchmark_shared_trunk_speculative.py:141-153`) and only block-verifies the final layer (`:154-180`). The public DFlash checkpoint's required hidden layers all lie below the existing cut at 35.

### Screen

- Arms: native tokenwise 8B, existing shared-trunk MLP exit k=4, public DFlash control, split shared-trunk DFlash b=8 and b=16.
- Matrix: existing four prompts, two repetitions after one warmup, 32 output tokens.
- Hard gates: 8/8 exact token equality, deterministic repetitions, no comparison across different prefill protocols.
- Promote: aggregate geometric-mean total speedup >1.0 and no prompt slower by more than 10%. Stretch gate: >1.235× point estimate.
- Instrument: draft, trunk verify, hidden transfer, final-layer verify, correction replay, accepted length, verifier calls, and peak memory.

### Why rank 1

It replaces the 35-layer autoregressive drafting loop with a five-layer parallel draft plus a block-parallel authoritative trunk pass. It also preserves the successful architectural conclusion of this repository: lower target K/V is exact, never mapped from an independent model.

## 2. DFlash-aware adaptive scheduling

The existing scheduler starts at the minimum width, doubles after a fully accepted block, halves on zero acceptance, and otherwise selects `accepted + 1` (`qwen3_speculative_greedy_benchmark.py:867-939`). That is reactive and was mixed: adaptive 8→32 improved B2 TTFT, while max-first backoff increased verifier calls on the difficult B1 prompt.

DFlash exposes all position logits before verification, so use a predictive schedule:

- Compute each future position's top-1/top-2 log-probability margin.
- Calibrate two thresholds only on warmup/selection prompts: choose 16 if the first eight positions all clear the high threshold, 8 if the first four clear the low threshold, else 4.
- Add an online safety cap: after a rejection before position 2, cap the next block at 4; after two full acceptances, release the cap.
- Keep target bonus commits because the repository found disabling them increased calls.

Do not retrain b16 immediately. The DFlash paper reports some b16→b8 degradation, so truncation should reuse the first positions of the b16 output, not change the mask/layout unless the public implementation already supports it correctly.

Promotion is against fixed b16 on the same exact runtime, not merely against the old MLP exit.

## 3. DFlash-8B context producer with exact Qwen3-32B verifier

This is the direct attempt to beat the meaningful exact-32B frontier using public weights:

1. Prefill native 8B and native 32B in parallel, as the current exact speculative arm already does.
2. Use exact 8B hidden features to produce a DFlash block.
3. In parallel, run the proposed block through the 8B context producer on GPU 0 and exact 32B verifier on GPU 1.
4. Commit only the 32B-accepted prefix/correction. Crop and replay the 8B context state to the same committed sequence so the next DFlash feature is causal.

This does not transfer 8B K/V into the exact 32B state. It is a cross-model parallel drafter with an exact verifier. Compare against both the repository's custom ordinary exact arm and the 1.235× vLLM result. A custom-loop win that loses to vLLM is not a new exact serving frontier.

Risk is proposal mismatch. DFlash averages long accepted blocks against its matched 8B target, but 32B may reject earlier. Screen widths 4, 8, and 16 before adding any scheduler.

## 4. DFlash-4B context producer with the mapped 32B verifier

This is the best approximate hybrid because public checkpoint identity aligns with the current source model, `Qwen/Qwen3-4B@1cfa9a...`.

### State machine

- Reuse the exact 4B prompt prefill both for direct normalized-depth K/V mapping and for DFlash context features.
- Preserve the selected mapped state: direct 4B→32B copy, latest 32 prompt tokens repaired by the 32B target, adaptive widths bounded by 4 and 24, bonus tokens and known-token fast path.
- Replace sequential 4B proposals with b16 DFlash.
- During each verifier step, refresh native 4B context features and verify mapped 32B concurrently on separate GPUs.
- The mapped 32B decision remains authoritative for this approximate arm. Crop/replay the 4B context producer to the mapped-committed sequence.

The current mapped arm construction is localized at `qwen3_speculative_greedy_benchmark.py:1719-1769`, and `_mapped_states` already returns the 4B draft state and mapped target state. A dedicated block runner is safer than forcing DFlash through `GreedyBackend.propose`, because DFlash also owns a context-target cache.

### Gates

Use a two-stage fail-fast screen:

1. Four long prompts, one repetition: require >28.21 tok/s or lower paired total latency with mapped-verifier acceptance not below 80%.
2. Only if stage 1 passes, run the untouched eight-prompt timing/NLL matrix and frozen 128-case task set. Require target NLL ≤0.5097, task point estimate ≥96/128, and total-latency speedup lower CI >1.0 versus native 32B.

Changing the proposer can change the free-running approximate output, so a speed-only win is not a frontier win.

## 5. Draft-tree extension

DDTree constructs several trajectories from DFlash's per-position distributions without retraining. It could help the hard prompts where a single independent-position trajectory rejects early. The repository, however, has only linear causal block verification. Tree attention, cache ancestry, and exact rollback are a larger correctness surface, so this is a second-window experiment unless rank 1 finishes early. Use a fixed node budget and require native exactness before timing.

## 6. Mapped screen before exact verification

The existing `hybrid_exact_revalidation` path prefills native 32B and passes both mapped and exact verifiers (`qwen3_speculative_greedy_benchmark.py:1802-1848`). It restores authority but duplicates work. DFlash lowers draft cost, not this duplication.

Only test a mapped screen if it can change the exact verifier's **shape or call count** without changing exact output, for example by selecting a smaller verification width before the authoritative call. Never commit a mapped decision. Abort after the first timing decomposition if map + screen costs more than 5% of exact verification or authoritative calls do not decrease.

## 7. Target-KV-conditioned DFlash

The repository's target-KV adapter uses inverse-RoPE keys and values from exact 32B layers 20, 42, and 63, with a zero-gated cross-attention reranker. Scaling from 64 to 256 trajectories improved held-out agreement from 71.29% to 80.60%, but real acceptance moved only 210/278→212/277 and latency regressed 2.66% (`OUTPUTS.md:174-179`).

A credible DFlash version must fuse this signal once per block inside the DFlash feature projection. Calling the Python adapter separately for each of 15 future positions repeats the already-failed overhead pattern. It requires training because the public 8B checkpoint expects 8B hidden features, not 32B K/V, and no official Qwen3-32B DFlash checkpoint was found.

Use the existing immutable 256-trajectory bundle to prototype a zero-initialized low-rank K/V-to-context residual. Freeze DFlash and both base models first. Promote offline only if it improves accepted-prefix-weighted loss, then demand an online exact-verifier win. This is high scientific value but not a ten-hour frontier bet.

## Ten-hour execution plans

### Exact branch, recommended

| Hour | Work | Stop/go |
|---:|---|---|
| 0-1 | Pin DFlash code/checkpoint, run public 8B control, record compatibility and memory | Stop if checkpoint target/tokenizer mismatch or exactness fails |
| 1-5 | Implement split shared-trunk DFlash state machine and CPU state/cache tests | Stop timing if correction/crop tests fail |
| 5-6 | One-prompt b=4 smoke with full phase instrumentation | Require native equality |
| 6-8 | Four prompts × two reps at b=8 and b=16 | Promote the faster exact width only |
| 8-10 | Add confidence truncation and rerun hard prompts, or spend the time on held-out confirmation if fixed width already wins | Freeze thresholds before confirmation |

### Approximate branch, alternative

| Hour | Work | Stop/go |
|---:|---|---|
| 0-1 | Public 4B DFlash control and checkpoint pin | Require deterministic 4B-exact output |
| 1-6 | Implement dual 4B-context/mapped-32B block runner | Require state-length and crop invariants |
| 6-8 | Four-prompt b=4/8/16 speed/acceptance screen | Stop unless speed or TPS beats the frontier point |
| 8-10 | Untouched long-context NLL confirmation; queue task accuracy only for the surviving width | Do not claim joint frontier before quality completes |

## Evidence and source boundary

Repository evidence:

- Consolidated results and recommendations: `OUTPUTS.md`.
- Corrected experiment chronology: `PROGRESS.md`.
- Core speculative state machine and schedules: `research/router/research/real_kv_transfer/qwen3_speculative_greedy_benchmark.py`.
- Target-KV architecture and gates: `research/router/research/real_kv_transfer/TARGET_KV_EXPERIMENT.md` and `target_kv_proposer.py`.
- Shared-trunk proof: `research/kv-transfer/benchmark_shared_trunk_speculative.py`.
- Confirmed B2 frontier: `results/kv-transfer-speculative-20260830/high-tps-b2/final-report/RESULTS.md`.

External primary sources:

- Chen, Liang, and Liu, “DFlash: Block Diffusion for Flash Speculative Decoding,” arXiv:2602.06036v2 / ICML 2026: <https://arxiv.org/abs/2602.06036>
- Official implementation, inspected at Git tree `07ebd93db9f472af339b644bb70221ad8428328a`: <https://github.com/z-lab/dflash>
- Official model collection: <https://huggingface.co/collections/z-lab/dflash>

No external performance number is treated as directly comparable to this repository's H100 measurements. DFlash's published H200/B200/serving results justify the prioritization, while only same-hardware, same-prompt runs can establish a new repository frontier.
