# DFlash + KV-Transfer H100 Campaign

**Started:** 2026-08-31 22:48 UTC  
**Time budget:** 10 hours  
**Hardware:** 2 × NVIDIA H100 80GB HBM3 at `68.209.74.213`  
**Goal:** combine one-pass parallel token drafting with the repository's speculative decoding and KV-cache-transfer mechanisms, and beat the strongest current matched frontier without relaxing its quality contract.

## Rules

1. Keep exact-target and approximate-mapped claims separate.
2. A candidate beats a frontier only on matched model, prompt, output-length, hardware-allocation, warmup, and quality conditions.
3. Use native target, conventional speculation, and current mapped speculation as controls.
4. Record failures and implementation overhead, not only winners.
5. Select on one prompt split and confirm once on a disjoint split with at least three timing repetitions.
6. For exact greedy claims, compare token IDs against the same engine's native target output. Also record the known BF16 blockwise near-tie caveat.
7. Report TTFT, total latency, effective TPS, post-prefill decode TPS, draft latency, verify latency, accepted/proposed tokens, verifier calls, GPU memory, and target-relative quality.

## Frozen starting frontiers

### Exact target-authoritative frontier

From `OUTPUTS.md` and the retained vLLM matrix:

- Pair: Qwen3-8B draft → Qwen3-32B target.
- Output: 64 greedy tokens.
- Four prompt strata, one warmup and three repetitions.
- Median paired speedup: **1.235×**.
- Geometric-mean speedup: **1.207×**.
- Exact target equality: **4/4 prompts**.
- TTFT was worse on every prompt.

**Promotion gate:** exceed 1.235× median paired speedup and 1.207× geometric mean on the same prompts while retaining complete exactness. A compatible-target DFlash result may establish a separate stronger lossless frontier, but it does not replace the Qwen3-32B comparison.

### Approximate mapped-cache frontier

From `results/kv-transfer-speculative-20260830/high-tps-b2/final-report/RESULTS.md`:

- Pair: Qwen3-4B draft/prefill → mapped Qwen3-32B-BF16 verifier.
- Long context: eight prompts, 256 greedy tokens, one warmup and three repetitions.
- Total-latency speedup over native 32B: **1.177×**, 95% prompt-bootstrap CI **[1.045, 1.325]**.
- TTFT speedup: **2.636×**, CI **[2.333, 2.866]**.
- Median throughput: **28.21 tok/s** versus **23.70 tok/s** native 32B.
- Approximate mapped-verifier acceptance: **84.11%**.
- Strict-final task accuracy: mapped **96/128**, native 4B **89/128**, native 32B **95/128**; the mapped-minus-4B lower confidence bound was exactly zero.
- Native-32B exactness: **0/8 prompts**.

**Promotion gate:** improve matched long-context latency/TPS while maintaining at least 96/128 on the frozen task set. Native exactness remains a separately reported failure unless an exact revalidation arm is used.

### Earlier high-throughput approximate frontier

The B1 Qwen3-8B → Qwen3-32B-FP8 mapped arm reached 28.46 end-to-end TPS, 42.42 post-initialization decode TPS, and 90.61% mapped-verifier acceptance on four policy-selected 8K prompts, but was not native-32B exact. These values are diagnostics, not the primary confirmation gate.

## Initial environment observation

At 22:49 UTC both H100s were reachable, but PID 653755 (`ultravox_campaign/.venv/bin/python serve_live_comparison.py`) occupied approximately 40.7 GiB on GPU 0 and 18.3 GiB on GPU 1. The process appears to be a pre-existing live service and was not stopped. Remaining memory is sufficient for an initial Qwen3-8B plus DFlash experiment and likely an FP8 hybrid, but all timings while it is resident must be labeled potentially contended.

Cached targets include Qwen3 0.6B, 4B, 8B, 8B-FP8, 14B, 14B-FP8, 32B, and 32B-AWQ. No DFlash checkpoint was cached at campaign start.

## Experiment queue

1. Install DFlash in an isolated remote environment and validate its CLI/imports.
2. Reproduce public DFlash on Qwen3-8B with greedy block sizes 1/4/8/12/16, first on short prompts and then on retained long prompts.
3. Profile one-cycle draft/verify costs and acceptance by position.
4. Compare DFlash to native 8B and conventional small-model speculation using matched prompts and output lengths.
5. Implement a hybrid where a native 8B state supplies target hidden features to DFlash, DFlash proposes a block in one pass, and mapped 32B-FP8 verifies it.
6. Compare hybrid against existing autoregressive 8B→mapped-32B-FP8 under the same mapped state.
7. Test adaptive DFlash block sizes using recent acceptance and per-position confidence.
8. Test exact native-8B verification as a lossless control and exact native-32B revalidation where memory/runtime allow.
9. If the 8B hybrid is blocked, try Qwen3-4B DFlash with mapped 32B and/or shared-trunk target-feature conditioning.
10. Confirm any promoted candidate on a disjoint split and rerun uncontended if the live service can be safely released later.

## Live log

### 2026-08-31 22:48–22:50 UTC: campaign initialization

- Verified SSH access and both H100s.
- Found 4.6 TB free disk.
- Preserved the pre-existing Ultravox live process.
- Froze exact and approximate promotion gates above.
- Started independent audits for public DFlash integration, baseline reproduction, and hybrid design.
- The system Python environment failed because extensions built against NumPy 1.x were imported under NumPy 2.2.6. A first isolated environment also inherited the incompatible system packages.
- Reused the repository's pinned `~/kv_cache/.venv-vllm` environment, bootstrapped its missing `pip`, and installed `dflash`, `datasets`, and `accelerate`. Validation reported Torch 2.13.0+cu130, Transformers 5.16.1, two visible GPUs, and a successful `DFlashDraftModel` import.

### 2026-08-31 22:50–22:52 UTC: first real DFlash runs

Public checkpoint: `z-lab/Qwen3-8B-DFlash-b16`. Target: `Qwen/Qwen3-8B`. Both runs used the Transformers DFlash benchmark on one H100 while the pre-existing Ultravox service remained resident, so absolute timings are potentially contended.

| Configuration | Native target | DFlash | Speedup | Mean acceptance |
|---|---:|---:|---:|---:|
| GSM8K 2, 64 tokens, block 8, default reasoning | 38.62 tok/s | 42.89 tok/s | 1.11× | 2.30 |
| GSM8K 4, 128 tokens, block 16, `--reasoning off` | 39.65 tok/s | 97.29 tok/s | **2.45×** | **6.47** |

Observations:

- Disabling Qwen3 reasoning was decisive: the measured speedup rose from 1.11× to 2.45× and average acceptance from 2.30 to 6.47. This is a required configuration control, not a minor prompt-format choice.
- The 2.45× result is already substantially above the repository's 1.235× exact speculative speedup number, but it is a **separate compatible-Qwen3-8B frontier**. It does not yet beat the frozen Qwen3-8B→Qwen3-32B exact frontier on matched models and prompts.
- The public benchmark does not provide repeated paired per-prompt measurements or verify emitted token IDs against native target outputs. The result is therefore promising smoke evidence, not a promoted claim.
- Next: run the reusable matched harness over block sizes 1/4/8/12/16, record per-prompt exactness and repeated timing, then use the strongest configuration as the inner parallel drafter in an 8B→32B hierarchical or mapped-cache verifier.

### 2026-08-31 22:54–23:00 UTC: public block-size screen

Eight GSM8K prompts, 256 maximum output tokens, greedy non-thinking mode, one H100. Each public CLI arm reloads the models and reports an aggregate native control, so compare its paired speedup rather than raw throughput across rows.

| Block | Native | DFlash | Speedup | Mean acceptance |
|---:|---:|---:|---:|---:|
| 4 | 39.70 tok/s | 62.05 tok/s | 1.56× | 3.34 |
| 8 | 41.03 tok/s | 89.74 tok/s | 2.19× | 5.29 |
| 12 | 38.38 tok/s | 98.69 tok/s | **2.57×** | 6.23 |
| 16 | 41.30 tok/s | **105.61 tok/s** | 2.56× | **6.85** |

Interpretation:

- Width 12 had the best reported speedup by 0.01×, while width 16 had the highest absolute DFlash throughput. This is effectively a tie under a one-pass aggregate screen and motivates a repeated paired comparison rather than premature tuning.
- Acceptance increases monotonically through width 16, but accepted tokens per proposed slot decline. Width selection therefore needs to trade target-call amortization against wasted parallel positions.
- A first vLLM 0.28 native-DFlash smoke was accidentally overlapped with this Transformers sweep and failed during engine initialization with a Triton CUDA illegal-memory-access error. The shell pipeline masked the failure as exit zero. No performance claim is drawn from it. Retry serially with `pipefail`, the documented vLLM width of 15 speculative tokens for a block-16 checkpoint, and the FlashAttention backend before deciding that serving integration is incompatible.
- A new repository harness now uses true `target.generate` as the native baseline, labels DFlash width 1 only as an algorithmic control, performs paired prompt/repetition timings, and compares emitted token IDs. Its CPU contract tests pass.

### 2026-08-31 23:01–23:05 UTC: matched frozen-prompt benchmark

Ran the true-native harness on the same four prompt texts and 64-token output length as the frozen exact frontier, with one warmup and three repetitions. This comparison is still a same-target Qwen3-8B control, not the 32B promotion test.

| Block | Median paired speedup | Geometric mean | Median latency | Mean accepted/step | Canonical exactness |
|---:|---:|---:|---:|---:|---:|
| 1 control | 1.092× | 1.091× | 1353.7 ms | 1.00 | 12/12 |
| 4 | 2.098× | 2.024× | 725.5 ms | 2.60 | 12/12 |
| 8 | 2.392× | 2.522× | 643.9 ms | 3.47 | 12/12 |
| 12 | 2.708× | 2.712× | 590.5 ms | 3.83 | 12/12 |
| 16 | **3.202×** | **2.984×** | **542.6 ms** | **4.25** | **12/12** |

Width-16 per-prompt geometric-mean speedups were 1.861×, 4.780×, 4.358×, and 2.046×. Thus every prompt improved materially, including the long-context case.

Exactness diagnosis:

- All three DFlash repetitions at every width were internally deterministic and matched the first and majority native output on all four prompts, giving 12/12 canonical matches for each width.
- One of three native `target.generate` repetitions on the long prompt diverged at token 20, while every DFlash width remained identical to the other two native repetitions. Consequently the original paired accounting showed 11/12 rather than 12/12 for every width. This is native BF16 near-tie instability, not a DFlash-width-specific divergence.
- The harness schema was revised to report canonical native equality, paired equality, and native determinism separately so this failure mode cannot be mistaken for speculative-decoding corruption.

Result: DFlash establishes a new compatible-Qwen3-8B exact control frontier at 3.202× median paired speedup, versus the repository's prior exact shared-trunk Qwen3-8B result below 1× aggregate. The next meaningful gate remains an authoritative Qwen3-32B hybrid.
