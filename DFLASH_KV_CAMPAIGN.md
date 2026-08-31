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
