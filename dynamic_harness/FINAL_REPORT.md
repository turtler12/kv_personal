# Final Report: Dynamic Harness + LSA × KV-Transfer

**2026-11-02 → 11-05 · 4 days · 20×H100 across 6 pods · 13 commits · 28 result files**
All raw JSONs: `dynamic_harness/results/` · deep detail: `PLAN.md`, `LSA_NOTES.md`

---

## Part 1 — Every experiment, in order

### Day 1-2: The dynamic harness (can we select what to prefill from 5M tokens?)

| # | experiment | scale | result |
|---|---|---|---|
| 1 | Selector shootout (bm25/tfidf/bigram/hybrid vs random/positional controls) | 5M tokens, 100 QuALITY Qs | bm25 .73 recall @32k; **controls ~.00** — query-aware selection is mandatory at this scale |
| 2 | Doc-level two-stage selection | same | **.85 recall @8k, .90 @32k** — granularity beat every scorer change; options-expanded query +.04-.09 |
| 3 | Answer-quality check (MPS, Qwen3-1.7B) | 1M tokens, n=30 | oracle .60 / selected .47 / floor .27 — found + fixed question-tail truncation bug |
| 4 | GPU end-to-end (select→prefill→map→decode) | 5M tokens, n=100+60 | works on both pairs; **TTFT 3.2×/4.4× vs native-on-window** (72B @16k/32k) after fixing a multi-GPU sync bug that had hidden the win |
| 5 | Mapper context cliff | 72B @32k budget | mapped acc → floor when window+tail ≈ mapper's 32k training length → **dynamic windows must stay ≤16k** |
| 6 | 5-dataset benchmark (QuALITY, ContractNLI, LongHealth, BAMBOO, LongBench2) | one 5M haystack, n≈100 ea, 2 pairs | recall .87-.95 on 3 domains, native-on-window ≈ oracle; **two failure modes found:** homogeneous corpora (ContractNLI recall .00) and docs > budget (LongBench2) |

### Day 3: LSA (Prefrontal, arXiv 2610.42147) hands-on

| # | experiment | result |
|---|---|---|
| 7 | Their stack on our H100s | sglang:lsa image + released 27B map **armed and serving**; full CuTeDSL unit suite passes on sm90 |
| 8 | TTFT + needle, LSA vs dense, same GPUs | dense wins ≤128k; **crossover ~350k** (hybrid model); needle 100% both arms to 384k |
| 9 | Oracle-sparse source → our mapper (3B→72B) | sparse .52 vs dense .56, 24/25 agreement, 1.8% KV dev — **mapper tolerates sparse sources** |
| 10 | Full D-LSA flat (training-free) implemented (`lsa_flat.py`, 4 CPU tests) | end-to-end on 3B→72B: **sparse .60 vs dense .56**, 24/25, 7.0% dev |

### Day 3-4: Cross-pair replication (3 parallel swarm lanes)

| # | pair | mapped dense | mapped sparse | agree | KV dev |
|---|---|---:|---:|---:|---:|
| 11 | Qwen3 1.7B→8B (task mapper) | .68 | **.68** (and > native .64) | 24/25 | 6.6% |
| 12 | Qwen2.5 7B→72B (generic mapper) | .48 | **.48** | 23/25 | 6.3% |
| 13 | GLM-4.7-Flash self-pair (MLA) | .67 | .60 | **9/15** | **30%** |

GLM-5.3 receiver (753GB FP8) physically exceeds the fleet (640GB max pod); lily map verified + staged for 8×H200.

### Day 4: MLA fix attempt — indexer distillation (2 iterations)

| # | experiment | result |
|---|---|---|
| 14 | Distill per-layer indexer on GLM-4.7-Flash (paper's recipe, 4-min scale) | intrinsic recall .655→.686 (35/47 layers), agreement 9/15→12/15; acc flat |
| 15 | Bucket-budget sweep (offline + live p64) | keep-set recall .03-.27→.73-.78/layer; **cache deviation 30%→19.2%; answers still flat** (.40-.60 band, n=15) |

**Scientific conclusion:** on GQA architectures, LSA-sparse source prefill is **free** for KV-transfer (Δacc ≤ .04, agreement 92-96%, on 3 pairs). On MLA, answer agreement is pinned at 60-80% by architecture — every cheap intrinsic improvement (recall, deviation) failed to move answers. Fixes that remain: full-scale distillation or per-head selection — both documented, both beyond cheap.

---

## Part 2 — All benchmark numbers in one table

**Selection quality (5M-token haystack, doc-level BM25):**

| benchmark | recall @16k | native-on-window vs oracle |
|---|---:|---|
| QuALITY | .87 | −.01 (72B) |
| LongHealth | .94 | −.02 |
| BAMBOO PaperQA | .95 | .00 |
| LongBench-v2 28k | .71 | docs overflow budget |
| ContractNLI | .00 | homogeneous-corpus failure |

**End-to-end latency (5M context, 16k window, Qwen2.5 3B→72B):**
selector 0.1s + 3B prefill 0.3s + map 0.4s + tail 0.6s = **1.4s TTFT** vs 4.4s native-on-window (3.2×), vs **impossible** native-on-5M (OOM >127k).

**LSA-under-transfer (the new capability tested this week):**

| pair | sparsity cost | verdict |
|---|---:|---|
| 1.7B→8B, 3B→72B, 7B→72B (GQA) | **.00 / +.04 / .00** | safe |
| GLM MLA | −.07…−.27 (n=15) | blocked on indexer |

---

## Part 3 — What we can productionize NOW

### Ship-ready today (validated, no new training)

1. **The dynamic harness as the huge-context front door.**
   `select_doc_level` (BM25, doc-level, options-expanded query) → 16k window → the existing mapped-prefill path.
   - Evidence: .85-.95 recall on 3 domains, 3.2× TTFT vs native-on-window, answers questions over contexts nothing can natively prefill, ~100ms selector, index reusable across questions.
   - Guardrails to encode: **window ≤16k** (mapper cliff); route ContractNLI-like homogeneous corpora and >16k single docs to fallback (native prefill of the selection, still correct — dyn_native matched oracle).
   - Integration cost: one `kvt dynamic-prefill` entry point; the arm/timing code already exists (`gpu_e2e.py`).

2. **The multibench harness as a regression gate.** `gpu_multibench.py` runs byte-exact kvt rows for 5 benchmarks against any (selector, budget, mapper) config — use it as the promotion test for every future mapper fit.

### Ship after one engineering step (no research risk)

3. **LSA on GQA source prefills for ≥64k windows.** The numerics are proven free on all three GQA pairs; their CuTeDSL kernels pass on our H100s. What's missing is plumbing, not science: precompute index maps per source model (offline PCA suffices on GQA) and serve through their SGLang plugin instead of my Python reference (which is 30-300× too slow deliberately). **Gated behind #4** because ≥64k windows currently hit the mapper cliff.

### The one research item that unlocks the rest

4. **Window-matched mapper fit (`task:dynwindow`)** — the single highest-leverage next run. Every pair showed the same bottleneck: the mapper loses .14-.32 on assembled multi-doc windows it never saw in training. The repo's eval-matched-corpus machinery does exactly this kind of fit; the multibench gives the acceptance test. Fixes the gap AND unlocks ≥64k budgets (which fixes LongBench2 + most of ContractNLI + makes #3 worth shipping).

### Explicitly NOT ready

- **MLA pairs (GLM, DeepSeek) under sparse prefill** — blocked on full-scale indexer distillation (8×H200-class) or per-head selection; measurements say don't ship anything cheaper.
- **GLM-4.7-Flash→GLM-5.3 at all** — hardware (needs 8×H200; map staged and verified, runs same-day when rented).
- **n=15-25 probe numbers as marketing claims** — promotion-grade requires the repo's paired-CI protocol at n≥300 (the harness supports it; it's GPU-hours, not code).

---

## Commit ledger

`6e66dc0a` harness + 5M recall → `4a820335` QA check → `b146f309`/`3670fb16`/`bf8bad3c` GPU e2e + timing + cliff → `4b559a22` 5-dataset bench → `70a7fe6c` LSA port + oracle probe → `0d89c716` D-LSA flat e2e → `316040b8` 4-pair replication → `4d8e43cb` summary → `ff686411`/`9a6ef621` MLA distillation iters 1-2.
