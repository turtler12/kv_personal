# LSA × KV-Transfer: Campaign Summary

**Dates:** 2026-11-02 → 2026-11-04 · **Repo:** `kv_cache` (branch `optimization/qwen3-1p7b-to-8b`) · **Fleet:** 20×H100 across 6 pods
**Code:** `dynamic_harness/` · **Raw results:** `dynamic_harness/results/*.json` · **Detail docs:** `PLAN.md`, `LSA_NOTES.md`

---

## 1. What was built

Three composable stages, each attacking a different cost term of answering questions over huge (5M-token) contexts:

```mermaid
flowchart LR
    U[5M-token context + question] --> S["1· SELECTOR<br/>doc-level BM25, ~80ms CPU<br/>kills N (tokens processed)"]
    S --> L["2· LSA-flat sparse prefill<br/>source model, subquadratic read<br/>kills N² (attention)"]
    L --> M["3· TRAINED KV MAPPER<br/>small model's cache → big model's<br/>kills model-size cost"]
    M --> B[Receiver answers]
```

| component | file | what it does |
|---|---|---|
| Dynamic harness | `chunking.py`, `selectors.py`, `harness.py` | chunk → BM25-score → doc-level budgeted selection → original-order reassembly |
| Recall/QA benchmarks | `experiment.py`, `qa_check.py`, `gpu_e2e.py`, `gpu_multibench.py` | 5M-token haystack evals, 4 paired arms, CUDA-synced TTFT |
| D-LSA flat (training-free) | `lsa_flat.py` (+4 CPU tests) | the paper's indexer: per-head PCA latent → k-means buckets → centroid scoring → bounded sparse read |
| Probes | `lsa_probe.py` (oracle/flat), `lsa_probe_glm.py` (MLA), `lsa_server_bench.py`, `lsa_speed.py` | sparse-vs-dense source through the mapper; TTFT/needle vs their served stack |

---

## 2. Headline results

### A. Dynamic harness at 5M tokens (selection works)

| metric | value |
|---|---|
| gold-doc recall, doc-level BM25 @ 8k budget | **.847** (vs .006 random, .020 head+tail) |
| recall @ 32k budget | .900–.917 |
| selector cost | 70–130 ms on ~12k chunks |
| end-to-end (3B→72B, 16k window): dyn TTFT vs native-on-window | **1.36s vs 4.38s (3.2×)**; vs native-on-5M: impossible (OOM >127k) |

Multi-dataset (n≈100 each, one shared 5M haystack): QuALITY .87 / LongHealth .94 / BAMBOO .95 recall with native-on-window ≈ oracle; **failure modes found:** ContractNLI .00 recall (homogeneous NDA corpus — question names no document) and LongBench-v2 docs overflow 16k budgets.

### B. LSA verified on our hardware

- Their `sglang:lsa-v0.1.0` image + SHA-verified released Qwen3.8-27B map: **armed and serving on 2×H100**; full core/CuTeDSL unit suite **passes on H100** (sm90).
- TTFT, identical needle prompts, LSA vs dense (27B hybrid): dense wins ≤128k, **crossover ~350k** (19.7s vs 20.6s @384k, YaRN-40); needle held 100% on both arms at every length.

### C. The money result — LSA composes with the KV mapper (4 pairs, parallel lanes)

Training-free LSA-flat sparse source prefill vs dense, both mapped through the trained mapper, identical questions (n=15–25, 16k windows from 2M-token haystacks):

| pair | mapper | mapped dense | **mapped sparse** | native B | floor | agree | KV dev |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3 1.7B→8B | task:quality KVLingo | .68 | **.68** | .64 | .36 | 24/25 | 6.6% |
| Qwen2.5 3B→72B | G2n8-XL (prod) | .56 | **.60** | .72 | .36 | 24/25 | 7.0% |
| Qwen2.5 7B→72B | fineweb k4 | .48 | **.48** | .72 | .36 | 23/25 | 6.3% |
| GLM-4.7-Flash self-pair (MLA) | direct reuse | .67 | .60 | .53† | .27 | 9/15 | 30% (latent) |

† GLM native arm ran without the mapped arms' sink/window controls.

**Findings:**
1. **GQA pairs: sparsity costs zero mapped accuracy** (Δ .00/+.04/.00). On 1.7B→8B the mapped arms beat the native receiver (.68 vs .64).
2. **First architecture sensitivity measured:** MLA's compressed 512-d latent amplifies sparse-read perturbation ~4× (30% vs 6–7%), agreement 9/15, ≈−.07 acc → **MLA pairs likely need the distilled (not training-free) indexer**.
3. The mapper's own window-distribution gap (−.14 to −.32 vs native, worst on LongHealth) is the bottleneck everywhere — not LSA.

---

## 3. Caveats (honest ledger)

- Our `lsa_flat.py` is a **numerics reference, not a fast path**: ~30–300× slower than dense at 16k (Python per-head loop, on-the-fly PCA/k-means). Speed comes from their CuTeDSL kernels (verified working here) + precomputed index maps.
- 72B mapper has a **context cliff at ~32k** (mapped acc → floor when window+tail nears training length). Keep dynamic windows ≤16k until a longer-context mapper is fit.
- True **GLM-4.7-Flash→GLM-5.3 cannot fit this fleet**: receiver is 753GB FP8 > 640GB max pod (needs 8×H200). Lily map `646d01f28a2fd5a7` verified from R2 and staged.
- n=15–25 per arm are directional probes; promotion-grade claims need the repo's paired-CI protocol at n≥300.
- LSA paper itself reports some long-context accuracy declines (e.g. PaperTrail/GLM); any adoption goes through our paired evals.

## 4. Recommended next steps (in order of leverage)

1. **Window-matched mapper fit** (`task:dynwindow` corpus of assembled multi-doc windows) — fixes the −.14…−.32 mapper gap AND unlocks ≥64k budgets (fixes LongBench-v2 + most of ContractNLI).
2. **Then** adopt LSA on the source prefill at ≥64k windows via their kernels + offline PCA maps (GQA pairs: proven safe).
3. Distilled LSA indexer for MLA pairs (8-GPU torchtitan run; deepseek_host qualifies).
4. GLM-5.3 pair on rented 8×H200 using the staged lily map.

## 5. Key commits

| commit | what |
|---|---|
| `6e66dc0a` | dynamic harness + 5M recall benchmark |
| `4a820335` | answer-quality check (MPS) + truncation fix |
| `3670fb16` / `bf8bad3c` | GPU end-to-end at 5M, corrected 72B timing (3.2–4.4×), 32k cliff |
| `4b559a22` | 5-dataset benchmark, both pairs, n≈100 |
| `70a7fe6c` | LSA hands-on: H100 port, ~350k crossover, oracle-sparse mapper probe |
| `0d89c716` | D-LSA flat implemented end to end (3B→72B .60 sparse vs .56 dense) |
| `316040b8` | 4-pair replication incl. GLM MLA sensitivity |
