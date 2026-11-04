# Dynamic prefill harness: findings and plan

**Date:** 2026-11-02. **Status:** prototype validated on retrieval recall at 5M est. tokens and on answer quality at 1M tokens (MPS, Qwen3-1.7B).

## 1. What this is

Today the KV-transfer pipeline accelerates the prefill of whatever window it is given (A prefills, mapper converts, B decodes). The dynamic harness adds the missing front half: when the user hands us a context far beyond any sane prefill window (1M-5M+ tokens), **select the question-relevant slice first, then prefill only that slice through the mapped path.**

```mermaid
flowchart LR
    U[User: 5M-token context + question] --> C[Chunker 400-token chunks with provenance]
    C --> S[Selector: BM25 doc-level, ~50ms CPU]
    S --> W[Selected window ≤ 32k tokens original order + elision markers]
    W --> A[Model A prefill]
    A --> M[Trained KV mapper A→B]
    M --> B[Model B decodes answer]
```

The two stages multiply: at 5M tokens the selector discards ~99.4% of the context (5M → 32k), and the mapper then makes the remaining 32k prefill ~9× faster (measured 9.64× at 127k in `kv_cache-1m/results/3b72b-1m-20261022`). Native 72B prefill at 5M is not even runnable on the 8×H100 layout; the harness makes the question answerable at all, in roughly the time of a 32k source prefill plus a 50ms CPU selector.

## 2. Measured results (this machine, 2026-11-02)

Haystack: 1,654 docs, ~5.0M est. tokens (QuALITY gold articles interleaved in ContractNLI filler), 13,069 chunks of ~400 tokens, 100 real QuALITY questions. Metric: fraction of the gold article's tokens that survive selection (`mean_gold_token_recall`), and the share of questions with ≥50% gold coverage (`retrievable@50%`). Code: `dynamic_harness/`, raw JSON in `dynamic_harness/results/`.

### Flat chunk selection (question + options as query)

| selector | budget | gold recall | retrievable@50% | selector time |
|---|---:|---:|---:|---:|
| bm25 | 8k | .586 | .61 | ~30ms |
| bm25 | 16k | .671 | .73 | ~15ms |
| bm25 | 32k | .734 | .78 | ~15ms |
| tfidf | 32k | .664 | .68 | ~400ms |
| random | 32k | .011 | .00 | — |
| positional (head+tail) | 32k | .020 | .02 | — |

### Two-stage doc-level selection (score chunks, rank docs by top-3 chunk scores, take whole docs)

| selector | budget | gold recall | retrievable@50% | selector time |
|---|---:|---:|---:|---:|
| **bm25+doc** | **8k** | **.847** | **.85** | **~60ms** |
| bm25+doc | 16k | .872 | .87 | ~55ms |
| bm25+doc | 32k | .900 | .90 | ~50ms |
| tfidf+doc | 32k | .917 | .92 | ~460ms |

### Takeaways

1. **Query-aware selection is the whole game.** Query-agnostic baselines (random, head+tail positional) are at ~0-2% recall at a 0.64% retention budget. Nothing static survives 5M tokens.
2. **Granularity hierarchy matters more than the scorer.** Doc-level BM25 at an 8k budget beats flat-chunk BM25 at a 32k budget (.847 vs .734). Score at chunk level, select at document level, keep original order inside what you take.
3. **Include the answer options/expanded query in the retrieval query** (+.04-.09 recall for flat BM25).
4. **Selector cost is negligible**: ~50ms CPU on 13k chunks vs seconds-to-minutes of prefill saved. Even at 5M tokens the index build (one pass of tokenize+count) is ~10s and reusable across questions on the same context.
5. A naive hybrid (bm25+bigram rank fusion) *hurt* (ties in the sparse bigram signal polluted ranks even after tie-averaging). Keep plain BM25 as the baseline to beat; add rerankers only against this number.

### Answer quality (1M-token haystack, Qwen3-1.7B on MPS, 30 QuALITY questions)

Arms answer the same letter-scored multiple-choice question: **oracle** = gold article only, **selected** = doc-level BM25 selection from the full 1M haystack (6k budget, 8k forward cap), **none** = question+options only. File: `dynamic_harness/results/qa_1m_b6k_doclevel.json`.

| arm | accuracy |
|---|---:|
| oracle (gold doc) | .600 |
| **selected (6k from 1M)** | **.467** |
| none (floor) | .267 |

Paired: selection agrees with the oracle on 21/30; oracle-only wins 5, selection-only 1. The residual gap has two known causes: (a) the 6k budget truncates gold docs up to 8.5k tokens, and (b) ~10% of questions never retrieve the gold doc (the lexical-selector ceiling). Both are addressable (bigger budget on GPU, embedding selector). n=30 is a smoke test, not a verdict; the GPU-pod phase-3 eval uses the repo's paired-CI protocol at n>=300.

An earlier buggy run (`qa_1m_b8k_doclevel.json`, selected=.333) truncated the QUESTION tail off long prompts; `answer_letter` now always preserves the question/options and trims only the context. Keep for provenance, do not cite.

### GPU end-to-end (2026-11-03, 5M-token haystack, `gpu_e2e.py`)

The full production path ran on the pods: **select (doc-level BM25) → A prefills the window → trained mapper → sink1 + m128 native replay → B answers.** Arms on identical letter-scored questions; CUDA-synced timing. Raw JSONs in `dynamic_harness/results/gpu_e2e_*.json`.

**hannah, Qwen3 1.7B→8B** (mapper `21b4d65b1609` ridge_distill task:quality, m128+sink1), n=100:

| arm | acc @16k budget | acc @32k budget |
|---|---:|---:|
| oracle (gold doc, 8B) | .79 | .79 |
| dyn_native (8B prefills selected window) | .66 | .68 |
| **dyn_mapped (1.7B→8B on selected window)** | **.50** | **.52** |
| floor (question only) | .38 | .38 |

**deepseek_host, Qwen2.5 3B→72B** (production mapper `268fe75a2b96` = 1M-campaign G2n8-XL, m128+sink1), n=60 @16k:

| arm | acc |
|---|---:|
| oracle (72B) | .83 |
| dyn_native (72B prefills window) | .77 |
| **dyn_mapped (3B→72B)** | **.63** |
| floor | .45 |

Timing @16k (mean/question; note the 5M context does not fit ANY native prefill — these compare against native-B on the already-selected window):

| | 1.7B→8B | 3B→72B |
|---|---:|---:|
| selector | 0.08s | 0.11s |
| A prefill | 0.22s | 0.30s |
| map | 0.05s | 0.39s |
| B tail (sink+m128+question) | 0.14s | 0.57s |
| **dyn TTFT total** | **0.48s** | **1.36s** |
| native-B window prefill | 0.36s | **4.38s** |

**Timing correction (same day):** the first 72B run under-reported native prefill (0.84s) because `torch.cuda.synchronize()` only synced device 0 of the 7-GPU shard. With all devices synced (rerun, n=25, `gpu_e2e_72b_5m_b16k_timing.json` / `_b32k_timing.json`): native 72B window prefill is **4.38s @16k and 10.56s @32k**, vs dyn TTFT **1.36s / 2.42s** — the mapped dynamic path is **3.2× / 4.4× faster to first token** on the pair that matters, consistent in shape with the 1M-campaign scaling.

**Quality cliff at 32k on 3B→72B (rerun):** mapped acc fell to .36 (= floor) at a 32k budget while dyn_native held .68. The s16 mapper degrades hard when the assembled window approaches/exceeds its 32k training length (prompt = 30k+ window + question tail). At 16k the same run held mapped .52 / native .72 / oracle .80. Keep dynamic windows ≤16k for this mapper, or fit a longer-context window-matched mapper.

### Multi-dataset benchmark (2026-11-03, `gpu_multibench.py`, n=100/benchmark)

Byte-exact kvt lettered rows for the five canonical long-QA benchmarks, every benchmark document buried in ONE shared ~5.0M-est-token haystack (1,143 docs: all benchmarks' docs + ContractNLI taskdata filler, shuffled). Same four arms; question tail is the retrieval query. Raw: `results/multibench_5m_b16k.json`, `results/multibench72b_5m_b16k.json`.

**Qwen2.5 3B→72B** (production G2n8-XL mapper, m128+sink1, 16k budget):

| benchmark | n | recall | mapped | native-on-window | oracle | floor | dynTTFT | natTTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| quality_d50q10 | 100 | .87 | .60 | .86 | .87 | .47 | 1.3s | 4.4s |
| longhealth_test | 100 | .94 | .55 | .87 | .89 | .55 | 1.4s | 5.1s |
| bamboo_paperqa_16k | 84 | .95 | **.76** | .86 | .86 | .69 | 1.3s | 4.4s |
| longbench2_28k | 97 | .71 | .38 | .49 | .50 | .34 | 1.4s | 4.6s |
| contractnli_d50q10 | 100 | **.00** | .52 | .59 | .76 | .52 | 1.2s | 4.1s |

**Qwen3 1.7B→8B** (task:quality KVLingo mapper, 16k budget):

| benchmark | n | recall | mapped | native-on-window | oracle | floor |
|---|---:|---:|---:|---:|---:|---:|
| quality_d50q10 | 100 | .87 | .57 | .69 | .75 | .47 |
| longhealth_test | 100 | .94 | .48 | .79 | .82 | .50 |
| bamboo_paperqa_16k | 84 | .95 | .68 | .82 | .87 | .66 |
| longbench2_28k | 97 | .71 | .40 | .47 | .44 | .38 |
| contractnli_d50q10 | 100 | .00 | .42 | .43 | .62 | .48 |

**What the spread shows:**

1. **Selection generalizes across domains.** Fiction (QuALITY .87), medical records (LongHealth .94), scientific papers (BAMBOO .95), mixed LongBench-v2 (.71): recall stays high, and dyn_native tracks oracle within .00-.03 on the 72B for four of five benchmarks. Selector stays 70-130ms on an 11,962-chunk haystack.
2. **One real selection failure mode found: homogeneous corpora.** ContractNLI recall is .00 — the question tail is a generic NDA hypothesis ("Receiving Party may share Confidential Information...") and the haystack contains *hundreds of other NDAs* (the filler pool is ContractNLI itself), so BM25 cannot name the right contract. Nothing about the question identifies its document. This is the strongest argument for phase-2: (a) session mode where the user names the target doc, (b) embedding/entity selectors, (c) doc-id conditioning. Note dyn_native still scores .59 on the 72B *with the wrong contracts in context* — generic NDA knowledge, not retrieval.
3. **LongBench-v2 28k documents overflow a 16k budget by construction** (single docs are 16-28k tokens): recall .71 is partial-document coverage, and even oracle is weak (.50/.44 vs .35 majority) — these questions are hard with the full document. The harness needs the 32k budget here, which currently trips the 72B mapper's context cliff: budget must stay below mapper training length.
4. **Mapper gap is task-dependent.** On the 72B: BAMBOO −.10, QuALITY/ContractNLI −.26/−.07, but LongHealth −.32 (mapped barely above floor). Structured medical records appear farthest from the mapper's training distribution. The window-matched mapper fit (`task:dynwindow`) is the single highest-leverage next experiment, and the per-benchmark spread here is exactly the training-corpus recipe for it.
5. **TTFT advantage is uniform on the big pair:** 3.3-3.7× across all five benchmarks (1.2-1.4s vs 4.1-5.1s), independent of domain.

**Reading of the results:**

1. **The harness itself works at 5M tokens on the flagship pair:** 3B→72B mapped answers reach .63 vs a .45 floor and .83 oracle, and selection costs 80ms. dyn_native .77 vs oracle .83 confirms phase-1: selection loses little (−.06, within n=60 noise).
2. **The mapper step costs quality on out-of-window regimes:** mapped vs native-on-window is −.14 (72B) / −.16 (8B). The 1.7B→8B mappers were trained at stride 1 on 32k task docs but our windows are *concatenations of many documents* with elision markers — a text distribution the mapper never saw. Agreement with the native arm is only 62-71%, vs the ~91%-of-72B quality the same mapper family reports on single-document benchmarks. **Next fit: a mapper calibrated on assembled multi-doc windows (`corpus=task:dynwindow`)** — the repo's own eval-matched-corpus machinery is built for exactly this.
3. **Where the mapper TTFT win shows up:** with correct all-device sync, the 3B→72B mapped path beats native-72B window prefill 3.2× @16k and 4.4× @32k. The small 1.7B→8B pair stays below crossover at these window sizes (0.48s vs 0.36s): one H100 prefills 16k on an 8B too fast for mapping to pay. The harness win is separate and holds for both: an un-runnable 5M prefill becomes a 16k one (~312× token reduction) at ~100ms + ~.06 selection-quality cost.
4. At 5M tokens the whole-question flow runs ~1.4s TTFT on the 72B pair (vs 4.4s selection+native, vs impossible for native-full-context: the 127k OOM boundary measured in the 1M campaign).

## 3. Why this composes with the KV mapper (and what to watch)

- **Positions are contiguous after assembly.** The selected window is reassembled as one new string (original order, `[...]` elision markers) and prefilled from position 0, so RoPE handling in `kvt` is untouched. We are not stitching KV segments from non-contiguous positions — that is a known-hard variant (position re-encoding), deliberately out of scope for v1.
- The production quality arm (`m128+sink1`) and all mapper quality evidence applies unchanged: the mapper only ever sees a ≤32k prompt, which is exactly the regime where it has validated quality (QuALITY .703 / ContractNLI .687 at n=300 for 3B→72B).
- **The selected window is cacheable.** Same (context, question) → same window → source-side prefix caching still works. For multi-question sessions on one context, the chunk index is built once; windows across questions will overlap heavily, which the existing exact-prefix transport can exploit later (segment reuse is phase 3).

## 4. Risks and open questions

| risk | status / mitigation |
|---|---|
| Lexical BM25 misses paraphrase-only questions | Measured ceiling: at 32k doc-level, 8-10% of gold docs still missed. Phase 2: embedding retrieval (bge/gte class model) + BM25 union, and query expansion by the source model (it's already loaded). |
| Multi-hop / aggregation questions ("across all contracts...") need many docs | Budget split policy + per-doc caps; needs a dedicated eval (ContractNLI-style aggregate questions). Known external finding: LongBench-v2-hard questions are not solvable by retrieval alone. |
| Recall ≠ answer correctness | Measured (n=30, MPS): selected .467 vs oracle .600 vs floor .267; paired disagreements 5:1 for oracle, driven by budget < doc size and lexical misses. |
| Token estimate (bytes/4) vs real tokenizer | Fine for selection budgets (±15%); the real prefill path tokenizes exactly and can trim the window tail. |
| Chunk boundary cuts an answer | Doc-level selection sidesteps this for QuALITY-style tasks; flat mode keeps ±1 neighbor expansion. |
| Elision markers confuse the model | Markers only appear between non-adjacent chunks; doc-level mode mostly emits whole docs. Ablate markers vs plain concatenation in phase 2. |

## 5. Staged plan

**Phase 1 — selection quality (done, this machine).**
Prototype in `dynamic_harness/` (chunker, 6 selectors, budgeted order-preserving selection, doc-level two-stage mode), 5M-token recall benchmark with real QuALITY questions. Winner: **doc-level BM25, options-expanded query, 8-32k budget**.

**Phase 2 — answer quality + better selectors (this machine, then analysis pod).**
- `qa_check.py`: oracle vs selected vs none accuracy — done at n=30 (see above); rerun at n>=150 with a 16k budget on the analysis pod where forwards are cheap.
- Add an embedding selector (small encoder, CPU/MPS) and measure the paraphrase gap; try BM25 ∪ embedding union under one budget.
- Ablations: chunk size (200/400/800), top-k-per-doc, elision markers, budget sweep to find the quality knee.
- Multi-hop stressor eval where the answer spans ≥2 docs.

**Phase 3 — integrate with kvt on the GPU pod.**
- `kvt dynamic-prefill` entry point: context file + question → select → A prefill → map → B decode, reusing `evaluate_benchmark`'s arm framework (new arm label, e.g. `A->B(dyn:bm25doc:16k)@rc-<hash>`).
- Compare four arms on identical questions, paired CIs per repo rules: B-native on selected window (selection-only control), A→B mapped on selected window (full system), B-native full context where it fits (≤127k), question-only floor.
- End-to-end TTFT accounting: selector + A-prefill + map + boundary vs native-B-on-full-context; extend the `ttft_scaling.py` protocol.
- Session mode: build the chunk index once per context, reuse across questions; measure amortized cost.

**Phase 4 — learned/KV-native upgrades (research, only if phase 3 gates pass).**
- Query expansion by model A before selection (A is already resident).
- Learned selector: distill relevance from B's attention on solved examples (the "DeltaNet selector" idea already named in `prepare_deepseek_longbench_compression.py`).
- KV-level second stage: after mapping, SnapKV-style eviction inside the selected window for decode-memory savings (orthogonal, well-studied externally).
- Non-contiguous KV segment reuse across questions (position re-encoding) — hard, keep last.

## 6. How to reproduce

```bash
cd /Users/medha/Desktop/yc/kv_cache
# 5M-token recall benchmark (CPU, ~1-3 min per arm set)
research/kv-transfer/.venv/bin/python -m dynamic_harness.experiment \
  --haystack-tokens 5000000 --budgets 8000 16000 32000 \
  --selectors bm25 tfidf --questions 100 --include-options --doc-level \
  --out dynamic_harness/results/recall_5m_doclevel.json

# answer-quality check (MPS, Qwen3-1.7B; cap forwards at 8k, MPS is slow beyond)
research/kv-transfer/.venv/bin/python -m dynamic_harness.qa_check \
  --haystack-tokens 1000000 --budget 6000 --max-length 8192 --questions 30 \
  --doc-level --out dynamic_harness/results/qa_1m_b6k_doclevel.json
```
