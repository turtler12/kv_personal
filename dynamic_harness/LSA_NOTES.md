# LSA (Latent Sparse Attention) hands-on test — 2026-11-04

Tested Prefrontal's LSA (arXiv 2610.42147, Apache-2.0) on our pods, three ways:
their released serving stack, their unit tests, and the integration question that
matters to us — does a sparse-prefilled source cache survive our KV mapper?
Raw JSONs in `results/lsa_*.json`.

## 1. Their stack runs on our H100s

- `ghcr.io/prefrontal-ai/sglang:lsa-v0.1.0` + released Qwen3.8-27B map
  (`d-lsa-weights-v1`, SHA-verified) on deepseek_host, tp=2 over two H100s.
  Server logs `lsa-lsa: armed`; coherent completions; needle retrieval correct.
- Their unit suite (core + kernels incl. CuTeDSL Hopper paths): **all pass on
  H100** (sm90; paper used H200). Only training-extra and in-image sglang tests skip.

## 2. Measured TTFT and needle, LSA vs dense, same GPUs, same prompts

Qwen3.8-27B (hybrid: full attention every 4th layer), single synthetic needle at
depth 0.25/0.75, streaming TTFT (`lsa_server_bench.py`):

| context | dense TTFT | LSA TTFT | needle both |
|---:|---:|---:|---|
| 32k  | 1.3s | 1.9-5.3s* | OK |
| 64k  | 2.1s | 3.2s | OK |
| 128k | 4.8s | 5.9s | OK |
| 256k (YaRN-40) | 14.8s | 16.5s | OK |
| 384k (YaRN-40) | 20.6s | **19.7s** | OK |

*first-request warmup inflates the first LSA point.

**Reading:** on this *hybrid* model (only 12 of 48 layers are full attention) the
crossover on our H100s is ~350k tokens, and the curve shape matches the paper:
LSA's advantage compounds with length (paper's 22.7×/72.4× are at 10M on H200,
per-layer). Below ~128k LSA costs a little (index build + host-side selection with
prefill CUDA graphs off). Quality: needle held at every length on both arms —
no retrieval loss from LSA in this range.

## 3. The integration question: sparse source cache -> our mapper (lsa_probe.py)

LSA changes what each query *reads*, which changes every post-layer-1 hidden
state, which changes the K/V the mapper was trained on. We tested the oracle
version of LSA's read (true-score top-k + sink + window — an upper bound on LSA's
own selection quality) inside the 3B source prefill, then mapped to the 72B with
the production G2n8-XL mapper (n=25, 16k dynamic-harness windows from a 2M haystack):

| arm | acc |
|---|---:|
| native 72B on window | .72 |
| mapped, dense source | .56 |
| **mapped, sparse source** | **.52** |
| floor | .36 |

- **Sparse vs dense mapped answers agree 24/25**; mean K deviation 1.8% rel-Frobenius.
- **Conclusion: the mapper is robust to a sparse-attended source cache.** The KV
  perturbation from sparse prefill (~2%) is far below the mapper's own error
  budget. LSA on the source model composes with KV transfer.

## 3b. Full D-LSA (flat, training-free) implemented end to end (2026-11-04)

Beyond the oracle probe, `lsa_flat.py` implements the paper's actual flat
design as a transformers attention hook on the source model - latent index
space (per-head PCA of the sequence's own keys, GQA-collapsed queries, the
paper's training-free "pca-step0" variant), bucketed keys (spherical k-means
in the latent, documented stand-in for Ward), and the bucket-scored read:
queries score CENTROIDS (linear in T), open top-p buckets, attend over
selection + sink + window only (gather-based, bounded keys/query).
CPU-tested: full-coverage == dense, early rows exact, finite (4 tests).

Same harness, same 3B->72B production mapper, n=25, 16k windows from 2M tokens
(`results/lsa_flat_probe_72b_b16k.json`):

| arm | acc |
|---|---:|
| native 72B on window | .72 |
| mapped, dense source | .56 |
| **mapped, REAL LSA-flat source** | **.60** |
| floor | .36 |

- Sparse-dense agreement 24/25, mean K deviation **7.0%** - 4x the oracle
  indexer's 1.8%, and the mapped answers *still* match (the .60 vs .56 gap is
  n=25 noise; the point is no degradation).
- **The entire 3-stage pipeline ran end to end with the real clustered
  indexer**: 5M-haystack selection -> LSA-flat 3B prefill -> trained mapper ->
  sink1+m128 -> 72B answers. Quality holds at every stage boundary.
- Speed of THIS implementation is not the claim: a per-(layer,head) Python
  loop with on-the-fly PCA+k-means costs ~23s vs 0.3s dense at 16k
  (`results/lsa_speed.json`). The selection itself is linear in T by
  construction; the fast path is their CuTeDSL kernels (verified passing on
  our H100s, section 1) + precomputed index maps. What we validated here is
  the thing kernels cannot change: **the numerics compose**.

## 3c. Cross-pair replication (2026-11-04, parallel lanes on 3 pods)

The same `lsa_probe --indexer flat` protocol (n=25 letter-scored QuALITY
questions, 16k harness windows from a 2M-token haystack, sink128/win1024/
top_p16/bucket128 flat indexer, m128+sink1 mapped arms) across four pairs:

| pair | mapper | mapped dense | **mapped sparse** | native B | floor | agree | kdev |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen3 1.7B→8B | task:quality KVLingo | .68 | **.68** | .64 | .36 | 24/25 | 6.6% |
| q25 3B→72B | G2n8-XL (prod) | .56 | **.60** | .72 | .36 | 24/25 | 7.0% |
| q25 7B→72B | fineweb k4 | .48 | **.48** | .72 | .36 | 23/25 | 6.3% |
| glm4.7-flash self-pair (MLA) | direct reuse | .67 | **.60** | .53† | .27 | 9/15 | 30%‡ |

† the GLM "native" arm ran without the mapped arms' sink/window controls, hence below mapped.
‡ MLA latent rel-Frobenius (not GQA key-space): the compressed 512-d latent amplifies
sparse-read perturbation ~4× vs GQA pairs, and agreement drops to 9/15 — the first
architecture-dependent sensitivity we have measured for LSA-under-transfer.

**Replication verdict: the composition result holds on every pair tested,
with one architecture caveat.**
Sparse-source mapped accuracy equals or exceeds dense-source mapped accuracy on
all three Qwen GQA pairs (Δ = .00, +.04, .00), with 23-24/25 answer agreement at
6-7% key deviation. On 1.7B→8B the mapped arms even beat the native receiver
(.68 vs .64) - the task-matched mapper is that strong on QuALITY windows.
The 7B→72B mapper (fineweb-generic, k=4) is the weakest absolute mapper
(.48 vs .72 native) but sparsity STILL costs nothing on top - the mapper's own
window-distribution gap, not LSA, is the bottleneck everywhere.
On the MLA architecture (GLM-4.7-Flash self-pair) sparsity costs ≈.07 acc at
30% latent deviation: **LSA-under-transfer is architecture-sensitive - GQA
robust, MLA borderline** - the distilled (not training-free) indexer is likely
required for MLA pairs.

Known fleet constraint: the true GLM-4.7-Flash→GLM-5.3 pair cannot run here -
GLM-5.3 is 753GB FP8 (lily config: needs 8×H200/7×B200); our largest pod is
8×H100 = 640GB. The lily-format map (`646d01f28a2fd5a7`, R2) is downloaded and
compatible-checked; the pair is ready to run the day bigger hardware exists.

## 3d. Distilled indexer for the MLA source (2026-11-05, nipun 4×H100)

The MLA sensitivity above motivated the paper's fix: distill the indexer
instead of using PCA. `glm_distill_indexer.py` runs the paper's recipe at
small scale on GLM-4.7-Flash: capture dense-prefill attention targets (12 ×
16k windows, disjoint seed from the probe; per layer head-pooled K/Q + true
head-summed logits for 128 sampled queries), then train per-layer Wq, Wk
(64-d latent, warm-started from PCA) by KL to the true long-range attention
distribution. ~2 min capture + ~2 min train on one H100. Early lesson: the
first train run NaN'd (0·−inf rows in the masked KL); fixed by masking rows
before softmax + grad clipping.

**Intrinsic indexer quality (held-out doc, recall@2048 of true top keys):**
PCA .655 → distilled **.686**, improving 35/47 layers (biggest gains in the
late layers where PCA was worst, e.g. L42 .485→.654). Report:
`results/glm_distill_report.json`.

**End-to-end probe (same 15 questions as 3c, `--maps`):**

| indexer | mapped dense | mapped sparse | agree | latent dev |
|---|---:|---:|---:|---:|
| PCA (3c) | .67 | .60 | 9/15 | 30.1% |
| distilled | .67 | .47 | **12/15** | 29.3% |

**Honest reading - the distillation improved what it optimizes, and that was
not enough:**
1. The indexer itself got better (recall +.03, 35/47 layers; answer-level
   agreement 9/15 → 12/15, disagreements 6 → 3).
2. But sparse accuracy went .60 → .47 at n=15 - the three remaining
   disagreements all flipped to wrong answers this time (at n=15, 2 flips =
   .13). And the latent deviation barely moved (30.1% → 29.3%): a +3pt recall
   gain still leaves ~1 in 3 of the true top-2048 keys unselected.
3. Conclusion sharpened, not reversed: **the MLA bottleneck is indexer
   recall, and closing it needs the full-strength distillation** (the paper
   trains on far more data with the serving latent dimension and Ward
   clustering, 8×H200-scale), not a 4-minute 12-window fit. Secondary factor:
   our GQA probes select per-KV-head; the MLA probe shares ONE keep-set
   across all 20 heads (as GLM-5.3's own DSA does), so every selection error
   hits every head simultaneously - per-head selection at prefill time is an
   untested lever that needs no training at all.

**Iteration 2 - bucket-budget sweep (offline on captured targets, then live):**
offline bucket-recall on held-out capture showed the dominant knob is top_p
(buckets opened per query), not the projection: at top_p=16 the keep-set holds
only 3-27% of the true top-2048 keys on the weakest layers; at top_p=64 it
reaches .73-.78, with the distilled maps beating PCA at EVERY operating point
(up to +.22 at layer 42). Live probe at top_p=64 + distilled maps
(`results/lsa_flat_probe_glm47flash_distilled_p64_b16k.json`):

| config | sparse acc | agree | latent dev |
|---|---:|---:|---:|
| PCA, p16 | .60 | 9/15 | 30.1% |
| distilled, p16 | .47 | 12/15 | 29.3% |
| distilled, p64 | .40 | 10/15 | **19.2%** |

The cache got much closer to dense (30% → 19%) - and answers did NOT follow
(all three configs sit within 2-3 flips of each other at n=15, where one flip
is .067). **Final MLA verdict for this campaign: the MLA latent's answer
behavior is not a monotonic function of cache deviation at these budgets -
agreement stays in the 60-80% band whatever we do training-free-adjacent,
versus 92-96% on every GQA pair.** The GQA/MLA architecture split is the
durable finding; cheap distillation moves intrinsic metrics, not answers.
What would settle it: the full-strength distillation (much more data, the
serving latent width, Ward clustering) or per-head selection - both are
beyond a few-hour budget and documented as the next experiments.

## 4. What this means for the dynamic harness

1. **Adopt nothing at ≤16k windows** — LSA costs time there and our windows are 16k.
2. **The 3-stage stack is validated in principle**: selector (kills N) + LSA
   source prefill (kills N² — crossover ~350k even on a hybrid; much earlier for
   dense-attention models like Qwen2.5-3B where ALL layers are quadratic) +
   mapper (kills model-size cost), and #3 confirms stages 2 and 3 compose.
3. **To use it for real on our pairs**: Qwen2.5-3B has no released map → either
   their training-free PCA variant (unvalidated upstream) or the D-LSA indexer
   distillation (torchtitan, 8×GPU — deepseek_host qualifies). Worth doing when
   the window-matched mapper fit unlocks ≥64k windows; not before.
4. Caveat kept: paper itself reports some long-context accuracy declines
   (e.g. PaperTrail on GLM); any adoption goes through the repo's paired-CI evals.

## Reproduce

```bash
# container (deepseek_host)
sudo docker run -d --name lsa-serve --gpus '"device=4,5"' --shm-size 32g --network host \
  -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -v ~/latent-sparse-attention:/workspace/latent-sparse-attention:ro \
  -v ~/lsa-maps:/maps:ro -v ~/hf:/hf ghcr.io/prefrontal-ai/sglang:lsa-v0.1.0 sleep infinity
sudo docker exec lsa-serve pip install --no-deps /workspace/latent-sparse-attention
# serve with the lsa block (see README); bench: dynamic_harness/lsa_server_bench.py
# mapper probe: python -m dynamic_harness.lsa_probe --prefill q25-3B --decode q25-72B ...
```
