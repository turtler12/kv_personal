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
