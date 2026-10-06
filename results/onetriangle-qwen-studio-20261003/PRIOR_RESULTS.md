# Prior Results Survey for OneTriangle Qwen Studio

This inventory summarizes reports already present in this repository. It was
retrieved for planning; no experiment was rerun and no report is a claim that a
new studio mapper has been validated. Most text results use synthetic factual
recall, so they are not evidence of general coding, RAG, or arbitrary-document
quality.

| Campaign | Retrieved evidence | What it establishes | Limitation / decision |
| --- | --- | --- | --- |
| TinyLlama 1.1B → Qwen3 4B | `results/cross-family-20260925/selected-result.json` | 187/192 mapped versus 192/192 native on an eight-record color-recall task. | A scoped small-scale result; no acceleration and not a general-language result. |
| Llama 3.1 8B → Qwen3 14B | `results/cross-family-scale-20261001/CONTINUATION.md` | 726/768 mapped versus 768/768 native synthetic-recall answers. | Failed the per-length quality gate at 512 and 1024 tokens; do not use as a product-quality mapper. |
| Llama 3.1 8B → Qwen3 32B | `results/cross-family-scale-20261001/remote-evidence/campaign-32b-recovery-v1/32b-full-expandable-l6/heldout-summary.json` | 705/768 mapped versus 767/768 native; a real trained cache mapper on two H100s. | Failed every mapped/native five-point quality-gap bucket. The selected `best.pt` is an engineering baseline, not a behavior-certified checkpoint. |
| Sparse Llama 8B → Qwen3 14B | `results/cross-family-sparse-20261002/RESULTS.md` | Sparse alignment reduces mapping overhead while preserving dense output/EOS behavior. | Sparse and dense quality were identical; it is a performance transform, not a quality repair. |
| Sparse Llama 8B → Qwen3 32B | `results/cross-family-sparse-scale32-20261002/RESULTS.md` | At 8K, sparse transfer was 471 ms versus native 1,217 ms, with 61/64 versus native 64/64 recall. | The frozen quality gate failed at 2K and 4K. This is a valid negative quality result despite real latency savings. |
| Cross-family speed | `results/cross-family-speed-20261002/RESULTS.md` | Optimized folding, alignment, and cache building reduce overhead. | Existing optimization did not beat native Qwen under its quality/timing protocol. |
| Cache-alignment optimization | `results/cache-alignment-optimization-20260928/README.md` | Documents compatibility, numerical, and kernel/cache-building engineering work. | Not a behavioral evaluation or transferable-cache acceptance. |
| Four-model communication | `results/four-model-communication-20260926/natural-pure-kl-coverage-v1/comparison-v1.json` | Broad natural-data training can improve relative KL/control metrics. | It did not qualify behaviorally; pure cache-MSE, CE, or KL improvements are not a release criterion. |
| ABC frontier review | `results/abc-frontier-20260916/CONCLUSIONS.md` | Direct Qwen3 8B → 32B and partial suffix repair did not recover native target trajectories. | Recommends receiver-conditioned behavioral distillation instead of more reconstruction-only sweeps. |
| Ultravox 70B → 8B audio | `results/ultravox-70b-to-8b-audio-20260830/summary.json` and `three_way_summary.json` | 81.7% transferred versus 69.0% native 8B heldout audio accuracy, while retaining 99.7% of 8B decode TPS. | Serialized full TTFT was 7.69× native 8B; narrow audio evidence, not a text-serving result. |
| Ultravox 8B → 1B behavioral residual | `results/abc-frontier-20260916/CONCLUSIONS.md` | The repository review records a rank-64 sequence-distillation residual as a positive behavioral-adapter precedent. | It is a domain-specific audio result and must be re-established for Qwen. |
| Qwen2.5 72B scale campaign | `results/cross-family-scale72-20261003/CONTINUATION.md` | Staged data/protocol and a smoke only. | No completed 72B quality or latency result exists. |

## Reusable engineering components

- `research/router/research/real_kv_transfer/cross_family_prefill.py` provides
  `CacheTranslator`: normalized affine ridge initialization plus a layerwise
  low-rank SiLU residual.
- `research/router/research/real_kv_transfer/cross_family_optimized.py` folds
  mapper normalization for BF16 inference and builds target caches in chunks.
- `research/router/research/real_kv_transfer/cross_family_multigpu.py` contains
  target-cache construction for sharded receiver placement.
- `research/router/research/real_kv_transfer/ultravox_residual.py` is the
  closest behavioral-residual reference surface.

## Implication for the studio mapper

The Qwen3-8B → Qwen3-32B studio campaign should use the document-QA corpus in
`demos/onetriangle-transfer/dataset.py`, frozen base models, and a
receiver-conditioned behavioral objective. Select checkpoints on development
answer/EOS and teacher-continuation metrics, report full source-prefill plus
mapping plus target-decode latency, and keep an exact native-target baseline.
The cache mapper is approximate unless such an evaluation passes; raw KV tensors
from different Qwen checkpoints must never be treated as directly compatible.
