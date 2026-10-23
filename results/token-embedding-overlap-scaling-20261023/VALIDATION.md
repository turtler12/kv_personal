# Validation and requirement traceability

| Requirement | Public or integration check | Observed result |
|---|---|---|
| Overlap mapping with source-cache prefill | `tools/overlap_scaling_campaign.py` calls `pipelined_bridged_prefix_cache` with `overlap=False` and `overlap=True` through the real Qwen2.5 3B→72B serving path | Completed on 8×H100 for 32K, 64K, 127K, 262K, and 524K |
| Compare TTFT versus context size | Same prompt pool, artifact, chunk size, model placement, and boundary-token forward for each serial/overlap pair | Results recorded in `summary.json` and the figure |
| Exercise token embeddings | Exact artifact `d327c010c5c3`, SHA-256 `cb21a362...af881`, loaded on the target mapping device | `has_embedding_residual=true`; completed through 524K |
| Preserve output correctness | Compare sampled assembled caches, boundary logits, and argmax after both schedules | Every completed point has exact cache equality, zero logit difference, and equal argmax |
| Test up to about 1M tokens | Real 1,000,000-token campaign invocation for both schedules | Both attempted and failed with source-GPU OOM; exact allocator evidence retained in raw JSON |
| Check quality | Reuse the prior matched n=300 paired benchmark because scheduling does not alter adapter math, then verify scheduling with exact logits | Pooled delta +0.0033, CI crosses zero; overlap output is exact |
| Reproducible visual and summary | Run `python3.11 results/token-embedding-overlap-scaling-20261023/analyze.py` | Produces `summary.json`, PNG, and SVG |
| Regression coverage | `python3.11 -m pytest -q tests/kvt/test_pipelined_arm.py tests/test_overlap_scaling_campaign.py tests/test_long_context_campaign.py` | 22 passed in 1.00 s |

## Feedback loop conclusion

The full public campaign path falsified the initial expectation that overlap would materially reduce token-embedding TTFT. The first 2K configuration was slower under overlap. Increasing chunks to 8K removed most scheduling overhead and substantially improved both modes, but overlap remained within roughly ±4% at all measured points and within ±0.4% at 32K, 127K, 262K, and 524K. The deployment decision is therefore serial 8K chunks, not overlap.

## Limitations

- The 32K–127K points have three repetitions. The 262K and 524K points have one repetition because each 524K schedule takes about 11.7 minutes.
- The cache-only visual reference uses 2K chunks and must not be interpreted as a matched token-embedding overhead estimate.
- 1M did not produce TTFT because the single source H100 exhausted memory before cache completion.
- Local Python 3.13 aborted while importing the ML stack. The supported Python 3.11 environment passed all mapped tests.
