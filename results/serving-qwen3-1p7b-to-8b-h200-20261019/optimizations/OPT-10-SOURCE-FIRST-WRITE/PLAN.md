# OPT-10: exact source-prefill first-write cache adoption

Status: **REJECTED FOR INTEGRATION, PROBE ONLY, DEFAULT OFF**

## Hypothesis

Transformers 4.57.3 initializes each `DynamicLayer` with empty tensors and uses
`torch.cat` for the first source-prefill K/V update. For contiguous Qwen3 K/V,
adopting those tensors on the first write should remove the empty-cache copy
without changing SDPA arithmetic. The guard accepts Qwen HND views whose last
(head-dimension) stride is one, rather than requiring whole-tensor contiguity.
Every later update delegates to the upstream `DynamicLayer.update`
implementation.

## Safety boundary

- No runtime service file is changed.
- The candidate runs only with `--enable-candidate`.
- The probe requires exactly Transformers 4.57.3 and, by default, an H200.
- First-write adoption fails closed for non-tensors, non-rank-4 or mismatched
  K/V, empty updates, dtype/device mismatch, and tensors whose last dimension
  does not have unit stride. This admits the Qwen HND views observed by the probe
  without admitting arbitrary strided head dimensions.
- Configurations containing anything other than plain dynamic layers are
  rejected. Sliding, static, hybrid, quantized, offloaded, and compiled caches
  are deliberately unsupported.

## Gates and timing

At 32 and 13,350 source tokens, compare baseline and candidate for:

1. candidate pointer adoption at every source layer;
2. bitwise source K/V, source last logits, and source top-1;
3. bitwise mapped target K/V;
4. bitwise target-boundary K/V, logits, and top-1;
5. the next 32 greedy target tokens;
6. direct synchronized CUDA and wall timing for source prefill and the complete
   source-prefill, map, target-boundary, and 32-token greedy pipeline.

The probe raises instead of writing a success result if any exactness gate fails.
The integration decision additionally requires a non-regressing long-context
end-to-end p50. The H200 run passed every exactness gate but failed that
performance criterion, so the candidate remains unintegrated. See `RESULT.md`.

## Exact H200 command

From the repository root, in the frozen H200 environment:

```bash
python results/serving-qwen3-1p7b-to-8b-h200-20261019/optimizations/OPT-10-SOURCE-FIRST-WRITE/raw/opt10_source_first_write_probe.py \
  --enable-candidate \
  --mapper /opt/kvt-artifacts/G2n8sup1k.safetensors \
  --expected-digest b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a \
  --lengths 32 13350 \
  --greedy-tokens 32 \
  --output /opt/opt10-source-first-write.json
```
