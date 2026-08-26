# V5 partial recomputation causal screen

## Question

Can mapped lower-layer KV from Qwen3-32B improve a frozen Qwen3-8B decoder if Qwen3-8B recomputes its upper prefix layers?

## Method

This was a non-deployable causal screen on two H100 80GB GPUs. For each target boundary, the run combined:

1. Qwen3-32B prefill and the frozen k=2 ridge mapper for lower target KV layers.
2. The exact native Qwen3-8B prefix hidden state entering the selected boundary.
3. Real frozen Qwen3-8B execution from that boundary through layer 35 to materialize upper KV.
4. Frozen Qwen3-8B decoding.

The screen used 24 previously frozen selection-only 4K RULER cases, six cases from each of four retrieval tasks. It did not open kill-gate or final-only cases.

## Results

| Arm | Upper 8B layers recomputed | Theoretical target-layer speedup only | Macro F1 | Delta vs native 8B |
|---|---:|---:|---:|---:|
| Native 8B | 36 | 1.00× | 97.62% | reference |
| Ridge only | 0 | n/a | 0.00% | −97.62 pp |
| Boundary 12 | 24 | 1.50× | 97.62% | 0.00 pp, 95% CI [−2.38, +2.38] |
| Boundary 18 | 18 | 2.00× | 89.34% | −8.28 pp, 95% CI [−14.43, −2.48] |
| Boundary 24 | 12 | 3.00× | 0.00% | −97.62 pp |
| Boundary 30 | 6 | 6.00× | 0.00% | −97.62 pp |

Boundary 12 had 2 paired wins, 20 ties, and 2 losses versus native 8B. It changed the generated response on 23 of 24 cases but produced no net F1 gain. The paired CI lower bound was −2.38 percentage points, narrowly below the frozen −2.00-point gate. Boundary 18 was significantly worse, and boundaries 24 and 30 collapsed to the ridge baseline.

All arms generated the fixed 64-token budget and were therefore marked truncated. Scoring remains comparable across paired arms because answer atoms occurred within the fixed window, but this is a selection screen rather than a final generation-quality result.

## Decision

**Stop and do not train the conditional static hidden bridge.** Boundary 12 restored native-8B mean retrieval quality but did not outperform native 8B, while cheaper boundaries lost quality sharply. The current mapped-lower-KV plus native-compatible-boundary mechanism therefore does not provide evidence for enriched-cache quality transfer.

## One-sentence conclusion

**Recomputing the upper 24 of 36 Qwen3-8B layers recovered native 8B F1 exactly at 97.62%, but delivered 0.00-point improvement with a paired 95% CI of −2.38 to +2.38 points, so the frozen promotion gate failed.**

## Evidence

- Protocol: `configs/kv-transfer/qwen3-32b-to-8b-partial-recompute-v4-protocol.json`
- Raw rows: `results/kv-transfer/qwen3-32b-to-8b-partial-recompute-v4-20260826/full/results.jsonl`
- Canonical report: `results/kv-transfer/qwen3-32b-to-8b-partial-recompute-v4-20260826/full/report.json`
- Summary: `results/prefill_big_decode_small/v5_partial_recompute_causal_screen.json`
- Graph: `results/prefill_big_decode_small/v5_partial_recompute_causal_screen.png`
