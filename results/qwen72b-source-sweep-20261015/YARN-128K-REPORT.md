# YaRN 128k extension — champion maps beyond their training length (2026-10-19)

Question: do the fitted champion maps (7B ν4, 14B r64 — trained only on ≤32k positions) survive
YaRN-4 rope scaling to 124k context? **Answer: yes — quality holds, and the speedup grows.**

Protocol: `tools/long_ladder.py` on deepseek_host (72B sharded 6–7 GPUs). Same KL protocol as the
32k ladders (128-token continuation, full-vocab KL vs native 72B). New: needle retrieval *through
the mapped cache* (fact planted at 10/50/90% depth, B must greedy-decode it), and end-to-end TTFT.
`KVT_YARN=factor=4` loads BOTH models with static YaRN (rope_type yarn, orig 32768); the mapper
artifacts are byte-identical to the 32k campaign (content-space maps; only strip/apply tables change).
Docs: deterministic concatenations of held-out FineWeb (no single 124k docs exist in the corpus).

## Results (median KL / needle acc / TTFT speedup)

| L | 7B ν4 base | 7B ν4 YaRN4 | 14B r64 base | 14B r64 YaRN4 |
|---|---|---|---|---|
| 16k | .230 / .67 / ×4.8 | .289 / .78 / ×4.8 | .207 / .44 / ×3.5 | .275 / .44 / ×2.9 |
| 32k | .254 / .39 / ×5.3 | .337 / .28 / ×5.3 | .256 / .22 / ×3.4 | .299 / .39 / ×3.0 |
| 64k | — | .316 / **.92** / ×5.6 | — | .292 / .39 / ×2.9 |
| 96k | — | .373 / **.83** / ×5.8 | — | .318 / .42 / ×2.9 |
| **124k** | — | .372 / .50 / **×5.9** | — | **.292 / .67 / ×2.8** |

(native 72B TTFT grows 5s → 94s from 16k → 124k; transfer grows 1s → 16s (7B) / 33s (14B).)

## Findings

1. **Content-space maps survive YaRN extrapolation.** KL at 124k (.29–.37) is within ~.08 of the
   32k values for both champions — 4× past every position the maps were fitted on. The map acts on
   RoPE-stripped features, so YaRN's table change passes through it almost freely.
2. **The YaRN tax is small and front-loaded**: +.03–.08 KL within ≤32k (the known YaRN short-length
   degradation), then roughly flat — no blow-up with length.
3. **Needle retrieval through the mapped cache is noisy but real at 124k** (.50–.67; 3 depths × 3–6
   docs, so ±1 needle moves the number ~.1). 7B peaks mid-range (.92 @64k); both dip at 32k in the
   base runs too — the dip is a map property, not a YaRN property.
4. **Speedup grows with length** (prefill is superlinear, mapping is linear): 7B ν4 reaches **×5.9 at
   124k** (94s → 16s). This is the commercial case for transfer at long context: at 124k the 72B's
   native prefill is painful and the transfer makes it interactive.
5. Engineering: at ≥96k the full 80-layer mapped cache (~42 GB) no longer fits on the mapping GPU —
   fixed by streaming each mapped layer to its decoder layer's device (`layer_devices` in
   `map_source_cache_to_target_cache`, committed).

## Caveats

Small n (3–6 docs/length; needle ±.1), synthetic concatenated docs, no benchmark-grade evals at
>32k (QuALITY/ContractNLI have no 124k variants), KL-vs-native-under-YaRN measures transfer
fidelity, not absolute task quality of YaRN'd 72B itself. TTFT via the research path (HF forward),
not a serving engine. Raw: `raw/long-*.json`; plot: `yarn-long-context.png`.

## The "32k dip" — resolved as noise + a text confound, not an edge effect (dip probe, 2026-10-19)

Fine-grained approach to the boundary (7B ν4, no YaRN, 18 trials/point; `raw/dip-probe-7b.json`):
20k .39 · 24k .67 · 28k .61 · 30.7k .50 · 31.7k .61.

No monotone degradation toward the 32,768 RoPE/training boundary — needle at 31.7k (.61) matches 24–28k
and is *above* 20k. The RoPE-edge and map-training-edge hypotheses are refuted. The per-doc pattern
instead shows failures tracking specific pool slices (the same back-half docs collapse at several
lengths): the original 32k dip was binomial noise concentrated by a few pathological haystack
regions shared across all four configurations (which sample the same slices). Conclusion: there is
no boundary cliff; the earlier 9–18-trial points simply have ±.2 CIs, as the error bars show.
