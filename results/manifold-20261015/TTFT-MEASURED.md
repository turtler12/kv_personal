# Measured anchor-arm TTFT @32k (round 2 coordinator extras, 2026-10-16)

Replaces the estimated `ANCHOR_1024_MS = 235 ms` in frontier v3 with per-pair
MEASURED end-to-end numbers. Frontier v4 (`figures/make_frontier_v4.py` →
`frontier-quality-vs-speedup-v4.png`) reads these JSONs directly.

## Protocol

`tools/ttft_bench.py --anchor-m 0 1024` (new flag, commit `5ee606b8`; CPU
semantics test `tests/kvt/test_ttft_anchor.py`, 3 passed — m=0 is
token-identical to the historical plain-transfer path). Per arm, CUDA-synced
p50 of 10 reps after 3 warmups:

- m=0: A prefills 32768 tokens → RoPE strip → map → RoPE re-apply → B decodes 1 token.
- m=1024: A prefills + maps only [0, 31744); B natively recomputes the last
  1024 context tokens on top of the mapped cache + 1-token decode
  (one `run_on_prefix` call, same semantics as `--native-window 1024`).

Host: deepseek_host (209.20.157.40), GPUs 4-7 (72B sharded on 3×H100, A +
driver on the 4th) — same GPU class/count as the 1015 sweep. Mappers: 7B ν4
(`8570ac5a27d7`, sha prefix 4f406f00) and 14B r64 (`2757de4fa3c3`), run
configs `sweeps/1015v_nu4.json` / `sweeps/1015v_rank64.json`.

## Results (p50, ms)

| pair | native 72B | m=0 (control) | m=1024 | anchor delta | speedup m=0 | speedup m=1024 |
|---|---|---|---|---|---|---|
| q25-7B→72B ν4  | 12124 | 2223 | 3224 | +1001 | 5.46× | 3.76× |
| q25-14B→72B r64 | 12120 | 4003 | 4914 | +911 | 3.03× | 2.47× |

Raw: `raw/ttft-anchor-7b.json`, `raw/ttft-anchor-14b.json`.

## Notes

- In-run m=0 controls track the 1015 sweep closely: 7B 2223 vs 2214 ms,
  14B 4003 vs 4003 ms, native 12124/12120 vs 12180 ms. The m=1024 − m=0
  DELTA is therefore clean.
- The 235 ms estimate was ~4× too low: recomputing 1024 tokens that attend
  over ~31k mapped positions costs ~0.9-1.0 s, not the ~0.23 ms/token measured
  at 6.6k context. Real anchor speedups are 3.8× (7B) and 2.5× (14B), not the
  ~5× / ~2.9× implied by v3.
- The campaign-best framing survives: 14B r64 + anchor1k = .740 mean ≈
  14B-native quality at 2.5× the 72B TTFT (vs 14B native's 3.7×), and the 7B
  anchor arm (.717 mean) is now the better speed-quality tradeoff at 3.8×.
