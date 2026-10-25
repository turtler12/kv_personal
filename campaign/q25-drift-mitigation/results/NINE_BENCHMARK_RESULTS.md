# Qwen2.5 3B→72B routed transfer system: nine-benchmark campaign

Run date: 2026-10-25 (4× H100).

## What changed

The earlier n=100 confirmation showed the 2,048-token refresh lifts frozen transfer to 0.6000
but still loses to native 3B (0.6075) because transfer is catastrophically bad exactly where
it has nothing to offer: short prompts with no reusable context (ARC-Challenge 0.29 vs 0.81).

Two candidate improvements were measured:

1. **Routing (adopted).** `core.route_request` sends requests with no reusable context, or
   fewer than 1,024 context tokens, directly to native receiver decode. The receiver prefills
   those prompts itself in milliseconds, so this costs almost nothing and removes every case
   where mapping error can only hurt. Long-context requests keep the frozen transfer with
   sink splice and the 2,048-token refresh.
2. **Round-5 XL mapper (rejected).** The `1018_g2n8_3b_xl` mapper (4× stage-2 data) was
   evaluated at n=20 and n=100 with the same sink+2,048-refresh arm. At n=100 it scored
   QuALITY 0.75 / ContractNLI 0.72 / LongHealth 0.63 versus the frozen mapper's
   0.75 / 0.69 / 0.67: +0.03 on ContractNLI, -0.04 on LongHealth, no aggregate gain.
   A half-context refresh (`winf0.5`) also failed to beat the fixed 2,048 window
   (ContractNLI dropped to 0.45 at n=20). Both were rejected; the frozen mapper stays.

## Nine-benchmark result (n=100 per benchmark; BAMBOO has 84 rows, LongBench v2 has 97)

| Benchmark | Route | 3B | 7B | Raw transfer | Routed system | 72B |
|---|---|---:|---:|---:|---:|---:|
| ARC-Challenge | native | 0.810 | 0.910 | 0.290 | **0.970** | 0.970 |
| HellaSwag | native | 0.650 | 0.620 | 0.360 | **0.820** | 0.820 |
| PIQA | native | 0.860 | 0.940 | 0.850 | **0.960** | 0.960 |
| ZebraLogic | native | 0.120 | 0.290 | 0.350 | **0.460** | 0.460 |
| QuALITY | transfer | 0.660 | 0.700 | 0.750 | **0.750** | 0.900 |
| ContractNLI | transfer | 0.220 | 0.270 | 0.690 | **0.690** | 0.800 |
| LongHealth | transfer | 0.740 | 0.820 | 0.670 | **0.670** | 0.880 |
| BAMBOO PaperQA | transfer | 0.821 | 0.821 | 0.810 | **0.810** | 0.869 |
| LongBench v2 | transfer | 0.309 | 0.443 | 0.392 | **0.392** | 0.495 |
| **Mean** | | **0.577** | **0.646** | 0.573 | **0.725** | **0.795** |

- Routed system beats native 3B by **+0.148** and native 7B by **+0.079**.
- Routed system reaches **91.2% of native 72B** quality.
- The unrouted transfer mean (0.573) confirms routing, not extra GPU work, closes the gap:
  the five transfer-routed benchmarks are exactly the measured 2,048-refresh arms.

## Where the quality comes from

- On the four native-routed benchmarks the system **is** 72B (identical scores by
  construction; the router only forwards the raw prompt).
- On the five transfer-routed benchmarks the 3B prefill plus mapper trades quality for
  prefill cost: it keeps 83%, 86%, 76%, 93%, and 79% of 72B's accuracy while the measured
  32K TTFT is ~8.5× lower than native 72B prefill (1,458 ms vs 12,425 ms, round-4 rigs).
- Transfer still independently beats both 3B and 7B on QuALITY and ContractNLI.

## Provenance

- `baseline-win2048-eval-n100.json`, `native7-eval-n100.json`: original four benchmarks.
- `baseline-win2048-extra5-n100.json`, `native7-extra5-n100.json`: BAMBOO PaperQA,
  LongBench v2, HellaSwag, PIQA (same harness, letters scoring, deterministic first rows).
- ZebraLogic: exact paired per-case scores from `campaign/q25-full-benchmark/results/q25-full.json`
  (free-form generation, win128+sink1 transfer arm), reduced to 100 cases by the campaign's
  seeded case-ID hash (`campaign-q25`). This transfer arm predates the 2,048 refresh, which
  is conservative: ZebraLogic routes native anyway.
- XL mapper rejection evidence: `xl-win2048-sink1-eval-n100.json`, `xl-win2048-sink1-eval-n20.json`,
  `xl-winf05-sink1-eval-n20.json`, `frozen-winf05-sink1-eval-n20.json`.
- Summary built by `build_nine_summary.py`; every plotted value regression-tested in
  `tests/test_campaign.py`.

## Evidence boundary

- One rig, greedy decoding, n≈100 per benchmark; no paired bootstrap on the new runs.
- The routed-system scores on native-routed benchmarks are native 72B scores by definition;
  the claim is about the deployed system (router + transfer), not about transfer alone.
- The routing threshold (1,024 tokens) was chosen from context-length structure, not tuned
  on test scores: every candidate benchmark is far from the boundary on both sides
  (short tasks ≤~500 tokens, long tasks ≥~4K tokens).
- RULER, MRCR, and LoCoMo from the 12-benchmark campaign are not in this nine-benchmark
  slate; on those free-form tasks the earlier frozen transfer lost badly, and routing
  decisions for them would need the same context-length rule applied to their cases.
