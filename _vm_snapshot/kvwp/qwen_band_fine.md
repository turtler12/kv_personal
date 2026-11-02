# Qwen band-fine oracle (fixq R9): pricing "stitching"

Pair: Qwen3.5-4B -> Qwen3.8-27B. Base map: s2 (sup1k_s2_tok). Eval: gsminf@on on the HF fast path. GPUs 0 and 1 on b300,
06:50-08:40 UTC (about 3.7 GPU-h). This is a diagnostic: nothing was fitted. Full section: round 9 in
reports/1029_fix_maps_qwen_log.md on fixmaps-qwen (commit 7d6cd48b).

Each arm puts native k + v on the listed attention layers only. All other attention layers and every DeltaNet slot stay
mapped.

## Confirm (60 items)

All contrasts use a paired 95% bootstrap with 10k resamples. * = the CI excludes 0.

| arm (key) | acc | vs s2 | won / lost | loop % | cap % |
|---|---|---|---|---|---|
| s2 (cf78246b4417fa90) | .117 | - | - | 25 | 57 |
| L2: 59, 63 (baa4911fbdcbac89) | .083 | -.033 [-.117, +.050] | 3 / 5 | 30 | 60 |
| L4: 51-63 (d7397076942089bf) | .100 | -.017 [-.117, +.083] | 4 / 5 | 22 | 65 |
| L8b: 35-47 (4d69f631b270aa0c) | .767 | +.650 [+.500, +.783]* | 41 / 2 | 2 | 8 |
| L8: 35-63 (af2ff4dbe9a5fe26, R7 B) | .767 | +.650 [+.533, +.767]* | 39 / 0 | 2 | 22 |
| source qwen3.5-4b (HF) | .617 | | | 2 | 37 |

Other contrasts on confirm:
* L8b - L8: .000, 8 / 8.
* L8b - L4: +.667*, 42 / 2.
* L8b - source: +.150 [.000, +.300].

## Dev (60 items)

| arm | acc |
|---|---|
| s2 | .167 |
| L2 | .067 |
| L4 | .167 |
| L8b | .800 |
| L8 | .633 |
| source | .600 |

* L4 - s2: .000, 4 / 4.
* L2 - s2: -.100, 3 / 9.
* L8b - s2: +.633*, 39 / 1.
* L8b - L8: +.167 [+.033, +.300]*, 15 / 5.

## Readings (no decision)

* Native K/V on only the last 4 or last 2 attention layers ties s2 on both sets.
* The deep-band gain is in layers 35-47. That band alone matches or beats the whole band 35-63.
* These are oracle upper bounds: the native K/V come from the receiver's full prefill.

## Where things are

Outputs are in /workspace/experiments/fixmaps_20261030/qwen/band_fine/ (analysis, scripts, logs, rows). On the pod they are in
/root/kvt/fixq/r9/.
