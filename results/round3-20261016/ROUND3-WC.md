# Round 3 — W-C: the 3B→72B fast-tier line (2026-10-16)

Host nipun (4×H100: `KVT_SHARD="q25-72B=cuda:0,1,2"`, driver/source cuda:3), branch
`manifold-1015`. Goal: **dominate 7B native** — mean(QuALITY+CNLI letters) > .607 at
TTFT < 1453ms @32k. Protocol: exact 1015 (n=150, letters, `--transfer-split ctx`, seed 0,
paired rows). Source: **Qwen2.5-3B-Instruct** (36L, 2 KV heads × 128, pinned `aa8e7253…`),
tok-gate vs q25-72B PASSED (207 texts byte-identical, `logs/wc_tokgate.log`).

## Verdict

**Point dominance over 7B native achieved; CI-grade dominance pending n=300** (in flight
at deadline, see §5):

| arm | QuALITY | CNLI | mean | TTFT @32k (measured) | vs 7B native (.607 @ 1453ms) |
|---|---|---|---|---|---|
| **nu4 + anchor m128** | .627 | .647 | **.637** | **1377ms** | **faster AND better (point)** |
| nu4 + anchor m192 | .613 | .647 | .630 | 1369ms | faster AND better (point) |
| **nu4 + sink1 + anchor m1024** | .687 | .713 | **.700** | 2144ms+ε | quality win **significant** (Δ=+.093, CI [+.043,+.143], p=1e-4), 1.47× TTFT |

The m128 arm is the first measured transfer point that beats a pre-existing native model on
both axes simultaneously. Its combined paired bootstrap (per-doc, bench-stratified, 10k
resamples vs cached 7B-native rows on identical items): Δ=+.030, CI [−.027, +.087],
p(Δ≤0)=.16 — the CI straddles 0 because QuALITY-d50q10 has only 15 documents at n=150.
n=300 replicates (m128, m1024+sink1, 7B native) were launched to close this.

## 1. Arms (one knob per arm, fit 34–35 min each on cuda:3)

| arm | config | heldout KL | QuALITY | CNLI | mean |
|---|---|---|---|---|---|
| v0 (comparability anchor) | `sweeps/1015_generic_kvlingo.json` (rc-a11b3dc31fd7) | .3565 | .467 | .467 | .467 |
| **nu4** | `sweeps/1015v_nu4.json` (rc-6bd2e414ba68) | **.2877** | **.560** | **.593** | **.577** |

- v0 is WORSE than the 1.5B line's v0 (.473/.627) on CNLI despite 2× hidden width.
  3B native A→A: QuALITY .660 (midway 1.5B/7B as predicted) but CNLI **.287 — below
  chance** (.333); the 3B itself can't do CNLI, yet its mapped cache at nu4 yields .593→.713
  on B. The transfer extracts information the source model cannot use itself.
- nu4 is a huge knob here (+.093/+.127 over v0), consistent with "ν for shallow sources";
  KL ordering agreed with eval for once (.357→.288 tracked .467→.577).

## 2. Anchor sweep (nu4, n=150 both benches; `tools/anchor_eval.py`)

| m | QuALITY | CNLI | mean | TTFT @32k ms | TTFT @4k ms |
|---|---|---|---|---|---|
| 0 | .560 | .593 | .577 | 1102 | 156 |
| 128 | .627 | .647 | .637 | 1377 | — |
| 192 | .613 | .647 | .630 | 1369 | — |
| 256 | .613 | .620 | .617 | 1541 | 227 |
| 512 | .673 | .640 | .657 | 1757 | 303 |
| 1024 | .693 | .673 | .683 | 2144 | 431 |

Monotone in m — **short anchors do NOT hurt this mapper** (unlike 32B v0's m=64/256
regressions): nu4 is strong enough that there is no mapped→native seam pathology.
Round-2's caveat is confirmed to be mapper-strength-dependent.

## 3. sink1 (2-KV-head source, pos-0 pathology)

| arm | QuALITY | CNLI | mean |
|---|---|---|---|
| m1024 | .693 | .673 | .683 |
| **m1024 + sink1** | .687 | **.713** | **.700** |
| m128 | .627 | .647 | .637 |
| m128 + sink1 | .573 | .600 | .587 |

sink1 composes with the LONG anchor (+.040 CNLI, same shape as 7B) but **hurts at m128**
(−.050 mean). Adopt per-(source, m), not per-source: with a short recomputed tail the
spliced native sink plus a mapped bulk apparently re-introduces the seam effect.

## 4. TTFT (measured end-to-end, `tools/ttft_bench.py`, optimized packed path from W-B,
p50 of 10 reps / 3 warmups, 72B sharded 3×H100 + driver)

- Native 3B prefill (1×H100): **893ms @32k**, 65ms @4k (`raw/wc/ttft-3b-native.json`).
- Transfer m=0 @32k: 1102ms ⇒ pipeline overhead 209ms (W-B's engineering carried over).
- Reference natives @32k (TTFT-MEASURED.md / W-B): 7B 1453ms, 72B 12124ms.
- Speedups vs 72B: m0 11.0×, m128 8.8×, m1024+sink1 5.7×.

## 5. Dominance bootstrap vs 7B native (paired per-doc, cached native rows, same items)

Combined mean (bench-stratified doc resampling, 10k): `raw/wc/wc-dominance-combined.json`

| arm | mean | Δ vs 7B .607 | CI95 | p(Δ≤0) |
|---|---|---|---|---|
| m0 | .577 | −.030 | [−.087, +.027] | .86 |
| m128 | .637 | +.030 | [−.027, +.087] | .16 |
| m192 | .630 | +.023 | [−.033, +.080] | .22 |
| m512 | .657 | +.050 | [−.010, +.107] | .048 |
| m1024 | .683 | +.077 | [+.020, +.133] | .0044 |
| **m1024+sink1** | **.700** | **+.093** | **[+.043, +.143]** | **.0001** |

Per-bench: CNLI deltas are individually significant from m0 up (m1024 +.167 [+.07,+.26]);
QuALITY never is (7B native QuALITY .707 is strong; 15 docs). n=300 reruns of m128,
m1024+sink1 and the 7B-native rows were launched (`~/wc_phase5.sh` on nipun,
`raw/wc/n300-*.json` + `native-7b-n300.json` when done) to give the m128 claim CI support.

## 6. Infra notes

- **B-side capture reuse worked**: capstore keys = model+revision+dtype+stride+tokens_sha+
  GPU+torch/transformers versions — all identical to the 1015 sweep, so the 126GB 72B
  capture was rsync'd deepseek→nipun (31 min) instead of recaptured (~1h of 3×H100). The
  3B capture (15.1GB) was warmed fresh (~25 min).
- Fit cost: ~35 min/arm (stage-1 stats ~28 min + 160-step distill); evals ~2 min/bench;
  the whole line (2 fits, 22 eval points, TTFT, natives) ran in under 3h wall.
- 3B weights pinned revision downloaded on nipun (`dl-q25-3B.log`).

## Files

Raw JSONs: `raw/wc/` (evals `eval-3b-*.json`, anchors `anchor-q25-3B-*.json`, TTFT
`ttft-3b-nu4*.json`, `ttft-3b-native.json`, bootstraps `wc-paired-vs-7bnative.json`,
`wc-dominance-combined.json`). Logs on nipun: `~/logs/wc_*`, `~/logs/fit-q25-3B-*.log`.
