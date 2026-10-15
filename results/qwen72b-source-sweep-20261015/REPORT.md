# 1015 sweep REPORT — best Qwen source → Qwen2.5-72B-Instruct KV transfer (KVLingo)

Date: 2026-10-15. Code: branch `medha-72b` (final `tools:` commit). Hosts: deepseek_host 8×H100
(fits, KL, probes, timing), nipun 4×H100 (72B natives), megha 2×H100 (source natives).
Maps: generic KVLingo (`ridge_distill`, 1013 recipe verbatim: FineWeb n200+32 L32k s16 base, ν=2
uncentered; distill n1280+100 L1024 rank16 steps160×8, early stop p4; seed 0; run `rc-a11b3dc31fd7`).
72B sharded over 3 GPUs (`KVT_SHARD`, frac 0.72). Mapper SHA-256s in `raw/` + host records.

## Headline

**There is no single winner — the answer splits by what you optimize:**

- **Fidelity winner: q25-14B.** Best distill KL (0.2375, the only early-stopped run), best KL at
  every probe length (.15/.22/.27 median at 896/4k/8k), best retention on QuALITY (.633/.88 = 72%)
  and near-native ARC through a fully mapped prompt (.900 vs B .960). Speedup only ×3.0 @32k.
- **Speed + usefulness winner: q25-1.5B.** ×13.5 TTFT at 32k (12.18 s → 0.90 s), and the only
  source that *beats using itself* anywhere: ContractNLI A→B .627 vs A .467 (+.16, above the 72B
  question-only floor .468; 82% retention of B .767).
- **q25-7B is dominated**: middle KL, middle speed (×6.2), and fails the usefulness gate on all
  three probe benches.
- **Strict pre-registered acceptance (pooled Δ(A→B − B) ≥ −0.05): NO source passes.** Generic
  KVLingo at 72B scale is not yet retention-grade; it is a speed/quality trade, not a free lunch.

## Evidence

### Distillation curves (held-out final-logit KL, 100 docs)

| source | base (stage 1) | after distill | step |
|---|---|---|---|
| q25-1.5B | 2.379 | 0.358 | 159 (cap) |
| q25-7B | 3.670 | 0.266 | 159 (cap) |
| q25-14B | 3.136 | **0.238** | 135 (early stop) |

(1013's 1.7B→8B reached 0.128: the 80-layer target is ~2× harder in KL.)

### KL ladder (median full-vocab KL, 16 held-out docs, cont 128)

| prefix | 1.5B | 7B | 14B |
|---|---|---|---|
| 896 | .302 | .159 | **.152** |
| 4096 | .380 | .294 | **.222** |
| 8192 | .399 | .357 | **.267** |

All maps hold with length (no blow-up to 8k).

### Probe evals (letters, n=150, paired; A→B = ctx transfer; arc = full-prompt transfer)

| bench (B / floor) | arm | 1.5B | 7B | 14B |
|---|---|---|---|---|
| QuALITY (.880 / .456) | A | .553 | .707 | .807 |
| | **A→B** | .473 | .520 | **.633** |
| ContractNLI (.767 / .468) | A | .467 | .507 | .680 |
| | **A→B** | **.627** | .533 | .507 |
| ARC-C (.960 / —) | A | .767 | .887 | .947 |
| | **A→B full** | .240 (≈chance) | .673 | **.900** |

Usefulness gate (A→B > A and > floor): passes ONLY for 1.5B on ContractNLI (and marginally 7B
ContractNLI, +.027). 14B's transfer is always below 14B-alone — if you can run the 14B, just run it,
*unless* you need B's decode (voice/format/downstream exactness) or the TTFT win.

Notable science: **KL rank ≠ eval rank** (7B/14B beat 1.5B on KL everywhere, 1.5B wins ContractNLI
transfer outright), confirming the probe tier was necessary — and the repo rule about never ranking
configs on held-out KL. And the 1.5B's ARC collapse (.24) shows a 2-KV-head source's map breaks when
the *entire* prompt (not a long doc prefix) must survive the transfer.

### TTFT, end to end (A prefill + map + B 1-token decode vs B native; p50 of 10, same 3×H100 B)

| context | native 72B | via 1.5B | via 7B | via 14B |
|---|---|---|---|---|
| 4k | ~1.03 s | 0.41 s (×2.5) | 0.48 s (×2.1) | 0.46 s (×2.2) |
| 32k | ~12.2 s | **0.90 s (×13.5)** | 1.98 s (×6.2) | 4.00 s (×3.0) |

## Recommendation

1. For **latency-first long-context serving** (and tasks shaped like ContractNLI — long doc, B's
   floor low, small model weak alone): **q25-1.5B → 72B**, ×13.5 at 32k, and it adds accuracy over
   the small model (+.16).
2. For **fidelity-first** transfer research: **q25-14B → 72B** is the base to build on (best KL,
   .90 ARC through a mapped prompt); the next lever is a task-specific map (1013 showed task
   distillation roughly halves val KL) to try to clear the usefulness gate on QuALITY.
3. Drop 7B.

## Caveats (1-day scope)

n=150 letters-only probes (CIs ±.08); generic maps only (no task-specific stage); no generation
evals; QuALITY transfer fails usefulness for every source; 1.5B ridge anchor impossible
(same-head scorer needs equal KV heads — explicit error now); all numbers from one seed; 14B
stage-1 moments needed a CPU fit (104 GB fp64). Raw JSONs in `raw/`; native table in
`native-letters.json`; distill/probe details in `kl-and-probe-interim.json`.

## Frontier: every arm, quality vs TTFT speedup @32k (`frontier-quality-vs-speedup.png`)

Native-source TTFT @32k: 1.5B 0.50 s (×24 vs 72B), 7B 1.45 s (×8.4), 14B 3.27 s (×3.7).
Quality = mean of the two long probes (QuALITY + ContractNLI).

| arm | speedup | quality |
|---|---|---|
| 1.5B native | ×24.5 | .510 |
| **1.5B→72B** | ×13.5 | **.550** |
| 7B native | ×8.4 | .607 |
| 7B→72B | ×6.2 | .527 |
| 14B native | ×3.7 | .744 |
| 14B→72B | ×3.0 | .570 |
| 72B native | ×1 | .824 |

**Pareto frontier: 1.5B native → 1.5B→72B → 7B native → 14B native → 72B native.**
- **1.5B→72B is ON the frontier**: at ×13.5 nothing beats its .550 (it adds +.04 quality over 1.5B
  native while staying 1.6× faster than 7B native). It is the only transfer arm that survives.
- **7B→72B and 14B→72B are strictly dominated by native smaller/equal models**: 7B→72B (.527 @×6.2)
  loses to 7B native (.607 @×8.4) on both axes; 14B→72B (.570 @×3.0) loses to 14B native (.744 @×3.7).
- Direct answer to "smallest→72B vs native medium": **1.5B→72B beats 7B native on speed (×13.5 vs
  ×8.4) but loses .06 quality; it beats 14B native by 4.5× on speed but loses .19 quality.** With
  generic maps, transfer buys speed at these exchange rates — it does not yet buy quality over the
  equal-latency native model, except at the very fast end of the curve.
- Regime caveat: the per-bench panel shows the aggregate hides sign flips (ContractNLI: 1.5B transfer
  is a quality WIN; QuALITY: a loss; ARC full-prompt: 1.5B collapses). Task-shaped deployment or
  task-specific maps can move individual points a lot.
