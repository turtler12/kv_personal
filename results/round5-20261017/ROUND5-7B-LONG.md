# ROUND 5 — W-7B-LONG: long-prompt stage-2 corpus (q25-7B → q25-72B, G2n8 recipe) — 2026-10-18

Owner: bonehound (W-7B-long). Branch: round4-g2n8. Host: deepseek (8×H100, idle at claim), checkout `~/kv_r4data`.
Declared knob (coordinator-authorized after the ctx24k VACUITY proof, ROUND5-7B-CTX24K.md): the **stage-2 prompt
length distribution** — the mapper had never seen a mapped prefix >9.6k tokens during stage 2 while QuALITY contexts
run to 32k. The context_len 12,288→24,576 raise is INCLUDED in this knob per the vacuity proof (it is only a doc cap;
it does nothing until the data reaches it).

## Corpus: `generic-selfstudy-q25-long` rev `cf0d34b4b4e8…` (prompts `generic-selfstudy-long` rev `0834a253d0de…`)

Same five families, instruction TEMPLATES, decontam rules, q25 non-thinking template, response cap 2,048 as
round 4 / XL; ONE change: context cap 7,500→**21,000**, prompt cap 8,192→**22,528** (= 24,576 − 2,048).
1,380 rows + first-100 held out (round-4 volume: the XL arm proved stage-2 VOLUME is a precise null on this line).
Drawn from the SCALING-STREAM side with the generic-mix-600 pool's AND the XL corpus's units excluded up front,
overlap ASSERTED (build_selfstudy_xl, commit 98f0b9fc):

- **0 shared ids / 0 shared units vs the round-4 corpus; 0 shared units vs generic-mix, generic-mix-600, and the
  XL corpus for code / web / puzzle / chat.**
- **Documented exception — dialogue:** MeetingBank's stream side holds 1,000 kept meetings; mix-600 + XL consumed
  all but 29, each < MIN_CONTEXT (1,024). The 276 dialogue rows therefore REUSE XL stream-side meetings
  (fresh-first order, re-chunked at 21k vs XL's 7.5k; 266/276 row ids coincide with XL ids). Benign because the
  long corpus REPLACES the XL corpus in the fit (they are never co-trained) and eval decontam is unchanged.
  Coordinator pinged before proceeding (commit 0869694c).

**Per-family prefix length distribution (p10/p50/p90/max tokens) — the skew is reported, not forced:**

| family | p10 | p50 | p90 | max |
|---|---|---|---|---|
| code | 668 | 2,025 | 11,813 | 21,036 |
| dialogue | 2,567 | 12,299 | 20,389 | 21,011 |
| web | 7,392 | 10,685 | 20,257 | 21,015 |
| puzzle | 56 | 141 | 443 | 716 |
| chat | 32 | 87 | 295 | 1,745 |

code/dialogue/web carry the long tail (web p10 is already near the OLD cap); puzzle problems and chat prefixes
(AM drawn at pre8192) are naturally short. 72B generation: 2 deepseek tp=4 shards (pinned snapshot 495f3936,
t.7/p.8/k20, per-row seeds salt `selfstudy-q25-long-v1`, max_model_len 25,088, `disable_custom_all_reduce` — the
default custom all-reduce crashed at init on this host), **~15 min**, 1,316 stop / 64 length-cap (4.6%).
Response decontam: 3/1,380 hit eval 13-grams, ALL regenerated clean (first clean attempts 1, 1, 8) —
`contaminated_responses` EMPTY. vLLM gotcha reconfirmed: ninja must be on PATH or the engine dies at init.

## Fit: `sweeps/1018_g2n8_7b_long.json` (rc-8734690b583b, calib 504d095652fb, store g2n8-7b-d32dd3c0)

Knob discipline asserted in the generator (tools/make_g2n8_7b_long_sweep.py): vs round-4 the diff is
{data, context_len 12,288→24,576, steps cap 640→1280}; stage 1 untouched. 5-GPU layout (piglet-validated):
`KVT_SHARD=q25-72B=cuda:0,1,2,3`, train cuda:4, `KVT_STAGE1_MOMENTS=force`, `--fit-device cpu`, 6h hard stop.
2-doc smoke passed first (base cache HIT, docs to 16,134 tok > the old 12,288 cap = knob live; smoke mapper
archived to deepseek `~/smoke-artifacts/7b-long/`).

- Stage 1: **base cache HIT** `d00d0fd229ae7680` (heldout NRMSE .3668) — zero recompute, piglet's recipe held.
- Stage 2: 1,280+100 docs, tokens 109–**23,069**, supervised **981,741 tokens ≈ round-4's 961,481** (volume
  matched; the knob is purely length). Train-dev peak alloc 25.7 GiB (the 72.2 GiB projection in ROUND5-7B.md
  was off: KVT_DISTILL_RECOMPUTE + streaming keep the footprint near the 12k case).
- **EARLY STOP 165/1280, best heldout KL 0.1161 @ step 145** (XL: .1232@170, r4: .1221@180 — different heldout
  sets, not directly comparable). ~61 s/step; fit wall ~3 h. Digest **9b2dacfe2e2d**.

## Evals (round-4 protocol, letters, ctx split, seed 0; BASELINE = the XL arm)

**n=150** (raw/7b-long/sink1/):

| arm | quality_d50q10 | contractnli_d50q10 | longhealth_test | bamboo_paperqa_16k |
|-----|----|----|----|----|
| **long m1024+sink1 (primary)** | **.780** | **.733** | **.753** | **.833** |
| long m0+sink1 | .727 | .673 | .767 | .845 |
| XL m1024+sink1 (baseline) | .760 | .760 | .707 | .833 |
| round-4 m1024+sink1 | .773 | .760 | .727 | .833 |
| 7B native (A→A) | .707 | .507 | .813 | .821 |
| 72B native (B→B) | .880 | .767 | .860 | .869 |

QuALITY Δ(n150) = **+.020 → trigger met exactly** → n=300 + paired Δ + dominance run.

**n=300**: QuALITY **.790** (XL .773), CNLI **.723** (XL .730). Pooled .757 (= round-4's .757).

**Δ(long − XL), paired doc-clustered bootstrap on the same n=300 rows** (raw/7b-long/delta_long_vs_xl.json):

- QuALITY **+.0167 [−.0067, +.0400], P(>)=.922** — positive but the CI crosses zero.
- CNLI −.0067 [−.0233, +.0133], P(>)=.242.
- **POOLED +.005 [−.010, +.020], P(>)=.754 — not significant.**

**Dominance vs 14B native** (raw/7b-long/dominance_g2n8_7b_long_vs_14b.json, n=600 paired):
QuALITY −.040 [−.090, +.010] P(>)=.054; CNLI +.023 [−.033, +.080];
**POOLED −.008 [−.045, +.030], P(>)=.328 → PARITY, not strict dominance.**

## Verdict

**The prompt-length knob produced the first non-negative movement on the 7B line — QuALITY +.0167 paired
(P(>)=.92), the residual vs 14B native narrowing from −.057 (XL) to −.040 (P(>)=.054) — but it is NOT
statistically significant and strict dominance was NOT achieved (pooled −.008 [−.045, +.030]).** Round-4's
parity-at-1.17×-TTFT remains the 7B headline. Reading across the three knobs: volume = precise zero
(XL, [−.018,+.008]), ctx cap alone = provably vacuous, length distribution = small positive trend concentrated
exactly where the hypothesis predicted (QuALITY, the longest-context bench; LH also +.047 at n150) and nowhere
else. If the coordinator wants one more pull on this thread, the suggestive next arm is length×volume (a 4-5×
long corpus — the stream side still has code/web/puzzle/chat headroom, dialogue is exhausted) or longalign;
otherwise the 7B line closes for round 5 with: data null, ctx-cap vacuous, **length trend-positive-but-null at
n=300**.

Raw: `results/round5-20261017/raw/7b-long/` (corpus manifests + sample, build/smoke/fit logs, 8 sink1 n150
cells, 2 n300 cells, paired delta, dominance). Mapper on deepseek:
`~/kvt/mappers/q25-7B-to-q25-72B/mapper-k8-l0.01-s16-std0-504d095652fb-ridge_distill.safetensors`
(digest 9b2dacfe2e2d).
