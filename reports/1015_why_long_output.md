# 1015 — Why do generic KV maps fail on long outputs? (1.7B → 8B, KVLingo)

Status 2026-10-16 ~01:50 UTC: **final** for what was run. The baseline review's corrections (§6) are folded in.
Tools: `tools/why_long_output.py` (data), `tools/why_long_summary.py`, `tools/why_long_p0.py`, `tools/why_long_p1.py`
(analyses). Full tables: `/root/why_long/{tables,p0,p1}.md` on the pod, also copied to
`/workspace/lambda_OT/kvt/analysis/why_long/`. Plots are in `plots/` (gitignored):
`plots/1015_why_F_position.png`, `plots/1015_why_kl_position.png`, `plots/1015_why_copy.png`, `plots/1015_why_onpolicy.png`.

## 0. Answer in five lines

1. **Compounding through the generated text (H1, exposure-bias form): supported.** A generic map loses a growing
   share of the context as the response goes on. On its OWN trajectory its per-token error is 2–3× its error on 8B's
   response by token 1k. After 1,024 generated tokens, swapping in 8B's native cache rescues only about a third of the
   failures; swapping at the start rescues all of them.
2. **Recall of exact context strings (H2): not the main mechanism.** Copy tokens lose *less* of the context than
   other tokens. Copy positions are risky for every map, and generic maps are worse there only on DevEval (code), where
   copy tokens carry about 17% of the generic−task gap.
3. **Query mismatch (H3): not supported.** Once context attention mass is factored out, generic maps are no worse
   under reasoning queries than under web queries, beyond what query-agnostic noise of the same size does.
4. **What the task map changes: the CONTEXT domain, mostly in stage 1.** A ridge base fit on the task's own documents
   alone gets most of the K/V gain (ZebraLogic centred K/V R² .52/.36 → .90/.92). The linear family is not the limit:
   an in-sample oracle map reaches 8B's accuracy (.785 vs .79, n=200). Keys matter more than values per unit of error;
   the generic map's value error is smaller in effect but structured.
5. **Why short outputs survive:** one answer token gets the early, still mostly intact context read (generic F ≈ .14 in
   the first 64 tokens on ZebraLogic) and has no trajectory to compound. Long outputs keep reading a lossy context
   from their own increasingly off-distribution prefix.

## 1. The question

| | ZebraLogic (reasoning) | DevEval (code) | QMSum (summary) |
|---|---|---|---|
| 1.7B / 8B | .595 / .79 | .274 / .380 | .322 / .395 |
| best generic | .395 | .224 | .312 |
| task KVLingo | .79 | .306 | .344 |

Generic maps tie or beat 1.7B on reasoning-off QA (one answer letter) but fall far below 1.7B on long outputs. Generic
ZebraLogic failures are mostly out-of-budget rambling. Only the CONTEXT cache is mapped: tokens 8B generates get 8B's
own native K/V, so errors cannot accumulate inside the cache. Long-output damage can only come from 8B misreading the
mapped context, and the generated text drifting as a consequence.

Hypotheses: **H1** compounding (small per-token error accumulating over a long trajectory); **H2** recall (error
concentrated on exact lookups of context n-grams); **H3** query mismatch (the map is accurate for web-continuation
queries but not for reasoning / code / summary queries).

## 2. Setup (what every number rests on)

* **Maps.** Old generic `rc-a11b3dc31fd7` (FineWeb, L1024 cont128); best generic `rc-3ba4e6d11ff0` (reasoning chat,
  natural responses ≤4k); FineWeb 1k `rc-ba298e701117`. All three share ONE stage-1 base. Per-bench task KVLingo maps:
  ZebraLogic `rc-d20f4e599ee7`, QuALITY `rc-15cdc8b30cb2`, DevEval `rc-90962817986b`, QMSum `rc-4b3e9ddea946`.
  Each map was loaded from its own store with its digest checked against the eval rows.
* **References.** 8B split = 8B prefills the context itself through the same code path (numerical floor: KL
  .000–.002). 1.7B native (a different, self-consistent model). 8B question-only (context removed). Derived measure
  **F = (KL_arm − KL_split) / (KL_q-only − KL_split)** = fraction of the context's information the arm loses.
* **Teacher-forced (TF), on 8B's own responses.** First 50 eval items per bench, first ≤ 2,048 response tokens:
  ZebraLogic 50 puzzles, QuALITY-think 50 articles, DevEval 50 items / 9 repositories, QMSum 50 queries / 26 meetings.
  Short reference: QuALITY reasoning-off, 50 items, answer position only. The mapped path is exactly the eval path
  (`kvt.task_stage2.student_rows`): the KL reproduces TraceKL to 6 decimals on smoke items with the same (no-cache)
  teacher.
* **On-policy.** Each arm's own eval trajectories teacher-forced through 8B: ZebraLogic 200, QuALITY-think 200 (50
  articles), DevEval 500 (76 repositories), QMSum 274 (34 meetings).
* **Controls (P1, ZebraLogic, 50 puzzles):**
  - K/V hybrid caches: keys from one source, values from another (n = 8B, g = reasoning-chat generic, t = task);
  - matched-magnitude perturbations of the native cache;
  - context-renormalised attention error under response vs web queries;
  - the sampler hazard h_tf.
* **K/V reconstruction.** 50 documents per bench, all 36 layers × 8 KV heads, RoPE-free keys, first (sink) token
  excluded. Floors: a mean predictor, and token-shuffled mapped K/V.
* **Causal tests.**
  - Re-anchoring: 32 failed ZebraLogic trajectories per generic map (old and reasoning-chat), handed to the native
    vs the mapped cache at the divergence onset and at token 1,024, same seed stream, total budget 8,192.
  - In-sample **oracle** map on ZebraLogic: the task recipe fit on the 200 eval contexts + 8B's own eval traces
    (`rc-363f884710b4`, local store, diagnostic only).
* **Statistics.** All CIs are 95% bootstraps over clusters: puzzle, repository, meeting or article. Token means are
  ratio estimators; contrasts are paired. Small or n.s. differences are ties.

## 3. Claims → controlled evidence → verdict

### C0. Per-token KL to 8B does not predict long-output accuracy across model types

TF token-mean KL(8B ‖ arm), 95% CI:

| bench (n) | old generic | reasoning chat | FineWeb 1k | task | 1.7B | q-only |
|---|---|---|---|---|---|---|
| QuALITY reasoning OFF, 1 token (50) | .62 [.42, .85] | .75 [.53, 1.05] | .60 [.40, .84] | .39 [.29, .50] | 2.59 [1.99, 3.27] | 1.52 [1.15, 1.99] |
| ZebraLogic (50) | .100 [.093, .107] | .058 [.053, .063] | .085 [.078, .091] | .012 [.011, .014] | .220 [.210, .231] | .265 [.248, .282] |
| QuALITY-think (50) | .32 [.28, .38] | .26 [.23, .31] | .31 [.27, .36] | .18 [.16, .20] | .87 [.78, .96] | .71 [.62, .83] |
| DevEval (50 / 9 repos) | .131 [.110, .146] | .098 [.080, .110] | .129 [.109, .144] | .047 [.041, .053] | .457 [.437, .476] | .303 [.253, .342] |
| QMSum (50 / 26) | 1.06 [.96, 1.16] | .88 [.80, .95] | 1.05 [.96, 1.15] | .56 [.51, .61] | 1.69 [1.56, 1.82] | 2.63 [2.47, 2.80] |

Generic maps are closer to 8B than 1.7B is on every bench, yet less accurate on long outputs. **Verdict:** per-token
TF disagreement is not the explanation by itself. The evidence has to come from normalized, on-policy and causal tests
(below).

### C1. H1 — compounding

| evidence (ZebraLogic unless noted) | old generic | reasoning chat | task map |
|---|---|---|---|
| F by position 0–64 / 64–256 / 256–1k / 1–2k | .14 / .28 / .59 / .67 | .09 / .15 / .36 / .37 | .007 / .013 / .10 / .11 |
| paired early (0–256) − late (1–2k) F | −.43 [−.54, −.35] | −.24 [−.30, −.19] | −.09 [−.12, −.08] |
| on-policy ÷ TF KL, same items: 0–64 / 64–256 / 256–1k / 1–2k | 1.15 / 1.69 / 2.55 / 2.20 (late CIs [1.8, 3.0]) | 1.11 / 1.70 / 2.43 / 2.74 | .97 / 1.26 / 1.07 / 1.04 |
| sampler hazard: observed on-policy ÷ predicted on 8B's prefix, 1–2k | 1.84 [1.25, 2.74] | 3.19 [1.81, 5.11] | 1.49 [0.26, 2.65] |
| re-anchor at onset (~token 32): solved native vs mapped cache (n=32) | .84 vs .06 | .81 vs .09 | — |
| re-anchor at token 1,024 | .16 vs .00 | .38 vs .06 | — |
| 8B from scratch on the same failed items | .75 | .69 | — |

Pooled over both generic maps (n=64 trajectories), native − mapped cache:
- at the onset: +.75 [.64, .85]; rescue fraction of the gap to 8B 1.17 [1.04, 1.39];
- at token 1,024: +.23 [.14, .33]; rescue fraction .34 [.22, .46].

The other benches show the same shape, weaker:
- QuALITY-think on-policy ÷ TF KL: 1.0 → 1.5–1.6 at 256–1k (n ≈ 48);
- DevEval: ≈1.0 → 1.35–1.56 (wide CIs, 42 items reach 256+);
- QMSum (≤ ~90-token outputs): ≈1.0–1.2;
- F rises on DevEval (.26 → .50; early−late −.11 [−.19, −.01]) and QMSum (.39 → .48), and is flat on QuALITY (n.s.).

**Verdict: SUPPORTED, in the exposure-bias form.**
- The generic map's absolute error is largest where the response first reads the context. But the fraction of context
  information it loses grows with position.
- On its own prefix its errors grow relative to 8B's prefix: 2–3× by 1k tokens on ZebraLogic. The task map stays ≈ 1×.
- Handing the trajectory to the native cache after ~30 tokens fully rescues it. After 1,024 tokens it rescues only a
  third: by then most of the failure is in the generated text, which keeps reading a lossy context from an
  off-distribution prefix.
- This is not "uniform small per-token error". The per-token rate itself rises on-policy.

### C2. H2 — recall of exact context strings

| evidence | ZebraLogic | QuALITY-think | DevEval | QMSum |
|---|---|---|---|---|
| F context-copy vs other tokens, old generic (paired diff) | .12 vs .41 (−.29 [−.32, −.25]) | .11 vs .50 (−.39) | .39 vs .44 (−.05 [−.17, .02]) | .21 vs .41 (−.20) |
| on-policy event odds ratio, 8B-intent context copy, adjusted (old generic / reasoning chat / task) | 4.8 / 1.5 / 2.5 [1.1, 5.4] | 3.1 / 1.8 / 1.8 | 9.4 / 8.5 / 4.8 [3.5, 6.3] | 1.15 / .83 / 1.0 |
| share of the generic→task KL reduction on context-copy tokens | 4–6% | 4–6% | 17–19% | 1% |

Notes:
- Context-copy token: completes a context 4-gram that is not earlier in the output.
- The raw DevEval "5× KL on copy tokens" is copy tokens' 4–5× higher context dependence: q-only shows the same ratio.
- The adjusted odds ratio controls for position bin and 8B-entropy decile; the event is "8B gives p < .01"; the class
  is 8B's intended token.

**Verdict: NOT the main mechanism.** Copy positions are high-stakes for every map, including the task map. Generic maps
recall copies as well as or better than other tokens per unit of context dependence. A generic-specific excess
appears only on DevEval (OR ~1.8× the task map's) and accounts for under a fifth of the gap there.

### C3. H3 — query mismatch

ZebraLogic, P1, context-renormalised attention-output error. Response ÷ web ratio:

| | old generic | reasoning chat | FineWeb 1k | task | isotropic K+V noise | V noise only |
|---|---|---|---|---|---|---|
| response ÷ web ratio | 1.06 | 1.01 | 1.05 | .91 | 1.09 | 1.13 |
| DiD vs the task map | 1.17 [1.15, 1.18] | 1.11 [1.10, 1.12] | 1.16 | — | 1.20 | 1.25 |

Isotropic noise is query-agnostic by construction. Full-output-error DiD from P0: ZebraLogic 1.10–1.18 (8–14% of the
log gap); QuALITY .94–1.03, DevEval .90–.96, QMSum .99–1.00. The raw ratios < 1 reported earlier came from context
attention mass (web queries sit right after the context).

**Verdict: NOT SUPPORTED** beyond mechanics. Generic maps' extra response-query error on ZebraLogic equals what
query-agnostic noise of the same magnitude produces; on the other benches DiD ≈ 1.

### C4. What the task map changes relative to the generic maps

**K/V reconstruction** (centred R² over 50 documents; mean predictor = 0, token-shuffled = −0.6 to −1.0):

| bench | old generic K / V | generic stage-1 base K / V | task stage-1 base K / V | task map K / V |
|---|---|---|---|---|
| ZebraLogic | .52 / .36 | .57 / .39 | .90 / .92 | .88 / .90 |
| QuALITY | .60 / .47 | .65 / .49 | .72 / .57 | .66 / .53 |
| DevEval | .35 / .15 | .40 / .18 | .67 / .51 | .61 / .47 |
| QMSum | .55 / .42 | .61 / .45 | .77 / .66 | .72 / .61 |

* The task map's reconstruction gain is already in its **stage-1 base**: a ridge fit on the task's documents, with no
  queries and no traces involved. The distillation stage slightly lowers R² for both families: it trades
  reconstruction for end-to-end KL.
* The generic deficit is spread over all layers. It is worst for values in the middle and late layers (DevEval
  L27–35 V R² .04, i.e. at the mean-predictor floor).
* The three generic maps share one base and have near-identical R² (ZebraLogic K .47–.52, V .34–.36), yet their
  accuracy is .185 / .395 / .35. Reconstruction explains generic vs task, not the differences among generic maps.
  Their distillation stages differ, and the reasoning-chat one lowers R² while raising accuracy.
* **Keys vs values** (TF hybrid caches, ZebraLogic, 50 puzzles, paired):

  | effect | KL | 95% CI |
  |---|---|---|
  | K effect (KgVn − KnVn) | .071 | [.064, .078] |
  | V effect (KnVg − KnVn) | .040 | [.038, .043] |
  | K − V | .031 | [.026, .036] |
  | interaction | −.054 | sub-additive |
  | task keys into the generic cache | −.015 | [−.018, −.013] |
  | task values into the generic cache | −.009 | [−.012, −.007] |

  Matched-magnitude perturbations of the native cache:
  - keys are far more sensitive per unit of error: isotropic noise at the generic key residual's norm gives KL .162,
    at the value residual's norm on values .010;
  - key noise at the values' relative error gives KL 4.7; value noise at the keys' relative error gives .007;
  - the generic map's real value error (.041) is structured: more harmful than isotropic noise of the same norm (.010)
    or its own token-shuffled residual (.031);
  - its key error is less harmful than random error of the same size (.072 vs .162 isotropic, .32 shuffled).

  So both K and V matter, K more. Per corrections #7, the "values specifically" claim stays retracted.
* **Where the task map's KL reduction sits:** 80–99% on "other" (non-copy) tokens; positions 64–1,024 carry most of it
  on ZebraLogic, QuALITY and DevEval; QMSum mostly 0–64.
* **Capacity:** the in-sample oracle (same recipe as the task map, fit on the 200 ZebraLogic eval contexts + 8B's
  traces) scores **.785** (n=200; 157 correct, 1 wrong, 42 out of budget) — equal to 8B (.79) and the out-of-sample
  task map (.79). The linear per-token family is not the bottleneck on ZebraLogic. (DevEval oracle not run.)
* **Stage-1 base alone, end-to-end** (TF KL of the bases vs the full maps, same items): see §4 (filled from the
  `--bases` pass).

### C5. Why short outputs survive

On QuALITY reasoning-off the generic map's answer-token KL is .60–.75 (F ≈ .4: about 60% of the context information
kept) against 1.7B's 2.59, with top-1 agreement .58–.72 (task .74, 1.7B .42). One answer token is read with the
context still mostly intact and has no trajectory to derail. On ZebraLogic, F in the first 64 response tokens is only
.14 for the old generic map and .09 for the reasoning-chat map. The damage builds over the following hundreds of tokens
as the model conditions on its own drifting text (C1).

## 4. Stage-1 base vs trained map, end-to-end (TF KL, same 50 items per bench)

*Running* (`tf --bases` on GPU 2, ZebraLogic → DevEval → QMSum → QuALITY-think, ~01:45 UTC). This section is filled in place when it finishes. The K/V side of this decomposition is already in C4: the task map's reconstruction gain is in its stage-1 base.

## 5. Implied training changes (UNTESTED proposals, ranked)

None of these were implemented or run. Each is one knob off an existing generic run and is tested on ZebraLogic 200 +
DevEval 500 (paired vs its baseline and vs 1.7B; ties are ties).

1. **Trajectory-aware (on-policy) distillation.**
   - *Change:* the supervised continuation is generated by 8B **on the mapped cache** (student rollouts, DAgger
     style), with 8B native as the teacher on that same prefix. Today the student only sees teacher prefixes: web text,
     or 8B / dataset responses.
   - *Evidence:* on-policy ÷ TF error 2–3× by 1k tokens (C1); re-anchoring after 1,024 tokens rescues only .34.
   - *Prediction:* late-position on-policy ÷ TF ratio → ≈1 (like the task map); fewer out-of-budget rambles;
     ZebraLogic +.1 or more.
   - *Test:* `continuation_source` "next" → "student" on `rc-3ba4e6d11ff0`; measure h_on/h_tf by position plus
     accuracy.
   - *Refuted if:* the late ratio stays ≥ 2, or accuracy ties.
   - *Cost:* ~2 GPU-h (rollouts + fit) + 1.5 GPU-h evals.
   - *Note:* the existing "policy" option (8B's own continuation) helped QuALITY-think in 1014; the student-rollout
     version targets the exposure gap directly.
2. **Context-domain coverage in the stage-1 base.**
   - *Change:* fit the generic base on a broad mixture of non-web contexts (code files, tables, puzzles, transcripts,
     contracts; never eval-matched), at the same token count.
   - *Evidence:* the task gain is mostly the stage-1 base fit on task-like documents (C4: ZebraLogic K/V R² .57/.39 →
     .90/.92), and the oracle shows capacity suffices.
   - *Prediction:* DevEval / ZebraLogic K/V R² up by more than .15, TF KL down, accuracy up.
   - *Test:* `base.corpus` fineweb → mixture, everything else fixed. First check the held-out FineWeb K/V R² of the
     current generic map: if it is already low on web text, this is a map-family limit, not a shift (P1 item not run).
   - *Refuted if:* R² rises but accuracy ties.
   - *Cost:* ~1 GPU-h fit + evals.
3. **Key-weighted objective.**
   - *Change:* weight key error by its effect on attention logits (query-weighted q·Δk), or turn on the existing
     attention-map loss term.
   - *Evidence:* keys are ≥ 1.8× as damaging as values in the factorial. Isotropic noise at each one's own residual
     norm hurts 16× more on keys, although the value residual is ~2× larger in relative terms (C4).
   - *Prediction:* smaller K effect in the TF factorial; ZebraLogic gain.
   - *Test:* `learned.loss_attn_map` 0 → >0 on the old generic recipe.
   - *Refuted if:* the K effect does not drop by ≥ 30%, or accuracy ties.
   - *Cost:* ~1 GPU-h + evals.
4. **Context-dependence-weighted KL.**
   - *Change:* weight each continuation token by 8B's KL with vs without the context.
   - *Evidence:* weaker — F is roughly uniform over token types and rises late, so this mostly re-weights toward early
     tokens.
   - *Test:* one knob, as above.
   - *Refuted if:* there is no on-policy benefit.
   - *Cost:* ~1 GPU-h.
5. **Not recommended on this evidence:**
   - more rank / capacity (the oracle reaches 8B; r256 did not help);
   - query-matched training alone (H3 not supported);
   - copy-weighted losses (H2 not supported).

## 6. Corrections to the preliminary version (all resolved above)

1. "Front-loaded" was retracted: F rises with position (C1).
2. The DevEval copy excess is context dependence (C2).
3. The p < .01 onset is uncalibrated. With the calibrated definition (64-token window above 8B's own 99th percentile),
   every generic trajectory diverges in its first window, against 2–27% of 8B's own on QuALITY / DevEval / QMSum and
   86% (median token 1,436) on long ZebraLogic. The onset itself is harmless (re-anchor at onset rescues fully); what
   matters is the next ~1k tokens (C1).
4. The cluster bug is fixed: every CI clusters by puzzle / repository / meeting / article.
5. H3: the < 1 ratios were attention-mass mechanics; the context-renormalised DiD equals the noise reference (C3).
6. K/V reconstruction explains generic vs task only, not among generics (C4).
7. The "values specifically" claim is retracted (C4: keys matter more).

## 7. Not done (and why)

These were all removed from the queue under the user's final scope (no new jobs beyond the stage-1 decomposition):
- the trained **null map** (cross-document shuffled pairs): code and tests in kvt, run config `rc-a0df95f05330`, never
  fitted;
- the matched-error task map;
- the DevEval oracle;
- 1.7B on-policy scoring;
- P1 controls on DevEval / QuALITY / QMSum;
- held-out-FineWeb K/V reconstruction;
- the generation K/V swap.

The commands are in `/root/why_long/queue2.dropped.txt`.
