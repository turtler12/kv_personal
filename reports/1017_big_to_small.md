# 1017: big → small KV-cache transfer pilot (8B prefills → map → 1.7B decodes)

*2026-10-17 / 18. Pod: 1×H200 (213.181.104.52). Outputs: `/workspace/lambda_OT/kvt/v3_bigsmall/`. Plot:
`plots/1013_p1_accuracy.png` (copy `_bigsmall.png`): red = big→small pilot, hatched light red = SELF control.*

## Final verdict (2026-10-18, after rounds 1–8; supersedes the round-1 verdict below)

**Big → small does not work as an information transfer.** With the 8B prefilling and the 1.7B decoding, no method
tried beats BOTH native 1.7B and its matched own-cache control: linear, non-linear, fused or replaced caches, reader
LoRA, on-policy, context-weighted or QA objectives, split or prompt layout, and protocol A or B.

- **Generic, protocol A** (the target: the 8B prefills the context, the 1.7B reads the question):
  - every arm lands at native ± .02 on QuALITY-off, and ties its own-cache control (§0.10);
  - replace-cache arms lose 6–8 points;
  - the best point estimate, FUSER-MLP-CW .570, is a tie with native (+.018 [−.010, +.046]) and with its control
    (+.026 [−.002, +.054]);
  - its own-cache control collapses on ZebraLogic (.180), the fused one does not (.565). The 8B band acts as a
    stabiliser, not as an information source.
- **Generic, protocol B** (the 8B also prefills the question; flagged):
  - the replace-cache pilot gains on single-token letter scoring (QuALITY-off .666 vs .552; with a reader LoRA .664);
  - it breaks generation: QuALITY-think .438 with 32% loops, DevEval .202 / .224 (with LoRA), ZebraLogic .430;
  - fused / own-cache maps under B stay at native (.554 / .538).
- **Task-specific** (labelled):
  - ZebraLogic task map TASK-Z .670 vs native .595, BUT its own-cache control TASK-Z-SELF reaches .665 on the same 8B
    traces.
  - The gain is task-specific steering of the 1.7B, which needs no 8B prefill. It is not the 8B's representation.
  - TASK-Z − 1.7B: +.075 [+.015, +.135]; TASK-Z − TASK-Z-SELF: +.005 [−.055, +.065] (§0.11).
- **What the KL objective measures:** every arm halves the held-out KL to the 8B on the 8B's own answers (.555 →
  ~.27). The own-cache controls do the same. That KL is a style / steering metric, not a reading metric, at this
  context split.
- **No clean recipe to recommend.** The ablation ladder was never triggered, because no arm passed both bars.
- **Recommended instead** (outside these rules, for the user to decide):
  - if the goal is 8B quality at 1.7B decode cost, use plain task distillation of the 8B into the 1.7B (the own-cache
    / LoRA controls are as good);
  - if the goal is cache transfer, keep the forward direction (1.7B → 8B, `reports/1016_canonical_generic_map.md`),
    where the reader is the strong model.

## Verdict, round 1 (top-line)

**No.** In this setup a trained linear map from the 8B's cache into a frozen 1.7B does not beat the 1.7B alone on
any eval. The 8B's information does not help through this channel.

**Pilot: below 1.7B on all four evals, and below SELF on all four.**

| eval | 1.7B | 8B | **pilot big→small** | pilot − 1.7B | **SELF** (own cache + KL-to-8B adapter) | SELF − 1.7B | pilot − SELF |
|---|---|---|---|---|---|---|---|
| QuALITY off, 500 (50 docs) | .552 | .768 | .492 | **−.060 [−.100, −.018]** | .546 | −.006 [−.026, +.014] | **−.054 [−.094, −.014]** |
| QuALITY think, 500 | .638 | .838 | .568 | **−.070 [−.110, −.032]** | .624 | −.014 [−.048, +.018] | **−.056 [−.104, −.012]** |
| DevEval 500 (76 repos) | .274 | .380 | .200 | **−.074 [−.105, −.044]** | .234 | **−.040 [−.069, −.011]** | **−.034 [−.064, −.004]** |
| ZebraLogic 200 | .595 | .790 | .385 | **−.210 [−.275, −.145]** | .585 | −.010 [−.070, +.050] | **−.200 [−.270, −.130]** |

- Paired, clustered 95% CIs with the plot's clusters / resamples (`tools/plot_1013_p1.py --rev-* --rev2-*`). Bold = the
  CI excludes 0.
- Gap closed (pilot): −.28 / −.35 / −.70 / −1.08, i.e. the pilot moves away from the 8B.
- **Pre-registered rule (§0)** — "8B information helps iff big→small − SELF > 0 with CI excluding 0 on ≥ 2 of 4,
  none significantly negative": **failed in the strongest way.** big→small − SELF is significantly NEGATIVE on all 4.
- **User's bar** (beat 1.7B native): **not met by any arm.**
  - SELF ties native on 3 of 4 and loses DevEval.
  - The round-2 FUSION variants, which keep the 1.7B's own cache and add 8B information, all failed the QuALITY-off gate:

| arm (round 2; one knob each vs the pilot recipe) | held-out KL | held-out CW-KL | QuALITY-off | gate |
|---|---|---|---|---|
| 1.7B native (reference) | .555 | 1.698 | .552 | — |
| stage 1 alone (ridge base, no stage 2) | .996 | 3.503 | .456 | — |
| pilot big→small | .2985 | .740 | .492 | (pre-registered pair) |
| SELF | .2824 | .660 | .546 | (pre-registered pair) |
| FUSION (1.7B own KV + 8B band → correction) | .2816 | .651 | .530 | out |
| FUSION-CW (+ context-weighted KL) | .3159 | **.581** | .544 | out |
| FUSION-anchor (+ .1 · KL to native 1.7B) | .2821 | .655 | .534 | out |
| SELF-CW (CW objective on the SELF base; control for FUSION-CW) | .3143 | **.577** | .552 | passed (= native) → full panel |

- **Each round-2 arm vs 1.7B native and vs its no-8B control** (QuALITY-off, paired, clustered):

| arm | − 1.7B | − control |
|---|---|---|
| FUSION | −.022 [−.044, +.000] | − SELF: −.016 [−.036, +.004] |
| FUSION-anchor | −.018 [−.040, +.004] | − SELF: −.012 [−.028, +.004] |
| FUSION-CW | −.008 [−.036, +.020] | − SELF-CW: −.008 [−.032, +.016] |

  - **SELF-CW full panel vs 1.7B:**
    - QuALITY-off +.000 [−.032, +.032];
    - QuALITY-think −.014 [−.052, +.024];
    - ZebraLogic −.045 [−.110, +.020];
    - DevEval −.036 [−.069, −.004].
  - So no arm beats native anywhere, and every arm that adds 8B information is ≤ its no-8B control.
- **§0.1 verdict for FUSION-CW: refuted** by both pre-registered clauses:
  - (a) it ties FUSION on QuALITY-off (+.014, < .02);
  - (b) its CW-KL is not below the matched control's: SELF-CW .5772 vs FUSION-CW .5809, SELF-CW − FUSION-CW = −.0037 ±
    .0045. The matched control is, if anything, lower.
  - Per §0.1: **the linear channel into a frozen 1.7B is exhausted; we stop linear variants.**
  - The prediction (CW-KL ≤ .9 × SELF) was met only against the un-weighted SELF. Against SELF-CW it is a tie: the
    CW-KL gain is the objective, not the 8B.
- **Why**, from the held-out readouts (§4–5): everything the KL-to-8B objective buys is *steering* the 1.7B's own
  distribution (SELF gets it with no 8B information).
  - Matched FUSION ties SELF on KL and CW-KL (±1–2 SE).
  - The replace-cache pilot pays a large stage-1 reading loss that stage 2 cannot recover. It stays worse than SELF on
    every readout.
  - Lower KL to the 8B on the 8B's own continuations does not turn into better reading on the evals.

## 0. Pre-registration (written 2026-10-17 ~20:30 UTC, before any big→small or SELF eval result existed)

- **Arms.**
  - **big→small** (`rc-5c68571f87df`): Qwen3-8B prefills; the map turns its K/V cache into a Qwen3-1.7B cache; the 1.7B decodes.
  - **SELF control** (`file:SELF1017`): the 1.7B prefills its OWN cache. The same rank-16 correction is applied on the same 8-layer
    feature band, from an identity base (= the native cache at init). It uses the same stage-2 data, KL-to-8B teacher, steps,
    early stopping and seed.
  - Floor: 1.7B native. Ceiling: 8B native. Both use the plot's rows.
- **Evals** (the plot's items, prompts, budgets, scorers): ZebraLogic 200 (thinking on, 4,096 + 8,192 retry), QuALITY off
  (500), QuALITY-think (500, 4,096 + 8,192), DevEval 500 (pass@1, 1,024 + 4,096 retry, scorer `deveval-score-v2-clean`).
- **Statistics:** paired, clustered 95% bootstrap CIs, with the plot's clusters / resamples (`tools/plot_1013_p1.py --rev-*`).
- **Decision rule (coordinator, user-approved):** "8B information helps" iff big→small − SELF > 0 with the CI excluding 0 on
  ≥ 2 of the 4 evals, and none significantly negative.
- **Secondary readouts:**
  - big→small vs 1.7B native and vs 8B native;
  - gap closed = Σ(map − 1.7B) / Σ(8B − 1.7B);
  - small or n.s. differences are ties.

### 0.1 Round 2 pre-registration (written 2026-10-17 ~22:45 UTC, before any FUSION / FUSION-CW readout)

The binding question (coordinator, user away): can 8B → 1.7B transfer with a trained LINEAR map beat 1.7B native on the
evals, changing only the training objective / technique? The data mix, context sizes and doc counts stay identical.
The critic's diagnosis is in `scratchpads/1017_bigsmall_critic.md`.

- **Arms** (each one knob; same data / stage-2 recipe / early stopping / seed):
  - **FUSION** (`file:FUSE1017`, `tools/fusion_1017.py`, `kvt/fusion.py`):
    - the 1.7B prefills its own cache and the 8B prefills too;
    - per target layer t the linear map reads [1.7B own K/V of layer t ; 8B ν-8 band at t·35/27];
    - W0 is the identity on the own block (step 0 = native 1.7B);
    - the rank-16 correction reads only the 8B band (`DistillConfig.adapter_skip`), so its capacity equals SELF's.
  - **FUSION-CW** (`file:FUSECW1017`): FUSION with one change, the context-weighted KL (`DistillConfig.cw_eps = .1`).
    - Per token, w_t = .1 + .9 · d_t / mean_doc(d), with d_t = KL(8B with the prompt ‖ 8B on [chat header] +
      continuation).
    - The doc loss is Σ w KL / Σ w.
    - Early stopping uses the same weighted held-out KL.
  - The rank-256 pilot is **dropped** (critic §2.3). FUSION + r256 runs only if a FUSION arm beats SELF on CW-KL by > 2 SE.
- **Selection / headline:** fixed by held-out (CW-)KL on the 100 held-out rows (select-on-val). QuALITY-off 500 is a
  compute gate only:
  - every arm is reported on it;
  - only arms ≥ native on it, plus the pilot / SELF pair, get DevEval → QuALITY-think → ZebraLogic.
- **FUSION-CW predictions:**
  - held-out CW-KL ≤ 0.9 × SELF's;
  - QuALITY-off ≥ native + .03 (CI excluding 0) and ≥ FUSION + .02.
- **FUSION-CW refuted if** it ties FUSION on QuALITY-off (CI spans 0 or |Δ| < .02) AND its CW-KL is not below SELF's by
  > 2 SE. Then the linear channel into a frozen 1.7B is exhausted: we stop linear variants and say so.
- **If FUSION-CW wins:** run DevEval → QuALITY-think → ZebraLogic, and fit SELF-CW before claiming that 8B information
  helps.
- **Predicted:** FUSION ties SELF on standard KL (critic §1.2). That tie is weak evidence, which is why CW-KL is read out.
- **Two bars are reported for every arm:**
  - "beats 1.7B native" (the user's bar); a SELF-style win over native is steering and is labelled so;
  - "beats SELF" (the pre-registered test that 8B information transfers).

### 0.2 Round 3 pre-registration: FUSE-GKD (written 2026-10-18 ~02:30 UTC, before any FUSE-GKD fit or readout)

- **Arm FUSE-GKD** (`file:FUSEGKD1017`): the FUSION setup exactly (identity on the own block; the rank-16 correction
  reads only the 8B band). One knob changes: the stage-2 continuations are **ON-POLICY**.
  - The 1.7B student generates each turn from the fused cache of the prompt: `continuation_source="student"`, cap 1,024,
    the same prompts, per-row seed rule `item_seed(0, row)` and thinking / non-thinking sampling as the 8B turns.
  - Loss = KL(8B teacher with its native cache ‖ student) on those student-generated tokens (GKD / DAgger-style).
  - The rollouts are sampled ONCE from the base map (= the native 1.7B cache at init), as in the existing 1015
    student-rollout path. They are not refreshed during training (declared).
  - The held-out rows use the student's own rollouts as well, so held-out KL is not comparable to the earlier arms'.
  - Early stopping as usual.
- **Gate:** QuALITY-off ≥ .552 + .02 = .572.
- **If it passes:** fit SELF-GKD (the same on the SELF base), then ZebraLogic / DevEval / QuALITY-think on both.
- **Success:** FUSE-GKD > native with the CI excluding 0 on ≥ 2 evals AND > SELF-GKD.
- **If it fails the gate:** the final verdict above stands.

### 0.3 Round 4 pre-registration: beyond a linear map (user direction 2026-10-18; written ~03:10 UTC, before any readout)

User's direction: "try stuff beyond a linear map. Higher prefill cost is fine; decode must stay ~1.7B speed." The data,
contexts and doc counts stay identical.
- **Success (user's bar):** above native 1.7B on the evals, with paired clustered CIs excluding 0.
- **Also reported:** each arm vs its matched control.
- **Gate:** QuALITY-off 500 first; only gate-passers (≥ native .552) get ZebraLogic / DevEval / QuALITY-think.
- **Arms, in order:**
  0. **Q-IN-PREFILL** — DEMOTED by the user's clarification (~03:30 UTC, before any readout): the target setup is the
     ctx split (the 8B prefills the context only; the 1.7B processes the question). Q-IN-PREFILL runs only in idle gaps,
     is reported as "protocol variant, not the target setup", and never counts toward success. The priority is now
     FUSER-MLP vs SELF-MLP, then READER-LoRA + map vs LoRA-only, all with `--transfer-split ctx`.
     - The existing pilot, FUSION and FUSION-CW maps, evaluated with the question INSIDE the mapped prefix:
       `evaluate-benchmark --transfer-split full`, i.e. the source prefills the whole prompt and the 1.7B decodes only
       the boundary.
     - Training already maps the instruction (`chat_layout="prompt"`), so this matches training.
     - Compared with native 1.7B on the same items: native is unaffected by the split.
     - Prediction: up to +.03 vs the ctx split for the fusion maps; still ≤ native for the pilot.
  1. **FUSER-MLP** (C2C-style, prefill-only).
     - Per target layer and kind: the FUSION base (identity on the 1.7B's own K/V) plus a NON-LINEAR residual
       gelu(x U + b1) V, where x = [1.7B own layer t ; 8B ν-8 band] (9,216 features).
     - Hidden width 1,024. U ~ N(0, .02²), b1 = 0, V = 0, so the start is exactly the native 1.7B cache. With V = 0 a
       separate per-head gate would only re-parametrise V; declared instead of built.
     - Same data / KL-to-8B / early stopping (`adapter="mlp"`, `kvt.mapper.MlpResidual`).
     - Control: **SELF-MLP**, the same MLP on the SELF base (x = the 1.7B's own ν-8 band).
     - Decode cost: identical cache shape. Decode ms/token is reported from the reason harness against native.
  2. **READER-LoRA + map (joint).**
     - A LoRA on the 1.7B decoder (attention q/k/v/o + MLP), trained jointly with the FUSION linear map on the same
       KL-to-8B, data and early stopping. It is merged after training (zero decode cost).
     - Control: **LoRA-only** on the native cache (same rank / data / steps = plain generic distillation of the 8B into
       the 1.7B).
     - "The 8B's representation helps" = joint > LoRA-only. User's bar = > native.
     - Decode speed is measured after the merge.

### 0.4 Round 5 pre-registration: "make big→small work with any method" (user goal 2026-10-18 ~04:40 UTC; written before any readout below)

- **Goal:** 1.7B decoding with the 8B's prefill beats native 1.7B, ideally on every eval (first ZebraLogic, QuALITY
  off + think, DevEval), and ideally also beats the plain distillation baseline. Prefill cost does not matter; decode
  stays 1.7B.
- **Distillation baseline = LoRA-only** (`LORAONLY1017`):
  - the same rank-32 decoder LoRA, trained on the same data / KL-to-8B, with the 1.7B's own cache through a frozen
    identity map;
  - it gets the FULL panel regardless of the gate;
  - every later arm reports paired CIs vs native AND vs LoRA-only.
- **Two protocols, always labelled:**
  - **A** — the 8B prefills the context only; the 1.7B processes the question (the target setup).
  - **B** — the 8B prefills the whole prompt including the question, except the last token; the 1.7B decodes.
    - QuALITY-off: `evaluate-benchmark --transfer-split full`.
    - Reasoning / generation benches: `KVT_REASON_TRANSFER_SPLIT=full`, separate result root `reason_B/`.
    - Stage 2 already trains in this layout (the whole prompt is mapped), so no retraining is needed for B.
    - The dual-prefill source now extends its cache (FUSE arms can run B).
  - Both protocols are reported; "beats native" is claimed per protocol.
- **Order:**
  1. Round 4 as running (FUSE-GKD gate; FUSER-MLP vs SELF-MLP; FUSE-LoRA vs LoRA-only).
  2. The pilot's protocol-B panel (QuALITY-off .666 is already in): ZebraLogic / DevEval / QuALITY-think.
  3. Protocol B for the best FUSE-family arm.
  4. Task-specific fallback once the generic protocol-A arms are exhausted: the best protocol-A method trained per eval
     on its task data (kvt/taskdata.py splits, never eval items; stage 2 on 8B traces of task-train items, as in the
     1013 task maps), labelled task-specific.
- **Gate:** QuALITY-off first (≥ .552), then the panel. Selection by held-out KL; evals are reported.

### 0.5 Rounds 3–5 results so far (running log; paired CIs where computed)

| arm (protocol A unless noted) | held-out KL | QuALITY-off | gate | note |
|---|---|---|---|---|
| FUSE-GKD (on-policy student rollouts) | .2748 (own rollouts; not comparable) | .526 | failed (needed .572) | §0.2 verdict stands. Run 1 crashed: /dev/shm full (capture + teacher stores); re-run after moving the stores to local disk |
| FUSER-MLP (non-linear residual, hidden 1,024) | .2833 @ 90 | .530 | failed | |
| SELF-MLP (control) | .2855 @ 90 | .520 | failed | FUSER-MLP − SELF-MLP: KL −.002, QuALITY-off +.010 |
| pilot, **protocol B** (question in the 8B prefill) | — | **.666** (native .552, 8B .768) | — | protocol variant. B panel: QuALITY-think **.438** (32% loops; native .638), DevEval **.202** (native .274), ZebraLogic re-queued (OOM) |
| SELF, protocol B (step 0) | — | .538 | — | the protocol-B control |
| FUSION, protocol B (step 0) | — | .554 | — | native + small residual stays native even with the question mapped. Only replace-cache carries the 8B's state |

- FUSE / FUSE-CW under protocol B failed in the first attempt: the dual source could not extend its cache. That is fixed
  (5e26146a) and they will be rerun.

### 0.6 Round 6 pre-registration (critic `scratchpads/1018_bigsmall_iterate.md`; written ~06:30 UTC 10-18, before any readout below)

The user's feedback: task-specific maps are "kinda cheating", so the task lane is paused (code / configs kept) and the
work is generic only.
- **Step 0 (zero training):**
  - SELF-B and FUSION-B QuALITY-off (protocol B controls). Prediction: SELF-B .54–.56, FUSION-B .68–.72.
  - `1.7B+lora:LORAONLY1017` as a plain native arm (merged LoRA; the true distillation baseline), full panel.
- **FUSER-MLP-CW** (FUSER-MLP + cw_eps .1; one knob): QuALITY-off gate ≥ .552.
- **#1 SPLIT-FUSE-LoRA:** FUSE-LoRA with one knob, `DistillConfig.split_at_context`.
  - The mapped / fused prefix is only `<|im_start|>user\n` + context + `\n\n` (the eval's ctx piece).
  - The 1.7B (with its LoRA) runs instruction + tail + continuation natively.
  - KL on the continuation only, for training and the held-out check. Chat rows (20%) have no instruction, so their
    whole prompt is the context.
  - Gate QuALITY-off ≥ .572. If it reaches ≥ FUSE-LoRA + .02, the layout was binding.
- **#2 QA-SPLIT-FUSE-LoRA:**
  - The code / dialogue / web rows' instruction + continuation are replaced by ONE free-form question about the same
    context, written by the 8B, plus the 8B's own short answer (cap 256). Same contexts and doc counts. Puzzle and chat
    rows are unchanged. The letter-MC variant is held pending the user's OK.
  - Gate ≥ .572. Beats native (CI) under protocol A, and > #3 (CI) means "the 8B cache helps beyond distillation".
  - If #2 fails: stop protocol-A cache variants.
- **#3 QA-SPLIT LoRA-only:** the same data, map frozen at identity. Also evaluated as a merged native arm.
- **Only if #2 passes:** #4 q/o-only LoRA, #5 frozen QA-SPLIT-FUSION.
- **Every arm:** QuALITY-off first, paired CIs vs native and vs LoRA-only.

### 0.7 Round 7 pre-registration (written ~07:25 UTC 10-18, after step 0 showed FUSION-B .554 vs pilot-B .666, before any readout below)

Step 0 showed that only the REPLACE-cache pilot carries the 8B's state; native + small-residual designs stay native. So
two arms each change one knob vs their named parent:
- **#2r QA-SPLIT-PILOT-LoRA** (parent #2; knob: replace vs fusion).
  - The cache is the pilot's 8B → 1.7B map, initialised at the pilot's distilled map (`rc-5c68571f87df`), with its
    rank-16 correction trained further jointly with the rank-32 decoder LoRA.
  - Split layout, QA data (`generic-selfstudy-qa`), KL to the 8B, early stopping as usual (`tools/pilot_lora_1018.py`).
- **#Br PILOT-B-LoRA** (parent: the pilot; knob: + decoder LoRA). PROTOCOL B, flagged.
  - The pilot recipe from its stage-1 ridge base (whole prompt mapped, as stage 2 always trains) + the rank-32 decoder
    LoRA, trained jointly.
  - Aim: keep pilot-B's QuALITY-off letter gain (.666) while fixing its generation loops (QuALITY-think .438, 32%
    loops).
  - Evaluated under protocol B.
- **Gates:** QuALITY-off ≥ .572, then the panel including QuALITY-think. Paired CIs vs native and vs LoRA-only.

### 0.8 #2r / #Br decision rules (critic 3, `scratchpads/1018_bigsmall_critic3.md`; written ~10:30 UTC, before either readout)

- **#2r QA-SPLIT-PILOT-LoRA** (QuALITY-off 500; matched control = QA-SPLIT LoRA-only, .552 transfer / .554 merged):
  - base check: the base is the pilot's distilled map (digest 38ea841b = the pilot fit). Its step-0 held-out KL in the
    split / QA layout is .3534, not comparable to the prompt layout's .2985;
  - ≥ .590 with CI vs native excluding 0 → DevEval → QuALITY-think → ZebraLogic on #2r AND its LoRA-only control;
  - .572–.589 → tie: DevEval as a damage check; if ≥ 3 h remain, 3–4× QA data for #2r + control;
  - < .572 → protocol A closed; write the negative up cleanly.
- **#Br PILOT-B-LoRA** (protocol B, labelled), gates in order: QuALITY-off ≥ .62 → DevEval ≥ .274 → QuALITY-think ≥ .638
  with loops < 10% → ZebraLogic.
- SPLIT-FUSE-LoRA was stopped at step 45 to give #2r the GPU. SELF-MLP-CW was close to its end and was left to finish.

### 0.9 Round 8 pre-registration: TASK-SPECIFIC (written ~11:05 UTC 10-18, before any task-map readout)

Generic protocol A is closed (§0.8: #2r .470). The user's goal allows task-specific maps as the fallback. Every arm here
is labelled TASK-SPECIFIC.
- **TASK-Z** (`file:TASKFUSE_zebralogic`):
  - FUSION task map (dual source 8B&1.7B, identity on the own block + a rank-16 correction on the 8B ν-8 band);
  - stage 2 on the 8B's traces of ZebraLogic task-train items (rc-ea20437a2141 = the 1013 task KVLingo config with
    teacher 8B, ν 8; first 1,024 trace tokens; val-item trace KL early stopping);
  - eval: ZebraLogic 200 (the fresh 274 if it wins).
- **TASK-Z-SELF** (`file:TASKSELF_zebralogic`): the same objective / data on the 1.7B's own cache (identity base + the
  same correction).
  - A task LoRA-only was not built: the trace-stage trainer has no decoder-LoRA path (declared).
- **Then the QuALITY task map** (rc-dff01c5265c8) with its SELF control, gate on QuALITY-off; then DevEval
  (rc-c5e95dbcf8d5) if time.
- **Success:** > native with CI excluding 0 AND > the matched control.

### 0.11 Task-specific results (round 8, §0.9; ZebraLogic 200, protocol A, paired clustered CIs)

| arm | ZebraLogic | − 1.7B native (.595) | gap closed (8B .790) |
|---|---|---|---|
| TASK-Z (FUSION task map; 8B ZebraLogic task traces) | .670 | **+.075 [+.015, +.135]** | .39 [.10, .64] |
| TASK-Z-SELF (same objective / data on the 1.7B's own cache) | .665 | **+.070 [+.015, +.125]** | .36 [.09, .59] |
| TASK-Z − TASK-Z-SELF | — | +.005 [−.055, +.065] (tie) | — |

- Both beat native with the CI excluding 0. TASK-Z does NOT beat its matched control, so per §0.9 it is not a success
  for "the 8B's representation helps".
- The win is task-specific steering of the 1.7B's own cache on the 8B's task traces, which needs no 8B prefill. That is
  the same mechanism as the forward-direction task maps / A+FT.
- Val-item trace KL: TASK-Z .1326, TASK-Z-SELF .1312.
- **QuALITY task pair: NOT COMPLETED** (out of time). It was stopped at check step 50 of 160, with val trace KL
  TASKFUSE_quality .5335 vs TASKSELF_quality .5321: the same own-cache tie. The DevEval task pair was not run.
- **Protocol B with a reader LoRA** (#Br, PILOT-B-LoRA; held-out KL .2858):
  - QuALITY-off-B .664 (gate ≥ .62 passed);
  - DevEval-B 112/500 = .224 (gate ≥ .274 failed); stopped there per §0.8.

### 0.10 Protocol A: consolidated negative (rounds 2–7; written ~11:15 UTC 10-18)

Protocol A is the target setup: the 8B prefills the context only, and the 1.7B reads the question and decodes. The
table gives every generic arm's QuALITY-off 500. The gate is native .552; gate-passers and pre-registered controls got
the panel.

| arm | family | what changes | held-out KL (layout) | QuALITY-off | panel (ZebraLogic / DevEval / QuALITY-think) |
|---|---|---|---|---|---|
| 1.7B native | — | — | .555 (prompt) | .552 | .595 / .274 / .638 |
| pilot (rc-5c68571f87df) | replace | 8B→1.7B ridge + rank-16 KL-to-8B | .2985 | .492 | .385 / .200 / .568 |
| stage-1 base alone | replace | ridge only | .996 | .456 | — |
| SELF | own cache | identity + rank-16 on own band | .2824 | .546 | .585 / .234 / .624 |
| FUSION | fused | own + 8B band → rank-16 | .2816 | .530 | gated |
| FUSION-CW | fused | + context-weighted KL | CW .581 | .544 | gated |
| FUSION-anchor | fused | + .1 KL to native | .2821 | .534 | gated |
| SELF-CW | own cache | CW on SELF | CW .577 | .552 | .550 / .238 / .624 |
| FUSE-GKD | fused | on-policy student rollouts | .2748 (own rollouts) | .526 | gated (.572 gate) |
| FUSER-MLP | fused | non-linear residual (hidden 1,024) | .2833 | .530 | gated |
| SELF-MLP | own cache | same MLP on own band | .2855 | .520 | gated |
| **FUSER-MLP-CW** | fused | MLP + CW | CW .5881 | **.570** (vs native +.018 [−.010, +.046]) | .565 / pending / pending |
| SELF-MLP-CW | own cache | its control | CW .5880 | .544 | (control) running |
| FUSE-LoRA | fused + reader | + rank-32 decoder LoRA | .2708 | .544 (its LoRA'd 1.7B alone .546) | gated |
| LoRA-only (distillation baseline) | own cache + reader | identity map frozen + rank-32 LoRA | .2723 | .538 (merged native .546) | .555 / .244 / .620 |
| #2 QA-SPLIT-FUSE-LoRA | fused + reader | split layout + QA data | .2885 (split) | .548 | gated (.572) |
| #3 QA-SPLIT LoRA-only | own cache + reader | its control | .2907 (split) | .552 (merged .554) | — |
| #2r QA-SPLIT-PILOT-LoRA | replace + reader | pilot map + LoRA, split, QA | .3172 (split) | .470 | closed (§0.8) |

**Read:**
1. Every cache-side design that keeps the 1.7B as the reader lands at native ± .02 on QuALITY-off. Each is
   indistinguishable from its own-cache control (SELF, SELF-MLP, SELF-CW, LoRA-only, QA LoRA-only). The 8B's
   information does not get through a frozen or LoRA-adapted 1.7B reader at the context split.
2. Replace-cache designs (pilot, #2r) lose 6–8 points: the translation loss is never recovered.
3. Held-out KL to the 8B on the 8B's own turns falls by half for every arm (.555 → ~.27–.29), but it is not a proxy
   for reading. It measures steering the 1.7B toward the 8B's style, which the own-cache controls achieve equally.
4. The only point estimate above native, FUSER-MLP-CW .570, is a tie in CI (+.018 [−.010, +.046]). Its control
   SELF-MLP-CW reads .544 (difference +.026, CI pending). It is not a win by the pre-registered bar, and the ablation
   ladder was not triggered.

## 1. Method: what changed vs G2n8-sup1k

Parent: **G2n8-sup1k** (`rc-8660e1807241`, the canonical generic 1.7B→8B map, `reports/1016_canonical_generic_map.md`).

**Changed (two things, by the user's spec):**
1. **Direction:**
   - The pair is now 8B → 1.7B (store dir `8B-to-1.7B`). The direction is the `kvt learn --prefill/--decode` pair, not a
     run-config field.
   - Stage 1 is the same relative-depth ridge (ν 8, uncentered, λ .01). Source = 8B K/V (36 layers), target = 1.7B K/V
     (28 layers). Target layer t reads the 8 of the 8B's layers nearest c(t) = t·35/27, ties to the lower index.
   - **Declared couplings the direction forces:**
     - layer counts and band centres;
     - the map's output space is the 1.7B's K/V (28 layers × 8 KV heads × 128);
     - the docs are tokenized by the 8B tokenizer (identical to the 1.7B's: same prompts and same store keys, verified).
2. **Stage-2 loss: `learned.teacher = "8B"`** (new field, `kvt/distill.py` `DistillConfig.teacher`; hashed only when set).
   - **Teacher** = Qwen3-8B with its own native cache over the full sequence (prompt + continuation): its next-token
     distributions on the continuation tokens.
   - **Student** = Qwen3-1.7B decoding the continuation on the MAPPED cache of the prompt (8B prefill → map).
   - **Loss** = forward KL(teacher ‖ student) over the continuation tokens: per-doc mean, then mean over docs, as before.
   - The supervised continuations are sampled by the teacher (8B), never by the 1.7B.
   - Qwen3 shares one tokenizer and vocab (151,936). The code checks that the logits align at load.

**Held fixed (printed by `tools/bigsmall_1017.py`; every other field equals the parent):**
- **Base:** corpus `domain:generic-mix`, 200 train + 32 selection docs × 32,768 tokens, stride 16, scan 160,000, draw 0, no
  chat wrap / dedupe; method `ridge_distill`, ν 8, uncentered, λ .01, seed 0.
- **Stage-2 data:** `reasoning:generic-selfstudy` (v1, sha256 41ee9cde…), 1,280 train + 100 held-out prompts, layout
  `prompt`, continuation `natural` capped at 1,024 (incl. the chat tail), context 9,216 (prompt cap 8,192), doc overlap
  `allow`.
- **Stage-2 optimization:** rank 16 (init std .02, B = 0), lr 3e-4 constant after 5% warmup, weight decay 0, grad clip 1.0,
  eff batch 8, loss = KL only (weight 1), early stop (patience 4, every 5 steps, cap 640).
- Run hash `rc-5c68571f87df`; store tag `kv-n1280-L9k-st640-28b9477b`.

**Code changes (all on `lily`):**
- `kvt/distill.py`, `kvt/runconfig.py`: the teacher option.
- `tests/kvt/test_distill_teacher.py`, CPU:
  - the default path is unchanged: the sup1k record rebuilds to `rc-8660e1807241`, and loss + gradients equal the
    pre-change reference;
  - the teacher path equals KL to the other model, per doc, memoised and batched;
  - the SELF identity base reproduces the native logits.
- Tools:
  - `tools/regen_policy_store.py`: re-sample a lost policy store through the fit's own code path;
  - `tools/bigsmall_1017.py`: the config and its held-fixed list;
  - `tools/bigsmall_diag.py`: reference KLs;
  - `tools/self_control_1017.py`: the SELF control;
  - `tools/policy_answers_manifest.py`: the shared 8B answer cache;
  - `tools/plot_1013_p1.py --rev-* / --rev2-*`: red / light-red hatched bars.
- `tests/kvt/test_full_adapter.py::test_other_adapters_bitwise_unchanged` fails on this machine identically before and after
  the change (digest `ceb167eb…` both times). It is a pre-existing environment pin, not this change.

## 2. Data provenance

- **Stage-1 pool:** `/workspace/lambda_OT/hf/kvt-raw/domain/generic-mix-v1.jsonl` (sha256 b446e0d3…, 240 docs). It was copied
  once to local disk. The parent's calib key `f3e50568ec81` rebuilds from it, so the documents are identical to G2n8 / sup1k.
- **Stage-2 prompts:** `/workspace/lambda_OT/kvt/reasoning_corpus/generic-selfstudy-v1.jsonl` (sha256 41ee9cde…), copied once.
- **8B turns:** G2n8's cached 8B turns (the `8B-c4091` / `c4087` store files that sup1k truncated) were **not on
  /workspace** (lost with the old pod's local disk). They were **regenerated at cap 1,024**:
  - `tools/regen_policy_store.py`, through the fit's own path (`kvt.distill.mixed_thinking_turns` →
    `policy_continuations`), with the same rows, order, per-row streams `item_seed(0, str(i))`, sampling (thinking on:
    T .6 / top-p .95 / top-k 20; off: T .7 / .8 / 20), stop ids and store keys.
  - The store files `8B-c1019-stop-n552-abecfac0…` and `8B-c1015-stop-n828-3be78d75…` are the exact keys sup1k read.
  - sup1k used cap-4,096 turns truncated to 1,024. Token t of a row is drawn with the stream's uniform t whatever the budget,
    so the two are **distributionally equivalent, not bitwise**: GPU sampling is not bitwise reproducible.
  - Stats:
    - thinking on: 552 rows, 540 capped (sup1k: 539);
    - thinking off: 828 rows, 571 stopped / 257 capped, median 769 tokens, 5 loops (kept).
- **Shared cache:** the cap-1,024 turns are cached at `/workspace/lambda_OT/kvt/policy_answers/8B/cap1024/` (policy-store JSONs +
  `manifest.json`). A natural-length cap-16,384 generation follows as a separate job (`.../cap16384/`).

## 3. Smoke and the stage-1 base check

- **2-example GPU smoke** (tiny base: 4 docs × 4,096; 2 + 2 prompts; 4 steps): the whole path runs (fit, ZebraLogic,
  QuALITY ctx, DevEval).
- Its base held-out KL was 18.4. The diagnosis (`tools/bigsmall_diag.py`, 2 held-out docs):

  | KL | value |
  |---|---|
  | 8B native ‖ 1.7B native | .84 (logits and positions align) |
  | 8B ‖ 8B | 0 |
  | 8B ‖ 1.7B on the mapped base | 18.4 |
  | 1.7B native ‖ 1.7B on the mapped base (the map alone) | 18.4 |

  - The stub base has 1,024 rows for 8,192 features. The uncentered ridge interpolates (one head's |W| = 57k).
  - The same stub in the normal direction (1.7B→8B, teacher = decode) gives 17.5 (|W| 635k).
  - So the stub breaks both directions equally. The teacher path is clean.
- **Real base** (`rc-15070586ee33` = the pilot without a learned stage; 200 × 32k, 409,600 rows, ~15 min on the H200;
  shares `_base_cache` with the pilot):
  - one head's |W| is 340, so the base is well posed;
  - diag on the 100 held-out stage-2 rows:

  | KL | value |
  |---|---|
  | 8B ‖ 1.7B native | .555 |
  | 8B ‖ 1.7B on the mapped base | .996 |
  | 1.7B native ‖ 1.7B on the mapped base (map error alone) | .567 |

  - Stage 1 alone sits well below plain 1.7B relative to the 8B: the map's own error is as large as the whole
    1.7B-vs-8B gap.
  - **Stage-1-alone QuALITY-off 500: .456** (1.7B native .552, 8B .768).

## 4. Fit curves (held-out KL to the 8B by optimizer step; 100 held-out rows; check every 5 steps, patience 4)

| step | 0 | 10 | 20 | 50 | 100 | 150 | best (step) | stop |
|---|---|---|---|---|---|---|---|---|
| **pilot** big→small (`rc-5c68571f87df`) | .996 | .827 | .484 | .352 | .320 | .308 | **.2985** (255) | 275 |
| **SELF** control (`file:SELF1017`) | .555 (= native) | .430 | .334 | .296 | .287 | .284 | **.2824** (170) | 190 |

- **Pilot:** 11.2 s/step on the H200, about 51 min. Early stop on the held-out KL.
- **SELF:** 13 s/step. Its step-0 value equals native KL(8B ‖ 1.7B), so the identity base is exact.
- The pilot passes the native floor (.555) at about step 18 and ends 46% below it. SELF, with no 8B information, ends
  lower.

Round-2 fits (same data, same stage-2 recipe; early stopping on the held-out objective):

| arm | s/step | best held-out (objective) @ step | stop |
|---|---|---|---|
| FUSION (`file:FUSE1017`) | 19.4 | KL .2816 @ 175 | 195 |
| FUSION-CW (`file:FUSECW1017`) | 19–22 | CW-KL .5810 @ 180 | 200 |
| FUSION-anchor (`file:FUSEANC1017`) | ~24 | KL .2821 @ 175 | 195 |
| SELF-CW (`file:SELFCW1017`) | 17.7 | CW-KL .5775 @ 175 | 195 |

## 5. Evals and held-out readouts

### 5.1 Evals (paired, clustered 95% CIs; the plot's items / prompts / budgets / scorers)

The pilot and SELF table is in the Verdict section. Protocol:
- ZebraLogic: first 200 of the fixed order, thinking on, 4,096 + out-of-budget retry 8,192.
- QuALITY off: `--option-format letters --transfer-split ctx`, 500 questions on 50 documents.
- QuALITY think: same, 4,096 + 8,192.
- DevEval: 500, pass@1, 1,024 + 4,096 retry, scorer `deveval-score-v2-clean`.
- All on H200; the natives are the plot's (H100) rows. The pilot run also recomputed QuALITY-off natives on H200 and they
  match exactly (.552 / .768).

Outcome detail:
- **Pilot ZebraLogic:** 77 correct, 9 wrong, 1 looped, **113 / 200 out of budget at 8,192**. The mapped cache makes the
  1.7B reason without finishing.
- **SELF ZebraLogic:** 76 out of budget.
- **DevEval:** pilot 100 / 500 pass, SELF 117 / 500.
- **QuALITY-off calibration (pilot vs native):**
  - option mass is the same (mean .843 both);
  - letter histogram 110 / 145 / 120 / 125 vs 117 / 145 / 130 / 108 (gold 124 / 121 / 122 / 133);
  - so the pilot's drop is reading, not letter calibration.
- **QuALITY-off gate:** FUSION .530, FUSION-CW .544. Both are below native .552, so neither got further evals
  (pre-registered gate; reported, not hidden).
- **QuALITY-off gate, continued:**
  - FUSION-anchor .534: out.
  - SELF-CW .552: passed (= native), so it got the full panel:
    - QuALITY-think .624;
    - ZebraLogic .550 (outcomes on `eval_selfcw.log`);
    - DevEval .238 (119 / 500).

### 5.2 Held-out readouts (100 held-out stage-2 rows, 87,830 continuation tokens; `tools/bigsmall_ctxsplit.py`)

Definitions:
- **KL:** the fit's held-out KL(8B ‖ arm), per-doc mean.
- **CW-KL:** context-weighted, w_t = .1 + .9 d_t / mean_doc(d), with d_t = KL(8B with prompt ‖ 8B on [chat header] +
  continuation).
- **top-20 % / rest:** the token KL split at the 80th percentile of d_t. The context dependence is very concentrated:
  mean d is 2.74 in the top 20 % vs .047 in the rest.
- **fid.:** KL(native 1.7B ‖ arm) on the top-decile d tokens, i.e. how far the arm moves the 1.7B where the context
  matters.

| arm | KL | CW-KL | KL top-20 % | KL rest | fid. |
|---|---|---|---|---|---|
| 1.7B native | .5548 ± .030 | 1.698 ± .120 | 1.363 | .278 | 0 |
| stage-1 base | .9961 | 3.503 | 2.722 | .455 | 2.373 |
| pilot | .2985 ± .015 | .740 ± .042 | .681 | .172 | .529 |
| SELF | .2823 ± .015 | .660 ± .043 | .619 | .166 | .267 |
| FUSION | .2816 ± .015 | .651 ± .042 | .613 | .167 | .268 |
| FUSION-CW | .3159 ± .016 | .581 ± .031 | .626 | .203 | .339 |
| FUSION-anchor | .2821 ± .015 | .655 ± .043 | .617 | .166 | .234 |
| SELF-CW | .3143 ± .016 | .577 ± .031 | .627 | .200 | .329 |

Paired differences (SE over the 100 docs):

| contrast | KL | CW-KL | verdict |
|---|---|---|---|
| pilot − SELF | +.0162 ± .0027 | +.0800 ± .0113 | SELF better at ~6–7 SE |
| SELF − FUSION | +.0008 ± .0006 | +.0095 ± .0054 | tie (< 2 SE) |
| SELF − FUSION-CW | −.0336 ± .0017 | +.0792 ± .0184 | FUSION-CW trades standard KL for CW-KL. SELF was not CW-trained, so this comparison favours CW |
| SELF-CW − FUSION-CW | −.0016 ± .0008 | −.0037 ± .0045 | the matched control: tie (SELF-CW slightly lower) → clause (b) |
| SELF − FUSION-anchor | +.0003 ± .0005 | +.0048 ± .0048 | tie; the anchor moves less on context tokens (fid. .234 vs .267) |
| FUSION − FUSION-CW | −.0344 ± .0018 | +.0697 ± .0199 | |

- Arm (c), FUSION + r256, was conditional on FUSION beating SELF on CW-KL by > 2 SE. It did not (1.8 SE), so (c) was
  not run.
- The r256 pilot was dropped per the critic (`scratchpads/1017_bigsmall_critic.md` §2.3).

## 6. Honest read

- **The big→small pilot fails cleanly.** It loses to the 1.7B alone on all four evals (−.06 to −.21) and to SELF on all
  four.
  - The stage-1 ridge cannot map the 8B's cache into the 1.7B's without losing what the 1.7B needs to read: the map's
    own error (.567 nats vs native) is as large as the whole 1.7B–8B gap.
  - Stage 2 recovers only part of it (QuALITY-off .456 → .492; native .552).
  - In the forward direction (1.7B → 8B) the target model is the stronger reader and the map only has to reach its
    space. Here the weak reader must read a translated cache.
- **The KL-to-8B objective mainly buys steering.**
  - SELF removes half of native's held-out KL to the 8B (.555 → .282), including on the context-dependent tokens
    (1.36 → .62), with no 8B information at all.
  - Yet it reads exactly as well as native: QuALITY-off .546, QuALITY-think .624, ZebraLogic .585.
  - On code it is slightly worse (DevEval −.040). So lower teacher-forced KL on the 8B's own answers is not a proxy for
    eval gains here.
- **Feeding the 8B's information through a linear channel next to the 1.7B's own cache (FUSION) adds nothing
  measurable.** It ties SELF on KL and CW-KL, and its QuALITY-off is .530.
  - Re-weighting the loss toward context-dependent tokens (FUSION-CW) lowers the CW-KL but not QuALITY-off (.544).
    The same objective on the 1.7B's own cache (SELF-CW) gets the same CW-KL (.577) and QuALITY-off .552.
  - Anchoring to native (FUSION-anchor) keeps the arm closer to native but reads no better (.534).
- **Conclusion:** with a frozen 1.7B reader at the context split, a linear cache map does not transfer the 8B's
  reading.
  - The remaining levers are outside the current rules and need the user's sign-off (critic §2.4 / brainstorm #2–#3):
    a reader-side LoRA on the 1.7B's q/o projections trained with the map, the question inside the 8B's prefill, or
    cross-attention into the 8B's native KV.
- **The SELF control** (the "open control" of the original task) was run because the user approved it. It is what
  separates steering from information here. Its result: the pilot's apparent KL gain is steering, and the 8B route is
  worse than steering alone.
- **Caveats:**
  - One fit seed per arm. GPU fits are not bitwise reproducible.
  - The 8B turns were regenerated (cap 1,024, not sup1k's cached 4k-then-truncated turns; same keys, distributionally
    equivalent).
  - Natives from the plot (H100), arms on H200 (the QuALITY-off natives were re-checked on H200: identical).
  - Selection used held-out (CW-)KL; QuALITY-off was a compute gate only.

## 7. Artifacts

- **`/workspace/lambda_OT/kvt/v3_bigsmall/`** (one serialized writer from the pod's local `/root/bs`):
  - `cache/`, `reason/` (DevEval `.scores.jsonl` included);
  - `runconfigs/` (`rc-5c68571f87df` pilot, `rc-15070586ee33` stage-1 base);
  - `mappers/8B-to-1.7B/` (selections, records, safetensors);
  - `reason_mappers/` (SELF1017, FUSE1017, FUSECW1017, FUSEANC1017, SELFCW1017: `.safetensors` + `.json` records);
  - `rc/` (configs, incl. `bigsmall_gen16k.json`), `readouts/` (`ctxsplit1-4.json`, `rev_*.json` plot statistics),
    `logs/`, `plots/`;
  - `plot_base.sh` / `plot_rev.sh`: the exact render commands.
  - The plot re-rendered from these roots reproduces the local render's statistics exactly.
- **Plot:** `plots/1013_p1_accuracy.png` and `plots/1013_p1_accuracy_bigsmall.png` (local and
  `/workspace/lambda_OT/kvt/plots/`).
  - The render uses `tools/ft1015/plot_cfgs_1015.json`, the two generic v2 bars (`/workspace/lambda_OT/kvt/v2_sup1k/`),
    `--rev-*` = pilot (red) and `--rev2-*` = SELF (light red, hatched).
  - The gated round-2 arms are reported in the tables only.
  - Needs `KVT_SFT_ROOT=/workspace/lambda_OT/kvt/sft1015` and the MATH / BCB scorer venvs (`tools/bcb_harness.sh`; BCB
    needed `smart_open==8.0.3` to reproduce key `env-31ee2bc7f098`).
- **Shared 8B answer cache:** `/workspace/lambda_OT/kvt/policy_answers/8B/cap1024/` (the fit's turns, generated at cap
  1,024).
- **Natural-length `cap16384/`** (G2n8long-style config `rc/bigsmall_gen16k.json`): done 10-18 15:07 UTC.
  - Thinking on: 552 rows, cap hit 4.2%, p50 4,531 / p90 10,589 tokens.
  - Thinking off: 828 rows, cap hit 1.5%, p50 765 / p90 1,744.
  - The first attempt OOM'd on the thinking-off half; the saved thinking-on half was reused.
- **QA corpus** `generic-selfstudy-qa-v1` (sha 33d85889) is also in `/workspace/lambda_OT/kvt/reasoning_corpus/`.
- **Code (branch `lily`):**
  - `kvt/distill.py` (`teacher`, `adapter_skip`, `cw_eps`, `anchor_alpha`; all default-off);
  - `kvt/runconfig.py` (`DistillStage.teacher`);
  - `kvt/fusion.py` + `kvt/registry.py` (`DUAL` "8B&1.7B"), `kvt/reason.py` (byte tables), `kvt/analysis.py`
    (`file:` arms);
  - `tools/plot_1013_p1.py` (`--rev-*`, `--rev2-*`);
  - tools `bigsmall_1017.py`, `regen_policy_store.py`, `bigsmall_diag.py`, `bigsmall_ctxsplit.py`,
    `self_control_1017.py`, `fusion_1017.py`, `policy_answers_manifest.py`;
  - tests: `tests/kvt/test_distill_teacher.py` (11 CPU tests).
