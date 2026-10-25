# 1006 overnight: optimize HeteroFold & KVLingo for KV-cache transfer

Deliverable (morning): `reports/1006_hetero_kvlingo.md` — (1) needle sweep 1.7B→4B, (2) short- and
long-context QA for 1.7B→4B and 4B→8B. Goal: find a method (ridge / HeteroFold / KVLingo) with
consistently strong transfer: needle ≈ S→S (≈1.0), QA A→B > A→A (beats the small native).

## Constraints (from user)
- Train ONLY on FineWeb (never on eval data). Core math = paper; may change rank, #docs, etc.
- Sweeps: start with 3 points to see shape (bump → stop; monotone → continue that direction).
- One H100 → be economical. Sweep on **1.7B→4B only**; 4B→8B ONLY at the very end for the winners
  (a 4B→8B shortfall on the same settings is itself a finding).
- Needle screening at **1k, 8k, 32k** only (full 1k–32k only for finalists).
- Subagent debate on methodology every iteration; ≥10 focused iterations.

## ⚠ MISTAKES LOG — read before designing any experiment
1. **"Eval-matched" means PER EVAL** (user, 04:20 UTC 10-07).
   - What went wrong: asked to train the mapper on the eval's distribution, I built ONE mixed corpus
     (QuALITY + ContractNLI + BAMBOO docs) and fit ONE mapper for all three benchmarks. The fit
     distribution then matched no single eval; the base draw was 34 stories / 14 contracts / 2 papers.
   - Fix: purged all mixed artifacts; redone with one corpus + one mapper per benchmark, each scored only
     on its own benchmark.
   - Rule: when the user says "matched to X", match to EACH X separately unless told otherwise. If a design
     choice deviates from the literal request, ask first; don't decide silently.
3. **Scaling docs = same epochs, more docs** (user, 10:15 UTC 10-07).
   - Repeating data / epochs is FINE; changing the passes per doc while scaling docs is not.
   - What went wrong: the old KVLingo docs sweep held STEPS fixed (400), so passes per doc fell from 16 to 3.2 as
     docs grew. Then I over-corrected to 1 pass, and briefly archived all multi-pass results; that was restored.
   - Rule: keep the canonical epochs (calibration 4, KVLingo 6.4 passes) and only grow the dataset.
2. **One variable at a time vs the comparison point.**
   - What went wrong: the early "length" sweeps (fineweb-4k/8k/16k presets) changed length AND stride
     (stride = L/256). The HF 1k→4k "length" contrast also changed calibration length. The KV distill-docs
     sweep held steps fixed, so passes/doc changed too.
   - Rule: for every contrast, write down what changes and what is held fixed (docs, length, stride,
     selection docs, steps or passes/doc) BEFORE queueing. Total samples may grow; stride may not.

5. **Don't treat a scan window as a dataset limit** (user, 05:50 UTC 10-08).
   - What went wrong: long-doc presets only scanned FineWeb-Edu rows [0, 160k), because the needle haystacks start at
     row 200k. I then reported "only 324 docs reach 16k tokens", called Recolor n400 "infeasible", and never tested 32k-token
     base fits. But FineWeb-Edu sample-10BT has ~9.7M rows, and the needle uses only ~2–3k rows from 200k.
   - Fix: protect only the needle's rows (200k–250k) and use the rest of FineWeb through a cached long-doc pool
     (rows 250k–2.25M); 32k-token fits and n400+ are now in the scaling sweep.
   - Rule: when a resource looks scarce, check whether the limit is real (dataset size) or self-imposed (scan window,
     cap, preset default) before concluding "infeasible".

6. **Never `git commit -a` while subagents edit the tree** (06:45 UTC 10-08). Several `git commit -qam "scratchpad: ..."`
   commits swept a subagent's in-progress kvt/calibration.py / registry.py / CLAUDE.md edits into unrelated commits (without its
   new module). It was harmless only because the import was lazy; keys were verified unchanged afterwards. Rule: stage explicit
   paths (`git add <files>`); review `git status` before every commit.

## Infra & conventions (READ before submitting/stopping jobs)
- **RunPod (since 06:45 UTC 10-08; Lambda's runner stopped 06:34).** Pod `ssh -p 13961 -i ~/.ssh/id_ed25519 root@103.207.149.126`
  (add `-A` with id_ed25519_github loaded for git). 4×H100 80GB, 2 TB RAM, 224 CPUs.
  - Env: `source /workspace/kvenv-1006.sh` (= tools/runpod_env.sh). Artifacts are copied from Lambda to `/workspace/lambda_OT/{kvt,hf}`
    (S3-backed geesefs: no chmod/times/hardlinks; symlinks OK). Code `/opt/kv_cache` (git pull), venv `/opt/kv-venv`,
    model weights on local `/root/hf-hub` (pinned, re-downloadable).
  - Queue: `tools/qmulti.py` = one worker per GPU. State is on LOCAL `/root/q1006` (jobs.txt/done.txt format as before, claims/,
    logs/, current.<gpu>, STOP, SEEDED_AT, ARTIFACTS_READY). Evals wait for their fit; evals of Lambda-fitted mappers wait for
    ARTIFACTS_READY; KVT_SHARED_LOCK serialises cache/manifest merges. Status: `python tools/qmulti.py status`.
    Restart workers: `bash /root/restart_q.sh` (a script file — a `pkill` pattern inside an ssh command line killed its own shell
    AGAIN at 06:44).

- Node: `ubuntu@192.222.54.176` (1× H100 80GB, 221 GB RAM). From the lead machine every ssh/git push needs:
  `eval "$(ssh-agent -s)" >/dev/null && ssh-add ~/.ssh/id_ed25519_github` then `ssh -A ...`
  (docs/lambda-setup.md §1b). Code: edit locally → commit → push over 443 → `git pull` on node
  under the live `ssh -A` session. Never pull inside a nohup'd body.
- **Runner** `tools/q1006_runner.sh` (nohup on node) runs `/lambda/nfs/OT/kvt/q1006/jobs.txt` lines
  `<id>\t<timeout>\t<cmd>` in order, skipping ids in `done.txt` (`<id>\t<rc>\t<time>`), re-reading
  after every job, idling when empty. Logs: `q1006/logs/<id>.log`, `q1006/runner.log`;
  running job in `q1006/current` (`<id>\t<pgid>\t<start>`).
  - Add jobs: append lines (generate with `python tools/sweep1006.py jobs <cfg..> --pair 1.7B-4B --what fit,needle,short,long`).
  - Cancel pending: `printf '<id>\tcancelled\t-\n' >> q1006/done.txt`.
  - Stop the running job early: `kill -TERM -- -$(cut -f2 q1006/current)` (whole process group).
  - Stop the runner: `touch q1006/STOP` (it finishes the current job first).
  - **pkill pitfall**: a remote `ssh host '... pkill -f "[k]vt learn" ... pgrep "kvt learn"'` kills its
    own shell — the remote bash argv contains the unbracketed text. Bracket EVERY pattern on the line.
- **Config ids** (`tools/sweep1006.py parse`): `ridge`, `hf_d<N>` (HeteroFold-1k, attn-calib docs N;
  N=50 → fineweb-1k), `hf4k_d50`, `kv_r<R>_d<D>` (KVLingo rank R, distill docs D; r16/d200 →
  fineweb-1k). Non-default learned-stage knobs live under store-key-only presets
  `fineweb-1k-<tag>` (CalibrationSpec.tag; same 50 base docs) so they never overwrite each other.
- Every eval job is guarded by `sweep1006.py require <cfg>`: `evaluate-benchmark` auto-fits a missing
  mapper with DEFAULT learned-stage flags, which would silently mislabel a sweep point.
- Results: `python tools/sweep1006.py summary --pair 1.7B-4B` (needle per length + pooled CI + fit
  KL/“layers beat base”; short/long QA + mean Δ vs A→A), `... plots` → plots/needle_<pair>_sweep1006.png.
- Rough costs (1.7B→4B, 1 H100): KVLingo fit ≈ 11 min (400 steps, rank barely matters);
  HeteroFold fit ≈ 5 min @100 docs (scales ~linearly in docs); needle 1k/8k/32k transfer eval ≈ **30 s** (natives cached) — screening is ~free, fits dominate;
  short QA ≈ 9 min/method; long QA ≈ 10–15 min/method. Natives are cached once per model.

## Known baselines (1.7B→4B, fineweb-1k; from the 10-06 matrix)
| | hellaswag | piqa | arc_c | quality | contractnli | bamboo16k |
|---|---|---|---|---|---|---|
| A→A 1.7B | .594 | .740 | .380 | .586 | .482 | .679 |
| B→B 4B | .664 | .762 | .510 | .724 | .632 | .845 |
| ridge | .626 | .754 | .320 | .560 | .506 | .583 |
| hf_d50 | .590 | .732 | .346 | .552 | .500 | .702 |
Needle (ctx, 10/length): S→S = 1.0 at all lengths; ridge 0.9 / 0.7 / 0.2 (1k/8k/32k);
hf_d50 (h1k) ≈ 0.9 / 1.0 / 0.3; full-weight KVLingo (=its ridge base) 0.5 / 0.4 / 0.2.
Low-rank KVLingo r16/d200 (new): held-out KL **0.249 (ridge base, shared by all d200 configs) → 0.134** @ step 149.

## Iteration log
### Iter 1 (submitted 12:25 UTC): 3-point screens on needle 1k/8k/32k
- KVLingo rank {4,16,64} @ d200; KVLingo docs {200,500,1000} @ r16; HeteroFold docs {50,200,500}.
- Order: kv_r16_d200 needle → kv_r4 → kv_r64 (rank shape) → hf_d200 → hf_d500 (hf shape) →
  kv_r16_d500 → kv_r16_d1000 (kv docs shape). QA follows for the promising configs.

- Waiter: `tools/q1006_wait.sh <job ids>` (lead machine, run_in_background) wakes on targets done / any new failure / 4 h.

#### Iter 1 debate (strategist + statistician subagents) → methodology changes
- needle v1 (10 rows/length, all mid-depth) cannot read a 3-point shape: CI ±0.31 at n=10, rows
  are 10 clusters (one haystack per variation), 1k/8k at ceiling → only 32k (n=10) carries signal;
  a paired difference must be ≳0.25 pooled / ≳0.6 per length to be detectable.
- **needle v2** (`kvt/benchmarks/needle2.py`, built 12:27): 60 var/length = 40 SCREEN (`needle2s_*`,
  configs chosen on these) + 20 frozen CONFIRM (`needle2c_*`, finalists only); depths cycle
  10/50/90%; haystacks from FineWeb row 200k (fixes a leak: v1 haystacks start at row 10k, inside
  fineweb-4k/8k calibration scan windows of 40k/80k rows → hf4k v1 numbers are slightly
  contaminated (haystack text, not the needle)).
- **Primary screening metric:** pooled (1k/8k/16k/32k) mean log p(correct digit) renormalised over
  the 10 digits (continuous, free from cached per-option NLLs); report accuracy too.
- **Pre-registered shape rule** (x1<x2<x3, paired Δ on log p, bootstrap clustered by variation):
  monotone ⇔ CI(d13) excludes 0 and d12, d23 same sign → extend in that direction;
  bump ⇔ x2 beats x1 and x3 with both CIs excluding 0 → stop; else flat → take the cheapest config
  within noise, don't extend. Needle-acc differences < 0.25 pooled are noise.
- Held-out KL (distill) is low-noise but only paired across ranks at fixed docs (held-out set =
  docs[75+D:100+D] changes with D); use it as a secondary signal for the rank sweep only.
- KV docs sweep at fixed 400×8 steps = fixed compute (16→6.4→3.2 passes/doc) — label as such.
- Strategist: the 32k collapse is most likely a TRAINING-CONTEXT-LENGTH problem (everything is
  trained on 1k-token FineWeb docs), not rank/docs. Paper-faithful levers, ranked: HeteroFold
  calibration length (fineweb-4k/8k) + wider `--attn-tail`; KVLingo distill_seq_len 4k/8k (+ longer
  continuation); `nu` band; centering is a deviation (diagnostic only). Gate every winner on QA:
  short QA (full arm) is far more map-sensitive than needle (ctx arm).
- Selection on needle2 screening rows is selection-on-a-synthetic-test-set → report it as such and
  confirm finalists on the frozen needle2c rows (all 6 lengths) + the untouched 4B→8B direction.
- Tool: `python tools/sweep1006.py delta <cfgA> <cfgB> --pair 1.7B-4B` = paired Δlog p / Δacc per
  length + pooled with variation-clustered CIs.

### Iter 1b (queued 12:35): needle2 screening of baselines + the 3-point sweeps
hf_d50, ridge, hf4k_d50, kv_r16_d200, kv_r4_d200 (n2 only) → kv_r64 → hf_d200 → kv_d500 → hf_d500
→ kv_d1000 (fit + n2) → QA for kv_r16_d200 and hf4k_d50.

#### Iter 1b results (12:45, needle2 screening, 40 rows/length, 1.7B→4B)
| config | 1k | 8k | 16k | 32k | pooled acc | pooled log p | Δlog p vs hf_d50 [CI] |
|---|---|---|---|---|---|---|---|
| natives 1.7B / 4B | 1.00 | 1.00 | 1.00 | 1.00 | 1.000 | ≈0.00 | |
| ridge | .90 | .50 | .42 | .12 | .487 | -1.44 | -0.73 [-0.91,-0.55] |
| hf_d50 | .97 | .90 | .82 | .30 | .750 | -0.71 | ref |
| **hf4k_d50** | .97 | .95 | .82 | **.70** | **.863** | -0.46 | **+0.25 [+0.05,+0.46]** |
| kv_r16_d200 | .95 | .93 | .70 | .28 | .713 | -0.76 | -0.05 [-0.21,+0.11] |
| kv_r4_d200 | .97 | .90 | .72 | .33 | .731 | -0.78 | -0.07 [-0.24,+0.10] |
- **Finding 1: calibration context length is the lever.** HeteroFold calibrated at 4k doubles 32k
  retrieval (.30→.70); v1 had hidden this (noise + contaminated hf4k haystacks).
- Finding 2: KVLingo-1k ≈ HeteroFold-1k on needle; both collapse at 32k (trained on 1k docs).
- Finding 3: KV rank 4 vs 16 flat on needle (pooled Δlog p +0.013 [-0.04,+0.07]) and in held-out KL
  (0.139 vs 0.134, paired same docs); both plateau by step ~100–150 → data-limited, not rank-limited.
- Note: HeteroFold attn-calib caches activations in RAM (~1.2 GB/doc at 4k, ~2.4 GB/doc at 8k) →
  at 4k it is capped at ~100 docs, at 8k at ~60 docs on this 221 GB node.
### Iter 2 (queued 12:47, after kv_r64 n2): context-length lever
hf4k_d50_t256 (wider 256-token calibration tail), hf8k_d50 (8k calibration), kv_r16_d200_L4k_s200
(KVLingo distilled on 4k FineWeb docs; 200 steps since 1k fits plateau by ~150).
#### Iter 2 revision after devil's-advocate review (12:55)
- hf8k_d50 would cache 75 docs (50 cal + 25 held-out) × ~2.3 GB ≈ 175 GB → OOM risk; run
  **hf8k_d50_h10** (10 held-out docs, ~140 GB).
- Confound: hf4k changes BOTH the Recolor base (refit on 4k docs, stride 16) and the calibration docs
  (4k). Controls: **ridge4k** (closed-form only, 4k fit) and **hf_d50_cs4k** (1k base + 4k calibration
  docs via new `--attn-cal-seq-len`). ridge4k≈ridge ⇒ gain comes from calibration at long context;
  hf_d50_cs4k≈hf4k ⇒ calibration-doc length (not the base) is the lever.
- QA gate pulled forward for the leader (hf4k_d50) and the KVLingo default: short prompts are <1k
  tokens, so long-context calibration may not help (or may hurt) the short full arm.
- Doc sweep moved to where it works: hf4k_d25 / d50 / d75 (RAM cap ~100 docs incl. held-out);
  user-requested 1k sweeps (hf_d200/d500, kv_r16_d500/d1000) kept at the back of the queue.
- Rule: any config whose pooled needle Δlog p CI vs hf4k_d50 is >0 gets short+long QA; finalists then
  get needle2c (frozen, all 6 lengths) and finally 4B→8B.

#### Iter 1 concluded (13:05) — rank sweep + correctness fix + mechanism
- **BUG FIXED**: `_cluster` regex never matched the real exact_id
  (`kvt/needle-v2s:test:26:needle-v2-32768-26:<hash>`) → earlier "clustered" CIs were per-row.
  Now clustered by variation (40 clusters). Conclusions unchanged:
  hf4k_d50 − hf_d50 pooled Δlog p +0.254 [+0.03,+0.45], Δacc +0.113 [+0.04,+0.18];
  kv_r16 − hf_d50 −0.05 [−0.25,+0.13]; ridge − hf_d50 −0.73 [−0.96,−0.51].
- **KV rank sweep (d200, 1k): FLAT** → r4 .731 / r16 .713 / r64 .719 pooled acc; log p −.776/−.762/−.771
  (all Δ CIs straddle 0). Held-out KL monotone but tiny (.139/.134/.129, paired). Decision (pre-reg rule):
  flat → rank is not the bottleneck; keep r16 (default) / r4 is equally good and 4× fewer params.
- **Mechanism (needle2 by depth, 32k ctx; ~13 rows/cell):**
  | | 10% (pos≈3k) | 50% (≈16k) | 90% (≈29k) |
  |---|---|---|---|
  | hf_d50 (1k calib) | .36 | .23 | .31 |
  | hf4k_d50 (4k calib) | **1.00** | .38 | .69 |
  | kv_r16_d200 (1k distill) | .21 | .15 | .46 |
  HeteroFold-4k is perfect while the needle sits inside the positions it was calibrated on (<4k) and
  degrades beyond → the RoPE-free map does NOT generalise across ABSOLUTE POSITION: the source model's
  content-space K/V drift with position, so a map fit only on positions < L fails past L (90% depth
  beats 50% via recency). Prediction: longer FineWeb training contexts (8k/16k) extend the good range.
  Constraints: HeteroFold RAM cap (~60 docs @8k, ~25 @16k incl. held-out); KVLingo streams docs
  (compute ∝ length). Leak guard: fineweb_at(32768) scans 320k rows > needle2's 200k offset → don't
  use 32k presets; 16k (160k rows) is safe.

#### Iter 2 results (13:27) — controls + QA gate
| config | 1k | 8k | 16k | 32k | pooled acc | pooled log p |
|---|---|---|---|---|---|---|
| ridge (1k fit) | .90 | .50 | .42 | .12 | .487 | −1.44 |
| **ridge4k** (closed-form, 4k fit) | .97 | .78 | .65 | **.57** | **.744** | −0.84 |
| hf_d50 | .97 | .90 | .82 | .30 | .750 | −0.71 |
| hf4k_d50 | .97 | .95 | .82 | .70 | .863 | −0.46 |
| hf4k_d50_t256 (wider tail) | .97 | .85 | .80 | .65 | .819 | −0.71 |
| hf_d50_cs4k (1k base, 4k calib docs) | .97 | .80 | .80 | .35 | .731 | −0.87 |
- **Finding: the lever is the length of the docs the closed-form BASE is fit on**, not the
  calibration/distillation docs: ridge 1k→4k lifts 32k .12→.57 with NO learned stage; 4k calibration
  docs on a 1k base do nothing (.35). Wider calibration tail doesn't help (drop).
- Base fits are closed-form + strided → long contexts are CHEAP and NOT RAM-capped (only HeteroFold's
  calibration caches activations) → decouple: long base + short calibration/distillation.
- QA gate hf4k_d50: short mean .569 (A→A .571, B→B .645) — hellaswag .602 > .594 but arc_c .350 < .380;
  long mean .586 (A→A .582, B→B .734). ≈ small native, not above. ridge/hf_d50 similar.
### Iter 3 (queued 13:30): base-length sweep
ridge8k, ridge16k (ridge 1k/4k/8k/16k shape); hf16k_d50_cs4k (16k Recolor base + 4k calibration, RAM-safe);
kv_r16_d200_B16k (16k relative-depth ridge base + 1k distillation).
#### Iter 3 revision after review (13:32)
- **k-selection confound ruled out**: ridge (1k) and ridge4k both select k=4 (canonical NLL rule);
  HeteroFold's 1k→4k gain uses a fixed neighborhood anyway.
- Added **ridge16k_s16** (stride 16 → 1024 fitted positions/doc, 64 under 1k tokens) to separate
  position COVERAGE from sample DENSITY (ridge16k at stride 64 has only 16 fitted positions/doc <1k,
  which could hurt short contexts / short QA).
- Added the **position-drift falsifier** `tools/pos_drift.py` (no fitting): K/V relative squared
  reconstruction error per absolute-position bucket on 3 × 32k FineWeb haystacks (needle2 SCREEN
  contexts used purely as text). Prediction: an error cliff near the base fit length L.
- New `qa2` screening job (ARC-C + QuALITY only, the two below A→A) for cheaper QA gating.
- Pruned: kv_r16_d200_L4k_s200 (1k base + 4k distill — the HeteroFold analogue did nothing),
  hf4k_d25/d75 (calibration-doc count isn't the lever, RAM-capped), and the 1k doc sweeps → to be
  REBASED onto the winning long base (kv_r16_d{200,500,1000}_B<L>k, hf<L>k_d{50,200,500}_cs1k).
- Watch: kv_r16_d200_B16k distills on 1k docs with held-out KL on 1k docs → may pull the map back
  toward short-position behaviour; compare against its own step −1 base.

**Convention (user, 14:50): after EVERY iteration send one ADVERSARIAL AUDITOR subagent** to check
assumptions and flag weird/weak results (separate from planning debates). Snapshot of the summary
it audits goes to `scratchpads/1006/summary_<iter>.md`.

#### Iter 3 results (14:48) — base length × stride (needle2 pooled acc / 32k)
ridge: 1k .487/.12 · 4k .744/.57 · **8k .550/.42 (dip!)** · 16k(stride 64) .719/.55 · 16k(stride 16) **.800/.70**
HeteroFold: 1k .750/.30 · 4k .863/.70 · 8k(h10) .838/.65 · 16k base + 4k calib (cs4k) .838/.57 (1k needle 1.00)
- All ridge presets select k=4 (selection on 6 docs for ≥4k presets) → not a k artifact.
- Suspicion: every strided preset fits on ~12.8k positions (50 docs × 256) vs a 4096-dim design
  (k=4) → high-variance fit; 4× denser capture (16k, stride 16) .719→.800. Base length and SAMPLE COUNT
  are confounded; the 8k dip may be fit variance on a different 50-doc set.
- 1k→4k is the big jump; beyond 4k it plateaus for HeteroFold; 32k stays ≈.6–.7 (not ≈1.0).

#### Adversarial audit of iters 1–3 (15:00) → CORRECTIONS (supersede earlier claims above)
- No label/digest bugs found. But:
- ✗ RETRACT "position drift" mechanism. By context length × absolute needle position:
  hf_d50 (1k base) is fine at ALL positions at 8k/16k ctx (.71–.93) but fails at ALL positions at 32k
  (.26–.36) → tracks TOTAL CONTEXT LENGTH (more mapped distractors), not position past the fit range;
  hf4k retrieves at positions 4–16k in 8k/16k contexts (.93–1.00). Robust pattern instead: MID-DEPTH is
  hardest (50% cells .33–.67 vs ~.9 elsewhere; natives 1.0) — "lost in the middle" amplified by transfer.
- ✗ RETRACT "v1 hid the hf4k gain (noise+contamination)": v1 is all mid-depth; needle2's 50%-depth cell
  for hf4k at 32k is .38 ≈ v1's .30. The 32k ".30→.70" headline comes from the 10%/90%-depth rows.
- ⚠ SOFTEN "base length is the lever": ridge by base length .487/.744/.550/.719/.800 is non-monotone
  (fails our own pre-registered monotone rule). Paired (variation-clustered) deltas:
  ridge4k−ridge +.256 [+.19,+.34]; **ridge8k−ridge4k −.194 [−.26,−.13]** (real dip);
  ridge16k_s16−ridge16k (same docs, 4× samples) **+.081 [+.03,+.13]**; ridge16k_s16−ridge4k +.056
  [.00,+.12]; hf16k_cs4k−hf4k −.025 [−.10,+.06]; hf8k_h10−hf4k −.025 [−.09,+.04] (noise).
  Confounds: each length = different 50-doc set (different scan windows), ~12.8k samples vs a
  4096-dim design at λ=.01 (≈ OLS → high variance). What IS supported: 1k→4k base helps a lot; sample
  density helps; beyond 4k unclear.
- ⚠ "rank flat" holds only on the 1k base; "QA ≈ A→A" has no paired CIs and the needle leaders
  (ridge4k, ridge16k_s16, hf16k) have no QA yet. Natives = 1.000 → needle measures fidelity only.
- Fixed: `fineweb-<L>k-s<N>` etc. used to resolve silently to a TAG (stride unchanged); leading
  -s<N>/-n<N>/-ns<N> tokens now change stride/docs/doc-set seed for real (existing keys unchanged).
### Iter 4 (queued 14:58): base length vs sample count at ~51k positions: ridge@fineweb-4x (1k),
ridge@fineweb-4k-n200 (4k), [ridge16k_s16 (16k) done]; hf_d50_cs4k@fineweb-16k-s16, kv_r16_d200@fineweb-16k-s16.
### Iter 5 (queued 15:05): doc-set variance ridge@fineweb-4k-ns2/ns3, ridge@fineweb-8k-ns2; ridge@fineweb-8k-s8
(8k at equal samples); qa2 (ARC-C + QuALITY) for ridge4k, ridge16k_s16.

#### Iter 3b result (15:10): KVLingo with a 16k ridge base = best needle so far
kv_r16_d200_B16k (relative-depth ridge base on fineweb-16k stride 64 + logit-KL distill on 1k docs):
needle2 1.00/.97/.85/.78 → pooled .900, log p −.351; held-out KL .285→.184 @ step 149 (held-out set
differs from the 1k runs — not comparable). Paired vs hf4k_d50: Δacc +.037 [−.03,+.11], Δlog p +.105
[−.14,+.36] → **statistically tied with HeteroFold-4k** (not "better"). By position (32k ctx):
.71 (2–4k) / .57 (8–16k) / .89 (16–32k) → mid-depth still the weak spot.
Queued (iter 4a, ahead of iter 4/5): full short+long QA for it + **kv_r16_d200_B16k_nod** (same 16k
relative-depth base, no distillation) to isolate what Stage-2 distillation adds.

#### Position-drift falsifier result (15:00, tools/pos_drift.py; 3 × 32k FineWeb haystacks)
Relative squared reconstruction error by ABSOLUTE position is FLAT for every map:
K: ridge .069/.062/.061/.060/.068/.059/.061 (0–512, …, 16–32k) — no cliff at 1k; ridge4k no cliff at 4k.
→ **position-drift hypothesis FALSIFIED** (consistent with the audit retraction).
**Reconstruction error does not predict retrieval:** ridge 1k/4k/8k have identical K error (≈.06, V ≈.6)
yet needle .487/.744/.550; HeteroFold maps have HIGHER error (K ≈.08–.10, V ≈.70–.80) yet better needle
(.75–.86); KVLingo-16k K ≈.06–.07 with the best needle (.900). Only denser sampling (ridge16k_s16: K .045,
V .42) lowers error and helps. ⇒ needle fidelity depends on attention/logit-relevant structure that MSE
doesn't measure (KV-Lingo paper: reconstruction and continuation quality "can disagree sharply"), which
is what HeteroFold (attention-output calibration) and KVLingo (logit-KL) optimise. V is poorly
reconstructed by all maps (40–80% relative error). Plot: plots/posdrift_1.7B-4B.png.

#### Iter 4 results (15:35): KVLingo distillation is the key; first QA gains
- Base-only control kv_r16_d200_B16k_nod (16k relative-depth ridge, NO distill): needle2 .82/.40/.40/.20 →
  .456 (≈ ridge 1k). With logit-KL distillation (1k docs!): .900 → **distillation adds +.44 pooled**.
  Base length still matters under distillation (1k base + distill .713 vs 16k base + distill .900).
- Paired QA Δ vs A→A (question-level bootstrap; long QA not doc-clustered → optimistic):
  ridge SHORT −.005, LONG −.008 (ARC-C −.060 sig.); hf_d50 −.015/−.006; hf4k −.002/+.015 (ContractNLI +.056);
  **kv_r16_d200 SHORT +.002, LONG +.031 [+.002,+.059]** (ContractNLI +.082 [+.04,+.12]);
  **kv_r16_d200_B16k SHORT +.009 [−.01,+.03] (HellaSwag +.042 sig.), LONG +.018 [−.01,+.05]**.
  QuALITY and ARC-C remain ≤ A→A for every method. KVLingo is the only family with sig. gains over A→A.
### Iter 6 (queued): KVLingo docs {200 ✓, 500, 1000} on B16k. ### Iter 7: HeteroFold docs {50,200,500} on
4k base with 1k calibration docs (hf4k_d<N>_cs1k). Both ahead of the iter-5 ridge diagnostics.
- (15:50) Long-QA CIs now **document-clustered** (questions sharing an article/contract/paper resampled
  together; `qadelta`). Effect: kv_r16_d200 LONG +.031 → [−.007,+.072] (no longer sig.); surviving
  significant per-benchmark gains over A→A: **ContractNLI +.082 [+.03,+.14] (kv_r16_d200)** and
  **HellaSwag +.042 [+.01,+.07] (kv_r16_d200_B16k)**. No method yet beats A→A on POOLED short or long QA.

#### Adversarial audit of iter 4 (16:00) → outcomes
- "+.44 from distillation" is vs a WEAK base (uncentered relative-depth .456 < centered k-selected ridge16k
  .719 on the same docs). Fair numbers (paired, variation-clustered): **KVLingo-16k − ridge16k +.181
  [+.12,+.25]**, **− ridge16k_s16 +.100 [+.04,+.16]** → distillation adds ≈+.10–.18 over the best
  undistilled maps. Queued kv_r16_d200_B16k_ctr (distillation on a CENTERED base).
- ContractNLI is a low bar: A→A (1.7B) predicts option B on 492/500 rows (gold 53/240/207) → its .482
  ≈ majority-class rate; B→B 47/263/190; kv_r16_d200 9/376/115 (moves toward B's behaviour — real but
  beats a degenerate baseline). Report this caveat; apply Holm correction across QA tests in the report.
- pos_drift pools squared error by norm over layers/heads → claim softened to "AVERAGE reconstruction
  error does not predict retrieval" (per-head / attention-logit error not measured).
- Possible ~1-doc overlap between distill/held-out docs and the 16k base docs (nested candidate pools);
  no eval leakage. Configs chosen on needle2 SCREEN rows → finalists must be confirmed on needle2c.
- Data/compute matching added (iter 8): kv_r16_d50_B16k (50 docs = HeteroFold), hf16k_d200_cs1k
  (HeteroFold on the 16k base with 200 docs).

#### Iter 4b results (16:08): sample count vs length; DENSE 16k base → near-native needle
| config (needle2) | 1k | 8k | 16k | 32k | pooled | log p |
|---|---|---|---|---|---|---|
| ridge@fineweb-4x (1k, 200 docs, ~51k samples) | 1.00 | .85 | .65 | .38 | .719 | −.90 |
| ridge@fineweb-4k-n200 (4k, 200 docs, ~51k) | .97 | .75 | .60 | .62 | .738 | −.84 |
| ridge16k_s16 (16k, 50 docs, ~51k) | 1.00 | .82 | .68 | .70 | .800 | −.69 |
| hf16k_d50_cs4k (16k base stride 64 + 4k calib) | 1.00 | .93 | .85 | .57 | .838 | −.46 |
| **hf_d50_cs4k@fineweb-16k-s16 (16k base stride 16 + 4k calib)** | **1.00** | **1.00** | **.97** | **.88** | **.963** | **−.125** |
Paired: 4k−1k at equal samples +.019 [−.04,+.08] (ns!) → the earlier ridge "1k→4k" jump (.487→.744) was
mostly FIT-DATA VOLUME (ridge 1k had 12.8k samples / 51k text tokens). 16k−4k at equal samples +.062
[+.01,+.13]; 4k 12.8k→51k samples −.006 (ns). **Dense HeteroFold − hf4k +.100 [+.04,+.17]**.
⇒ Lever = a RICHER closed-form base fit (more/denser samples over long FineWeb docs) + a learned stage.
### Iter 9 (queued 16:10): QA gate for the dense HeteroFold leader; density 3rd point (stride 8: hf + ridge);
doc sweeps + fairness controls REBASED onto fineweb-16k-s16; ridge diagnostics moved to the back.

#### Adversarial audit of iter 4b (16:25) → outcomes
- Verified: hf_d50_cs4k@fineweb-16k-s16 = stride-16 16k base (key aa2ed4917fc9), calibration 4k docs from
  the same 160k-row window; no needle2 leak (scans stop at 160k < 200k).
- **Clean stride-only contrast** (same base docs, same calibration docs): dense − hf16k_d50_cs4k
  **Δacc +.125 [+.07,+.19], Δlog p +.334 [+.20,+.47]** → base-fit density is a real lever for HeteroFold.
  (Report this instead of "dense − hf4k", which changes length + density + calibration docs at once.)
- Learned stage not yet isolated for HeteroFold → hf_d50_nocal@fineweb-16k-s16 (queued) + cs1k variant
  (in the HeteroFold doc sweep).
- Winner's curse: best of ~25 configs on the same 40 SCREEN variations → frozen **needle2c** (20 var × 6
  lengths) queued for dense HF, hf4k, ridge16k_s16, kv_r16_d200_B16k. Natives = 1.000 → fidelity only.
- Disjointness caveat: when calibration-doc length ≠ base length, the "skip mapper_total docs" trick skips
  4k-eligible docs, not the 16k base docs → calibration text may overlap base text (no eval leakage).
- Soften ridge sample-count claim: pattern is an interaction (1k: more samples help .487→.719; 4k: no gain
  .744 vs .738) consistent with ridge saturating near ~.74 and 1k/12.8k being a low draw → added
  ridge@fineweb-1k-ns2 reseed (+ queued 4k/8k reseeds).

#### Iter 9 results (17:07): density shape + QA gate for the dense leader
- Base DENSITY (16k base, + 4k calibration): stride 64 .838 → 16 **.963** → 8 .956 (s8 − s16 Δacc −.006
  [−.03,+.02]) → saturating; pick **stride 16** (cheapest on the plateau). Shape rule: stop.
- **QA gate, hf_d50_cs4k@fineweb-16k-s16** (paired vs A→A; long doc-clustered):
  SHORT +.007 [−.012,+.026] (hellaswag +.020, piqa +.012, arc_c −.010);
  **LONG +.054 [+.005,+.106]** — first significant pooled long-QA gain over A→A
  (quality +.028 → .614 vs .586, first method ≥ A→A there; contractnli +.074; bamboo +.083).
  Raw: short .614/.752/.370, long .614/.556/.762 (mean .644 vs A→A .582, B→B .734).
- KVLingo on the same dense base (kv_r16_d200@fineweb-16k-s16) is slightly worse on needle than dense
  HeteroFold: Δacc −.050 [−.09,−.01]. KVLingo-16k QA: SHORT +.009 (n.s.), LONG +.018 (n.s.).
- ⇒ **Current overall leader: HeteroFold on a dense 16k FineWeb base + 4k calibration.**

#### Adversarial audit of iter 9 (17:30) → outcomes
- Added `kvt/benchmarks/qonly.py` (question-only variants of the 3 long-QA benches with a fixed "(document
  omitted)" context) → null-context floors for A→A/B→B. Queued `qonly__1.7B-4B` right after the current job.
  This checks whether the long-QA gains need the transferred document at all (the arm-confound worry).
- Base-doc reseed queued: hf_d50_cs4k@fineweb-16k-s16-ns2 (fit, n2) right after the n2c confirmations.
- qadelta upgraded (Holm across 6 per-benchmark tests, benchmark-stratified doc bootstrap, LONG
  without ContractNLI, cluster-coverage check: quality 28 docs, contractnli 29, bamboo 22, 0 rows missing a doc).
  | config | SHORT strat | LONG strat | LONG w/o ContractNLI | Holm-min p |
  |---|---|---|---|---|
  | dense HF (hf_d50_cs4k@16k-s16) | +.007 [−.012,+.027] p=.48 | **+.054 [+.006,+.105] p=.029** | +.036 [−.005,+.078] p=.089 | .86 |
  | kv_r16_d200_B16k | +.009 [−.011,+.028] | +.018 [−.017,+.056] p=.33 | +.005 [−.033,+.044] | hellaswag .057 |
  ⇒ No individual benchmark survives Holm. The pooled long gain for dense HF is significant only when ContractNLI
  is included (its A→A is near majority-class). Report it as **suggestive**, not established.
  KVLingo-16k's HellaSwag gain does not survive Holm (p=.057).

### Iter 10 (17:45): debate → queue reorder + PRE-REGISTERED finals rule
Reorder: qonly → nocal n2 → needle2c ×4 → kv_r16_d200@16k-s16 QA → **4B→8B dense-HF fit probe** → qonly 4B→8B
→ kv docs d500/d1000/d50 (dense base) → hf docs d50/200/500 cs1k (dense base) → base reseed → kv rank r4/r64 (dense base).
Dropped: ridge reseeds, kv_ctr (diagnostic of a paper deviation; low value). 4B→8B natives are already cached
(ridge@1k 4→8 sits well below A→A on long QA: −.113 [−.156,−.073]).
RAM check: calibration stores the target's full K/V per doc (n_kv·seq·128 × layers). 4B and 8B both have 36 layers,
so the per-doc RAM at 4→8 ≈ 1.7→4. The debate's hidden-size-scaling worry does not apply. Probe the fit anyway.
**Pre-registered finals rule (decided before the doc/rank sweeps finish):**
- One finalist per family, chosen on the 1.7→4 needle2 SCREEN (pooled log p) with the 3-point shape rule.
  Ties within the CI go to the cheapest config. Never select on QA. needle2c is reported, never used to re-select.
  Flag a finalist whose needle2c acc falls more than .10 below its screen acc.
- Finalists: dense HF (hf_d50_cs4k@fineweb-16k-s16 unless the doc sweep clearly wins), KVLingo
  kv_r16_d{D*}@fineweb-16k-s16, and ridge16k_s16 as the closed-form control.
- Endpoints on 4→8: pooled SHORT/LONG Δ vs A→A (4B), stratified doc-clustered CIs, Holm over 3 methods × 2 pools.
  Also report the gap to B→B and to B's question-only (qonly) floor.
- Report caveats: the HF doc sweep is cs1k while the leader is cs4k (compare within cs1k); single distillation
  seed; the KV docs sweep holds steps fixed; 4→8 is an untouched replication.

### Iter 11 (18:10 UTC = 02:10 user-local; user: "make full use of GPU till 7am", i.e. 23:00 UTC; look for simpler baselines)
**Results:**
- **nocal ties the leader on needle**: hf_d50_nocal@fineweb-16k-s16 (Recolor base only, NO attention calibration)
  .969 vs hf_d50_cs4k .963 (screen). ⇒ On a dense 16k base the learned stage adds nothing to needle. The simpler
  method is "Recolor moment-matching fit densely on long FineWeb". Plain dense top-k ridge (ridge16k_s16) is only .800,
  so Recolor's structure matters, not just the data.
- **needle2c confirms** (frozen 20 var × 6 lengths): dense HF .958 (screen .963, no winner's curse), kv_B16k .900,
  hf4k .892, ridge16k_s16 .842. Ordering preserved.
- **KVLingo on the dense base, QA**: SHORT +.021 [+.002,+.040] p=.034; LONG +.056 [+.013,+.100] p=.009
  (w/o ContractNLI +.026 n.s.). Its QA is at least as good as dense HF's. Needle is worse (.912 vs .963).
- **qonly floors (document omitted)**: quality A .392 / B .426; bamboo A .488 / B .583 → the transfers (≥.61 / ≥.71)
  clearly use the document. **ContractNLI: A_qonly .540 > A-with-doc .482**. The 1.7B does WORSE with the
  contract than without it, so "beats A→A on ContractNLI" is a weak baseline. B_qonly .382.
  ⇒ the report must lead with LONG w/o ContractNLI and say why.
**Queue (finals interleaved so they finish by ~22:00 UTC):** nocal QA 1.7→4 → qonly 4→8 → cs4k QA 4→8 → kv d500, d50
(3-point docs shape with d200) → nocal fit+QA 4→8 → kv d200 dense fit+QA 4→8 (provisional D*; swap if d500 clearly wins)
→ ridge16k_s16 4→8 → fillers: kv d1000, hf cs1k d200/50/500, reseed, kv r4/r64.

#### Adversarial audit of iter 11 (18:10 UTC) → outcomes
- nocal is verified in code as the same base spec, Recolor only. The cs4k calibration really trained: its fit log picks
  epoch 3 on 34/36 layers and epoch 1 on 2, never epoch −1.
- Paired, screen: **nocal − cs4k Δlog p −.023 [−.075,+.023], Δacc +.006 [−.019,+.031]** → "no detectable needle gain
  from the learned stage". By the pre-registered "ties → cheapest" rule **the HF finalist = nocal**, with cs4k
  secondary. nocal n2c queued. Needle null ≠ QA null: nocal QA 1.7→4 queued (reporting only).
- ContractNLI histograms (gold 0/1/2 = 53/240/207):
  1.7B with doc predicts 1 on 492/500 (degenerate); 1.7B qonly predicts {1: 293, 2: 207}.
  4B with doc {0: 47, 1: 263, 2: 190}; 4B qonly {1: 148, 2: 352}.
  ⇒ A_qonly .540 is a label-prior/cue artifact ("(document omitted)" + "Not mentioned"-style options), NOT a meaningful
  floor. ContractNLI's A→A baseline is degenerate either way → lead with LONG w/o ContractNLI.
- Queue (11b): nocal 4→8 fit+QA moved ahead of cs4k 4→8 QA. Reseed switched to nocal (-ns2, key a3ac61d87617).
  Cheap simpler baselines added as fillers: nocal@16k-s8 (density without calibration) and kv_nod dense (KVLingo base only).
#### 18:35 UTC: nocal QA (1.7→4) + 4B→8B qonly floors
- nocal vs A→A: SHORT +.003 [−.016,+.023]; LONG +.000 [−.041,+.043]; LONG w/o ContractNLI +.033 [−.012,+.079].
  cs4k is the same w/o ContractNLI (+.036); its extra LONG gain is all ContractNLI (−.038 for nocal vs +.074).
  ⇒ calibration only moves the degenerate benchmark. On the clean metrics nocal ≈ cs4k on needle and QA.
- 4B→8B: A→A .724/.632/.845 vs B→B .756/.660/.869 → the B−A headroom is only ~.03. qonly floors .43/.38/.58 (4B).
  The ridge-1k 4→8 transfer is .624/.492/.810, well below A→A.
- The cs4k 4→8 fit took 16 min with no RAM trouble.
#### 19:40 UTC: KV docs shape + nocal on 4B→8B
- KVLingo docs on the dense base (needle2s): d200 .912 (log p −.274) → **d500 .925 (−.204)**; paired d500−d200 Δlog p
  **+.070 [+.019,+.130]**, Δacc +.013 (n.s.). Increasing → per the shape rule, continue to d1000 (queued as filler); d50 is running.
  KV finalist D*=500 (best so far; d1000 lands after the 4→8 deadline-critical jobs). The 4→8 KV final is switched to d500.
- **nocal on 4B→8B vs A→A (4B)**: SHORT **+.021 [+.003,+.039] p=.021** (hellaswag +.050, Holm p=.009);
  LONG +.004 [−.024,+.030]. The transfer matches the 4B native on long QA, where headroom to 8B is only ~.03.
#### 19:55 UTC
- KV docs (dense base), needle2s log p: d50 −.345 (.894) → d200 −.274 (.912) → d500 −.204 (.925). Monotone increasing
  → shape rule: continue; d1000 queued right after the 4→8 finals.
- cs4k on 4B→8B: SHORT +.021 [+.003,+.039] (hellaswag Holm p=.033); LONG −.011 (n.s.; ContractNLI −.040).
  Same as nocal on 4→8 (+.021 / +.004) ⇒ calibration adds nothing on 4→8 either.
#### 22:10 UTC
- KV d1000 (dense) screen .894 (−.344); d1000 − d500 Δlog p −.141 [−.214, −.076] → bump at d500; STOP (shape rule).
  Lower held-out KL (.115) but worse needle.
- nocal@16k-s8 .950 (−.235) vs s16 .969: Δlog p −.087 [−.173, −.021] → stride 16 optimal for base-only too.
- Report written and audited (13 fixes applied): reports/1006_hetero_kvlingo.md.
#### 00:50 UTC (user: +1–2 h; run 1.7B→8B on winners)
- Fillers done:
  - HF calib docs on the dense base (cs1k): d50 .956 → d200 .881 → d500 .575, monotone DOWN, although held-out
    calibration loss improves (objective mismatch). nocal (0 docs) is best.
  - KV rank on the dense base: r4 .875 < r16 .912 ≈ r64 .925 → saturates at 16.
  - KV base-only (dense) .394 → distillation +.52.
- Queued 1.7B→8B: hf_d50_nocal@16k-s16, kv_r16_d500@16k-s16, ridge (1k), each fit + short + long.
  Natives are cached (1.7B, 8B).
- Plots: bench_plot adds 1.7B→8B as hollow markers right of the 8B group; new needle_1.7B-4B_ntrain_sweep.png.

### Iter 13 (01:15 UTC; user /goal): EVAL-MATCHED long-QA fits
- Corpus `kvt/evalmatched.py` → $HF_HOME/kvt-raw/evalmatched/longqa-v1.jsonl, 325 docs (exact prefill-span text):
  - QuALITY train 150 articles (eval = validation; article-disjoint);
  - ContractNLI contractnli_b train, 150 of 422 contracts (eval = test; 1 dropped as a near-duplicate of a test contract);
  - BAMBOO paperqa_4k 25 papers (eval = paperqa_16k; no overlap found).
  Caps match the eval-row mix (46/46/8%). Every eval document is excluded, so the test rows are identical to the
  original plots → directly paired.
- Preset `evalmatched-longqa`: 2048-token prefixes, stride 2 (1024 positions/doc × 50 = fineweb-16k-s16 sample count).
  Eligible ≥2048: 150 Q / 75 CNLI / 24 B → base draw 34/14/2, selection 14/10/1 (QuALITY-heavy; CNLI docs are short).
- KVLingo distill stream = the same corpus (opt-in exception to the FineWeb pin): d150 (pool-limited; 298 docs ≥1024).
- Configs: ridge / hf_d50_nocal / kv_r16_d150 @evalmatched-longqa, fit + long QA, 1.7→4 and 4→8.
  Length control (FineWeb at the same 2k/stride 2): ridge / hf_d50_nocal @fineweb-2k-s2 (1.7→4).
- Plots: crosses (same colour as the matching FineWeb-dense series) on quality/contractnli/bamboo plots.
#### 01:20 UTC: 1.7B→8B, HF base-only (dense16k) vs A→A (1.7B)
SHORT **+.040 [+.021,+.061]** (p<.001); LONG **+.083 [+.031,+.142]** (p=.003); LONG w/o CNLI **+.062 [+.019,+.101]** (p=.003).
Per benchmark: hellaswag +.052 (Holm .012); quality +.056; cnli +.108; bamboo +.095 (Holm ~.11–.13).
⇒ First clean long-QA gain without ContractNLI: the biggest gap (8B ≫ 1.7B) leaves the most room.
#### 01:40 UTC: 1.7B→8B, KVLingo-dense (500) vs A→A (1.7B)
SHORT **+.075 [+.055,+.095]**; LONG **+.105 [+.051,+.164]**; w/o CNLI **+.079 [+.038,+.119]**. All six benchmarks survive Holm
(hellaswag +.100, piqa +.032, arc +.094, quality +.072, cnli +.136, bamboo +.119).
KV − HF base-only on 1.7→8: SHORT +.035 [+.020,+.051]; LONG +.022 [−.002,+.047] (n.s.).
#### 02:00 UTC: eval-matched ridge (1.7→4)
vs A→A: LONG +.012 [−.046,+.080], w/o CNLI −.033 (n.s.).
Paired vs ridge16k_s16 (FineWeb dense): LONG +.018 [−.014,+.054], w/o CNLI −.003. vs ridge-1k: +.020 [−.005,+.045].
⇒ in-domain fit text does not help ridge (only a small n.s. ContractNLI bump, +.04).
#### 02:40 UTC: eval-matched, interim
1.7→4 vs A→A (LONG / w/o CNLI): ridge +.012 / −.033; HF base-only **+.077 [+.023,+.143]** / +.034; KV d150 +.064 / +.007.
Paired vs FineWeb counterparts (1.7→4):
- HF-EM − HF-dense: LONG +.077 [+.037,+.121], but **ContractNLI +.166**, QuALITY +.008, BAMBOO −.036, w/o CNLI +.002.
- KV-EM(d150) − KV-dense d500: +.031 (CNLI +.088, BAMBOO −.083 sig., w/o CNLI −.017).
- KV-EM − KV-dense d200: +.007 n.s.
4→8: ridge-EM vs A→A LONG −.034. vs ridge-dense16k +.041 (CNLI +.092 only; w/o −.003); vs ridge-1k +.079 (QuALITY +.066, CNLI +.110).
⇒ Pattern: in-domain fit text helps ContractNLI (legal text, furthest from FineWeb-Edu; its 1.7B A→A is degenerate),
   does nothing for QuALITY, and slightly hurts BAMBOO (only 2/50 base docs are papers). No gain without CNLI.
KV-EM distill: best held-out KL .1375 @ step 249 (in-domain held-out, not comparable to FineWeb KLs).
#### 03:25 UTC: eval-matched complete (+ FineWeb 2k-s2 length control)
HF EM − HF FineWeb-2k-s2 (same length): LONG +.048, CNLI +.106, BAMBOO −.095, QuALITY +.014, w/o CNLI −.002.
4→8 HF EM vs HF dense: w/o CNLI −.021 [−.039,−.003]. KV EM 4→8 vs KV dense: exact tie (27/27, 48/48 discordant; verified not a bug).
⇒ Eval-matched fitting helps only ContractNLI; it is not a general lever. Report §2b. Legends renamed to method-stage-<docs>x<tokens>.

### Iter 14 (03:40 UTC): "do we need more total samples?" (user: one factor at a time, stride fixed; more samples OK)
Debate-agent plan, adopted. Recolor = hf_d50_nocal, stride 16 everywhere, 1.7→4 needle2 screen; metric = paired Δlog p vs 16k-n50;
noise floor = |reseed Δ|. Doc sets are nested (n100 ⊃ n50), so contrasts are paired on docs.
1. docs@16k: n50 (have) → -n100 (102k samples) → -n200 (205k)
2. docs@4k: fineweb-4k (12.8k) → -n200 (51k) → -n800 (205k)   [equal-sample crossings with line 1 at 51k and 205k]
3. length@50: 4k → fineweb-8k-s16 (25.6k) → 16k (have)
4. KVLingo docs at 6.4 passes/doc: d200_s160 → d500 (have) → d1000_s800 (+ existing d1000_s400 = steps-only contrast)
5. KVLingo distill length: d500_L4k (same docs and steps)
Correction to earlier claims:
- the fineweb-{1,4,8,16}k presets use stride = L/256, so the old "length" sweep was an equal-sample, varying-stride sweep;
- the HF calib-docs sweep was passes-fixed (4 epochs), so "more calib docs hurt" is a clean result;
- KVLingo d500 "best" is confounded by fixed steps.
Step 0: CPU pool check (16k n200 in the 160k-row window; 4k n800 in 40k rows).

### Iter 14 (03:45 UTC; user-approved): do we need MORE TOTAL SAMPLES?
Design (debated by a subagent): stride 16 fixed everywhere; one knob per contrast; total samples may grow. Recolor = hf_d50_nocal.
- docs@16k: n50 (have) → n100 → n200  (51k → 102k → 205k samples)
- docs@4k:  n50 → n200 → n800         (12.8k → 51k → 205k)
- length@50 docs: 4k → 8k-s16 → 16k   (12.8k → 25.6k → 51k)
- KVLingo distill, passes/doc fixed at 6.4 (steps ∝ docs): d200_s160 → d500 (have) → d1000_s800; distill length d500_L4k.
Rules: paired Δlog p (needle2 screen); "rises" = CI>0 AND > reseed noise; 3-point shape rule; never select on QA.
Corrections from the debate:
- the old fineweb-4k/8k/16k presets use stride L/256, so they were equal-sample sweeps that also changed stride;
- the HF calib docs sweep already had fixed passes per doc (4 epochs), so "more calib docs hurt" is clean;
- the KV distill docs sweep had fixed steps, so it is confounded (rerun above).
#### 04:00 UTC: eval-matched 1.7B→8B
vs A→A: ridge-EM +.020 / w/o CNLI −.021; HF-EM **+.126 / +.075**; KV-EM +.077 / +.034.
EM − FineWeb sibling: ridge (vs 50x1k) +.098 (w/o +.065; confounded with 1k vs 2k-dense); HF +.043 (w/o +.014 n.s.);
KV (d150 vs d500) −.029 (w/o −.045).

### Iter 15 (04:20 UTC): eval-matched REDONE PER BENCHMARK (user: the mixed pool defeated the purpose)
- Purged every mixed `evalmatched-longqa*` artifact: 24 mapper/selection files, 15 manifest rows, 13,756 cached rows;
  removed the corpus, preset and builder.
- New corpora = all HF splits minus the evaluated documents: QuALITY 237 (excl. 28 eval), ContractNLI 576
  (excl. 29 eval + 1 dup), BAMBOO 25 (paperqa_16k's 22 are all eval).
- Docs = min(avail, sibling): base 50 + 6 sel × 2048 tok, stride 2 (BAMBOO 20 + 4); KV distill = all remaining (156 / 404; none for BAMBOO).
  Same base docs across methods within a benchmark.
- Each mapper is scored only on its own benchmark (job kind long_<bench>). Pairs 1.7→4, 4→8, 1.7→8.
  Queued AHEAD of the scaling sweep.
- 04:17 UTC, user: eval-matched HeteroFold should be WITH calibration. Swapped all hf_d50_nocal@evalmatched-{quality,contractnli}
  jobs for hf_d50_cs2k (same 50+6 base docs + calib 50 docs × 2048 tok + 25 held-out, same benchmark corpus).
  Killed the just-started nocal fit (rc=143, no mapper saved). BAMBOO keeps nocal (24 papers, none left for calib).

### Iter 16 (04:50 UTC): audit fixes + LongHealth; focus = long-QA plots on 1.7B→8B
- Audit (iter 15) findings and fixes:
  - Learned-stage docs were "disjoint" by count → 25/404 ContractNLI KV distill docs were base docs.
    Now disjoint BY IDENTITY (`calibration.disjoint_docs`); distill held-out block first (fixed across D).
    At the same length this is behaviour-identical (CPU test).
  - KV-matched now keeps passes/doc = 6.4 like the FineWeb sibling: d156_s125, d404_s323.
  - Clean FineWeb siblings at the same 2k / stride 2 / selection 6 (BAMBOO 20 + 4) queued for 1.7B→8B:
    ridge, hf_cs2k, kv d156_s125 / d404_s323; ridge / hf_nocal for BAMBOO.
  - Scaling-sweep items flagged (length line changes docs; L4k changes docs; KV held-out moved) are cancelled pending redesign.
- DocFinQA dropped (user): 40k–400k-token contexts, free-form numeric answers.
- LongHealth added (`kvt/benchmarks/longhealth.py`): 400 q / 20 patients, 10.0k–13.2k tokens, 5 options, A–E counts
  57/103/120/74/46. FineWeb mappers on 1.7B→8B only; no eval-matched (all patients are evaluated).
- Queue order: LongHealth (3 evals) → eval-matched 1.7B→8B (ridge, hf_cs2k, bamboo nocal) → distill smoke → KV-matched 1.7B→8B
  → clean siblings 1.7B→8B → 4B→8B / 1.7B→4B matched → scaling.
#### 08:50 UTC: LongHealth diagnosis (1.7B→8B)
- Δ vs A→A: original ridge −.290 / HF −.312 / KV −.138.
- plain (format stripped) −.250 / −.242 / −.107; rec (instruction to tail) −.285 / −.168 / −.135.
- Eval-matched 2-fold −.285 / −.312; FineWeb 43×2k sibling −.265 / −.217. → none explains it (rule: +.10 for 2 of 3).
- By type: numeric-gold questions (161) 1.7B .66 / 8B .75 / ridge .26 / HF .21 / KV .36; non-numeric (239) .66 / .81 / .45 / .44 / .64.
  ⇒ the transfers lose exact numbers in dense tables; the gist survives. Not a bug. Next: 1.7B→8B needle; number-dense distillation.
#### 09:45 UTC: LongHealth controls
- Identity mapper 8B→8B: .790 vs native .7875, same letter 399/400 → the pipeline is clean (no bug).
- 4B→8B: 4B native .770; ridge .612, HF .688, KV .772 (= 4B native). ⇒ the 1.7B→8B drop is 1.7B→8B mapping fidelity
  (exact numbers lost), not a LongHealth problem.

### Iter 17 (09:00 UTC): scaling sweep, clean versions; plots for the user's return
- Queued after the audit: length line = the same 50×16k docs truncated to 4k/8k (-t4/-t8, stride 16);
  KV d500_v2 (identity-disjoint docs, fixed held-out, 6.4 passes); KV distill context: d500_D4k (1k ctx) vs
  d500_L4k_v2 (4k ctx), same docs (≥4k-token pool).
- New `scaling_plot` → plots/scaling_1.7B-4B.png. `tools/refresh_plots.sh` regenerates every plot + doc.md (with a plot index).
- Partial: Recolor 16k n100 Δlog p +.05 [+.02, +.08] vs n50 (above the ±.03 reseed noise); n200 +.04 n.s.;
  4k n50 −.25; stride 8 −.09.
- A waiter refreshes all plots when the sweep ends (last job kv_r16_d500_L4k_v2 n2).
#### 10:00 UTC (user): REMOVE all repeated-data results
Archived (not deleted) to /lambda/nfs/OT/kvt/archive_multipass_20261007/: 47 mapper selections (every calibrated HF at 4 passes,
every KVLingo at ≥6.4 passes, eval-matched included) + 46,680 cached rows; re-check = 0 left. Plots regenerated; report banner
withdraws every KVLingo / HF+calib number until 1-pass re-runs exist.
#### 10:10 UTC (user: "epochs are fine"): archive REVERTED
All 94 files, 47 manifest rows and 46,680 cached rows were restored from archive_multipass_20261007/ (now empty); verified.
Multi-pass learned stages (calibration 4 epochs; KVLingo 400 steps) are acceptable for the main results.

### STATE SUMMARY (13:30 UTC 10-07): compact of iters 16–18 (the session resumed on an old branch; this re-syncs)
**Eval-matched (per benchmark), all done.** 18 points on QuALITY / ContractNLI / BAMBOO plus LongHealth 2-fold patient split
(ridge, Recolor). Clean comparison on 1.7B→8B vs a FineWeb fit of the same shape (2k, stride 2):
- in-domain text helps only ContractNLI (ridge +.096 [+.05,+.15]; HF+calib +.044; KV +.022);
- QuALITY / BAMBOO ≈ 0; LongHealth eval-matched ≈ FineWeb or worse.

**LongHealth (1.7B→8B) is not a bug.**
- Identity control 8B→8B: .790 vs native .7875, same letter on 399/400.
- 4B→8B: KVLingo .772 vs 4B native .770 (no loss); HF −.083; ridge −.158.
- 1.7B→8B loses exact numbers. Numeric-answer questions (161/400): transfers ~chance (.21–.36) vs native .66.
  Non-numeric: KVLingo .64 vs .66.
- Format stripping and moving the instruction out explain only a little.

**Scaling ("are we data-limited?") on 1.7B→4B needle, one knob, canonical epochs fixed** (calib 4 epochs, KVLingo 6.4 passes/doc):
- Recolor base 16k: 50 → 100 docs +.05 log p, 200 flat ⇒ saturated (needle near ceiling).
- HF calibration: 50/200/500 docs → .956/.881/.575 (hurts).
- KVLingo: 200/500/1000/2000 → .938/.912/.869/.863 (hurts; held-out KL keeps falling) ⇒ objective-limited, not data-limited.
- BUT 1.7B→8B LongHealth: Recolor 200×16k vs 50×16k **+.113 [+.072,+.158]** (numeric .21 → .34) ⇒ the big gap IS data-limited.

**User rules learned:** epochs/passes are fine (canonical 4 / 6.4); "more data" = more unique docs at the same passes;
never remove results without confirming scope (the archive was restored); eval-matched = per eval.

**Queue (24 jobs, ~2.5 h, ETA ~16:00 UTC):**
1. 1.7B→4B scaling-mapper evals (HellaSwag + ContractNLI) for calib d200/d500 and KV d200/500/1000/2000
   → `plots/scaling_evals_1.7B-4B.png`.
2. 1.7B→8B short scaling run: Recolor 16k n50/n100/n200 and KVLingo d500_v2 / d1000_s800 on LongHealth + ContractNLI + HellaSwag
   → `plots/scaling_evals_1.7B-8B.png`.
`tools/refresh_plots.sh` regenerates all plots + doc.md.

### Iter 19 (14:30 UTC 10-07; overnight /goal): conclusive scaling on 1.7B→8B, then new methods
**Phase A grid (audited):** one knob per line; stride 16, base length 16k, learned-stage doc length 1k, epochs/passes fixed.
Every point gets n2 (needle 1k/8k/16k/32k), HellaSwag, ContractNLI, LongHealth. "Works" = beats the 1.7B native on QA;
needle ≈ native.
- R  Recolor base docs 50/100/200 (`hf_d50_nocal@fineweb-16k-s16[-n100|-n200]`).
- C  HF calibration docs 50/200/500 × 1k, 4 epochs, on the 50×16k base (`hf_d{N}_cs1k_v2`). _v2 forces fresh fits: the
     held-out block is now first and fixed across N (attn_calib heldout_first); old fits used train-first.
- K  KVLingo distill docs 200/500/1000 at 6.4 passes (`kv_r16_d200_s160`, `kv_r16_d500_v2`, `kv_r16_d1000_s800`);
     2000 (`_s1600`) only if 1000 ≥ 500 (gate; needs timeout > 80 min on 8B).
- KB KVLingo base docs 50 vs 200 (`kv_r16_d500_v2@fineweb-16k-s16-n200`, `--fit-device cpu`: the GPU fit would OOM at ~80 GB).
  Same 500 distill docs (identity-disjoint; the extra base docs lie outside the 1k distill window).
Audit caveats: KV checkpoints every 50 steps regardless of size (d200 has 4 candidates, d1000 16); the 1.7B→4B
calibration points (.956/.881/.575) used the old held-out order.
**Phase B (new methods, code done, CPU-tested):** per-layer distillation targets on the same adapters/docs/steps as
kv_r16_d500_v2 — `_ao` attention output (user's idea), `_am` attention map KL, `_hs` hidden state, `_e<N>` every N layers,
`_k0` drops the final-logit KL. A critic subagent is choosing the run list.
**Phase B run list (critic-refined; 1.7B→8B; vs baseline kv_r16_d500_v2@fineweb-16k-s16):** same base, adapters, 500 docs,
400 steps; checkpoint selection = pure held-out final KL for EVERY objective (fixed: was each run's own combined loss = a
2nd variable). Each run gets n2, LongHealth, ContractNLI, HellaSwag.
| run | answers |
|---|---|
| `_ao1` attention output, all layers + KL | does per-layer output matching help? (user's idea) |
| `_k0_ao1` attention output only | is the final KL itself the problem? |
| `_ao1_e4` every 4 layers + KL | dense vs sparse supervision |
| `_am1_e4` attention-map KL every 4 + KL | which per-layer quantity to match |
| `_hs10_e4` hidden state every 4 + KL (weight 10 ≈ KL scale) | which per-layer quantity to match |
| `_D4k_v2` 1k ctx, docs drawn from the ≥4k pool | noise floor for the next row |
| `_L4k_D4k_v2` 4k ctx, the same docs | does distillation context length matter (short-context objective)? |
Dropped idea: query-metric ridge (a per-token-constant metric is a no-op for an unconstrained linear map, and it is in
the KVLingo appendix). Candidate replacement: retrieval-weighted ridge (weight tokens by attention received from queries
≥1k positions later, sinks excluded).
**New method #4 (closed form): retrieval-weighted ridge (`rwridge`, kvt/rwridge.py; implemented by a subagent, reviewed, 6 CPU tests).**
Same features, targets, k grid and canonical selection as ridge, but the least squares is weighted per token and per target
KV head. The weight is B's own attention mass on that token from queries ≥1024 positions later (every 64th query; GQA groups
summed; sinks t<4 excluded), aggregated to the stride window, normalised to mean 1, tempered (^0.5) and clipped to [0.1, 10].
Comparison: `rwridge16k_s16` vs `ridge16k_s16` (identical 50×16k-s16 docs) on 1.7B→8B, queued after Phase B; GPU smoke first.
- 14:25 UTC: the rwridge GPU smoke first failed with NaN maps (float32 solve breakdown: dual path, 1024 samples < up to 4096
  features, weights 0.1–10). Fixed with a float64 re-solve on non-finite (aa446cf); the rerun passes end to end (selected k=4).
  The smoke k=1 NRMSE of 48 is ill-conditioning of the toy config; check NRMSE in the real 16k-s16 fit (51k samples).
#### 14:45 UTC: Phase A line R done (1.7B→8B). Recolor base docs 50 / 100 / 200 × 16k, stride 16:
needle pooled .931 / .988 / .988 (32k .72 / .95 / .95; log p −.259 / −.129 / −.094); vs A→A (1.7B):
HellaSwag +.052 / +.072 / +.084, LongHealth −.312 / −.278 / −.200, ContractNLI +.108 / +.098 / +.112.
n200 − n50: needle Δlog p +.165 [+.10,+.24], HellaSwag +.032 [+.016,+.050], LongHealth +.113 [+.07,+.16], ContractNLI +.004.
⇒ still RISING (shape rule: continue) → n400 needs a memory refactor (~107 GB captures + 2× cat peak); a subagent is
making the Recolor fit stream/preallocate. LongHealth still far below the 1.7B native.
- 15:25 UTC: the memory-refactor push succeeded after GitHub 500s; the node is at 8a0c253. The n400 pool FAILS (only 324 docs
  ≥16k tokens in the fixed 160k-row window; widening it risks the needle2 haystacks at ≥200k). Recolor line extended to
  **n300** instead (same window, superset of n200's docs, stride 16), queued after the KVLingo line.

### HOURLY SUMMARY 15:22 UTC 10-07
- **Finished since 14:45:** 6 jobs, all rc=0. KVLingo d500_v2 (1.7B→8B) fit + n2/LH/CNLI/HS (fit 25 min, evals 2–4 min each); d1000_s800 n2. 352 done in total.
- **Failures:** no new ones. Old ones are known: smoke_rwridge rc=1 (fixed in aa446cf, smoke_rwridge2 passed), selfxfer_ridge 8B-8B rc=1 (08:31), evalmatched-quality fit rc=143 (04:17).
- **Current:** kv_r16_d1000_s800 CNLI on 1.7B→8B, started 15:19 (361/500 rows cached). GPU0 at 21.6 GB; utilization reads 0% between batches but the cache keeps growing.
- **Pending:** 77 jobs = 13 fits (KV d200, KB n200 with a CPU fit, calib ×3, Phase B ×7, ridge, rwridge) + 57 evals on 1.7B→8B + 7 evals on 1.7B→4B. Rough ETA 8–12 h, so done around 23:30–03:30 UTC. Phase B fits are the big unknown (per-layer losses; L4k uses 4k context).
- **New numbers (1.7B→8B):** pooled needle (160 rows); Δ vs the 1.7B native for QA, with 95% CI.
| config | needle acc / log p | 32k | HellaSwag | LongHealth | ContractNLI |
|---|---|---|---|---|---|
| Recolor n50 (ref) | .931 / −.259 | .72 | +.052 | −.312 | +.108 |
| KV d500_v2 | .906 / −.298 | .70 | +.094 [+.06,+.13] | −.142 [−.18,−.11] | +.124 [+.03,+.23] |
| KV d1000_s800 | .906 / −.331 | .70 | pending | −.155 [−.20,−.12] | +.063* (331/500 rows) |
Best checkpoint (held-out KL): d500 .1381 at step 149; d1000 .1300 at step 449 (start .3216).
- **Paired deltas:**
  - KV d500 − Recolor n50: LongHealth **+.170 [+.12,+.21]**, HellaSwag +.042 [+.02,+.07], CNLI +.016 (n.s.), needle Δlog p −.039 [−.15,+.06]. KVLingo on the 50-doc base also beats Recolor n200 on LongHealth (−.142 vs −.200 vs native).
  - d1000 − d500: needle Δlog p −.033 [−.074,+.003] (16k −.048 [−.10,−.002]); LongHealth −.013 [−.04,+.01]; CNLI −.006 (partial). Δacc 0.
- **Flags:**
  - (1) GPU is not idle. Queue ≥ 3 h.
  - (2) One-knob check passes: d200/d500/d1000 differ only in docs and steps, at 0.8 steps/doc = 6.4 passes. d500_v2 uses the default of 400 steps. Known caveat: checkpoints every 50 steps, so d1000 had more candidates. The d1000 fit job id appears twice in jobs.txt; this is harmless because done.txt skips it.
  - (3) **KVLingo 2000-doc gate:** leaning NO. d1000 is not ≥ d500 on any finished eval: point estimates ≤ 0, CIs include 0, needle 16k is significantly worse. Decide once d1000 CNLI and HellaSwag finish (~15:35 UTC). If still no, do NOT add kv_r16_d2000_s1600 for 1.7B→8B (none is queued now).
  - (4) LongHealth is still well below the 1.7B native for every point (best −.142, KV d500).
#### 16:05 UTC: Phase A line K done (1.7B→8B). KVLingo distillation docs 200 / 500 / 1000 at 6.4 passes (base 50×16k):
needle .906 / .906 / .906 (32k .72 / .70 / .70; log p −.287 / −.298 / −.331); vs the 1.7B native: HellaSwag +.098 / +.094 / +.094,
LongHealth −.165 / −.142 / −.155, ContractNLI +.102 / +.124 / +.122. Held-out KL .150 / .138 / .130 (keeps falling).
Paired vs d500: d200 LH −.022 (n.s.), needle +.010; d1000 LH −.013, needle Δlog p −.033 [−.074,+.003]; HellaSwag 0.
⇒ PLATEAU from 200 docs (shape rule: cheapest) ⇒ KVLingo is NOT limited by distillation data; the 2000-doc point is NOT run (gate).
KV vs Recolor: KV wins LongHealth (−.142 vs −.200 for Recolor n200) and HellaSwag (+.094 vs +.084), but loses 32k needle
(.70 vs .95) — open question whether KV's 50-doc relative-depth BASE limits 32k (the KB point, 200-doc base, tests it next).

### HOURLY SUMMARY 16:21 UTC 10-07
- **Finished since 15:22:** 6 jobs, all rc=0: KV d1000_s800 HellaSwag (15:27), then KV d200_s160 fit (15:27–15:46, 19 min) + n2/LH/CNLI/HS (2–4 min each, done 15:59). 359 lines in done.txt. Line K is now complete (see the 16:05 entry).
- **Failures:** none new.
- **Current:** Recolor n300 fit (`hf_d50_nocal@fineweb-16k-s16-n300__fit__1.7B-8B`), started 15:59:45, 22 min in. It is in the CPU solve phase: 530% CPU, RSS 121 GB, 101 GB still available on the node, GPU0 at 4 GB and 0% (expected for this phase; not idle). The log only shows model loads so far. Timeout 4 h. Expect it to finish ~16:40–17:00 (n100 took ~16 min).
- **Pending:** 77 jobs including the current one = 14 fits (n300, KB n200 with a CPU fit, calib ×3, Phase B ×7, ridge, rwridge) + 56 evals on 1.7B→8B + 7 evals on 1.7B→4B. ETA 9–15 h, so done ~01:30–07:30 UTC 10-08. The unknowns are the KB CPU fit (timeout 3 h) and the Phase B per-layer and L4k fits (timeout 3 h each).
- **New numbers (1.7B→8B):** KV d200_s160 has the full set now. Needle is pooled over 160 rows; QA is Δ vs the 1.7B native with 95% CI.
| config | needle acc / log p | 16k / 32k | HellaSwag | LongHealth | ContractNLI | held-out KL |
|---|---|---|---|---|---|---|
| KV d200_s160 | .906 / −.287 | .90 / .72 | +.098 [+.06,+.13] | −.165 [−.20,−.14] | +.102 [−.02,+.24] | .1498 @149 |
| KV d200 − d500 (paired) | Δacc 0, Δlog p +.010 | | +.004 [−.01,+.02] | −.022 [−.05,+.00] | −.022 [−.06,+.02] | |
  The LONG stratified pool for d200 − d500 is −.022 [−.046,+.002] (p=.08). The plateau call from the 16:05 entry stands.
- **Phase B fit logs:** none have started yet, so there are no held-out KL or layer-term lines to report.
- **Flags:**
  - (1) GPU is busy with a CPU-bound fit phase, which is expected. Queue ≥ 3 h.
  - (2) One-knob check passes. n300 uses the same window and stride and is a superset of n200's docs. The KB fit has `--fit-device cpu` as planned.
  - (3) n300 memory: RSS is 121 GB of 221 GB. Watch it for OOM, since the cat peak is still ahead.
  - (4) Shape rule: no new decision is possible until n300's evals finish (~17:15 UTC). Whatever n300 shows, n400 is infeasible (the pool has only 324 docs ≥16k), so n300 ends line R. The calibration line has not started.
  - (5) The 7 tail evals on 1.7B→4B include kv_r16_d2000_s1600. That is the existing 4B point, so it does not violate the 8B gate.

### HOURLY SUMMARY 17:21 UTC 10-07
- **Finished since 16:21:** 7 jobs, all rc=0: Recolor n300 fit (15:59–16:25, 26 min; no OOM) + n2/LH/CNLI/HS (done 16:40); KB fit `kv_r16_d500_v2@fineweb-16k-s16-n200` (CPU ridge base, 16:40–17:16, 36 min) + n2 (17:18). 366 lines in done.txt.
- **Failures:** none new.
- **Current:** KB LongHealth (1.7B→8B), started 17:18. GPU0 at 25 GB (loading models); node RAM 215 GB available.
- **Pending:** 70 including the current job = 12 fits (calib ×3, Phase B ×7, ridge, rwridge) + 58 evals (KB ×3, 4 per fit ×12, 7 tail evals on 1.7B→4B). ETA 7–15 h, so done ~00:30–08:30 UTC 10-08. Phase B has not started, so there are no held-out KL or layer-term lines yet.
- **New numbers (1.7B→8B):** needle is pooled over 160 rows; QA is Δ vs the 1.7B native with 95% CI.
| config | needle acc / log p | 16k / 32k | HellaSwag | LongHealth | ContractNLI | held-out KL |
|---|---|---|---|---|---|---|
| Recolor n300 | .981 / −.092 | 1.00 / .93 | +.082 [+.05,+.11] | −.182 [−.23,−.14] | +.130 [+.01,+.27] | — |
| n300 − n200 (paired) | Δacc −.006, Δlog p +.001 [−.01,+.01] | 32k −.025 | −.002 [−.01,+.00] | +.018 [−.02,+.06] | +.018 [.00,+.04] | LONG +.018 p=.07 |
| KB: KV d500, 200-doc base | .931 / −.223 | .93 / .80 | pending | pending | pending | .1258 @249 (base .3047) |
| KB − KV d500 on the 50-doc base | Δacc +.025 [+.006,+.05], Δlog p **+.075 [+.03,+.12]** | 32k Δacc +.10 [+.03,+.20], Δlog p +.26 [+.09,+.46] | | | | .1381 → .1258 |
- **Line R is done (Recolor base docs 50/100/200/300):** LongHealth −.312/−.278/−.200/−.182; needle log p −.259/−.129/−.094/−.092; HellaSwag +.052/+.072/+.084/+.082. Every n300 − n200 difference is n.s. ⇒ **PLATEAU from 200** (shape rule: take the cheapest, n200). n400 is infeasible (324 docs ≥16k), so the line ends here. LongHealth still sits −.18 below the 1.7B native.
- **KB answers the 16:05 open question in part:** a 200-doc base lifts KV's 32k needle from .70 to .80, so the 50-doc base does limit 32k. KV is still below Recolor n200 (.95). QA lands ~17:35.
- **Flags:**
  - (1) GPU is not idle. Queue ≥ 3 h.
  - (2) One-knob check passes. n300 is a superset of n200 in the same window. KB keeps the same 500 distill docs and 400 steps, with `--fit-device cpu`. Caveat: KB's held-out KL baseline differs (.3047 vs .3216) because the base maps differ, so compare evals rather than KL.
  - (3) The calibration line (hf_d{50,200,500}_cs1k_v2) is next after the KB evals, so no shape call is possible yet.
- 17:30 UTC decisions: **line R ends at a plateau from n200** (n300 − n200 all n.s.; n400 infeasible) → Recolor ceiling = 200×16k.
  The KB point shows the KVLingo base IS data-limited (32k .70 → .80; Δlog p +.075 [+.03,+.12]) → KV base line extended
  to 50/100/200/300 (`kv_r16_d500_v2@fineweb-16k-s16-n100|-n300`, same 500 distill docs/400 steps, CPU ridge base), queued
  before the calibration line.
#### 17:35 UTC: KB point (KVLingo, base 200 docs, distill 500) on 1.7B→8B, vs the 1.7B native:
HellaSwag **+.106** [+.07,+.14] (best so far), LongHealth **−.135** (best so far), ContractNLI +.136; needle .931, 32k .80.
vs the KV 50-doc base: QA +.012 / +.007 / +.012 (n.s.), needle Δlog p +.075 [+.03,+.12] ⇒ the base mostly helps long-range retrieval.
vs Recolor n200: LongHealth **+.065 [+.02,+.11]**, HellaSwag +.022 (borderline), ContractNLI +.024 (n.s.); needle 32k .80 vs .95.

### 00:35 UTC 10-08: PHASE A COMPLETE (1.7B→8B) + Phase B 4/7 (session was down 17:33–00:20; the GPU queue kept running, 47 jobs rc=0)
**Line KB — KVLingo base docs 50/100/200/300 (distill 500, 400 steps):** needle .906/.906/.931/.925 (32k .70/.70/.80/.78);
HellaSwag +.094/+.104/+.106/+.102; LongHealth −.142/−.155/−.135/−.135; ContractNLI +.124/+.094/+.136/+.124.
n300 − n200 ≈ 0 everywhere ⇒ **plateau at n200**.
**Line C — HF calibration docs 50/200/500 × 1k, 4 epochs, on the 50×16k Recolor base:** needle .931/.950/.825
(32k .72/.80/.57); vs the 1.7B native: HellaSwag +.078/+.052/+.060, LongHealth −.275/−.155/−.215, ContractNLI +.124/+.056/+.000.
vs Recolor only: d200 LongHealth **+.158 [+.11,+.21]** (needle +.026 n.s.; ContractNLI −.052 n.s.); d500 needle −.330 (hurts)
⇒ **bump at 200** (calibration helps LongHealth a lot at 200; 500 over-fits the local objective).
**Ceilings (1.7B→8B):**
- Recolor n200: needle .988 (32k .95), HellaSwag +.084, LongHealth −.200, ContractNLI +.112.
- KVLingo n200 base + distill 500: needle .931 (32k .80), HellaSwag **+.106**, LongHealth −.135, ContractNLI +.136.
- HF calibration d200 (50 base): LongHealth −.155.
Combined ceiling queued: `hf_d200_cs1k_v2@fineweb-16k-s16-n200` (Recolor 200 + calibration 200; two knobs at their best, not a contrast).
**Phase B vs baseline KV d500 (50-doc base), 1.7B→8B, paired:**
| method | needle acc (32k) / Δlog p | HellaSwag Δ | LongHealth Δ | ContractNLI Δ | held-out KL |
|---|---|---|---|---|---|
| baseline final KL | .906 (.70) | — | — | — | .138 |
| + attn-out all layers (`ao1`) | .919 (.75) / +.035 n.s. | −.008 | −.003 | +.006 | .131 |
| attn-out only, no KL (`k0_ao1`) | .875 (.60) / **−.074 [−.13,−.03]** | −.008 | +.018 n.s. | +.022 n.s. | .170 |
| + attn-out every 4 (`ao1_e4`) | .919 (.75) / +.009 | −.002 | −.005 | +.018 | .138 |
| + attn-map KL every 4 (`am1_e4`) | .881 (.62) / −.057 n.s. | −.002 | −.010 | +.008 | .147 |
⇒ So far no per-layer objective significantly beats final-logit KL. `ao1` is the best for needle (32k +.05), and `k0_ao1` has the
best LongHealth of any 50-base KV (−.125) but loses needle. Queued: `ao1` and `k0_ao1` on the n200 KV ceiling base.
Remaining: hs10_e4 (running), D4k/L4k, ridge/rwridge, ceilings, 1.7B→4B tail. 47 pending (~6–7 h).
- 00:50 UTC (user): "are the methods additions to KVLingo?" Yes, except `k0_ao1` (attention output only = the user's original
  idea): needle .875 (32k .60), Δlog p −.074 [−.13,−.03] vs KVLingo; QA tied or better (LH +.018, CNLI +.022, HS −.008; all n.s.);
  held-out final KL .170 without training on it. Queued the replace-not-add variants for all three objectives:
  `k0_ao1_e4`, `k0_am1_e4`, `k0_hs10_e4` (after D4k/L4k). Scaling plot now also has Recolor n300 and the KVLingo base line.
- 00:40 UTC priority reorder (user asked): hs10_e4 evals → **HF ceiling (Recolor n200 + calibration d200)** → **1k vs 4k distill
  ctx (D4k / L4k)** → **KVLingo noise-floor reseed `kv_r16_d500_v2@fineweb-16k-s16-ns2`** (new; reseeds base + distill doc draws)
  → no-KL variants ×3 → ridge vs rwridge → ao1 / k0_ao1 on the n200 base → 1.7B→4B leftover evals (last).
  Rationale: single-seed comparisons with QA deltas ≤ .02 are uninterpretable without a noise floor.
- 00:45 UTC (user rule): a new method only WINS if it is clearly better (significant, ~≥.03 on a key metric, no significant loss
  elsewhere); otherwise "basically KVLingo". Under this rule ao1, k0_ao1, ao1_e4 and am1_e4 are all = KVLingo.
  Cancelled: the noise-floor reseed and ao1 / k0_ao1 on the n200 base.

### HOURLY SUMMARY Thu Oct  8 01:21 UTC 2026
**Queue:** done since 00:35: hs10_e4 n2/LH/CNLI/HS (rc 0), then `hf_d200_cs1k_v2@…-n200` fit (rc 0, 01:21; calib best heldout loss .3364 @ epoch 3, k=0).
10 ns2/n200-ao1 lines `cancelled-user-ties-are-kvlingo` (ignored). **No failures.** Running: HF ceiling n2 (GPU busy, not idle).
Pending **47**: HF ceiling evals ×4 → D4k, L4k_D4k (fit+4 each) → k0_{ao1,am1,hs10}_e4 (fit+4 each) → ridge16k_s16, rwridge16k_s16
(fit+4 each) → 7 1.7B→4B tail evals. That is 7 fits + 39 evals. ETA ~6.5–7.5 h, so the queue drains at **~08:00–09:00 UTC** (D4k/L4k fits are the uncertainty).
**New point: `hs10_e4` (KVLingo + hidden-state loss every 4 layers, w=10), 1.7B→8B.** Held-out KL .1338 (baseline .138).
- needle .919 (1k/8k/16k/32k 1.00/1.00/.93/.75).
- vs the 1.7B native: HellaSwag +.100 [+.07,+.13], LongHealth −.113 [−.15,−.07], ContractNLI +.146 [+.04,+.27].
- vs KVLingo baseline (`kv_r16_d500_v2@fineweb-16k-s16`), paired:
  - needle Δlog p **+.062 [+.02,+.11]** (32k +.161 n.s.), Δacc +.013 n.s.
  - HellaSwag +.006 n.s.; LongHealth **+.030 [+.00,+.06]** (Holm p .15); ContractNLI +.022 n.s.; LONG stratified +.026 [+.002,+.049] p=.04.
⇒ Under the user rule this is **basically KVLingo, but it is the strongest Phase B candidate so far**:
  - every sign is positive, the needle log p gain is significant and there are no losses;
  - LongHealth +.03 sits at the threshold, with a CI touching 0 and n.s. after Holm, and the needle accuracy gain is n.s. Not a clear win.
Phase B best held-out KL (last fit-log line): ao1 .131 | hs10_e4 .1338 (@399) | ao1_e4 .1378 (@149) | baseline .138 | am1_e4 .1471 (@149) | k0_ao1 .170.
**Flags:** no failures; GPU busy; queue ≥ 3 h (drains ~08–09 UTC); no clear winner over KVLingo. One-knob check OK: hs10_e4 changes only
the added layer loss. The HF ceiling is two knobs by design (labelled a ceiling, not a contrast). Stale NFS handle on the first
`delta` read during a live eval write; a retry succeeded, so it is harmless.
Not yet available: HF ceiling, D4k/L4k, k0_*_e4, ridge/rwridge (fits/evals pending).

### HOURLY SUMMARY Thu Oct  8 01:36 UTC 2026
**Queue:** done since 01:21: HF ceiling `hf_d200_cs1k_v2@…-n200` n2 (01:23), LongHealth (01:28) and ContractNLI (01:34), all rc 0. **No failures**
(the fit log has only the usual "token indices > 131072" tokenizer warning). Running: HF ceiling HellaSwag (since 01:34). The GPU is not idle:
util read 0% during model load, then 29–39%. Pending **43** (incl. the running job): 7 fits (D4k, L4k_D4k, k0_{ao1,am1,hs10}_e4, ridge, rwridge)
+ 36 evals (7 are the 1.7B→4B tail). ETA ~6–7 h, so the queue drains **~08:00–09:00 UTC**. The D4k/L4k fit lengths are the main uncertainty.
**HF ceiling (Recolor n200 + calibration d200), 1.7B→8B:** needle .963 (1k/8k/16k/32k 1.00/1.00/.97/.88); 36/36 layers beat base.
- vs the 1.7B native: LongHealth −.142 [−.20,−.08], ContractNLI +.136 [+.06,+.21], HellaSwag +.089 (PARTIAL, n≈146, eval still running).
- vs the KVLingo ceiling `kv_r16_d500_v2@…-n200`: everything ties.
  - QA: LH −.007, CNLI +.000, HS −.025 (partial); all n.s.
  - needle: Δacc +.031 [−.01,+.08], Δlog p +.070 [−.03,+.18] (32k +.257 n.s.); tiny significant losses at 1k/8k (−.02/−.06).
  ⇒ **The best HF equals the best KVLingo** (LH −.142 vs −.135).
- vs Recolor n200 `hf_d50_nocal@…-n200` (one-knob: + calibration d200):
  - LongHealth **+.058 [+.01,+.10]** (Holm .021); CNLI +.024 n.s.; HS +.000 (partial).
  - needle: Δlog p **−.059 [−.11,−.003]**, Δacc −.025 n.s. (32k .88 vs .95).
  ⇒ On the n200 base, calibration still buys ~+.06 LongHealth for a small needle cost (on the 50 base it was +.158).
**Not yet available:** D4k / L4k_D4k (fits not started; no L4k KL steps yet), k0_{ao1,am1,hs10}_e4, ridge / rwridge.
**Flags:**
- no failures; GPU busy; queue ≥ 3 h.
- Winners: none. HF ceiling = KVLingo ceiling (a tie, not a win, in either direction).
- One-knob check OK: the HF ceiling vs Recolor n200 changes only the calibration; the HF vs KVLingo ceiling comparison is cross-method,
  labelled a ceiling.
- L4k vs D4k: pending, so there is no 8k follow-up recommendation yet.

### HOURLY SUMMARY Thu Oct  8 02:38 UTC 2026
**Queue:** done since 01:36: HF ceiling HellaSwag (01:39), then `kv_r16_d500_D4k_v2` fit (02:08) and n2/LH/CNLI/HS (02:27), all rc 0. **No failures**
(the logs have only the usual "token indices > 131072" warning). Running: `kv_r16_d500_L4k_D4k_v2` fit since 02:27. At 02:38 it was still in the CPU-bound pre-distill phase:
one core at 100%, GPU 0% with 57 GB held, no "distill" step line yet. D4k's log shows the same phase. The whole D4k fit took 28 min, and L4k uses 4k ctx, so it should be slower (timeout 3 h).
If there is still no distill line by ~03:15, check it. Pending **37** (incl. the running job): 6 fits + 31 evals (7 are the 1.7B→4B tail). A Phase B fit+4 evals has been taking ~45 min.
ETA ~5–6 h, so the queue drains **~07:30–08:30 UTC**.
**HF ceiling (`hf_d200_cs1k_v2@…-n200`) HellaSwag, now full n=500:** vs the 1.7B native +.074 [+.04,+.11].
- vs the KVLingo ceiling `kv_r16_d500_v2@…-n200`: **−.032 [−.06,−.01]** (Holm .051, SHORT p .017). LH −.007 and CNLI +.000 are n.s.
- ⇒ The HF ceiling ties KVLingo on long QA and is slightly worse on HellaSwag. The best KVLingo is ≥ the best HF.
**`D4k_v2` (1k ctx, docs from the ≥4k pool; the noise-floor row for L4k) vs baseline `kv_r16_d500_v2@fineweb-16k-s16`:**
- needle .894 vs .906 (1k/8k/16k/32k 1.00/1.00/.90/.68). Δlog p −.016 [−.08,+.06], Δacc −.013 n.s. (tiny significant gains at 1k/8k).
- QA, paired: HellaSwag +.006, LongHealth +.005, ContractNLI +.034 [+.00,+.07] (Holm .19), LONG stratified +.021 [.000,+.043] p=.06.
- Held-out KL: best .1400 @299 vs .1381. Its base KL is .363 vs .322, so the held-out sets differ; read the KL loosely.
- ⇒ A tie. Changing only the doc pool moves CNLI by ~.03, which is a useful noise-floor reading.
**Not yet available:** `L4k_D4k` (fit running), `k0_{ao1,am1,hs10}_e4`, `ridge16k_s16` / `rwridge16k_s16` (fits pending).
**Flags:**
- no failures; queue ≥ 3 h (drains ~07:30–08:30).
- The GPU shows 0% only because the L4k fit is in CPU prep; it is not idle. Watch the item above.
- Winners: none. HF ceiling ≤ KVLingo ceiling; D4k = baseline.
- One-knob check OK: D4k vs baseline changes only the doc pool; L4k vs D4k will change only the distill ctx.
- L4k vs D4k is pending, so there is no 8k recommendation yet.
#### 03:35 UTC: DISTILLATION CONTEXT LENGTH helps long-range transfer (1.7B→8B; L4k vs D4k = same 500 docs, same steps, only the ctx)
| | needle (32k) | log p | LongHealth vs 1.7B | HellaSwag | ContractNLI |
|---|---|---|---|---|---|
| D4k (1k ctx) | .894 (.68) | −.313 | −.137 | +.100 | +.158 |
| L4k (4k ctx) | **.931 (.80)** | **−.208** | **−.100 (best of any method)** | +.080 | +.126 |
Paired L4k − D4k: needle Δlog p **+.105 [+.04,+.18]** (32k +.281 [+.06,+.52]); LongHealth +.037 [.00,+.07];
HellaSwag −.020 [−.04,−.00]; ContractNLI −.032 (n.s.). ⇒ supports the objective-mismatch hypothesis (short distill context limits
long-range transfer). Not yet a clear win over KVLingo (small short-QA cost). Queued: 8k pair `kv_r16_d500_D8k_v2` vs
`kv_r16_d500_L8k_D8k_v2` (next) and the 4k pair on the n200 ceiling base (after ridge/rwridge).

### HOURLY SUMMARY Thu Oct  8 03:35 UTC 2026
**Queue:** done since 03:30: none (the last completion was `L4k_D4k_v2` HellaSwag at 03:29, rc 0). No failures; the only log warning is the usual "token indices > 131072".
Running: `kv_r16_d500_v2_k0_ao1_e4@fineweb-16k-s16` fit (pid 213167) since 03:29, timeout 3 h. At 03:35 it had loaded the models and was in pre-distill prep.
The GPU went from 0% / 4.4 GB to 39% / 11.6 GB, so it is not idle. Earlier e4 fits took ~26 min, so this one should finish ~03:55.
Pending **52** (incl. the running job), in this order:
- the ao1_e4 fit
- the D8k fit+4 evals, then the L8k fit+4 evals
- the ao1_e4 evals (queued AFTER the 8k pair; just the order, no problem)
- am1_e4, hs10_e4, ridge16k_s16 and rwridge16k_s16 (5 jobs each)
- the n200 D4k and L4k pairs, then the 7-eval 1.7B→4B tail
That is 9 fits + 43 evals. ETA ~8 h, so the queue drains **~11:00–13:00 UTC**.
**8k distill fit (`L8k_D8k_v2`):** not started yet, so there is no "distill … step" line and no OOM/timeout to check.
- It should start ~04:45 (after the D8k fit+evals). Its timeout is 14400 s (4 h). For reference, the L4k fit took 42 min (400 steps, best KL .1529 @349).
- At 8k ctx, check GPU memory and the step rate once it is running.
**New numbers:** none. `k0_ao1_e4`, `D8k_v2` and `L8k_D8k_v2` have no evals yet (the ao1_e4 fit is still running, and the 8k pair has not started).
The L4k-vs-D4k result is in the 03:35 entry above.
**Flags:**
- no failures/OOM; GPU busy (not idle); queue ≥ 3 h.
- Winners: none new. L4k is promising but not a clear win (HellaSwag −.020 significant, LongHealth +.037 borderline).
- One-knob check OK: D8k vs L8k differ only in `--distill-seq-len 8192` (same 500 docs from the ≥8k pool, same draw-len 8192, same steps). The same holds for L4k/D4k at 4096.
- L8k vs L4k is a loose comparison only (different doc pools: ≥8k vs ≥4k).
- Next check (~04:35): the D8k fit should be done; confirm the L8k fit starts.

### HOURLY SUMMARY Thu Oct  8 04:36 UTC 2026
**Queue:** done since 03:35 (all rc 0): `k0_ao1_e4` fit (03:54), then for `D8k_v2` the fit (04:26), n2 (04:28) and LongHealth (04:33).
No failures. The only log warning is the usual "token indices > 131072".
Running: `D8k_v2` ContractNLI eval (pid 215384, started 04:33). It is loading models, so the GPU reads 0% / 21.6 GB. That is not idle.
Pending **47** (incl. the running job): 7 fits + 40 evals. Order:
- D8k CNLI/HS, then the L8k fit+4 evals, then the ao1_e4 evals
- am1_e4, hs10_e4, ridge16k_s16 and rwridge16k_s16
- the n200 D4k and L4k pairs, then the 7-eval 1.7B→4B tail
ETA ~8–9 h, so the queue drains **~12:30–13:30 UTC**.
**8k distill fit (`L8k_D8k_v2`):** not started yet, so there is no step line and no OOM/timeout to check.
- It should start ~04:50. Its timeout is 4 h; the L4k fit took 42 min.
- The cmd is confirmed to have `--distill-seq-len 8192 --distill-draw-len 8192`.
- For reference, the D8k fit (1k ctx) ran 400/400 steps: KL .4649 → .2058 @399. That held-out set is 8k-pool docs, so the KL is not comparable to the baseline's .1381.
**New numbers: `D8k_v2` (1k ctx, docs from the ≥8k pool) vs baseline `kv_r16_d500_v2`, partial (CNLI and HS still pending):**
- needle .887 vs .906 (1k/8k/16k/32k 1.00/1.00/.93/.62 vs .70). Pooled Δlog p −.010 [−.08,+.05] and Δacc −.019 [−.04,+.01], both n.s. (tiny significant gains at 1k/8k).
- LongHealth, paired: +.022 [−.01,+.05] (Holm .18, n.s.); vs 1.7B it is −.120 (baseline −.142, L4k −.100).
- ⇒ So far a tie with the baseline, just as D4k was: the doc pool alone does not matter. It is a clean reference for L8k.
- `k0_ao1_e4`: fit only (best KL .1663 @299, with layer-term). Its evals are queued after the 8k pair, so there are no numbers yet.
**Not yet available:** `L8k_D8k` (fit pending), `k0_{am1,hs10}_e4`, `ridge16k_s16` / `rwridge16k_s16`.
**Flags:**
- no failures/OOM; GPU busy (eval loading, not idle); queue ≥ 3 h.
- Winners: none. D8k = baseline.
- One-knob check OK: D8k vs baseline changes only the doc pool; L8k vs D8k will change only the distill ctx (8192).
- Next check: confirm the L8k fit is stepping, and look at its GPU memory and step rate.

### HOURLY SUMMARY Thu Oct  8 05:35 UTC 2026
**Queue:** done since 04:36 (all rc 0): the `D8k_v2` CNLI eval (04:39) and HS eval (04:45), so `D8k_v2` is now complete. No failures; the logs show only the usual "token indices > 131072" warning.
Running: the `L8k_D8k_v2` fit (pid 216134, started 04:45:50). Pending **46** (incl. the running job): the L8k evals, ao1_e4 evals, am1/hs10, ridge16k/rwridge16k, the n200 D4k/L4k pairs, and the 7-eval 1.7B→4B tail.
The drain ETA is still **~12:30–13:30 UTC**.
**8k distill fit (`L8k_D8k_v2`):** no OOM, no timeout, no traceback.
- Latest step line: `step 200/400 lr=1.64e-04 best heldout KL=0.2118 @ step 149` (05:35). The base KL was .5296.
- Rate: ~200 steps in ~45 min, so the fit should finish ~06:20–06:30. That is far inside the 4 h timeout (08:45).
- GPU: 100% util, **77.8 / 81.6 GB**. That is tight (~3.7 GB headroom) but stable at the halfway point.
- Its KL is not comparable with D8k's .2058: the held-out ctx differs (base .5296 vs .4649).
**New numbers: `D8k_v2` (1k ctx, ≥8k doc pool) vs baseline `kv_r16_d500_v2`, now complete (1.7B→8B):**
- HellaSwag −.010 [−.03,+.00]; SHORT −.010 [−.026,+.004] p=.24.
- LongHealth +.022 [−.01,+.05]; ContractNLI +.010 [−.01,+.03]. LONG +.016 [−.002,+.034] p=.10. Holm p is .53 for all three.
- vs 1.7B: HS +.084 (baseline +.094), LH −.120 (−.142), CNLI +.134 (+.124).
- Needle (from 04:36): .887 vs .906, n.s.
- ⇒ **Tie with the baseline (basically KVLingo).** The ≥8k doc pool alone changes nothing, same as D4k. D8k is a clean paired reference for L8k.
**Not yet available:** `L8k_D8k` (fit at 200/400), `k0_ao1_e4` (evals queued after the L8k evals, ~06:45–07:05), `k0_{am1,hs10}_e4`, `ridge16k_s16` / `rwridge16k_s16`.
**Flags:**
- no failures/OOM; GPU busy (not idle); queue ≥ 3 h.
- Watch the L8k GPU memory: 77.8 GB used of 81.6 GB.
- Winners: none. D8k = baseline.
- One-knob check OK: D8k vs baseline changes only the doc pool; the running L8k fit's cmd differs from D8k only in `--distill-seq-len 8192`.
- Next check (~06:35): the L8k fit should be done and n2/LH running. Get the L8k-vs-D8k paired numbers as the evals land.

- 05:50 UTC (user): use the WHOLE FineWeb except the needle's protected rows; test 32k-token base fits first, as part of scaling.
  Mistake 5 logged. A subagent is building the long-doc pool (rows 250k–2.25M, ≥32,768 chars) + opt-in `extra_pool` presets
  (existing keys unchanged; tier 1 = old window, so lines stay nested). Next GPU priority once it is ready: Recolor 50×32k s16
  (`hf_d50_nocal@fineweb-32k-s16-x`) vs 50×16k, then n400×16k.
- 06:10 UTC: domain-matched HF datasets (subagent 1): QuALITY → `sedthh/gutenberg_english`@28973b04 sci-fi subset (~1,150 docs
  ≥16k tokens; drop QuALITY's 204 Gutenberg ids + title match) = FEASIBLE directly. BAMBOO → `allenai/qasper`@fdc9d821 (1,585
  2019–20 NLP papers, ~1% ≥16k) = needs concatenation (3–4 papers/doc). ContractNLI → `pile-of-law` atticus_contracts (EDGAR,
  ~18% long; NDAs rare) = general contracts feasible, NDA-only borderline; needs 13-gram filter vs ContractNLI. LongHealth →
  `AGBonnet/augmented-clinical-notes` (30k case reports, 0 long) = concatenation only, structure differs. Caveat: wherever
  concatenation is used, concatenate the FineWeb control the same way. Waiting on subagent 2 (embedding retrieval) to synthesise.
#### 06:40 UTC: 8k DISTILLATION CONTEXT = clear needle win, QA tied (1.7B→8B; L8k vs D8k: same 500 docs from the ≥8k pool, same steps)
needle .887 → **.956** (32k .62 → **.90**; Δacc 32k +.275 [+.15,+.43], Δlog p +.508; pooled Δacc +.069 [+.04,+.11], Δlog p +.150 [+.09,+.22]);
QA L8k − D8k: HellaSwag −.006, LongHealth −.005, ContractNLI +.004 (all n.s.). vs 1.7B: HS +.078, LH −.125, CNLI +.138.
Context line (50-doc base): 1k ≈ D4k/D8k (32k .68/.62) → 4k (.80) → 8k (.90). Long-range retrieval scales with distillation context.
vs the KVLingo ceiling (n200 base, 1k ctx): HellaSwag −.028 [−.05,−.01], LH +.010, CNLI +.002; 32k .90 vs .80.
Next: 16k distillation context, and 8k on the n200 base (RunPod, 4×H100).

### HOURLY SUMMARY Thu Oct  8 07:33 UTC 2026
**Queue (RunPod 4×H100):** runner restarted at 06:41/06:44, which killed the `k0_ao1_e4` LH/CNLI evals (rc=143). They are not in done.txt, so they stay pending.
- Done since 06:40: `am1_e4` fit rc=143 (killed on purpose). Everything else rc 0: `hf_d50_nocal@fineweb-32k-s16-x` fit/n2/LH; `ridge16k_s16` fit (1.7B→8B, selected k=4).
- Running: gpu0 `hf_d50_nocal@32k-s16-n25-x` fit (07:30, CPU stage); gpu1 n200 `D8k_v2` fit at step 150/400 (KL .5112→.1979); gpu2 n200 `L8k_D8k_v2` fit (still no step line after 48 min, base KL .5112); gpu3 `32k-s16-x` CNLI.
- Pending: **138** (incl. running). Drain ~13:00–14:00 UTC.
**Memory-lean fits** (L32k_D32k, L16k_D16k, cs32k, cs16k): none started yet; they sit at pending positions 37–60 of the 1.7B→8B list. No gpu_peak yet.
**Needle n2, 1.7B→8B** (screen set; values are 32k acc / pooled acc / pooled log p):
- `hf_d50_nocal@32k-s16-x` (50×32k): .95 / .988 / −.119
- `@16k-s16-n100` (equal samples): .95 / .988 / −.129. **Tie.**
- `@16k-s16`: .72 / .931 / −.259. `@16k-n200`: .95 / .988 / −.094.
- KV refs: `kv_r16_d500_v2` .70 / .906; n200 ceiling .80 / .931.
- Recolor at ≥102.4k samples beats the KV ceiling on 32k.
**Matched-data needle (n2c):** no rows yet. Next jobs: Recolor fits/n2c for 32k-n25-x, 8k-n100, 1k-n800, 8k-n200, 1k-n1600, 4k-n200/400, then the 16k-n100, 32k-x and 16k n2c, then the ridge set and `ridge16k_s16` n2c (pos 36).
**QA, `hf_d50_nocal@32k-s16-x`** (CNLI PARTIAL: eval running, ~207/500 rows):
- vs 16k-n100 (equal samples): LH **+.055 [+.01,+.10]** (Holm p .015); CNLI −.010 (partial); LONG +.033 [−.002,+.068].
- vs 50×16k: LH +.090 [+.05,+.13]; LONG +.057 [+.023,+.090].
- So 32k-x vs equal-sample 16k-n100: needle ties, LH is up. Provisional until CNLI and HellaSwag (HS) land.
**Flags:**
- Failures: none, apart from the intentional and restart kills.
- Idle GPUs: none. gpu0 is at 0% during fit CPU prep (normal). gpu3 is at 0%, ~21 GB, 31% CPU, 10 min into the CNLI eval: watch it.
- Watch the gpu2 L8k n200 fit: no step-50 line after 48 min (timeout 4 h → ~10:45).
- One-knob check OK: the n200 L8k vs D8k cmds differ only in `--distill-seq-len 8192`.
- Drain is not < 3 h. Winners: no clear winner yet (the 32k-x LH gain is on one benchmark, CNLI is pending).

### HOURLY SUMMARY Thu Oct  8 08:32 UTC 2026
**Queue:** 137 pending (incl. running), down from 138. Done since 07:33 (all rc 0): n200 `D8k_v2` fit (07:37), n200 `L8k_D8k_v2` fit (08:29), `32k-s16-x` CNLI (07:41). The 3 rc=143 kills at 08:29 were intentional (refit with `--fit-device cuda`); they are not in done.txt, so they stay pending.
- Running (all started 08:29, ~3 min in, CPU prep/model load): gpu0 `hf_d50@8k-n100` fit (cuda); gpu1 `ridge@8k-n100` fit; gpu2 `hf_d50@8k-n200` fit (cuda); gpu3 `ridge@32k-n25-x` fit.
- The ridge fits have no `--fit-device` flag (CPU). That matches `ridge16k_s16`, so it is OK within ridge.
**Matched-data needle (n2c):** still no rows for any Recolor or ridge preset at 51.2k or 102.4k. The first n2c rows land after the current fits finish.
**n200 KVLingo context pair (L8k vs D8k):** both fits done, n2/QA not run yet. Best held-out KL: L8k .1997 @249, D8k .1835 @299. Probably not comparable, since held-out is likely measured at each run's own distill length.
**`hf_d50_nocal@32k-s16-x` QA, now with full CNLI:**
- vs `16k-n100` (equal samples): LH **+.055 [+.01,+.10]** (Holm p .015); CNLI −.020 [−.06,+.02] (p .38); LONG +.013 [−.017,+.043] (n.s.).
- vs 50×16k: LH +.090 [+.05,+.13] (p<.001); CNLI −.030 (n.s.); LONG +.023 [−.011,+.056] (n.s.).
- Verdict: vs equal-sample 16k-n100, needle ties (.95/.988 both) and pooled LONG ties. The LH gain is single-benchmark and CNLI leans the other way, so **not a clear winner**.
**`ridge16k_s16` (1.7B→8B):** fit done 07:23 (k=4), but no n2/QA rows yet.
**Flags:**
- Failures: none, apart from the intentional kills.
- Idle GPUs: none. All 4 show 0% / 4.4 GB, but all 4 have jobs in model load (~3 min); recheck next hour.
- Two `/root/tokcache-dev/verify.py` processes have been running 15 min (~50–60% CPU each, 3–4 GB RSS). They are not queue jobs; they compete with fit CPU prep.
- Drain: 137 pending and only ~3 completions this hour (fits are slow), so not < 3 h. Likely ≥14:00 UTC.
- One-knob violations: none seen.
#### 08:50 UTC: domain-matched block queued (1.7B→8B), ahead of the HeteroFold ceilings
**Pools:** `gutenberg-fiction` (18,103 docs; 15,062 ≥16k) and `atticus-contracts` (EDGAR, 113,453; 18,037 ≥16k).
- Softened decontamination: 13-grams in ≥3 benchmark docs or ≥10 pool docs count as boilerplate. A pool doc is dropped at
  ≥3% / ≥100 shared distinctive 13-grams; drops were 198 and 215.
**Runs.** Presets `domain-<pool>-16k-s16-n200`, field-for-field = `fineweb-16k-s16-n200` (CPU test). The fits use `--fit-device cuda`.
- Gutenberg is scored on QuALITY: `hf_d50_nocal@` (Recolor 200×16k) and `hf_d200_cs1k_v2@` (+ calibration 200×1k from the same pool).
- Contracts are scored on ContractNLI: the same two configs.
- FineWeb siblings: `hf_d50_nocal@fineweb-16k-s16-n200` and `hf_d200_cs1k_v2@fineweb-16k-s16-n200`. Both are CPU-stat fits (Lambda);
  their QuALITY evals are queued.
**Caveats.**
- Device: domain fits use GPU stats, the siblings used CPU stats. They are equal to float tolerance, not bit-identical.
- Gutenberg 16k base docs skew to Victorian juvenile adventure novels (with title pages); its 1k calibration docs are mostly magazine sci-fi.
- EDGAR keeps the hard 80-char line wraps; ContractNLI premises are unwrapped.
**Also:** Recolor fits switched to `--fit-device cuda` at 08:29 after CPU-stat fits took >50 min under contention. On GPU they take ~10 min.

### HOURLY SUMMARY Thu Oct  8 09:31 UTC 2026
**Queue:** 124 pending, down from 137. Done since 08:32: 21 jobs, all rc 0 (13 fits, 8 Recolor n2c). The `ridge@32k-s16-n25-x` rerun on CPU (gpu1, started 09:03) is still running: k=2 held-out NRMSE .398, not finished yet.
- Running: gpu0 `hf_d50@16k-n100` n2c (10 min, log idle 8 min, 0% GPU, 2000% CPU); gpu1 `ridge@32k-n25-x` fit (CPU); gpu2 `ridge@32k-s16-x` fit (CPU, log idle 24 min); gpu3 `hf_d50@16k-s16` n2c (all 6 lengths).
**Matched-data needle n2c, Recolor `hf_d50_nocal` (1k / 8k / 32k | pooled acc | pooled log p):**
- 51.2k samples: 25×32k-x 1.00/.95/.80 | .917 | −.343. 50×16k is running. 100×8k 1.00/1.00/.80 | .933 | −.205. 200×4k 1.00/1.00/.85 | .950 | −.152. 800×1k 1.00/1.00/.90 | .967 | −.115.
- 102.4k samples: 50×32k-x is pending. 100×16k is running. 200×8k 1.00/1.00/.80 | .933 | −.185. 400×4k 1.00/1.00/.85 | .950 | −.138. 1600×1k 1.00/1.00/.85 | .950 | −.151.
- Ridge: no n2c rows yet. 8 ridge fits plus `ridge16k_s16` are done, but their n2c jobs sit at the head of the queue waiting for a GPU slot.
**Paired deltas (log p / acc at 32k):**
- 51.2k, 25×32k − 800×1k: 32k Δlog p **−.50 [−1.09,−.08]**, Δacc −.10 [−.25,0]; pooled Δlog p **−.23 [−.42,−.08]**.
- 51.2k, 100×8k − 800×1k: 32k Δlog p −.23 [−.54,−.003], Δacc −.10 [−.25,0].
- 51.2k, 25×32k − 100×8k: 32k −.27 [−.79,+.18], n.s.
- 102.4k, 200×8k − 1600×1k: 32k −.10 [−.43,+.13], n.s.
- 1k only, 1600 − 800 docs (twice the samples): 32k −.10 [−.29,+.04], n.s.
- **Verdict:** at equal samples, longer docs do not help the 32k needle. At 51.2k they hurt log p (monotone, CI excludes 0), but accuracy ties (every acc CI touches 0; n=20 per length). At 102.4k the result is a tie so far. Doubling samples does nothing. Pending: 16k rows, 32k-x@102.4k, all ridge.
**Domain-matched / KVLingo n200 L8k vs D8k:** nothing new. No domain fits and no n200 n2/QA jobs have run yet.
**Flags:**
- Failures: none.
- GPUs: 2 of 4 GPU slots are held by CPU-only ridge fits at 0% util, which blocks the ridge n2c jobs. `ridge@32k-s16-x` is quiet, and its 4800 s timeout means it could be killed at ~10:25.
- Both 16k n2c evals hit a map-cache miss: gpu3 is redoing "Recolor base fit" + a calibrate pass inside the eval; gpu0 is likely doing the same (CPU-bound). Node load is 135 on 224 cores.
- Device mix (believed to be float tolerance, see 08:50): the 8k/4k/1k Recolor fits (after 08:29) and 25×32k-x were fit with stats on GPU (cuda); 50×32k-x, 16k-s16 and 16k-n100 used stats on CPU.
- Drain: ~21/h, but that was mostly short fits and evals. 124 remain, including KVLingo fits with 4–13 h timeouts, so drain is likely ≥15:00 UTC.
- Clear winners: none.
#### 09:45 UTC INCIDENT: Lambda-fitted mappers were invisible on RunPod → 2 evals silently refit (fixed)
- **Cause:** manifest rows store ABSOLUTE paths (`/lambda/nfs/OT/kvt/mappers/...`). On RunPod, `store.find` saw "file missing" for every
  Lambda-fitted mapper, so `evaluate-benchmark` refit inside the eval.
  - `require` only checked the selection JSON, so it passed.
  - The two Recolor n2c evals for `hf_d50_nocal@fineweb-16k-s16` and `-n100` (1.7B→8B) refit the base map and overwrote the mapper
    files in place (NRMSE .45689 vs Lambda .45691; new digests). They were killed during the calibration pass, so no calibrated map was saved.
  - Lambda was already shut down, so the original files are gone.
- **Fix (commits dde7420, + require):**
  - `store._row_to_record` re-roots rows under `MAPPER_ROOT` (sha256 still verified; test added).
  - `sweep1006 require` now also needs `store.find` to return the selected digest.
  - Holds released. Only those 2 evals refit (all eval logs since 06:40 checked).
- **Consequence:** the canonical `hf_d50_nocal@fineweb-16k-s16` / `-n100` (1.7B→8B) maps are now the RunPod refits. Their n2/LH/CNLI/HS
  are re-run as `*rp` job ids, plus n2c. Older numbers for those two configs (Lambda maps) are superseded.
- **Also at ~09:00:** `ridge@32k-n25-x` hit a GPU OOM in k-selection. Both 32k ridge fits now use `--fit-device cpu` (other ridge points
  are GPU fits; equal to float tolerance). All pending jobs are capped at `OMP_NUM_THREADS=56` (load was 370 on 224 cores).

### HOURLY SUMMARY Thu Oct  8 10:36 UTC 2026
**Queue:** 104 pending (was 124). 30 done since 09:31, all rc 0, so no failure tails needed. Running: gpu0 `hf_d200@gutenberg-n200` quality; gpu1 `hf_d50_cs32k@32k-x` fit; gpu2 `hf_d50_nocal@32k-x` hellaswag (its n2c finished during this check); gpu3 next job. No idle GPUs.
**Matched-data n2c 1.7B→8B (1k/8k/32k | pooled log p over the 3 shared lengths). Recolor `hf_d50_nocal`:**
- 51.2k: 25×32k-x 1.00/.95/.80 −.343; 50×16k(RunPod refit) 1.00/.90/.80 ≈−.28; 100×8k 1.00/1.00/.80 −.205; 200×4k 1.00/1.00/.85 −.152; 800×1k 1.00/1.00/.90 −.115.
- 102.4k: 50×32k-x NOT IN (only partial rows were in the table when read, so not used); 100×16k(RunPod refit) 1.00/1.00/.80 −.183; 200×8k 1.00/1.00/.80 −.185; 400×4k 1.00/1.00/.85 −.138; 1600×1k 1.00/1.00/.85 −.151.
**Ridge:**
- 51.2k: 25×32k-x 1.00/.85/.50 −.685; 50×16k 1.00/.95/.45 ≈−.63; 100×8k 1.00/.85/.55 −.617; 200×4k 1.00/.85/.30 −.901; 800×1k 1.00/.85/.30 −.962.
- 102.4k: 50×32k-x 1.00/.90/.55 −.595; 100×16k 1.00/.90/.45 −.585; 200×8k 1.00/.90/.60 −.549; 400×4k 1.00/.85/.35 −.812; 1600×1k 1.00/.80/.30 −.996.
**Paired longest − shortest within each budget (32k Δacc, 32k Δlog p, pooled Δlog p):**
- Ridge 51.2k (32k-x − 1k): **+.20 [+.05,+.40]**, **+.52 [+.13,+.99]**, **+.28 [+.09,+.52]**.
- Ridge 102.4k (32k-x − 1k): **+.25 [+.05,+.45]**, **+.78 [+.31,+1.32]**, **+.40 [+.18,+.66]**. Ridge 16k − 1k also helps: pooled +.33 / +.41, CI excludes 0 at both budgets.
- Recolor 51.2k (32k-x − 1k, from the 09:31 summary): −.10 [−.25,0], **−.50 [−1.09,−.08]**, **−.23 [−.42,−.08]**. 16k − 1k: −.10 [−.25,0], **−.32 [−.67,−.03]**, **−.17 [−.30,−.05]**.
- Recolor 102.4k: 32k-x − 1k is pending. 16k − 1k: −.05 [−.15,0], −.09 [−.43,+.17], −.03 [−.15,+.05], a tie.
- **Verdict:** method × doc-length interaction. Ridge clearly gains from longer docs at equal samples. Recolor is flat or worse. Recolor ≥ ridge at every cell (not tested as a paired delta).
**Domain-matched, 16k-s16-n200, doc-clustered CI:**
- Gutenberg→QuALITY, Recolor: vs fineweb −.026 [−.059,+.006], a tie. vs A +.084 [+.03,+.13]; fineweb vs A was +.110. hf_d200 gutenberg quality is still running.
- Contracts→CNLI, Recolor: vs fineweb **−.044 [−.078,−.010]**; vs A +.068 [−.05,+.19].
- Contracts→CNLI, hf_d200_cs1k_v2: vs fineweb **−.058 [−.097,−.022]**; vs A +.078 [.00,+.17]; fineweb vs A +.136.
- An earlier n=255 read was a partial eval and has been superseded. Domain-matched data does NOT help: it ties or hurts.
**16k RunPod re-runs, Recolor (assumes sweep picks the `*rp` rows):**
- n100 vs n50: LH **+.065 [+.01,+.11]**, CNLI −.020 [−.05,+.01], LONG +.018 n.s., hellaswag +.020 [.00,+.04].
- vs A: n50 LH −.318, CNLI +.116; n100 LH −.253, CNLI +.096. Both still have a big LongHealth deficit.
**Flags:**
- Failures: none.
- Drain: ~30/h last hour, but long KVLingo fits remain, so still ≥14:00–15:00 UTC.
- One-knob caveats: Recolor 16k maps are RunPod refits (stats on CPU, like 32k-x), while 1k–8k stats were on GPU. Ridge 32k fits ran on CPU, the other ridge fits on GPU. Both believed to be float tolerance.
- Clear winner: ridge favours long docs (+.20–.25 32k acc). Nothing beats the baseline for Recolor.
_Correction to the 10:36 Queue line:_ gpu2 is still running the `hf_d50_nocal@32k-x` **n2c** (started 10:30). gpu3 is the one that started `hf_d50_nocal@32k-x` hellaswag, at 10:34, after the d200 contracts fit and CNLI eval finished (10:32 / 10:34).

### HOURLY SUMMARY Thu Oct  8 11:34 UTC 2026
**Queue:** 59 pending, including 4 running (was 104). 40 done since 10:36, all rc 0. The HF-429 reruns with `HF_DATASETS_OFFLINE=1` all finished rc 0: cs32k ×5, 1k-n800 HS, 8k-n200 ×3, 1k-n1600 ×3, L8k HS, ridge16k ×4.
**Running:** gpu0 L16k_D16k fit (55m in, step 100/400). gpu1 `hf_d50_nocal@32k-x` 1.7B-4B fit (5m). gpu2 D4k-n200 fit (9m). gpu3 L4k_D4k-n200 fit (8m). Util was 0 on gpu1/gpu3 at the snapshot, but both were just loading models (logs active). No GPU is idle.
**Drain:**
- Left: 5 fits not yet started (v2@32k-x 8B and 4B, nocal 32k-n100-x, nocal 32k-n200-x, L32k_D32k) plus about 50 evals. That is about 17 GPU-h of fits and 7 GPU-h of evals.
- L16k should finish around 13:30–14:00. D4k and L4k around 12:20–12:50.
- L32k_D32k (7–9 h) is the critical path. It is near the end of jobs.txt, so it probably starts around 13:00–14:00, and the queue drains around 22:00–24:00 UTC.
- All 4 GPUs stay busy for the next 3 h. Expect a tail of about 4 h from about 18:00 where only L32k runs and 3 GPUs sit idle.
**KVLingo n200, 1.7B→8B, D8k vs L8k_D8k (one knob: L):**
- n2 (1k/8k/16k/32k): both 1.00/1.00/.90/.80. Pooled log p −.246 vs −.237.
- L8k − D8k: HS −.012 [−.03,.00], LH +.030 [.00,+.06] (Holm p .20), CNLI +.002, LONG +.014 [−.004,+.033]. **A tie.**
- vs A: D8k HS +.092, LH **−.122**, CNLI +.126, LONG +.016 n.s. L8k HS +.080, LH **−.092**, CNLI +.128, LONG +.030 n.s.
- L4k/D4k n200 and L16k_D16k are not done, so no numbers yet. L16k fit `gpu_peak alloc=54.0GiB reserved=54.7GiB` (steps 50 and 100). Heldout KL .537 at base, .236 at step 100.
**Recolor matched-data QA vs A (HS / LH / CNLI / LONG). The 4k-n200 and 4k-n400 evals are still pending:**
- 51.2k: 32k-n25-x +.048/−.265/+.084/−.071. 8k-n100 +.070/−.207/+.098/−.038. 1k-n800 +.076/−.170/+.054/−.046.
- 102.4k: 32k-x +.066/−.223/+.078/−.056. 16k-n100 +.076/−.253/+.096/−.059. 8k-n200 +.076/−.168/+.038/−.053. 1k-n1600 +.078/−.170/+.054/−.046.
- **Paired, long − 1k:** 51.2k 32k: HS **−.028 [−.05,−.00]**, LH **−.095 [−.14,−.05]**, CNLI +.030 n.s., LONG −.026 n.s. 102.4k 32k-x: LH **−.052 [−.09,−.01]**, CNLI +.024 n.s., LONG −.010 n.s., HS tie. 102.4k 16k: LH **−.083 [−.12,−.04]**, CNLI **+.042 [+.01,+.07]**, LONG tie.
- **Verdict:** yes, QA moves with doc length for Recolor. Longer docs hurt LongHealth, CNLI shows a small gain, and pooled LONG is a tie. This matches the Recolor needle trend (flat or worse with long docs).
- 102.4k n2c is now in: 32k-x 1.00/1.00/1.00/1.00/1.00/.85 (pooled −.141) vs 1k-n1600 1.00/1.00/.85 (pooled −.151, its own lengths). 32k acc is equal, so a tie.
**Flags:** no failures and no idle GPUs. Drain is more than 3 h. One-knob is OK (D8k→L8k changes only L; Recolor matched pairs change only doc length × count). No clear winner: L8k vs D8k is a tie. Every config is still well below A on LongHealth (−.09 to −.27). Tail-idle risk: L32k_D32k sits last in the queue.

### HOURLY SUMMARY Thu Oct  8 12:33 UTC 2026
**Queue:** 43 pending, including 4 running (was 59). 16 done since 11:34, all rc 0. Running: gpu0 L16k_D16k fit (115m). gpu1 L32k_D32k fit (54m; log idle 44m, still before step 50). gpu2 `v2@32k-x` 8B n2c. gpu3 `v2@32k-x` 1.7B-4B fit (21m). No GPU is idle.
**L32k_D32k fit (claimed 11:36):** only the base line so far, heldout KL .521, no step or gpu_peak line yet. nvidia-smi shows 35.2 GB in use. L16k ran about 20 min per 50 steps. L32k is already past 44 min for its first 50, so the 400-step fit likely ends around 18:30–21:00.
**L16k_D16k fit:** step 250/400, best heldout KL .212 @149 (flat since step 150), peak 54.0 GiB. Should finish around 13:20–13:30.
**Drain:**
- Everything except L32k is short. The 2 Recolor 32k fits (n100-x, n200-x) take about 15–30 min each. The `v2@32k-x` 4B fit takes about 25 min. Evals take about 2–5 min each, and there are about 30 of them. The L16k evals start after about 13:30.
- **Gpu0, gpu2 and gpu3 likely drain by about 14:00–14:30.** After that only L32k runs, plus its 5 evals at the end. **All 4 GPUs will NOT stay busy for 3 h.** Expect about 5–7 h with 3 GPUs idle.
**KVLingo n200, D4k vs L4k_D4k (one knob: L), 1.7B→8B:**
- n2 (1k/8k/16k/32k): D4k 1.00/1.00/.93/.65 (log p −.308). L4k 1.00/1.00/.93/.85 (log p −.161). There is no CI because the tool has no paired n2 delta, and it is 40 rows per length.
- L4k − D4k: HS −.010 [−.03,+.01], LH +.015 [−.01,+.04], CNLI −.026 [−.06,.00], LONG −.008 [−.03,+.015]. **QA is a tie.** The needle lean toward L4k matches L8k, also a tie.
- vs A: D4k HS +.102, LH **−.113**, CNLI +.166, LONG +.042 n.s. L4k HS +.092, LH **−.098**, CNLI +.140, LONG +.034 n.s.
**KVLingo `v2@32k-x` vs `v2@16k-s16` (one knob: base doc length 16k→32k at 50 docs):**
- n2: 32k-x 1.00/1.00/.93/.85 (log p −.170) vs 16k 1.00/1.00/.93/.70 (log p −.298). No CI.
- QA, 32k-x − 16k: HS +.008 [−.01,+.02], LH +.015 [−.02,+.05], CNLI −.006 [−.04,+.03], LONG +.003 [−.02,+.03]. **A tie**, all Holm p 1.0.
- vs A: 32k-x HS +.102, LH **−.128**, CNLI +.118, LONG +.009. 16k HS +.094, LH **−.142**, CNLI +.124, LONG +.006.
- The ridge base gain from long docs (+.25 32k acc) mostly washes out after 1k distillation: needle 32k +.15 without a CI, QA ties.
**Other new 1.7B→8B results:** none. The `v2@32k-x` n2c is running. Recolor `@32k-x` 1.7B-4B fit and n2c finished rc 0 (4B pair, not read).
**Flags:**
- No failures.
- **Tail-idle:** 3 GPUs are expected to idle from about 14:00 until L32k ends (about 19–21h).
- L32k step rate is unconfirmed (no step-50 line after 44 min). Check at the next hourly.
- One-knob caveat: the 32k-x ridge base was fit on CPU and the 16k base on GPU (believed to be float tolerance).
- No clear winner. Every KVLingo config is still about −.10 to −.14 vs A on LongHealth.
- 12:40 action: queued one-knob refs `kv_r16_d500_D16k_v2@fineweb-16k-s16-x` (GPU) and `kv_r16_d500_D32k_v2@fineweb-32k-s16-x` (--fit-device cpu),
  fit + n2/n2c/LH/CNLI/HS each, timeout 14400. Each differs from L16k / L32k ONLY in --distill-seq-len (same >=Lk doc pool, same
  base, steps and device), like the D4k/D8k refs. They also fill the 3-idle-GPU tail while L32k runs.

### HOURLY SUMMARY Thu Oct  8 13:35 UTC 2026
**Queue:** 20 pending, including 4 running (was 43). 33 done since 12:33, all rc 0, no failures. Running: gpu0 D8k@16k-s16 n2c (8B, just started). gpu1 L32k_D32k fit (2 h). gpu2 Recolor 32k-n200-x fit (started 13:22). gpu3 `kv_r16_d500_v2@16k-s16` 4B hellaswag. Already finished: D16k and D32k refs (all 5 jobs each), L16k_D16k (all 5), Recolor 4k-n200 and 4k-n400 (all), 32k-n100-x (all).
**L32k_D32k fit:** step 50/400 logged at 12:45. Best heldout KL .236 @49 (base .521). Peak alloc 32.5 GiB, reserved 33.7. It runs about 65 min per 50 steps, so the fit ends around 20:15–21:00 and its 5 evals end around 21:30. The 48000 s timeout is OK (00:56). The log has been idle 45 min, which is consistent with step 100 landing around 13:50.
**Drain:** the rest is short: n200-x n2/LH/CNLI/HS after its fit, about 6 4B evals (d200/d500/d1000/d2000 CNLI/HS), and D8k n2c. **gpu0, gpu2 and gpu3 go idle around 14:30–15:00.** After that only L32k runs, so 3 GPUs sit idle for about 6 h. The D16k and D32k refs meant to fill this tail are already done (the D32k CPU fit finished fast).
**Recolor 32k plateau, 1.7B→8B.** Needle n2 at 1k/8k/16k/32k, with pooled log p:
- 32k-x (n50) 1/1/1/.95 (−.119). 32k-n100-x 1/1/1/.90 (−.111). 16k-n100 1/1/1/.95 (−.123). 16k-n200 1/1/1/.95 (−.094). n200-x is still fitting.
- vs A (HS / LH / CNLI / LONG): 32k-x +.066/−.223/+.078/−.056. 32k-n100-x +.068/**−.185**/+.082/−.037. 16k-n100 +.076/−.253/+.096/−.059. 16k-n200 +.084/**−.200**/+.112/−.027.
- 32k-n100-x − 32k-x: HS +.002, LH +.037 [+.01,+.07] (Holm .08), CNLI +.004, LONG +.019 [.000,+.038] (p .06). A small LongHealth gain from 2× docs, similar to the 16k n100→n200 step (+.053 unpaired). **Not a clear win.**
- **Equal samples (204.8k), 32k-n100-x − 16k-n200:** HS −.016, LH +.015 [−.04,+.07], CNLI −.030 [−.06,.00], LONG −.010. **A tie.** Neither length plateaus yet on LongHealth. At a fixed sample count, doc length is a wash.
**Recolor 4k (new, closes the matched set).** Needle n2: 4k-n200 1/1/1/.90 (−.107). 4k-n400 1/1/1/.95 (−.067).
- vs A: 4k-n200 +.078/−.165/+.066/−.037. 4k-n400 +.092/−.165/+.092/−.022.
- 4k-n200 − 1k-n800 (51.2k): every Δ is ≤ .012 and all Holm p are 1.0. **A tie.**
- 4k-n400 − 1k-n1600 (102.4k): HS +.014 [.00,+.03], LH +.005, CNLI +.038 [+.01,+.07] (Holm .045), LONG +.023 [+.001,+.048]. **Only a marginal edge.**
- 4k-n400 − 4k-n200: a tie (LONG +.014 n.s.).
- **Matched-data picture on LongHealth:** 1k ≈ 4k (−.165 to −.170) > 8k > 16k/32k (−.19 to −.27). Short docs (≤4k) stay best for Recolor. The best Recolor result is still −.165 vs A.
**Not read:** the 4B-pair runs and the excluded L16k/D16k/D32k/v2@32k-x.
**Flags:**
- No failures.
- **Tail-idle:** 3 GPUs idle from about 14:30 to about 21:00 with nothing queued.
- One-knob is OK. The 4k cfg names lack "s16", but their sample counts match (256/doc), so this is just naming.
- No clear winner. Every Recolor config is still −.165 or worse vs A on LongHealth.
- 13:40 action (fill 3-GPU tail until L32k ends ~21:00), all 1.7B→8B, each one knob vs an existing point:
  - Recolor at 204.8k samples, short docs: `hf_d50_nocal@fineweb-4k-n800` and `@fineweb-1k-s16-n3200-sel6`, vs 16k-n200 / 32k-n100-x
    (same samples, stride 16, 6 sel). Fits use GPU stats; n2c at 1k/8k/32k.
  - Best HeteroFold with a short-doc base: `hf_d200_cs1k_v2@fineweb-4k-n800` vs `hf_d200_cs1k_v2@fineweb-16k-s16-n200`. Same 204.8k base
    samples, same calibration 200×1k; only the base split changes.
  - KVLingo on the 200-doc base: `kv_r16_d500_L16k_D16k_v2@fineweb-16k-s16-n200-x` vs its ref `kv_r16_d500_D16k_v2@fineweb-16k-s16-n200-x`.
    `--fit-device cpu` like the n200 KV ceiling; only --distill-seq-len differs.
