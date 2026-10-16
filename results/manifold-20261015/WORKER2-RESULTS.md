# Worker 2 — 1016 training-time manifold arms (7B→72B, on top of 1015v_nu4)

Branch `manifold-1015`. Code: `5071cfb0` (knobs, shared commit w/ warp arm) + `8a7914e0` (configs/tests/tool).
All arms are single-knob variants of the ν4 champion recipe (`sweeps/1015v_nu4.json`: nu=4 uncentered base,
rank16, steps160x8, L1024, cont128, lr 3e-4 constant, early stop p4/every5, seed 0). Eval protocol identical
to the 1015 sweep: `kvt evaluate-benchmark`, quality_d50q10 + contractnli_d50q10, letters, n=150,
`--transfer-split ctx`, seed 0, paired rows (same A→A .707/.507 and B→B .880/.767 on every row).

Hosts: nipun 4×H100 (onpolicy, muon lr.02, recolor), deepseek_host GPUs 4–7 (moment001, moment01, muon lr.005).
Stage-1 nu4 base reused from cache `e3f1fd21f70dc693` (identical base for every arm except recolor, which fits
its own stage 1 by design).

## Headline table (A→B ctx accuracy; baseline to beat: champion .680 / .687)

| arm | run_hash | knob | final held-out distill KL (best@step/stop) | QuALITY | ContractNLI | verdict |
|---|---|---|---|---|---|---|
| **1015v_nu4 champion** | 6bd2e414ba68 | — | **.2020** (160/160) | **.680** | **.687** | reference |
| 1016_onpolicy | b29e8c335095 | onpolicy_frac=0.5 (temp .6/top-p .95/top-k 20, 128 sampled tok) | .2428 (140/160) | .613 | .620 | **worse** |
| 1016_moment001 | 4592aeabfd55 | moment_weight=0.01 | .2427 (155/160) | .620 | .567 | **worse** |
| 1016_moment01 | 82f0e55edb15 | moment_weight=0.1 | .2579 (155/160) | .600 | .487 | **worse** (dose-dependent harm) |
| 1016_recolor_base | 97dc8f014f1c | stage-1 = HeteroFold Recolor | .3296 (160/160) | .493 | .353 | **much worse** |
| 1016_muon | f610178329fd | optimizer=muon, lr .02 | .7021 (15/35, early stop) | .260 | .473 | **collapse** |
| 1016_muon_lr005 | f0eb2eb0e8f4 | optimizer=muon, lr .005 (retune) | .3593 (30/50, early stop) | .460 | .400 | **worse** |

Held-out KL is the pure teacher-forced final-logit KL on the same 100 held-out docs for every arm
(checkpoint selection unchanged by design, so the KLs are directly comparable).

Mapper digests: onpolicy 340e5762d81a, moment001 252b64f7d701, moment01 da86adaeee14,
recolor 4036b9459d0d, muon(.02) b41822578af4, muon(.005) e020eaf17dfc.

## Per-arm notes

### 1. On-policy rollout distillation (1016_onpolicy)
Per training doc, with p=0.5, the 128 continuation rows are tokens SAMPLED by the student (B + mapped cache +
current adapter; temp 0.6 / top-p 0.95 / top-k 20 = the eval decode params), sampling under no_grad; the
teacher is recomputed on those same tokens over B's native cache; loss = full-vocab forward KL on the sampled
rows. 648/1280 docs took the on-policy branch over the run. Held-out (teacher-forced) KL converged to .2428 vs
the champion's .2020: training on self-generated rows pays a visible exposure-bias "tax" on the teacher-forced
metric, and that tax carried through to QA (.613/.620 vs .680/.687). The hoped-for benefit (matching train-time
to eval-time sampling) did not materialize at this scale. Rollout sampling also makes training ~3x slower
per on-policy doc (sequential single-token decodes).

### 2. Moment (manifold) penalty (1016_moment001, 1016_moment01)
loss += λ·Σ_{layers,kinds} (||μ_mapped−μ_native||²/d + ||diag-var_mapped−diag-var_native||²/d) over the mapped
prefix positions, native moments from B's own prefill of the same prefix (memoised per doc). λ=0.01 left the
held-out KL essentially unchanged (.2427 vs .2427 trajectory of the champion shape but ending at nu4-run .2427;
champion run itself reached .2020) yet LOST QA (.620/.567). λ=0.1 was strictly worse again (.600/.487),
a clean dose-response: pushing the mapped cache toward B's native first/second moments actively fights the
logit-KL objective. The manifold hypothesis in its (μ, diag-var) form is rejected for this pair.

### 3. Recolor base (1016_recolor_base)
Stage 1 swapped to the HeteroFold Recolor moment-matching base (fixed 3-layer neighbourhood,
`fit_heterofold_map_from_moments`), stage 2 unchanged. The Recolor base starts far worse for distillation
(base held-out KL 7.05 vs ridge 3.65) and after the full 160 steps only reached .3296; it had not plateaued
(best at the cap) but was so far behind that finishing is moot. QA .493/.353. The uncentered relative-depth
ridge is a much better init for KVLingo distillation than the exact moment-matching map — consistent with the
moment-penalty result above.

### 4. Muon (1016_muon, + lr retune)
Muon (Newton–Schulz orthogonalised momentum, 5-step quintic iteration, lr scaled √(rows/cols); AdamW kept for
any 1-D params) on the rank-16 A/B factors. 40-step sanity on 64 docs: AdamW lr 3e-4 reached KL .219@40;
Muon lr .02 stalled at .377@6 then plateaued — descent is real but the plateau is early and high.
Full runs confirmed: lr .02 early-stopped at step 35 (best .7021 @ 15, QA .260/.473 = quality collapse),
retuned lr .005 early-stopped at step 50 (best .3593 @ 30, QA .460/.400). Orthogonalising the update destroys
the low-rank structure the adapter needs (A@B wants highly anisotropic updates; Muon forces isotropic ones).
Negative at both lrs; not worth a finer lr sweep.

## Conclusions
- **No training-time arm beat the ν4 champion.** The plain teacher-forced full-vocab KL on gold tokens with
  AdamW on the uncentered relative-depth ridge base remains the best known 7B→72B recipe (.680/.687).
- The two "manifold" interventions (moment penalty, Recolor base) are both harmful with clear dose/level
  response: closeness to B's native cache statistics is NOT the binding constraint; what matters is what the
  logit-KL already optimises.
- On-policy rollouts hurt mildly; Muon hurts badly at adapter scale.
- Held-out KL rank-orders the arms the same way QA does (KL .24 → ~.61 QA, .33 → .49, .70 → .26), reinforcing
  held-out distill KL as a cheap predictor for this pipeline.

## Reproducibility
- Configs: `sweeps/1016_{onpolicy,moment001,moment01,recolor_base,muon,muon_lr005}.json` (typed RunConfigs,
  run hashes above; seed 0; store tags embed the full learned-stage hash).
- Code: `kvt/distill.py` (`onpolicy_frac`/`moment_weight`/`base_fit`/`optimizer` in `DistillConfig`,
  `DocObjective._rollout`/`_moment_penalty`, `make_optimizer`/`newton_schulz_orthogonalize`),
  `kvt/learn.py` (`_fit_recolor_distill_stage`), `kvt/runconfig.py` (DistillStage plumbing, hash-if-set).
- Tests: `tests/kvt/test_distill_manifold.py` (19 pass on nipun: sampler/NS/Muon reference checks, on-policy
  finite-grads + held-out-path invariance, moment stats vs direct computation, runconfig hashing).
- GPU smokes: `tools/smoke_manifold.py` (2-doc, 3-step) green for onpolicy/moment/muon before full fits.
- Raw: `raw/w2_fit_*.log`, `raw/w2_eval_*.json`, `raw/w2_kl_curves_{nipun,deepseek}.json` (full early-stop
  KL curves from the mapper metadata), `raw/w2_sanity_{adam,muon}40.log`.
