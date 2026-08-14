# KV-transfer diagnostic phase runbook: Qwen3 1.7B -> 4B

This runbook defines the next research phase for the real-checkpoint KV-cache
transfer program. It sequences the new diagnostic modules
(`k_replay`, `evaluate` fidelity metrics, `diagnostic_execution`,
`diagnostic_interventions`, and `diagnostic_report`) into one ordered,
resumable investigation of why the Qwen3 1.7B -> 4B linear mapper clears every
gate except next-token top-1 agreement, and what to do about it.

It follows the conventions of
[`kv-transfer-poc-runbook.md`](kv-transfer-poc-runbook.md) and the plan in
[`kv-cache-transfer-research-plan.md`](kv-cache-transfer-research-plan.md). No
result in this document is fabricated: every number cited below is a retained
artifact, and every experiment that has not run is explicitly marked NOT YET
RUN.

## 1. Evidence ledger: what is observed versus what is not

### 1.1 Already observed (retained artifacts, do not rerun to "check")

| Evidence | Where | Status |
|---|---|---|
| Toy divergence diagnosis: changed layers create 13-22% hidden-state divergence; affine maps hit a representation ceiling (8-12% residual); ridge sweep did not help; oracle layer splices localize behavioral damage | `results/toy_layer_divergence_analysis/` | Observed on toy models, CPU |
| Toy fix validation: real target-side partial recompute (L2 anchor, L3 anchor) beats mapping on 10/10 seeds; L3 anchor reaches 100% top-1 at ~1.4e-6% logit error | `results/toy_fix_validation/` | Observed on toy models, CPU |
| 0.6B -> 1.7B H100 baseline: k=1 mapper, 61% top-1 vs 80% gate, NO-GO; all controls passed | `results/kv_transfer_h100_report.md`, `results/kv_transfer_h100_20260809T084345Z/` | Observed on H100 |
| 0.6B -> 1.7B forced k=4: catastrophic failure traced to FP32 ridge instability at absolute lambda=0.01, not RoPE or positions | `results/kv_transfer_k4_h100_report.md`, `results/kv_transfer_k4_failure_analysis.md` | Observed on H100 |
| 0.6B -> 1.7B adaptive-k with FP64 solve, lambda=10: uncertainty-aware rule selects k=1 for all 28 layers | `results/kv_transfer_adaptive_k_20260810T001700Z/` | Observed on H100 |
| 1.7B -> 4B paper-scale FP32 run: selected k=24, top-1 65% (CI 56-74%), retention 91.2% PASS, perplexity ratio 1.238 PASS, "rollout collapse 99%" under the now-retired legacy heuristic | `results/kv-transfer/qwen3-1p7b-to-4b-paper-scale-fp32-eval100-20260810T031000Z/` | Observed on H100 |

Two code facts matter for interpreting the last row:

1. Commit `25fa1a0` corrected rollout quality evaluation. The legacy
   `collapsed` heuristic (`common_prefix < 8 or repetition > 0.5`) labeled the
   oracle itself as collapsed on normal text. The retained "99% collapse" is
   therefore not yet trustworthy evidence of degeneration and must be
   re-audited with the corrected `rollout_quality` metrics before any
   conclusion is drawn from it.
2. Commit `aca5b68` fixed the intervention path so metrics stay causally
   valid (no post-hoc cache mutation leaking into already-computed logits).

### 1.2 NOT YET RUN (this phase, all on H100)

- E1: corrected-metric audit of the retained 1.7B -> 4B evaluation.
- E2: fresh-disjoint all-k replay over `k in {1,2,4,6,8,10,12,16,20,24}`.
- E3: causal oracle K-only / V-only / KV single-layer and cumulative
  interventions on the real pair.
- E4 (conditional): exactly one of the three follow-ups in section 7.
- E5: quality gates and latency for whichever variant E4 produces.

Do not report any E1-E5 number as a result until its artifact exists.

## 2. Hypotheses under test

- **H1 (metric artifact):** part of the 65% top-1 miss and the 99% "collapse"
  reading is a measurement defect of the legacy rollout heuristic, and the
  corrected multistep/rollout-quality metrics will show materially different
  fidelity. Testable by E1 alone, no GPU model changes.
- **H2 (k misselection):** the legacy selector froze k=24 on a selection split
  that rewards reconstruction, and a smaller or different k wins on
  behavior-level metrics (multistep KL primary). Testable by E2.
- **H3 (localized cache damage):** a small set of target layers, or one cache
  part (K vs V), carries most of the behavioral error, as in the toy analysis
  and the k=4 value-map failure. If true, target-side anchor/partial recompute
  of those layers is the fix, mirroring the toy L2/L3 anchor result. Testable
  by E3.
- **H4 (representation ceiling):** the damage is diffuse across layers and
  parts, matching the toy finding that deeper target representations are not
  affine functions of source representations. If true, no k tweak fixes it;
  richer mapping, more data, or a different fit is required. Testable by E3
  (diffuse profile) plus E2 (flat k curve).

H3 and H4 are mutually exclusive outcomes of the same experiment. The toy
evidence supports both mechanisms existing; the open question is which
dominates for the real 1.7B -> 4B pair.

## 3. Prerequisites, placeholders, and leakage protection

### 3.1 Host and environment

Same provisioning discipline as the POC runbook. One H100 80GB (the pair
needs ~7-15 GiB residency for evaluation; capture and FP32/FP64 solves at
k=24 are the memory/disk peak). Placeholders used throughout:

```bash
export REPO=/path/to/kv_cache                # this repository, at the pinned commit
export CFG=configs/kv-transfer/qwen3-1p7b-to-4b-diagnostics.yaml
export TRUSTROUTER_KV_RUN_ROOT=/mnt/kv-transfer/artifacts
export BASE_RUN_DIR=$TRUSTROUTER_KV_RUN_ROOT/<baseline-run-id>   # section 4
export DIAG_DIR=$TRUSTROUTER_KV_RUN_ROOT/diagnostics-$(date -u +%Y%m%dT%H%M%SZ)
export PYTHONPATH="$REPO/research${PYTHONPATH:+:$PYTHONPATH}"
KV='uv run --project research/kv-transfer python -m router.research.real_kv_transfer'
PYMOD='uv run --project research/kv-transfer python -m'
mkdir -p "$DIAG_DIR"
```

Record `git rev-parse HEAD`, `nvidia-smi`, and `pip freeze` equivalents into
`$DIAG_DIR/repro/` before the first GPU stage, as the pipeline manifests do.

All diagnostic modules (`diagnostic_execution`, `diagnostic_interventions`,
`diagnostic_report`) are committed. Once the orchestration script
`research/kv-transfer/run_diagnostic_phase.sh` is committed, prefer it for the
replay/interventions/report sequence: it wires the same module CLIs with
`smoke`/`full` staging profiles (`KV_DIAGNOSTIC_PROFILE`), dry-run support,
and consistent artifact paths under `RUN_DIR/diagnostics/`. The manual
commands below remain the reference for what it runs. Before the GPU day,
confirm `python -m pytest research/tests/real_kv_transfer` passes on the
exact checkout you will run.

### 3.2 Data-split leakage rules (mandatory)

- The 100 retained WikiText **evaluation** chunks and the 1,000-example
  HellaSwag/PIQA suites from the paper-scale run are the **final test set**.
  They must never be read by E2, E3, or any tuning step.
- E2/E3 use `diagnostic_validation` chunks from the config-pinned
  `Salesforce/wikitext` / `wikitext-2-raw-v1` dataset, forced to the
  **validation** split via `--dataset-split validation` (the config's own
  `wikitext` block points at the `test` split, which the prior phase consumed
  for final evaluation; the diagnostic CLIs refuse `test`/`final` splits by
  construction, keep that guard intact). Chunks are drawn strictly after
  `--chunk-offset`, which is **exclusive**: offset 0 starts at chunk 1.
  WikiText-2 validation is small, so verify the requested `count` of complete
  chunks exists at your offset; the loader raises if it runs out.
- Choose `--chunk-offset` at least as large as the highest chunk index any
  prior selection or evaluation consumed. Verify disjointness by comparing
  `token_sha256` values in the new replay artifact against
  `$BASE_RUN_DIR/evaluation_sample_ids.json` and
  `$BASE_RUN_DIR/sample_ids.json`; the intersection must be empty. Record the
  check's output in `$DIAG_DIR/leakage_check.json`. The replay runner also
  scans the run directory's retained sample-ID manifests itself; keep those
  files in place so its provenance guard can see them.
- Any k, layer set, or method chosen in E2-E4 is frozen **before** the final
  E5 evaluation touches the retained test set. One shot, no post-hoc reselect.
- Oracle cache splicing (E3) is diagnostic-only, never a serving method: the
  production handoff has no target-oracle cache. The module prints this
  warning; keep it in every derived report.

### 3.3 Cost-conscious staging

H100 on-demand is roughly $2.50-$3.50/hr. Stage samples: run every experiment
first at pilot scale, inspect artifacts, then scale only what the decision
rule needs.

| Stage | Pilot | Full | Est. GPU time (pilot / full) |
|---|---:|---:|---:|
| E0 reuse or re-baseline | manifest check only | capture+fit if needed | 0.2 h / 6-10 h |
| E1 corrected audit | 20 eval prompts | 100 | 0.5 h / 2-3 h |
| E2 all-k replay | 16 chunks, 10 k values | 48-64 chunks | 1-2 h / 4-6 h |
| E3 interventions | 8 samples, single-layer only | 24 samples + cumulative sweeps | 1-2 h / 4-8 h |
| E4 conditional follow-up | depends on branch | depends on branch | 2-10 h |
| E5 gates + latency | n/a | full protocol | 3-5 h |

Budget one 24 h reservation for E0-E3 plus the E4 decision, and a second
reservation only if E4/E5 are justified by the decision rules. Total worst
case is roughly 40 GPU-hours (~$140 at $3.50/hr); the fail-fast rules below
exist to spend much less.

## 4. E0: reproduce or reuse the baseline

Goal: a run directory containing captures, the ten fitted mapper candidates,
and manifests for the exact pinned pair
`Qwen/Qwen3-1.7B@70d244cc...` -> `Qwen/Qwen3-4B@1cfa9a72...`.

Preferred: **reuse** the retained paper-scale run from NFS. Copy it to local
NVMe, verify every `.sha256` sidecar, and verify `run_manifest.json` matches
the pinned revisions in `$CFG`:

```bash
rsync -a <nfs-host>:<nfs-path>/qwen3-1p7b-to-4b-paper-scale-fp32-eval100-20260810T031000Z/ "$BASE_RUN_DIR/"
( cd "$BASE_RUN_DIR" && find . -name '*.sha256' -execdir sha256sum -c {} \; ) | grep -v OK || true
```

Only if the artifacts are unavailable or fail checksums, re-run the baseline
stages (this is the expensive path, budget 6-10 h):

```bash
$KV --config "$CFG" --run-dir "$BASE_RUN_DIR" doctor
$KV --config "$CFG" --run-dir "$BASE_RUN_DIR" stage0
$KV --config "$CFG" --run-dir "$BASE_RUN_DIR" smoke
$KV --config "$CFG" --run-dir "$BASE_RUN_DIR" controls
$KV --config "$CFG" --run-dir "$BASE_RUN_DIR" capture
$KV --config "$CFG" --run-dir "$BASE_RUN_DIR" fit
```

Gate to proceed: compatibility, reinjection, negative-control results present
and passing; mapper artifacts for all `k_candidates` exist with checksums.

Expected artifacts: `run_manifest.json`, `compatibility_manifest.json`,
`fit/` mapper files and diagnostics, `sample_ids.json`.

## 5. E1: audit the retained evaluation with corrected metrics

Goal: re-score the existing baseline with the post-`25fa1a0` corrected
`rollout_quality` metrics, so H1 is settled before any new modeling work.
Note the scope precisely: the corrected rollout-quality metrics are wired
into the standard `evaluate` stage; the oracle-forced multistep fidelity
metrics are **not** part of standard evaluation and appear only in the E2
diagnostic replay (`--oracle-checkpoints`).

```bash
$KV --config "$CFG" --run-dir "$BASE_RUN_DIR" evaluate
cp "$BASE_RUN_DIR/evaluation.json" "$DIAG_DIR/evaluation_corrected.json"
```

This recomputes the evaluation on the same retained evaluation split with the
corrected code. That split is thereby *consumed for auditing only*: nothing
downstream may tune against it (it already served as the final set of the
previous phase; the E5 final set is defined in section 8).

Decision rules:

- If corrected rollout quality shows the mapped variant tracks the oracle far
  better than the legacy 99% "collapse" implied (for example, mean exact
  common-prefix length comparable between mapped and reinjected-oracle
  variants), record that H1 explains the scare metric, and continue to E2
  focused on the real 15-point top-1 gap.
- If corrected metrics confirm genuine rollout degeneration (mapped rollouts
  diverge immediately and degenerate while oracle rollouts do not), H1 is
  rejected; E2/E3 proceed with degeneration as a primary symptom and
  `--rollout-tokens` raised (32 -> 64) in E2.
- Either way, do not modify any threshold in `$CFG` in response to E1.

Expected artifacts: `evaluation_corrected.json` (+`.sha256`), a short
`e1_audit.md` note in `$DIAG_DIR` quoting old vs corrected rollout fields.

## 6. E2: fresh-disjoint all-k replay

Goal: rescore **every** fitted k on fresh, disjoint `diagnostic_validation`
chunks with behavior-level metrics, and reselect k with the uncertainty-aware
rule (primary metric: `multistep_kl`; supporting: next-token KL/top-1,
continuation NLL, attention cosine, mapping time).

Pilot, then full:

Remember `--chunk-offset` is exclusive: `--chunk-offset 0` starts at chunk 1,
and `--chunk-offset N` starts at chunk `N+1`.

```bash
# Pilot: 16 chunks
$PYMOD router.research.real_kv_transfer.diagnostic_execution replay \
  --config "$CFG" --run-dir "$BASE_RUN_DIR" \
  --output "$DIAG_DIR/k_replay_pilot.json" \
  --count 16 --chunk-offset <OFFSET_PAST_ALL_PRIOR_USE> \
  --candidate-ks 1 2 4 6 8 10 12 16 20 24 \
  --oracle-checkpoints 1 8 32 128 \
  --dataset-split validation \
  --rollout-tokens 32 --baseline-k 24

# Full: scale count only if pilot CIs overlap for the leading candidates
$PYMOD router.research.real_kv_transfer.diagnostic_execution replay \
  --config "$CFG" --run-dir "$BASE_RUN_DIR" \
  --output "$DIAG_DIR/k_replay_full.json" \
  --count 48 --chunk-offset <SAME_OFFSET> \
  --candidate-ks 1 2 4 6 8 10 12 16 20 24 \
  --oracle-checkpoints 1 8 32 128 \
  --dataset-split validation \
  --rollout-tokens 32 --baseline-k 24
```

(`--checkpoints` still exists only as a deprecated alias for
`--candidate-ks`; do not use it in new scripts.)

Then aggregate/select (also usable standalone on an existing records file):

```bash
$PYMOD router.research.real_kv_transfer.k_replay \
  --records "$DIAG_DIR/k_replay_full.json" \
  --output "$DIAG_DIR/k_selection.json" \
  --baseline-k 24 --uncertainty standard_error
```

Run the leakage check of section 3.2 against the replay artifact immediately.

Hypothesis links and decision rules:

- **H2 supported:** some `k* != 24` beats k=24 on `multistep_kl` beyond one
  standard error. Freeze `k*`. If E3 shows a *localized* profile, still run
  E3's branch first; otherwise the conditional follow-up is
  **selected-k final validation** (section 8A).
- **H2 rejected, curve flat or k=24 best:** k selection is not the lever.
  Proceed to E3 with `--mapper-k` set to the best available k.
- Prior-evidence caveat: for 0.6B -> 1.7B, wider k either exploded (FP32,
  lambda=0.01) or was rejected by the one-standard-error rule (FP64,
  lambda=10, k=1 everywhere). Expect the honest outcome here to possibly be
  "no k wins"; that is informative, not a failure of the experiment.

Expected artifacts: `k_replay_pilot.json`, `k_replay_full.json`,
`k_selection.json`, all schema `kv-transfer-k-replay/v1` or
`kv-transfer-diagnostic-execution/v1`, with per-sample `token_sha256`,
`exact_id`, and split tags.

## 7. E3: causal oracle K/V/KV layer interventions

Goal: localize behavioral damage by splicing the target-oracle cache into the
mapped cache one layer (and one part) at a time, plus bottom-up and top-down
cumulative sweeps. Diagnostic only; see the module warning.

Use `diagnostic_interventions`, not the older `cache_interventions` runner:
the current code rejects the retired fake forced-multistep path and instead
runs a staged A/B **true forced** evaluation on fresh chunks. It screens the
full single-layer/cumulative spec grid cheaply, then promotes the `--top-specs`
most promising specs to true oracle-forced decoding on `--forced-samples`
samples at the `--oracle-checkpoints` horizons. Never point E3 at the saved
selection split; it draws its own fresh `diagnostic_validation` chunks. Give
it a chunk range disjoint from E2 (for example, offset = E2 offset + E2
count; the offset is exclusive, as in E2).

```bash
# Pilot: few samples, small promotion budget
$PYMOD router.research.real_kv_transfer.diagnostic_interventions \
  --config "$CFG" --run-dir "$BASE_RUN_DIR" \
  --replay "$DIAG_DIR/k_replay_full.json" \
  --output "$DIAG_DIR/interventions_pilot.json" \
  --count 8 --chunk-offset <E2_OFFSET_PLUS_E2_COUNT> \
  --dataset-split validation --mapper-k <K_FROM_E2> \
  --top-specs 3 --forced-samples 4 --oracle-checkpoints 1 8 32

# Full: more samples and a wider promotion budget
$PYMOD router.research.real_kv_transfer.diagnostic_interventions \
  --config "$CFG" --run-dir "$BASE_RUN_DIR" \
  --replay "$DIAG_DIR/k_replay_full.json" \
  --output "$DIAG_DIR/interventions_full.json" \
  --count 24 --chunk-offset <SAME_E3_OFFSET> \
  --dataset-split validation --mapper-k <K_FROM_E2> \
  --top-specs 5 --forced-samples 12 --oracle-checkpoints 1 8 32
```

The module resumes from partial output by default; pass `--no-resume` only to
restart deliberately.

Read the profile with the narrative report tool:

```bash
$PYMOD router.research.real_kv_transfer.diagnostic_report \
  --replay-json "$DIAG_DIR/k_replay_full.json" \
  --intervention-json "$DIAG_DIR/interventions_full.json" \
  --output-json "$DIAG_DIR/diagnostic_report.json" \
  --output-markdown "$DIAG_DIR/diagnostic_report.md"
```

Decision rules (predeclared boundary: a candidate layer set is "localized"
when replacing it with oracle caches recovers at least 80% of the
mapped-to-oracle KL gap, matching `BOUNDARY_REDUCTION_TARGET`, using at most
~1/3 of the target's layers):

- **Localized (H3):** a small contiguous or near-contiguous set of layers, or
  one part (for example V-only in middle layers, echoing the k=4 value-map
  instability), recovers >=80% of the gap. Branch to 8B.
- **Diffuse (H4):** recovery grows roughly linearly with the number of
  replaced layers; no small set clears 80%. Branch to 8C.
- **K vs V asymmetry:** whichever profile appears, record the K-only vs
  V-only decomposition; it directs where 8B recomputes or 8C spends capacity.

Expected artifacts: `interventions_full.json`
(`kv-transfer-diagnostic-interventions/v1`), `diagnostic_report.{json,md}`.

## 8. E4: choose exactly one conditional follow-up

Only one branch runs on the second reservation. The choice is made from E2+E3
artifacts alone and written to `$DIAG_DIR/e4_decision.md` *before* launch,
including the frozen k, layers, and method.

### 8A. Selected-k final validation (if E2 found a clear winner and E3 is not localized)

Freeze `k*`. The final validation must run on a **new** final evaluation
slice that E2/E3 never touched: a fresh, frozen chunk range disjoint by hash
from both the paper-scale evaluation chunks and every diagnostic chunk. The
previous retained test set is already consumed (it was the prior phase's
final set and E1 re-audited it) and cannot serve again.

**Explicit engineering prerequisite:** the standard `evaluate` CLI currently
has no chunk-offset or fresh-slice option; it always rebuilds the same
config-defined evaluation split. Copying captures and mappers into a new run
directory and re-running `evaluate` does **not** create a fresh slice. Before
8A can execute, a final-evaluation path must be added that (1) takes a new
frozen chunk range, (2) writes a hash manifest of the chosen chunks, and (3)
is verified disjoint against all prior sample-ID manifests, all *before* the
one-shot final evaluation is launched. Land that with CPU tests first.

Once that exists:

```bash
export FINAL_RUN_DIR=$TRUSTROUTER_KV_RUN_ROOT/qwen3-1p7b-to-4b-k<K*>-final-$(date -u +%Y%m%dT%H%M%SZ)
# copy captures + selected mapper from $BASE_RUN_DIR, freeze and verify the
# new final chunk manifest, then run the final evaluator plus:
$KV --config "$CFG" --run-dir "$FINAL_RUN_DIR" latency
$KV --config "$CFG" --run-dir "$FINAL_RUN_DIR" report
```

Success is the unchanged gate set in `$CFG` thresholds. A miss is a valid
negative result; do not rerun with a different k after seeing the final set.

### 8B. Target-side anchor / partial recompute (if E3 localized)

This transfers the toy L2/L3-anchor result to the real pair: keep mapped
caches for well-transferred layers, and rebuild the localized bad layers with
**real target computation** (boundary hidden states through the target's own
layers), not oracle splices. This is the only branch with a toy-validated
expectation of near-exact recovery (10/10 seeds, 100% top-1 at the deeper
anchor), but that evidence is toy-only and does NOT yet exist for Qwen3.

Steps:

1. Define the anchor layer from the E3 cumulative bottom-up curve: the
   shallowest layer whose cumulative replacement clears the 80% boundary.
2. Implement/extend a real recompute path (the toy implementation is in
   `results/toy_fix_validation/generate.py`; the real harness needs an
   equivalent using the existing boundary-decode helpers). This is new code:
   land it with CPU tests before the GPU day.
3. Measure the recompute cost honestly: the saving shrinks as the anchor
   deepens. Report quality *and* the fraction of full-prefill FLOPs consumed;
   an anchor at 2/3 depth that saves less than the 2x latency gate requires
   is a negative result even at perfect quality.
4. Evaluate on a fresh final slice as in 8A (same engineering prerequisite),
   then latency and report.

### 8C. Richer mapping / more data / better fit (if E3 diffuse)

Diffuse damage plus the toy affine-ceiling evidence means linear-per-layer k
tuning is exhausted. Predeclare and run at most two of, in this order of
prior support:

1. **Fit hygiene at scale:** FP64 solve with scale-relative (standardized)
   ridge and a lambda grid, exactly the fix that stabilized 0.6B -> 1.7B k=4;
   refit only, reuse captures (cheapest, a few hours).
2. **More calibration data:** raise `counts.train_prompts` 500 -> 2000 and
   refit the current best k; decide via the E2 replay protocol on new
   disjoint chunks, not the final set.
3. **Nonlinear or structured maps:** per-layer low-rank + MLP residual maps,
   trained on the same captures, evaluated with the identical replay
   protocol. This is a new modeling effort; scope it as its own phase plan
   if steps 1-2 fail to move `multistep_kl` by more than one standard error.

Each step reuses the E2 machinery for selection and only then earns an
8A-style final validation.

## 9. E5: quality gates and latency

Whatever E4 produces, the finishing protocol is fixed:

1. Full evaluation on the untouched final slice (WikiText continuation +
   next-token suite + HellaSwag/PIQA retention per `$CFG` counts), via the
   fresh-slice final evaluator required by 8A.
2. All correctness controls re-verified in the final run directory.
3. Latency suite at 128/512/2048/8192 tokens, 50 warmups, 100 reps,
   synchronized timing, including any recompute cost from 8B inside the
   measured transfer path.
4. `report` writes the verdict against unchanged thresholds: top-1 >= 80%,
   perplexity ratio <= 1.25, retention >= 80%, p50 <= 250 ms, p95 <= 400 ms,
   speedup >= 2x at 8k. Remember the latency thresholds were declared for
   L40S; on H100 report both the raw numbers and the threshold verdict, and
   do not silently rescale gates.

## 10. Resumability and artifact discipline

- Every stage writes into an immutable run or diagnostic directory with
  `.sha256` sidecars. The E2 k replay hardens resume semantics and preserves
  checksums across restarts, and `diagnostic_interventions` resumes from
  partial output by default; re-invoking either must resume or refuse to
  overwrite, never silently restart.
- After any interruption, re-run the same command with the same `--output`;
  for the staged pipeline, consult the run directory's `current-stage.txt`
  and per-stage `.rc` files to find the restart point, as the paper-scale
  retry did.
- Keep per-sample `exact_id` + `token_sha256` in every JSON so disjointness is
  provable after the fact.
- Retain in git only compact JSON/MD summaries under `results/` (mirroring
  existing reports); large captures, mappers, and shards stay on NVMe + NFS.
- Record the launch commit hash in each artifact; if code changes mid-phase,
  restart the affected experiment rather than mixing schema versions.

## 11. Fail-fast summary

```mermaid
flowchart TD
    E0[E0 reuse/re-baseline] --> E1[E1 corrected-metric audit]
    E1 --> E2[E2 fresh-disjoint all-k replay]
    E2 --> E3[E3 oracle K/V/KV interventions]
    E3 -->|localized >=80% recovery, small layer set| B[8B anchor/partial recompute]
    E3 -->|diffuse| C[8C fit hygiene -> data -> richer maps]
    E2 -->|clear k* and E3 not localized| A[8A selected-k final validation]
    A --> E5[E5 gates + latency]
    B --> E5
    C --> E5
```

Stop conditions: if E1 shows the corrected metrics already clear the honest
quality picture at some existing k (unlikely given the 65% top-1), skip to 8A.
If E3 is diffuse **and** 8C step 1-2 both fail to improve `multistep_kl`
beyond one standard error, declare a negative phase result for linear-family
mapping on this pair and write the closing report; the transcript-fallback
production boundary from the POC runbook remains the shipping answer.
