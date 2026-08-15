# Cross-Model KV-Cache Transfer: Experiment Synthesis and Staged Roadmap

> **Status:** Ready for review
> **Paper track:** Heo et al., arXiv:2608.03893
> **Product context:** TrustRouter

## Context

### Goal

Create a method to transfer KV caches between models, allowing a conversation handoff at a turn boundary without paying the target model's full prefill cost.

The repository holds approximately 62 commits and 15 experiment campaigns, ranging from toy NumPy models to Qwen3-0.6B → 1.7B and Qwen3-1.7B → 4B experiments on H100s. The originally frozen hidden-anchor protocol has now also been run on H100s and rejected for the 1.7B → 4B pair.

This document synthesizes the experiments, identifies exploitable findings, and proposes a staged roadmap.

### User decisions

- Use a staged roadmap.
- Maintain both quality tracks:
  - strict trajectory gate
  - judged response-quality track
- Assume 2–4 H100s are available.
- Test a sibling or fine-tune pair first, then return to cross-scale transfer.

## Evidence Review Update: 15 August 2026

The supplied roadmap was written before the hidden-anchor experiment completed. The current branch contains an authoritative H100 result and independent recheck, so Phase 2 is no longer proposed work.

### Material new result

| Confirmation metric | Mapped KV baseline | Exact-boundary oracle | Learned hidden anchor | Gate |
|---|---:|---:|---:|---:|
| Forced 32-step KL | 0.5970 | 0.0651 | 1.2566 | diagnostic |
| KL-gap recovery | 0.0000 | 0.8910 | −1.5939 | ≥ 0.8000 |
| Next-token top-1 | 0.6875 | 0.9375 | 0.4792 | ≥ 0.8000 |
| Top-1 Wilson 95% lower bound | n/a | n/a | 0.3447 | ≥ 0.7500 |
| Continuation PPL ratio | 1.2255 | 1.0407 | 1.2058 | ≤ 1.2500 |
| Mean exact rollout prefix, 32 tokens | 2.3542 | 10.5625 | 0.8958 | diagnostic |

The exact boundary-12 hidden-state oracle worked, but the learned static ridge bridge made KL and rollout fidelity worse than mapped KV alone despite approximately 0.990 held-out hidden-state cosine. This cleanly identifies the learned bridge as the failure point. It also shows that representation cosine is not an adequate bridge-selection objective.

Oracle feasibility declined with later boundaries: 0.8134 recovery at boundary 12, 0.6977 at boundary 18, and 0.4924 at boundary 24. Only boundary 12 passed the frozen 0.80 oracle-feasibility rule, and its theoretical target-layer speedup ceiling is only 1.5×. The instrumented implementation measured 0.165× on H100, though that path was explicitly unoptimized and is not a production latency result.

### Roadmap consequence

1. **Mark Phase 2 complete and rejected.** Do not rerun the same static hidden ridge bridge or consume the reserved final test slice.
2. **Keep the sibling-pair experiment as the lead GPU campaign.** It remains the cleanest test of whether architectural alignment changes the ceiling.
3. **Move context-conditioned, rollout-aware bridge training ahead of banded recompute.** The exact-hidden oracle passes while the learned bridge fails, directly motivating a better bridge objective and architecture.
4. **Treat position-band work as a separately pre-registered diagnostic, not an automatic economics rescue.** Full exact-hidden suffix recompute already fails the oracle gate at boundaries 18 and 24. A cheaper banded intervention must establish its own causal upper bound before implementation work is justified.
5. **Finish the judged-quality track, but do not infer its answer yet.** A local blind Qwen3-4B judge run is being prepared in `results/local-rollout-judge-20260815T024900Z/`; only input and model-copy artifacts exist at review time, not a completed judgment report.

### Evidence authority

- `docs/kv-transfer-h100-results.md`, especially “Test a learned hidden anchor plus real target suffix recomputation”
- `configs/kv-transfer/qwen3-1p7b-to-4b-anchor-recompute-protocol.json`
- Authoritative audit named by the results document: `diagnostics/e6-hidden-anchor-audit.json`, SHA-256 `e90a2fa69b41460d29ad354de82d22001a51e52a0c7c0d8fb142738f8e056f51`
- Independent recheck named by the results document: `diagnostics/e6-hidden-anchor-independent-recheck.json`, SHA-256 `0c7d2c3753a8220c096b34be044013279e5e65ef0d5cf408bcc233dc125e48f7`

## Part 1: What the Experiments Established

| Campaign | Verdict | Key results |
|---|---|---|
| Toy four-layer model with shared embedding and layer 0, α-perturbed | Mapping works, but the ceiling is representational | Top-1 improved from 79% to 98% at α = 0.12. Affine-irreducible hidden residual was approximately 8–12%. Exact-boundary recompute reached 100% top-1 across 480 cases and 10 seeds. |
| Qwen3-0.6B → 1.7B on H100 | **NO-GO** | Best result at k = 1: top-1 61% against an 80% gate, PPL ratio 1.14 passed, and retention 0.851 passed. Direct injection reached 2%. Reinjection control reached 99–100%. |
| Forced k = 4 with FP32 and λ = 0.01 | Invalid run due to solver blowup | Seven value maps had R² < 0, with a worst value of −378,306 and ‖W‖ = 1.75e7, at 3.1 samples per feature. FP64 at the same λ reached R² = 0.688. Top-1 remained 0.60–0.62 across all k, λ, and precision variants. |
| Adaptive per-layer k | k = 1 selected for all 28 layers | Rank is not the lever. |
| Qwen3-1.7B → 4B paper-scale experiment and E1–E6 diagnostics on 2×H100, pre-registered | **NO-GO** for static linear maps | At k = 24, top-1 was 0.650 with CI [0.56, 0.74], retention was 0.9123, and PPL ratio was 1.2384. Free rollouts diverged after 2.45 of 128 tokens. E3 found diffuse damage: the best single layer recovered no more than 24.5% of KL, and 24 of 36 layers were required for 80% recovery. The conditioning and more-data variants both failed their frozen promotion thresholds. The inferred root cause is context-dependent nonlinear representation mismatch accumulating across upper target layers. |
| Hidden-anchor protocol v2 | **RUN AND REJECTED** for 1.7B → 4B | The boundary-12 exact-hidden oracle recovered 0.8910 of the KL gap and reached 0.9375 top-1. The learned bridge produced −1.5939 mean per-sample gap recovery, 0.4792 top-1, and a 0.8958-token rollout prefix. It passed only the PPL-ratio gate. |

### Settled findings to carry forward

1. **KV is lossy. The residual-stream hidden state is the restartable currency.** This was the key amendment from forced protocol v1 to v2.
2. **One-token metrics are insufficient.** Top-1, PPL, and retention can nearly pass while free decoding collapses after roughly 2.5 tokens. Future gates must include oracle-forced multistep KL, specifically KL32, and rollout survival.
3. **Keys are more linearly predictable than values.** Best R² was 0.55 for K versus 0.42 for V on the small pair, and 0.42 versus 0.21 on the large pair. Every solver explosion occurred in V maps. A single-layer V oracle splice recovered 3.4× more than a K splice.
4. **Fit hygiene is settled.** Use standardized FP64 ridge, scale-relative λ, Cholesky, Woodbury dual, joint-map R² gates, and ‖W‖ guards. The probe-finiteness gate alone did not catch the original blowup.
5. **The infrastructure is clean and reproducible.** Reinjection KL was 0.00056. Sample manifests were byte-identical across k-variant runs. Data and model revisions are pinned. The work uses a pre-registration house style.
6. **Test-data reserves require care.** WikiText test chunks 100–143 remain unused. Validation was exhausted through chunk 127, so new diagnostics need either a pre-verified fresh region or a declared move to WikiText-103.
7. **Production latency and speedup have not been measured for a passing method.** Existing baseline 1e12 values are sentinels because fail-fast quality gating prevented the public latency stage. Hidden-anchor produced diagnostic stage timings and an unoptimized 0.165× result, but no accepted method exists. The accounting convention for whether source prefill is sunk also remains unpinned.
8. **Known footguns:**
   - `stage0` in every real run is the identical toy probe.
   - The `k=1` baseline manifest retains `transfer.k=4`.
   - `fit/mapper-k24.safetensors` was retained in the authoritative run environment long enough for the independent recheck to verify its digest, but it is absent from this checkout. A local reproduction therefore requires regeneration through the deterministic `prepare` phase; the authoritative hidden-anchor decision is already recorded and should not be rerun as new evidence.

## Part 2: Exploitable Findings, Ranked

### 1. Retention and fidelity are decoupled

Mapped caches preserve task performance, with 0.91 retention and a passing PPL ratio, while failing trajectory matching throughout the model. For turn-boundary handoff, judged response quality may be the relevant product bar and may already pass.

**Immediate zero-GPU action:** finish the in-progress offline LLM-judge pairwise comparison on the stored 128-token rollout IDs in `results/`.

### 2. Reuse and recompute form a spectrum

The toy experiment reached 100% with exact-boundary recompute. The completed hidden-anchor experiment operationalized this idea for real models. Its `operational_causal_ceiling` arm separated two failure modes:

- mapped lower KV is too damaged
- the hidden bridge is too weak

For 1.7B → 4B, the ceiling passed only at boundary 12 and the learned bridge failed badly. The next follow-up is therefore a context-conditioned, rollout-aware bridge, not another static ridge fit. The sweep also produced CUDA-synchronized stage timings, but its 0.165× H100 result came from an unoptimized path and is diagnostic rather than a production benchmark.

### 3. The sibling regime is untested

Both real pairs changed width and depth. The toy α-sweep predicts near-pass behavior at small drift, reaching 96.9% at α = 0.05.

Same-dimension candidates such as Qwen3-4B ↔ Qwen3-4B-Instruct-2507 or Thinking-2507 require mostly configuration work plus model-ID and layer-count registry updates. They resemble a useful product feature: switching between instruct and thinking modes mid-conversation. They are the highest-probability first GO.

Direct injection should also be retested in this regime because, at small drift, it bounds how much the learned mapping contributes.

### 4. Position has not been studied

E3 localized damage over layers and K versus V, but not token positions. If damage concentrates in attention sinks and the recent window, banded upper-layer recompute could cost O(w·n) instead of O(n²).

The supplied planning estimate projects an upper-suffix cost reduction from 66.7% to 4–6% of target prefill and a resulting **8–9× speedup at 8K**, compared with the approximately 1.5× full-anchor ceiling. This is an unvalidated analytic projection, not an observed result, and it does not override the current unoptimized hidden-anchor measurement of 0.165×.

This appears to require only a small extension of the existing intervention infrastructure, but the 8–9× figure is a planning projection rather than a measured result. Because full exact-hidden suffix recompute missed the oracle threshold at boundaries 18 and 24, position-band localization now needs a prospective causal-feasibility gate before the banded execution path is built.

### 5. Economics must be pinned

The frozen protocol's **layer-only theoretical ceilings** are 1.5× at boundary 12, 2.0× at boundary 18, and 3.0× at boundary 24. The supplied pre-run planning model reduced these to approximately 1.37×, 1.77×, and 2.5× after map overheads. Those adjusted values are projections, not measurements.

The only hidden-anchor timing now recorded is 0.165× at boundary 12 on an explicitly unoptimized H100 path. It is useful as an implementation warning, but not as a production acceptance benchmark. The repository economics calculator models Qwen3-14B → 32B using paper latency anchors, so it is not direct evidence for the 1.7B → 4B or sibling pairs. If source prefill is not considered sunk, the supplied planning model says no option passes. Report both sunk and non-sunk accounting, use sunk accounting as the primary convention, and require a measured end-to-end result before making a speedup claim.

### 6. The training objective is mismatched to behavior

Current maps minimize cache MSE, while the behavior gate is KL32. The mapping path is differentiable end-to-end through de-RoPE rotations and matrix multiplications. Captured source caches can be reused as training inputs.

Rollout-aware fine-tuning has not been attempted. Start with the smallest parameter set, the 2048×2560 hidden bridge, and pre-register an E4-style minimum improvement threshold to avoid tuning without a falsifiable decision rule.

### 7. Treat K/V asymmetry as a design principle

Keep K linear because de-RoPE places it in a near-linear space. Spend model capacity or recomputation budget on V through higher-rank maps, nonlinear residuals, or recomputation. This principle should be integrated into hidden-anchor and banded experiments rather than run as a separate campaign.

### 8. Read out unexplained layer anomalies from existing or planned grids

- Layer 3 is uniquely poor for 0.6B → 1.7B and appears conditioning-sensitive.
- Layers 29, 31, 32, and 33 collapse for 1.7B → 4B, near the region where 28 → 36 fractional depth alignment is most strained.

Use the band × layer grid to test depth-warping explanations without creating a separate experiment.

### 9. Reuse the experimental discipline

Carry forward:

- pre-registration
- frozen decision rules
- reserved test slices
- shuffled and random-band negative controls
- bootstrap confidence intervals
- gap-recovery denominator guards

A near-zero gap-recovery denominator means the boundary is above the damage stack. Treat that as a result rather than an error.

## Part 3: Staged Roadmap

### Hardware plan

Each track fits on one H100-80GB. The doctor gate requires at least 45 GB, while combined Qwen3-1.7B and Qwen3-4B BF16 weights occupy approximately 11.5 GB.

- **2 GPUs:** run the sibling experiment and a prospectively frozen context-conditioned bridge pilot in parallel.
- **3rd and 4th GPUs:** use only for pre-registered position-band diagnostics or fine-tuning sweeps that clear their pilot gates.

### Phase 0: Zero-GPU preparation

1. Finish the in-progress offline LLM-judge pass over stored rollout token IDs in:
   - `results/kv-transfer/...eval100.../`
   - H100 report arms
2. Use the result as the baseline for the lossy-handoff quality track.
3. Pin speedup accounting:
   - report both sunk and non-sunk accounting
   - use sunk accounting as the primary economics convention
4. Create sibling configuration files:
   - copy `configs/kv-transfer/qwen3-1p7b-to-4b-diagnostics.yaml`
   - create `qwen3-4b-to-4b-instruct-2507.yaml`
   - optionally add thinking ↔ instruct
   - verify Hugging Face checkpoint names and revisions
   - add 36-layer entries to `pipeline._QWEN3_LAYER_COUNTS` for every 4B variant
5. Pre-verify a new WikiText region strictly after the 64 train chunks consumed by hidden-anchor pilot and confirmation, with token hashes disjoint from all prior artifacts, or declare a WikiText-103 deviation.
6. Run:

   ```bash
   uv run --project research/kv-transfer --locked python -m pytest research/tests/
   uv run --project research/kv-transfer --locked python -m ruff check research/
   ```

### Phase 1: Lead with a sibling-pair run

**Estimated cost:** 0.5–1 GPU-day.
**Engineering scope:** configuration only.

Run:

```bash
CONFIG=configs/kv-transfer/qwen3-4b-to-4b-instruct-2507.yaml
export KV_DIAGNOSTIC_CONFIG="$CONFIG"
export PYTHONPATH="$PWD/research${PYTHONPATH:+:$PYTHONPATH}"

# prepare already runs doctor, stage0, smoke, controls, capture, fit, and evaluate
research/kv-transfer/run_diagnostic_phase.sh "$RUN_DIR" prepare

# Run these only after the quality decision permits them.
uv run --project research/kv-transfer --locked python \
  -m router.research.real_kv_transfer \
  --config "$CONFIG" --run-dir "$RUN_DIR" --json latency
uv run --project research/kv-transfer --locked python \
  -m router.research.real_kv_transfer \
  --config "$CONFIG" --run-dir "$RUN_DIR" --json report
```

The diagnostic shell runner accepts `prepare`, `replay`, `interventions`, `report`, or `all`; it does not accept `evaluate` or `latency` as shell phases.

The direct-injection arm is included by default.

#### Decision

Use the standard gates:

- top-1 ≥ 0.80
- PPL ratio ≤ 1.25
- retention ≥ 0.80

A **GO** unlocks the previously unexercised latency stage and a first potentially shippable capability.

A **NO-GO** with equal dimensions implies that the 0.60–0.65 ceiling is driven by model divergence rather than shape mismatch. That result raises Phase 4 priority and limits expectations for all static linear maps.

Report the judged-quality result from Phase 0 alongside the strict gates.

### Phase 2: Hidden-anchor protocol, completed and rejected

**Pair:** Qwen3-1.7B → 4B
**Status:** Complete. Do not repeat as a new campaign.

#### Observed branch

- Boundary-12 exact-hidden ceiling passed: 0.8910 KL-gap recovery and 0.9375 top-1.
- Learned hidden bridge failed: −1.5939 mean per-sample KL-gap recovery and 0.4792 top-1.
- Boundaries 18 and 24 failed the oracle-feasibility rule at 0.6977 and 0.4924 recovery.
- The learned bridge passed only the PPL-ratio gate.
- Conditional final evaluation was correctly skipped, leaving test chunks 100–143 and task evaluations untouched.

#### Reproduction note

The mapper and raw H100 run directory are not stored in this checkout, although the independent recheck verified the retained mapper's digest in the authoritative run environment. A local reproduction must regenerate `fit/mapper-k24.safetensors` with `prepare`. The `sweep` command also requires the explicit artifact argument:

```bash
--hidden-maps "$RUN_DIR/hidden_anchor/hidden-boundary-maps.safetensors"
```

The recorded authoritative audit and independent recheck are the decision authority. Reproduction should verify them, not reopen candidate selection.

### Phase 3: Position-band localization and banded hidden anchor

This is now an optional, separately pre-registered diagnostic. Implement Stage 1 only after the sibling configuration is ready and the context-conditioned bridge protocol is frozen. Do not build Stage 2 speculatively.

#### Stage 1: Oracle position-band localization

**Estimated scope:** 200–350 LoC plus tests.
**Estimated GPU cost:** 2–4 H100-hours.

Add `PositionBandSpec` to:

- `cache_interventions.py`
- `diagnostic_interventions.py`

Run an oracle-splice grid over:

- **Band:** sink4, recent_w, sink4 + recent_w, middle-only, random-n
- **Window:** 32, 64, 128
- **Part:** K, V, KV
- **Scope:** upper_from_12, upper_from_18, upper_from_24, all

Retain boundary KL and true forced-KL32 metrics. Include middle-only complement and random-band controls.

#### Stage 2: Banded recompute

**Estimated scope:** 150–250 LoC.

Implement two-pass banded recompute in `execute_target_suffix_layers`:

1. recompute the sink
2. recompute the recent window over `concat[fresh-sink KV, mapped-middle KV]`

The rectangular-mask path already exists.

Include two arms:

- exact-hidden band recompute to isolate contamination
- mapped-hidden band recompute as the complete method

Pre-register this as protocol v3 before measuring.

#### Promotion rule

Promote only if all conditions hold:

1. Stage-1 sink + recent recovery is at least 0.8 of full top-down-through-12 recovery.
2. Stage 2 retains at least 0.8 of Stage-1 recovery.
3. Projected composed speedup is at least 2× under the pinned accounting.

Otherwise, reject banded recompute for this pair. Boundary-24 full suffix is not a fallback because its exact-hidden oracle recovered only 0.4924 of the gap.

#### Free readouts

- Layer 29–33 anomaly by band × layer
- K/V asymmetry through the `part` dimension

### Phase 4: Rollout-aware fine-tuning

**Estimated scope:** 400–700 LoC.
**Estimated GPU cost:** 1–3 GPU-days.
**Execution:** highest-priority cross-scale follow-up after the sibling run is launched.

Attempt in this order:

1. context-conditioned hidden bridge initialized from the ridge bridge, trained with rollout-aware loss
2. V-only low-rank plus MLP residual on the worst V layers
3. hidden-state-first synthesis: map the residual stream and synthesize KV using the target model's own Wk/Wv, keeping generated KV on-manifold by construction

The third option is the largest rewrite and should be attempted only if the first two show traction.

#### Objective

Optimize forced-KL32 through the frozen target using truncated backpropagation through time. Initialize from ridge artifacts and reuse captured source caches.

#### Pre-registered kill rule

Require both a behavioral floor and a meaningful gain:

- held-out KL32 must beat the mapped-KV baseline, not merely the much worse ridge bridge
- held-out KL32 gap recovery toward the exact-boundary oracle must improve by at least 0.15 over mapped KV, or top-1 must improve by at least 5 percentage points with a non-overlapping confidence interval

If these conditions fail, reject the objective-limited bridge hypothesis. A 0.15 gain relative only to the failed ridge initialization is insufficient because it can remain worse than mapped KV.

### Phase 5: Economics and overlap serving

Run only after a GO.

1. Execute the existing latency stage on the GO arm using sequence lengths 128, 512, 2,048, and 8,192.
2. Publish both speedup accounting conventions.
3. Reconcile measurements against the paper anchors of 67.8 ms map time versus 1,154.8 ms re-prefill at 8K.
4. Prototype overlap serving:
   - draft using the mapped cache
   - recompute suffix or position bands in the background
   - perform one-pass speculative verification
   - swap caches
5. Require measured first-verified-token latency below 0.5× re-prefill TTFT at 8K, at swapped-cache quality.

## Decision Graph

```mermaid
flowchart TD
    P0[Phase 0: memo, judge, metrics, accounting] --> P1[Phase 1: sibling pair]
    P2[Phase 2 complete: exact ceiling passed only at boundary 12; static bridge failed] --> P4[Phase 4: context-conditioned rollout-aware bridge]

    P1 -->|GO| Product[Productize]
    Product --> P5[Phase 5: latency and overlap]
    P1 -->|NO-GO| P4

    P4 -->|No behavioral gain| Reject[Reject learned bridge for this pair]
    P4 -->|Quality improves but economics fail| P3[Phase 3: prospective position-band diagnostic]
    P4 -->|Quality and economics pass| P5

    P3 -->|Causal upper bound fails| RejectBand[Reject banded recompute]
    P3 -->|Promotion rules pass| P5
```

### Near-term budget

- Phase 2 GPU cost is already sunk.
- Budget approximately 0.5–1 GPU-day for the sibling run and 1–3 GPU-days for a gated context-conditioned bridge pilot.
- Add 2–4 H100-hours for position-band Stage 1 only if its protocol is frozen and the bridge branch shows a quality path.
- Reserve approximately one engineering week for the optional banded path rather than starting it immediately.

## Verification

### Before GPU spend

```bash
uv run --project research/kv-transfer --locked python -m pytest research/tests/
uv run --project research/kv-transfer --locked python -m ruff check research/
```

Current collection is 184 tests across `research/tests/`, including 168 in `research/tests/real_kv_transfer/`. The historical acceptance record reported 182 before the offline-judge tests were added. The protocol-loader test must continue to pin the frozen JSON.

### Every run

- staged fail-fast CLI: doctor → stage0 → smoke → controls → remaining stages
- reinjection control
- shuffled or random negative controls
- bootstrap confidence intervals
- sample-manifest hashing
- reserved test slice untouched until confirmation passes

### New position-band diagnostic

Verify with an “exact everything” equivalence control modeled on `exact_suffix_control`. Validate banded-recompute masks against the existing tiny-decoder exact-equivalence test pattern.

### Judged-quality track

Pin the judge model and prompt. Report judged quality alongside strict trajectory gates. Never replace the strict gates silently.

## Critical Files

| File | Role |
|---|---|
| `configs/kv-transfer/qwen3-1p7b-to-4b-anchor-recompute-protocol.json` | Frozen hidden-anchor protocol and template for the banded v3 amendment |
| `research/router/research/real_kv_transfer/hidden_anchor.py` | `capture-fit` and `sweep` entry points; `execute_target_suffix_layers` is the banded-recompute reuse surface |
| `research/router/research/real_kv_transfer/cache_interventions.py` | Cache splice primitives to extend with `PositionBandSpec` |
| `research/router/research/real_kv_transfer/diagnostic_interventions.py` | Diagnostic intervention primitives to extend with `PositionBandSpec` |
| `research/kv-transfer/run_diagnostic_phase.sh` | `prepare` phase that regenerates `fit/mapper-k24.safetensors` |
| `research/router/research/real_kv_transfer/mapper.py` | Mapping implementation and differentiable map path |
| `research/router/research/real_kv_transfer/ridge.py` | Fit hygiene and ridge solver |
| `research/router/research/real_kv_transfer/evaluate.py` | Evaluation metrics |
| `research/router/research/real_kv_transfer/pipeline.py` | Pipeline and layer-count registry |
| `research/router/research/real_kv_transfer/compatibility.py` | Model compatibility checks |
| `configs/kv-transfer/qwen3-1p7b-to-4b-diagnostics.yaml` | Template for sibling-pair configuration |
