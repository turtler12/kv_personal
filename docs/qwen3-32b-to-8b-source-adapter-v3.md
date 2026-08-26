# Qwen3 32B → 8B source-conditioned adapter campaign v3

## Status

**Frozen, not launched.** This protocol was created before v3 measurement. The runner has no
implicit campaign command and no default stage. Every GPU-bearing stage requires both an
explicit stage name and `--execute`.

The campaign asks whether information available only in the 32B source cache can improve an
8B decoder over the frozen ridge path and the current mapped-only residual. Teacher KL is
recorded, but promotion is driven by paired downstream prefix behavior and 512-token
stability.

Frozen files:

- Runtime: `configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3.yaml`
- Protocol: `configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-protocol.json`
- Windows: `configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-windows.json`
- Validator: `research/kv-transfer/validate_source_adapter_v3.py`
- Runner: `research/kv-transfer/run_qwen3_32b_to_8b_source_adapter_v3.sh`

No changes to `residual_rollout.py` are part of v3.

## Fixed comparisons

Every selection proxy, kill gate, and final suite uses the same four baselines:

1. `native8`: 8B prefill and decode.
2. `ridge`: 32B prefill, frozen k=2 ridge mapping, 8B decode.
3. `current_mapped_only_residual`: an immutable pre-v3 checkpoint whose digest is frozen at
   preflight.
4. `native32`: 32B prefill and decode.

The candidate is a fifth arm. Negative controls are additional arms, never substitutes for a
fixed baseline. A report is incomplete if a required baseline or paired interval is absent.

## Architecture screen

The reference screen uses rank 16, residual scale 0.3, native anchor 0.05, and no KV warmup.

| ID | Base | Features | Existing kind | Interpretation |
|---|---|---|---|---|
| `source_conditioned_residual` | ridge | `aligned_source_base` | `mlp` | nonlinear correction conditioned on normalized-depth-aligned source and ridge caches |
| `mapper_source_conditioned_residual` | ridge | `mapper_source_base` | `mlp` | nonlinear correction conditioned on mapper-selected source layers and the ridge cache |
| `gated_residual` | ridge | `aligned_source_base` | `gated` | bounded zero-initialized learned gate over an aligned source/ridge trunk |
| `direct_source_conditioned_mapping` | direct | `base` | `mlp` | direct source cache plus a learned nonlinear correction |

The direct arm is conditional. Preflight records `capability.json` and requires source layer
coverage, equal KV-head width, equal head dimension, and the public direct/base path. If those
conditions fail, the arm is recorded unsupported and is not replaced by a look-alike. With the
pinned Qwen pair and current public runner, those static conditions are supported.

## Staged search and successive halving

This is deliberately not a full factorial search.

1. **Architecture:** exactly 4 reference arms at key rank 16 and value rank 16, promote at most 2 after 36 steps.
2. **Rank:** diagonal key/value pairs `{(4,4),(16,16),(64,64)}` only for promoted architectures, at most 6 arms, promote 3 after 60
   steps.
3. **Anchor:** `{0,0.05,0.25}` only for promoted rank configurations, at most 9 arms, promote 2
   after 90 steps. The parent 0.05 result may be reused only when all other settings and the
   window match. Otherwise it is retrained.
4. **Warmup:** `{0,12}` only for promoted anchor configurations, at most 4 arms, promote 2 after
   120 steps.
5. **Scale:** `{0.1,0.3,1}` is evaluation-only for the final two checkpoints, at most 6 arms,
   freeze one winner.

The plan generator refuses a round with the wrong parent promotion artifact or more arms than
the frozen `start_max`.

### Promotion input

`evaluate-round` invokes `V3_ROUND_METRICS_CMD`. That callback must write the normalized JSON
file named by `V3_METRICS_OUTPUT`:

```json
{
  "round": "architecture",
  "rows": [
    {
      "candidate_id": "source_conditioned_residual",
      "configuration": {
        "architecture": "source_conditioned_residual",
        "base_mode": "ridge",
        "feature_mode": "aligned_source_base",
        "residual_kind": "mlp",
        "rank": 16,
        "key_rank": 16,
        "value_rank": 16,
        "residual_scale": 0.3,
        "native_anchor_weight": 0.05,
        "kv_warmup_steps": 0
      },
      "paired": true,
      "paired_case_count": 64,
      "prefix_proxy_delta_vs_current": 0.04,
      "prefix_proxy_delta_ci95": [0.01, 0.07],
      "prefix_gap_recovery": 0.35,
      "stability_512": {
        "finite_fraction": 1.0,
        "loop_rate_delta_vs_native8": 0.0,
        "p95_kl32_vs_native8": 0.2
      },
      "source_teacher_kl": 0.12
    }
  ]
}
```

The prefix proxy is a frozen 4K RULER subset disjoint by sample index and case hash from the 4K kill set and all
final cases. Candidate eligibility requires all finite 512-token rollouts, loop-rate degradation
at most 0.02, p95 KL32 at most 0.5, and paired proxy lower confidence bound at least -0.01.
Ranking starts with the paired proxy lower bound and gap recovery. Teacher KL is the fifth
tie-break, never the primary objective.

The repository's `ruler_recall_runner` can provide candidate/ridge/native8 retrieval and
corruption rows. The v3 callback must also merge the separately frozen current-residual and
native32 rows under identical case IDs. It must not pretend the existing runner emits those
extra baselines in one invocation.

## Leakage controls

The windows file freezes seven nonoverlapping FineWeb-Edu offset ranges above all prior v2
ranges. Each round receives a new training/validation range. For each of the four existing
RULER tasks, selection uses sample indices 0–5 at 4K, the kill gate uses 6–11 at 4K, and final
uses 12–19 at both 4K and 16K. Their case hashes are frozen separately. The LongBench, legal,
and corruption cases remain separate final-only roles.

Before training, provide all historical mapper and residual manifests:

```bash
export V3_PRIOR_MANIFESTS=/runs/ridge/sample_manifest.json:/runs/v2-a/sample_manifest.json:/runs/v2-b/sample_manifest.json
```

The first generated manifest for a numeric window is verified against every prior manifest and
then atomically frozen. Every later arm must match its train and validation token hashes in
exact order. Any row ID, normalized-content hash, or token-hash overlap stops the campaign.
Missing prior manifests also stop it.

## 4K kill gate and final evaluation

After the scale winner is immutable, a previously untouched 4K RULER set is opened. All of the
following must pass:

- candidate answer-atom F1 ≥ 0.60;
- lower paired 95% bound versus native8 ≥ -0.02;
- lower paired 95% bound versus the current mapped-only residual ≥ 0;
- missing-atom rate ≤ 0.25;
- shuffled-cache and no-context F1 ≤ 0.20;
- all outputs finite.

Failure writes `kill4k/FAILED` and leaves final cases closed. Passing permits exactly one final
opening containing:

- RULER at 4K and 16K;
- LongBench v2 document and multihop families;
- long-document legal QA with answer and citation metrics;
- 512 generated-token stability;
- correct-cache versus no-context, position-shuffle, layer-corruption, and head-corruption
  causal controls.

All effects use case-paired 10,000-resample bootstrap 95% intervals. Correct cache must beat
every corruption with a lower interval bound above zero.

The existing LongBench case file is not directly eligible: 34 of 60 cases exceed 32K and 24
exceed the pinned 40,960-token limit, and THUDM data is not in the isolated offline cache. An
eligible document/multihop hash manifest and cache must be frozen before that stage. There is
also no repository-native legal QA or residual 512-token free-generation runner that meets this
contract. These later stages are planned blockers and refuse to run without all five explicit
callbacks rather than silently dropping a suite. Architecture training does not depend on them.

## Durable operation

From the repository root:

```bash
RUNNER=research/kv-transfer/run_qwen3_32b_to_8b_source_adapter_v3.sh

# CPU-only checks. These never launch training.
$RUNNER static
$RUNNER plan architecture
$RUNNER status

# Required immutable inputs on the H100 host.
export V3_MAPPER=/runs/frozen/qwen3-32b-to-8b-20260825T212500Z-amended002/fit/mapper-k2.safetensors
export V3_PRIOR_MANIFESTS=/runs/ridge/manifest.json:/runs/v2-a/manifest.json:/runs/v2-b/manifest.json
$RUNNER preflight
$RUNNER freeze

# The immutable current residual is needed before selection access, not training.
export V3_CURRENT_RESIDUAL=/runs/v2/current-mapped-only.pt
export V3_CURRENT_RESIDUAL_SHA256=<64-hex-digest>

# Every GPU action is separate and explicit.
$RUNNER run-round architecture --execute
export V3_ROUND_METRICS_CMD='/opt/campaign/evaluate_v3_round.sh'
$RUNNER evaluate-round architecture --execute
$RUNNER select-round architecture
$RUNNER run-round rank --execute
```

Repeat evaluate/select before the next round. `--resume` permits a reviewed partial training arm
to continue. Completed arms are skipped. A GPU-pair lock prevents concurrent stages, atomic
markers distinguish complete work, and `stage-ledger.jsonl` is fsynced after lifecycle events.

The scale round creates immutable checkpoint references and does not retrain. Then:

```bash
$RUNNER run-round scale --execute
$RUNNER evaluate-round scale --execute
$RUNNER select-round scale

export V3_KILL4K_CMD='/opt/campaign/evaluate_v3_kill4k.sh'
$RUNNER kill4k --execute

export V3_FINAL_RULER_CMD='/opt/campaign/final_ruler.sh'
export V3_FINAL_LONGBENCH_CMD='/opt/campaign/final_longbench.sh'
export V3_LEGAL_QA_CMD='/opt/campaign/final_legal_qa.sh'
export V3_FINAL_STABILITY_CMD='/opt/campaign/final_stability.sh'
export V3_CORRUPTION_CMD='/opt/campaign/final_corruptions.sh'
$RUNNER final --execute
```

Callbacks receive campaign paths through exported `V3_*` variables. They must be noninteractive,
resume-safe, and write to the exact output paths. The final stage is single-use. If interrupted
after `.opened`, inspect and resume the callback outputs directly rather than reopening cases.

## Budget and stop rules

The hard cap is 24 wall-clock hours on two H100s, 48 reserved H100-hours, or $168 at $3.50 per
H100-hour. Stage allocations sum to 24 hours. The runner checks the global elapsed cap before
each arm and stage. Operators must also stop a currently running arm before its stage allocation
would be exceeded.

Stop immediately for any digest or token mismatch, missing baseline, sample overlap, non-finite
value, failed control, batch-size-one OOM, insufficient promotable candidates, failed 4K gate,
or budget cap. Changes after measurement require a dated amendment created before more GPU work.
