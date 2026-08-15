# Qwen3-4B sibling KV-transfer H100 campaign

## Status

**State:** preflight and protocol freeze, before model measurement
**Started:** 2026-08-15 UTC
**Hardware:** 2× NVIDIA H100 80GB on the previously used host
**Frozen protocol:** `configs/kv-transfer/qwen3-4b-instruct-thinking-sibling-protocol.json`

This document is the durable intermediate-results ledger. It is updated only from preserved stage artifacts and does not promote partial observations into final claims.

## Fundamental isolation

The prior real-model pairs changed model width and depth. This campaign removes those confounds by testing the official Qwen3-4B Instruct-2507 and Thinking-2507 siblings in both directions.

The two checkpoints have identical:

- architecture: `Qwen3ForCausalLM`
- hidden width: 2,560
- decoder layers: 36
- query heads: 32
- KV heads: 8
- head dimension: 128
- RoPE theta: 5,000,000
- maximum context: 262,144
- `tokenizer.json`, `vocab.json`, and `merges.txt` artifact identities

Their chat templates differ. The experiment uses already-rendered raw token sequences, so the protocol permits that mismatch only when the core raw-tokenizer artifacts and probe token IDs are identical. The compatibility waiver is recorded in the smoke artifact. A product implementation would need to pin canonical history token IDs before switching models.

The original candidate second arm, Qwen3-4B → Qwen3-4B-Instruct-2507, was removed before measurement because the models use different RoPE theta and context limits. Bidirectional Instruct ↔ Thinking is the cleaner causal test.

## Frozen arms

| Arm | GPU | Source | Target | Config |
|---|---:|---|---|---|
| Instruct → Thinking | 0 | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f` | `Qwen/Qwen3-4B-Thinking-2507@768f209d` | `qwen3-4b-instruct-2507-to-thinking-2507.yaml` |
| Thinking → Instruct | 1 | `Qwen/Qwen3-4B-Thinking-2507@768f209d` | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f` | `qwen3-4b-thinking-2507-to-instruct-2507.yaml` |

Each arm evaluates oracle target prefill, exact target-cache reinjection, unmapped direct source-cache injection, and mapped transfer.

## Frozen fit and evaluation

- Standardized FP64 ridge, λ = 1.0
- k candidates: 1, 2, 4, 8
- Primary hypothesis: k = 1 exact same-layer alignment
- 500 FineWeb-edu fit prompts, 100 held-out selection prompts
- Fresh WikiText-103 validation chunks starting at offset 0. This pre-measurement
  amendment was necessary because test offset 512 has no complete chunks and every
  feasible 100-chunk test window overlaps retained manifests.
- 100 next-token/PPL/rollout samples, 128-token free rollouts
- 28-sample forced replay at steps 1, 8, and 32, using every complete
  validation chunk left after the 100-sample primary evaluation
- HellaSwag and PIQA retention reported alongside trajectory fidelity
- Latency runs only after the strict trajectory gate passes
- Blind judged-quality track reported separately and never substituted for the strict gate
- Judged-quality corpus is reconstructed from hash-verified prompt chunks and retained
  rollout IDs by `rollout_corpus.py`; the pinned Qwen3-4B judge runs on a released H100

## Preflight observations

| Check | Result |
|---|---|
| H100 availability | Both GPUs free, approximately 81GB free each |
| Disk | Approximately 5.1TB free |
| Locked CUDA environment | Python 3.12.13, PyTorch 2.9.1+cu128, Transformers 4.57.3 |
| Prior remote repository | Preserved and untouched because it has uncommitted hidden-anchor work |
| Deployment plan | Fresh clone from the frozen local commit |
| Model snapshots | Prefetched at both pinned revisions before launch; evidence is preserved in `/home/ubuntu/kv-runs/sibling-20260815T052800Z/prefetch.log` |
| Fresh evaluation slice | WikiText-103 validation offset 0 supplies 100 unique 2,048-token chunks; intersection with 700 retained hashes = 0; aggregate hash `b047071269a29f77…` |

For a fresh host, reproduce the prefetch before either local-only arm:

```bash
research/kv-transfer/.venv/bin/python research/kv-transfer/prefetch_sibling_models.py \
  --output /path/to/campaign/prefetch.json
```

## Intermediate stage ledger

| Arm | Stage | Status | Key observation | Artifact |
|---|---|---|---|---|
| Instruct → Thinking | preflight | passed | Frozen data hash verification complete; awaiting deployment | `configs/kv-transfer/qwen3-4b-instruct-thinking-freshness.json` |
| Thinking → Instruct | preflight | passed | Same raw-token evaluation manifest shared across both directions | `configs/kv-transfer/qwen3-4b-instruct-thinking-freshness.json` |
| Both directions, attempt 1 | doctor + stage0 | passed | H100 environment and deterministic toy controls passed | `/home/ubuntu/kv-runs/sibling-20260815T052800Z/*/stages/` |
| Both directions, attempt 1 | smoke | stopped before measurement | Loader still pinned every Qwen3 checkpoint to the base model's 40,960-token context and rejected the verified 2507 value 262,144. No model output was measured. | `/home/ubuntu/kv-runs/sibling-20260815T052800Z/*/logs/stage-ledger.jsonl` |
| Both directions, attempt 2 | preflight | pending | Add checkpoint-specific RoPE/context metadata, revalidate, and deploy a new clean commit/run directory | pending |
| Both directions, attempt 2 | smoke + controls | passed | Exact sibling geometry accepted; chat-template waiver backed by identical raw tokenizer hashes; negative controls passed | `/home/ubuntu/kv-runs/sibling-20260815T053200Z/*/stages/` |
| Both directions, attempt 2 | capture + fit | passed | Exact source layer ranked first for all 36 target layers in both directions; selected k=8 in both arms | `/home/ubuntu/kv-runs/sibling-20260815T053200Z/*/fit/` |
| Both directions, attempt 2 | evaluation | running | 100-sample fresh primary evaluation in progress | `/home/ubuntu/kv-runs/sibling-20260815T053200Z/*/evaluation/progress.json` |
| Both directions, attempt 2 | forced replay amendment | frozen before replay | Validation contains 128 complete chunks; after primary chunks 0–99, exactly 28 disjoint chunks remain. Replay count corrected from infeasible 48 to 28 without changing primary measurement. | `configs/kv-transfer/qwen3-4b-instruct-thinking-sibling-protocol.json` |

## Decision interpretation

- **Both directions pass:** fine-tune siblings share a transferable cache space. Measure latency and prototype the product switch.
- **One direction passes:** specialization is asymmetric. Exploit only the passing switch and inspect the direction-specific layer/value pattern.
- **Direct injection passes and mapping adds no value:** remove mapper overhead and use direct reuse for this family.
- **Both directions fail:** width/depth mismatch was not the dominant barrier. Static transfer fails under fine-tune drift, raising the priority of context-conditioned rollout-aware bridges.
