# Qwen3 8B to 1.7B audio-data distillation report

Run date: 2026-10-27  
Selection policy: validation-only; frozen test metrics were not used to choose an adapter  
Remote run root: `/home/ubuntu/qwen_audio_distill_20261027`  
Local result root: `results/qwen3-8b-to-1p7b-audio-distill-20261027`

## Interpretation choices

The request left several implementation choices unspecified. The campaign made these explicit assumptions:

- "Q smaller" means pinned `Qwen/Qwen3-1.7B`, chosen over 0.6B as the smallest cached target with enough capacity for the requested OOD behavior.
- "audio model data" means the existing VoiceBench audio-benchmark examples represented as text prompts and references. The available pipeline did not expose waveforms or an audio encoder, so this is behavioral text distillation rather than raw-audio training.
- OOD robustness means both held-out MCQ subject areas and a held-out QA task family, measured on frozen `ood_subject` and `ood_task` splits.
- Qwen3-8B supplies the MCQ soft targets. QA uses leakage-safe gold rehearsal because the captured 8B QA teacher was only marginally better than the base student and was not reliable enough as the sole target.

If the intended deliverable was a waveform-consuming audio model, this package does not satisfy that interpretation. It is a smaller text model trained on audio-benchmark-derived supervision.

## Final outcome

The final student is a rank-32 LoRA adapter on pinned Qwen3-1.7B. It combines the earlier Qwen3-8B MCQ distillation objective with leakage-safe gold QA rehearsal so the same ungated adapter handles both the trained MCQ family and held-out-task QA.

- rank: 32
- alpha: 64
- learning rate: `5e-5`
- KD weight: `0.4`
- epochs: 2
- effective batch: 32
- micro batch: 4
- completed optimizer steps: 140
- train rows: 2,240, comprising 2,000 MCQ plus 240 QA
- validation rows: 313, comprising 256 MCQ plus 57 QA
- validation MCQ accuracy: **60.94%**
- validation QA exact match: **15.79%**
- validation QA token F1: **30.06%**

No task gate is required. Apply the final adapter to both MCQ and QA inputs.

## Frozen test results

| Arm | Val MCQ | Val QA F1 | ID MCQ | OOD subject MCQ | OOD task QA EM | OOD task QA F1 |
|---|---:|---:|---:|---:|---:|---:|
| Base Qwen3-1.7B | 33.59% | 15.19% | 38.67% | 42.58% | 5.47% | 19.77% |
| Legacy hybrid, raw adapter | 58.59% | 0.18% | 56.25% | 53.13% | 0.00% | 0.27% |
| Legacy hybrid, MCQ-gated | 58.59% | 15.19% | 56.25% | 53.13% | 5.47% | 19.77% |
| **Final mixed-task adapter, ungated** | **60.94%** | **30.06%** | **58.59%** | **53.13%** | **12.89%** | **26.67%** |

Relative to the base student, the final adapter gains:

- **+19.92 percentage points** on held-out in-distribution MCQ
- **+10.55 percentage points** on held-out-subject OOD MCQ
- **+7.42 percentage points** on held-out-task QA exact match
- **+6.90 percentage points** on held-out-task QA token F1

Relative to the prior task-gated deployment, it adds 2.34 points on ID MCQ and improves QA by 7.42 EM points and 6.90 F1 points, while matching its OOD-subject MCQ accuracy.

All three frozen test splits contain 256 examples. The final adapter produced a 0% invalid rate on each split.

## Validation-only selection

The mixed-task policy was fixed before candidate results:

1. require MCQ validation accuracy of at least 56%
2. among eligible arms, maximize QA validation token F1
3. break ties using MCQ validation accuracy

The first mixed-task wave swept QA replay ratios 1, 2, and 4 and learning rates from `2e-5` to `1e-4` across eight H100s. `mixed-r1-lr5e5` won with 60.94% MCQ and 30.06% QA F1.

A second eight-arm refinement searched nearby learning rates, one to three epochs, and continued training. None beat the incumbent on the same predeclared validation rule, so the first-wave winner remained final. `selection-mixed-wave1.json`, `selection-mixed-wave2.json`, and `selection-final.json` preserve the decision trail.

The mixed winner was opened on frozen tests only after its first-wave validation selection. The later refinement used validation metrics only and did not replace it.

## Leakage-safe QA rehearsal

The original `ood_task` split contains 256 SD-QA examples and remained frozen. From the remaining SD-QA pool, the campaign built:

- 240 QA training examples
- 57 QA validation examples
- 0 overlapping stable IDs with frozen `ood_task`
- 0 overlapping normalized prompt hashes with frozen `ood_task`

QA rehearsal SHA-256: `23b8ad00d2643e2a76a189168e6c2b55c018652023a3cea35a7e20fbecfd8c2b`  
Final mixed input SHA-256: `a5125d7d75964d5d682d2bea66cd78edbe00ea8268987ce3817a445046a7214f`

The final arm warm-started from the validation-selected MCQ adapter, then rehearsed every QA train example once alongside the 2,000 MCQ train rows. Higher QA replay ratios reduced the validation balance and were not selected.

## Why the concise teacher formulation mattered

The first Qwen3-8B capture generated up to 64 rationale tokens. Explicit answer parsing on validation yielded 53.91% accuracy and often failed to recover a clean answer from solve-first generations.

The second capture conditioned Qwen3-8B with an assistant-side `Answer:` prefix and normalized logits only across the four option-letter tokens. Its validation accuracy was **70.70%**:

- direct next-letter scoring: 42.19%
- `Answer:`-prefixed option scoring: **70.70%**
- `The correct answer is:`-prefixed option scoring: 67.97%

The MCQ objective uses the gold answer token for cross entropy and the `Answer:`-prefixed Qwen3-8B four-option distribution for KD. The QA rehearsal uses gold concise answers because the captured 8B QA teacher was not reliable enough to serve as the sole target.

## Data and scope

The deterministic VoiceBench-derived primary manifest contains 3,024 examples:

- `train`: 2,000 MCQ
- `val`: 256 MCQ
- `id_test`: 256 MCQ
- `ood_subject`: 256 held-out MMSU law and health MCQ examples
- `ood_task`: 256 held-out SD-QA examples

The training rows are derived from audio benchmark data but are consumed as text prompts. This campaign does **not** train a raw-audio encoder and the packaged student does not accept waveform input. It distills reasoning and answer behavior on audio-benchmark-derived supervision into a smaller text model.

## Reproducibility pins

| Role | Model | Revision |
|---|---|---|
| Teacher | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Student | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |

Transformers: `4.57.3`  
Original teacher capture SHA-256: `c47a42e120e810925bfaa13ce62790386d08d70426ee0bc0b086a0589aef08ef`  
Original hybrid MCQ input SHA-256: `bbf5b8ce0cd061bb89fcecdb833628f350a93bc7a138d79c4038c5d7d32ae565`

## Artifacts

Final adapter:

```text
results/qwen3-8b-to-1p7b-audio-distill-20261027/best_adapter/adapter.safetensors
```

- size: 139,503,664 bytes
- SHA-256: `49f01544ad17d8245da165f9f7bff6de1c3f51a744c10a6e1e6c79ac28bbec2b`
- provenance SHA-256: `63fb19ce406b236dd4712df0a63329abbdc72cc8118f5e86cee84ff16ddf6dda`

The prior MCQ-only adapter is preserved at `legacy_mcq_adapter/` with SHA-256 `a0052f53ac26c1f492c15635071da3521876ec3c530a6b60291f314081e48f9d`.

Metric summaries are under `metrics/`. Leakage and replay manifests are under `manifests/`.

The exact local adapter binary was uploaded into a clean remote package directory and loaded through the documented evaluator. It reproduced all recorded metrics exactly: 60.94% mixed-validation MCQ, 30.06% mixed-validation QA F1, 58.59% ID MCQ, 53.13% OOD-subject MCQ, and 26.67% OOD-task QA F1. Evidence is in `metrics/package-acceptance.json`.

## Inference and evaluation

```bash
python -m kvt.audio_distill_eval \
  --teacher-jsonl /path/to/teacher-letter-merged.jsonl \
  --adapter-dir results/qwen3-8b-to-1p7b-audio-distill-20261027/best_adapter \
  --split id_test \
  --split ood_subject \
  --split ood_task \
  --max-new-tokens 64 \
  --mcq-max-new-tokens 8 \
  --device cuda:0 \
  --output-jsonl /path/to/items.jsonl \
  --summary-json /path/to/summary.json
```

## Validation performed

- focused H100 suite after mixed-task code changes: 20 passed, 4 subtests passed
- real H100 smoke train, adapter load, generation, serialization, and resume checks
- six-arm verbose-teacher wave
- six-arm concise-teacher and gold wave
- five-arm hybrid sweep
- five-arm focused hybrid refinement
- eight-arm mixed-task replay sweep
- eight-arm mixed-task local refinement
- validation-frozen parallel ID and OOD evaluation
- clean-directory reload of the packaged local adapter with exact validation and frozen-test metric reproduction

Campaign implementation commits:

- `5e991adc` audio-distill: add Qwen3 OOD campaign
- `943ca935` audio-distill: fix verbose MCQ scoring
- `0beae84b` audio-distill: prefer explicit teacher answers
- `24f3f2de` audio-distill: add concise letter teacher
- `296a2261` audio-distill: gate adapters by task
- `b9a3eb8f` audio-distill: record final OOD results
- `c11f00d5` audio-distill: support mixed-task iteration
