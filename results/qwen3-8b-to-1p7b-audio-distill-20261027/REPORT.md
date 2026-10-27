# Qwen3 8B to 1.7B audio-data distillation report

Run date: 2026-10-27  
Selection policy: validation-only, frozen before opening `id_test`, `ood_subject`, or `ood_task` summaries  
Remote run root: `/home/ubuntu/qwen_audio_distill_20261027`  
Local result root: `results/qwen3-8b-to-1p7b-audio-distill-20261027`

## Outcome

The selected student is a rank-32 LoRA adapter on pinned Qwen3-1.7B. It combines gold-label cross entropy with the pinned Qwen3-8B teacher's four-option soft distribution:

- rank: 32
- alpha: 64
- learning rate: `4e-4`
- KD weight: `0.4`
- epochs: 3
- effective batch: 32
- micro batch: 4
- completed optimizer steps: 188
- validation MCQ accuracy: **58.59%**
- base validation MCQ accuracy: **36.33%**

For deployment, use `--adapter-task-gate mcq`. The adapter was trained only on multiple-choice rows, so gating it off for unseen QA tasks preserves the base student's QA behavior exactly while retaining the adapter's MCQ gains.

## Frozen test results

| Arm | Val MCQ | ID MCQ | OOD subject MCQ | OOD task QA EM | OOD task QA F1 | Invalid rate on ID / subject |
|---|---:|---:|---:|---:|---:|---:|
| Base Qwen3-1.7B | 36.33% | 38.67% | 42.58% | 5.47% | 19.77% | 32.03% / 15.63% |
| Verbose-teacher CE | 46.09% | 46.88% | 48.05% | 0.00% | 15.14% | 20.31% / 2.34% |
| Pure concise 8B distillation, `letter-r32-kd70` | 56.25% | **58.59%** | 49.61% | 0.00% | 1.25% | 0.00% / 0.00% |
| Gold-only control | 58.20% | 56.25% | 52.34% | 0.00% | 0.64% | 0.00% / 0.00% |
| **Selected hybrid, raw adapter** | **58.59%** | 56.25% | **53.13%** | 0.00% | 0.27% | 0.00% / 0.00% |
| **Selected hybrid, MCQ-gated deployment** | **58.59%** | 56.25% | **53.13%** | **5.47%** | **19.77%** | 0.00% / 0.00% |

Relative to the base student, the selected task-gated system gains:

- **+17.58 percentage points** on held-out in-distribution MCQ
- **+10.55 percentage points** on held-out-subject OOD MCQ
- no measured regression on held-out-task QA because the LoRA update is disabled outside its trained task family

The pure 8B-only concise distillation arm had the best ID test accuracy, but it was not selected because the hybrid arm won the predeclared validation comparison. Test results did not change the frozen selection.

## Why the second teacher formulation mattered

The first Qwen3-8B capture generated up to 64 rationale tokens. Explicit answer parsing on validation yielded 53.91% accuracy and failed to recover a clean answer for many solve-first generations.

The second capture conditioned Qwen3-8B with an assistant-side `Answer:` prefix and normalized logits only across the four option-letter tokens. Its validation accuracy was **70.70%**. This produced concise one-token targets and a four-way soft distribution:

- direct next-letter scoring: 42.19%
- `Answer:`-prefixed option scoring: **70.70%**
- `The correct answer is:`-prefixed option scoring: 67.97%

The final hybrid uses the gold answer token for CE and the `Answer:`-prefixed Qwen3-8B distribution for KD. This beat both the pure teacher and gold-only validation arms.

## Data and evaluation

The deterministic VoiceBench-derived manifest contains 3,024 examples:

- `train`: 2,000
- `val`: 256
- `id_test`: 256
- `ood_subject`: 256, held-out MMSU law/health categories
- `ood_task`: 256, held-out SD-QA task data

The MCQ train/validation/test rows are derived from audio benchmark data but are consumed as text prompts. This campaign does **not** train a raw-audio encoder or accept waveform input. It distills reasoning and answer behavior on audio-benchmark-derived supervision into a smaller text model.

## Reproducibility pins

| Role | Model | Revision |
|---|---|---|
| Teacher | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Student | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |

Teacher capture SHA-256: `c47a42e120e810925bfaa13ce62790386d08d70426ee0bc0b086a0589aef08ef`  
Final hybrid input SHA-256: `bbf5b8ce0cd061bb89fcecdb833628f350a93bc7a138d79c4038c5d7d32ae565`

## Artifacts

Best adapter:

```text
results/qwen3-8b-to-1p7b-audio-distill-20261027/best_adapter/adapter.safetensors
```

- size: 139,503,664 bytes
- SHA-256: `a0052f53ac26c1f492c15635071da3521876ec3c530a6b60291f314081e48f9d`
- provenance SHA-256: `5f7744d34bc6b02580ed236ee2df14aca05762f7706e9e00f594876e982f54d2`

Metric summaries are under `metrics/`. `selection-frozen.json` records the winner before test evaluation.

Task-gated evaluation example:

```bash
python -m kvt.audio_distill_eval \
  --teacher-jsonl /path/to/teacher-letter-merged.jsonl \
  --adapter-dir results/qwen3-8b-to-1p7b-audio-distill-20261027/best_adapter \
  --adapter-task-gate mcq \
  --split id_test --split ood_subject --split ood_task \
  --device cuda:0 \
  --output-jsonl /path/to/items.jsonl \
  --summary-json /path/to/summary.json
```

## Validation performed

- focused local suite before launch: 20 passed, 1 skipped, 4 subtests passed
- final evaluator regression suite: 8 passed
- real H100 smoke train: 2 optimizer steps, validation, adapter serialization, resume checkpoint serialization
- real H100 adapter load and generation smoke
- six-arm verbose-teacher wave
- six-arm concise-teacher/gold wave
- five-arm hybrid sweep
- five-arm focused hybrid refinement
- frozen parallel ID/OOD evaluation

Campaign implementation commits:

- `5e991adc` audio-distill: add Qwen3 OOD campaign
- `943ca935` audio-distill: fix verbose MCQ scoring
- `0beae84b` audio-distill: prefer explicit teacher answers
- `24f3f2de` audio-distill: add concise letter teacher
- `296a2261` audio-distill: gate adapters by task
