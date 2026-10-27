# Qwen3 8B to 1.7B audio-data distillation campaign

## Executed result

The 2026-10-27 campaign completed. The validation-selected rank-32 hybrid adapter, frozen ID/OOD metrics, task-gated OOD deployment policy, checksums, and limitations are documented in `results/qwen3-8b-to-1p7b-audio-distill-20261027/REPORT.md`.

## Objective and frozen model pins

Distill text supervision derived from audio datasets from the pinned Qwen3-8B teacher into manual LoRA adapters on the pinned Qwen3-1.7B student. Generation and evaluation run with thinking disabled. The campaign is offline and must use locally cached model files.

| Role | Registry name | Hugging Face model | Immutable revision |
|---|---|---|---|
| Teacher | `8B` | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Student | `1.7B` | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |

The evaluator checks the student pin at runtime, loads with `local_files_only=True`, applies the trainer's manual LoRA utility when an adapter is supplied, and calls the Qwen chat template with `enable_thinking=False`. Decoding is greedy (`do_sample=False`). The no-adapter base student is always evaluated as a control.

## Data and split policy

The build stage creates one stable JSONL with immutable example IDs, task type, domain, prompt/messages, choices where applicable, gold answer, and split. Teacher capture augments those records rather than replacing their identifying fields.

- `train`: only split used for optimizer updates.
- `val`: in-distribution development split. This is the **only** split used for checkpoint selection, early stopping, hyperparameter choice, and arm ranking.
- `id_test`: held-out in-distribution report split. Never inspect it to select an arm.
- `ood_subject`: held-out subject/domain shift report split. Never inspect it to select an arm.
- `ood_task`: held-out task/dataset shift report split. Never inspect it to select an arm.

The final report shows ID and OOD metrics for the arm already selected on `val`. If domains vary substantially in size, inspect both micro-averaged overall metrics and the evaluator's per-domain metrics. Do not tune extraction rules after viewing test predictions.

## Training matrix

All arms use the same teacher capture, training examples, validation examples, seed, optimizer budget, prompt formatting, and checkpoint-selection rule. LoRA targets and serialization are those implemented by `kvt.audio_distill_train`.

| Arm | Rank | Alpha | KD weight | Data restriction | Purpose |
|---|---:|---:|---:|---|---|
| `r16-kd70` | 16 | 32 | 0.7 | all tasks | Lower-capacity mixed CE/KD adapter |
| `r32-kd70` | 32 | 64 | 0.7 | all tasks | Primary mixed CE/KD arm |
| `r64-kd70` | 64 | 128 | 0.7 | all tasks | Capacity scaling |
| `r32-ce` | 32 | 64 | 0.0 | all tasks | Supervised-only ablation |
| `r32-kd100` | 32 | 64 | 1.0 | all tasks | Pure sparse-KD ablation |
| `r32-obqa` | 32 | 64 | 0.7 | OpenBookQA only | Narrow-domain generalization ablation |

The base Qwen3-1.7B model is an evaluation-only seventh arm. Alpha is twice the rank, giving the LoRA residual a scale of two. The CE and pure-KD arms bracket the primary 0.7 KD mixture. The OpenBookQA-only arm measures how much OOD robustness depends on mixed-domain audio-derived supervision.

## Planned nine-hour schedule

This is a wall-clock plan using four teacher GPUs and up to six concurrent student-training GPUs across the available H100 hosts. Resume completed artifacts instead of deleting or overwriting them.

| Elapsed time | Stage | Expected work |
|---|---|---|
| 00:00-00:30 | Build and smoke inspection | Materialize 2,000 train and 256 examples for each validation/test split. Verify local model availability. |
| 00:30-01:15 | Sharded teacher capture | Run four deterministic shards of Qwen3-8B with thinking off and sparse top-16 token targets. |
| 01:15-01:30 | Merge and integrity check | Merge shards in index order and verify all 3,024 unique IDs. |
| 01:30-04:30 | Parallel training wave | Train all six declared arms on separate H100s where possible. Select checkpoints only by `val`. |
| 04:30-06:30 | Validation and focused iteration | Rank arms on `val`, inspect failures, then run one or more evidence-driven follow-up arms. |
| 06:30-08:30 | Frozen test evaluation | Freeze the winner, then evaluate base, declared arms, and the winner on ID and OOD splits. |
| 08:30-09:00 | Summary and audit | Aggregate summaries, record artifact hashes/counts, commands, failures, and limitations. |

If capture or training exceeds the allocation, finish `r32-kd70` and base evaluation first. Do not shorten or subsample test splits in response to preliminary scores. A `--limit` evaluator run is only a pipeline smoke test and is not a campaign result.

## Orchestration

The noninteractive runner is `tools/run_qwen_audio_distill_campaign.sh`. Its default root is:

```text
/Users/medha/Desktop/yc/kv_cache/results/qwen3-8b-to-1p7b-audio-distill-20261027
```

Run the entire campaign:

```bash
REPO_ROOT=/Users/medha/Desktop/yc/kv_cache \
HF_HOME="$HOME/.cache/huggingface" \
HF_HUB_OFFLINE=1 \
TEACHER_GPUS=0,1,2,3 \
TRAIN_GPUS=0,1,2 \
bash tools/run_qwen_audio_distill_campaign.sh all
```

Or run one resumable stage:

```bash
bash tools/run_qwen_audio_distill_campaign.sh build
bash tools/run_qwen_audio_distill_campaign.sh teacher
bash tools/run_qwen_audio_distill_campaign.sh merge
bash tools/run_qwen_audio_distill_campaign.sh train
bash tools/run_qwen_audio_distill_campaign.sh eval
bash tools/run_qwen_audio_distill_campaign.sh summary
```

A stage skips a nonempty completed output and fails if a required upstream artifact is absent. It does not remove data or overwrite completed artifacts. Module names, paths, GPU lists, shard count, Python executable, and run root are explicit environment variables so the same script can be replayed on another host without editing it.

## Artifact layout

```text
RUN_ROOT/
  data/
    audio_distill.jsonl
  teacher/
    shards/part-000.jsonl ...
    teacher-merged.jsonl
  adapters/
    r16-kd70/
    r32-kd70/
    r64-kd70/
    r32-ce/
    r32-kd100/
    r32-obqa/
  eval/
    base/{items.jsonl,summary.json}
    r16-kd70/{items.jsonl,summary.json}
    r32-kd70/{items.jsonl,summary.json}
    r64-kd70/{items.jsonl,summary.json}
    r32-ce/{items.jsonl,summary.json}
    r32-kd100/{items.jsonl,summary.json}
    r32-obqa/{items.jsonl,summary.json}
  logs/
    teacher-*.log
    train-*.log
    eval-*.log
  report/
    campaign-summary.json
```

Each evaluator `items.jsonl` contains the prediction, normalized task scoring fields, teacher comparison, split, and domain. Each `summary.json` contains MCQ extraction accuracy, normalized QA exact match and token F1, teacher agreement, invalid rate, per-split and per-domain metrics, and deterministic 95% bootstrap confidence intervals where defined.

## Selection and reporting

1. Confirm all arms used the same merged teacher JSONL and pinned student revision.
2. Rank eligible arms using only the predeclared `val` objective. Use secondary `val` metrics only for a documented tie-break.
3. Freeze the selected arm name before opening `id_test`, `ood_subject`, or `ood_task` comparisons.
4. Report base and every ablation, not only the winner. Include confidence intervals and invalid rates.
5. Treat missing arms, incomplete shards, duplicate IDs, or pin drift as campaign failures rather than silently reducing the comparison set.
