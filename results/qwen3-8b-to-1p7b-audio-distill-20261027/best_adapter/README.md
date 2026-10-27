# Best adapter

This directory contains the final validation-selected mixed-task LoRA adapter for pinned `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

- Adapter SHA-256: `49f01544ad17d8245da165f9f7bff6de1c3f51a744c10a6e1e6c79ac28bbec2b`
- Rank: 32
- Alpha: 64
- Training: 2,000 audio-benchmark-derived MCQ rows plus 240 leakage-safe SD-QA rehearsal rows
- Deployment: apply the adapter to both MCQ and QA. No task gate is required.

Evaluation example:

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

The prior MCQ-only adapter is preserved under `../legacy_mcq_adapter/`.
