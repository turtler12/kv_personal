# Qwen3.5-4B to Qwen3.8-27B LoRA warm-start report

## Immutable inputs

- Source model ID and revision:
- Target model ID and revision:
- General mapper path and SHA-256:
- Container image or environment lock SHA-256:
- GPU inventory and driver:
- Git commit:

## Execution receipt

- Start/end UTC:
- Commands changed from `commands.sh`: none / list and justify
- Data manifest SHA-256:
- LoRA adapter SHA-256:
- Warm-start mapper SHA-256:
- Scratch mapper SHA-256:
- Any retries, OOMs, or nondeterminism warnings:

## Held-out exact match

| Arm | Correct / 512 | Exact match | Notes |
|---|---:|---:|---|
| Base target | | | No LoRA, no mapper |
| LoRA target | | | Transformer attention LoRA |
| General mapper unchanged | | | Frozen input checkpoint on LoRA target |
| Warm-start-refined mapper | | | Same initialization, 500 updates |
| Scratch target-specific mapper | | | Same architecture, budget, and data |

## Interpretation

Report both absolute scores and paired case-level differences. The warm-start claim is supported only if the warm-start arm beats the unchanged general mapper and the matched-budget scratch mapper. Do not select checkpoints or change decoding using held-out outcomes.

