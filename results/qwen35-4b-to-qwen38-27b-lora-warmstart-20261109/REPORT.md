# Qwen3.5-4B to fine-tuned Qwen3.8-27B mapper adaptation experiment

Date: 2026-11-09

## Question tested

Can a deployed general Qwen3.5-4B to Qwen3.8-27B cache mapper be reused after the 27B receiver is fine-tuned, and is it better to refine that mapper or train a new mapper from scratch?

The user did not specify Zach's eventual task, so this experiment uses a balanced private routing rule as a controlled proxy. The LoRA changes transformer attention projections, including K/V-producing paths, rather than only the LM head.

## Models and production baseline

- Source: `Qwen/Qwen3.5-4B`
- Receiver: `Qwen/Qwen3.8-27B`
- Fine-tuning: rank-8 LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, and `out_proj`
- Deployed general map digest: `3b5ecb09a147fd9b`
- Warm-start adapted map digest: `fff2194e5d28bfe0`
- Scratch map digest: `aa8b2904a78049d2`

## Target fine-tuning result

The balanced routing task had 256 training examples and 96 LoRA-held-out examples.

| Receiver | Held-out accuracy | Mean pair CE |
|---|---:|---:|
| Base 27B | 50.0% | 1.25654 |
| LoRA-tuned 27B | 100.0% | 0.00483 |

Training took 48.2 seconds and peaked at 55.08 GB GPU memory.

## Mapper training arms

All mapper arms use the real Lily KVT `kvt-slotmap-v1` path.

| Arm | Initialization | Stage 1 | Stage 2 | Fit time | Best held-out KL |
|---|---|---:|---:|---:|---:|
| General | deployed map | reused | none | 0 s | N/A |
| Warm-start | deployed map | reused | rank-16, 20 steps | 315.1 s | 0.2825 |
| Scratch | random/task fit | 582.0 s | rank-16, 20 steps | 900.4 s total | 9.1985 |

Warm-start and scratch received the same stage-2 budget: 64 training traces, 32 selection traces, rank 16, and 20 optimization steps. Scratch additionally had to estimate stage 1 from the small task dataset.

## Independent prompt-template test

This is the acceptance result. It uses 64 balanced examples with row IDs and prompt templates absent from mapper fitting and selection. The underlying 32 routing codes are reused, so this tests template generalization, not a wholly new task distribution.

| Arm | Correct | Accuracy | Finish behavior |
|---|---:|---:|---|
| Native fine-tuned 27B | 64/64 | 100.0% | 64 stop |
| General deployed mapper | 42/64 | 65.6% | 64 stop |
| Warm-start adapted mapper | 50/64 | 78.1% | 64 stop |
| Scratch mapper | 1/64 | 1.6% | 63 length, 1 stop |

Warm-start improved by **12.5 percentage points** over the unchanged production mapper. Paired comparison: 12 wins, 4 losses, and 48 ties. Scratch had 0 wins and 41 losses against the unchanged mapper.

## Selection-split diagnostic

These 32 examples were used for mapper selection and are included only as a diagnostic, not as the final held-out claim:

- Native target: 100.0%
- General mapper: 68.8%
- Warm-start mapper: 78.1%
- Scratch mapper: 0.0%

## Conclusion

For a transformer LoRA that changes K/V-relevant layers, Zach should **initialize from the deployed general mapper and run target-specific stage-2 refinement**. The general mapper still retained useful transfer after fine-tuning, but refinement recovered another 12.5 points on the independent prompt-template test. Training a complete mapper from scratch on 64 task traces was slower, used a large intermediate moments artifact, and collapsed.

This is a controlled smoke experiment, not a production sizing study. Before shipping a mapper for Zach's real model, repeat the warm-start flow using his checkpoint and a larger, representative calibration and held-out set from his actual customer task.

## Safety and reproducibility checks

- All four arms ran through the real KVT inference interface.
- The 64 test IDs did not overlap mapper train or selection IDs.
- All arms evaluated the same 64 IDs.
- Hosted customer API remained ready throughout.
- Customer GPUs 0-1 retained their existing allocations.
- Experiment GPUs 2-3 returned to 0 MiB after completion.
