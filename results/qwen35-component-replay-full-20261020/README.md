# Qwen3.5-9B to Qwen3.8-27B component-replay full campaign

Date: 2026-10-20

## Goal

Train a generic mapper that predicts Qwen3.8 DeltaNet update variables from Qwen3.5 activations, replays the native Qwen3.8 recurrence, and beats native Qwen3.5 quality without task-specific maps.

## Pre-registered arms

1. **Lily control:** full-vocabulary forward KL only.
2. **Transition arm:** KL plus a normalized recurrent-transition loss.
3. **Transition + state arm:** KL plus normalized transition and terminal-state losses.
4. **Component replay:** map token-dependent `k`, `v`, `beta`, and `g`, then apply the fixed Qwen3.8 recurrence. `q` is needed only for component-output diagnostics, not recurrent-state construction.

Auxiliary losses use frozen calibration-batch scale constants. They are never substituted for held-out final-logit KL when selecting a deployment candidate.

## Full control configuration

- Stage-1 base: `s1-nu8-a01-32x4096.safetensors`
- Training/heldout: 1,280 / 100 frozen generic-selfstudy rows
- Continuation horizon: 1,024 tokens
- Optimizer steps: 640
- Rank: 16
- Learning rate: 3e-4, constant with 5% warmup
- Effective batch: 8
- Evaluation every 5 steps
- Early-stop patience: 4
- Seed: 0
- Objective: exact full-vocabulary forward KL only
- Context ceiling: 32,768 for Qwen3.8 tokenizer compatibility. The exact 9,216 ceiling rejected pinned corpus rows 140 and 770 because their receiver-tokenized prefixes exceeded 8,192 tokens. The row set was preserved rather than silently dropping or truncating those examples.

## Launch state

- Full KL control launched on Hannah H100 GPUs 0-1 under `/home/ubuntu/qwen35_component_campaign`.
- Three-H200 pod provisioning uses `/dev/shm/qwen_hf` for pinned model snapshots because its persistent overlay is only 50 GB.
- Component-replay runtime and normalized objective ablations are under implementation and focused testing.
- Existing jobs on occupied Deepseek GPUs were not interrupted.

## Promotion gates

A candidate is promoted only after:

1. held-out full-vocabulary KL improves over the stage-1 parent;
2. recurrent replay has finite, bounded terminal-state NRMSE and transition error;
3. the real `kvt` mapped-continuation path succeeds;
4. the same artifact is evaluated on frozen downstream benchmarks;
5. quality exceeds native Qwen3.5 on aggregate, with TTFT reported separately.

## Existing component evidence

The prior whole-document-disjoint probe found ridge NRMSE values of `k=0.5191`, `v=0.4981`, `beta=0.1347`, and `g=0.1972`, compared with `0.8412` for direct terminal recurrent-state mapping. These results justify replay testing but are not themselves end-to-end acceptance evidence.
