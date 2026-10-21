# Qwen3.5-9B to Qwen3.8-27B DeltaNet-aware mapper training

Date: 2026-10-21

## What is being learned

The mapper starts from the stage-one artifact and trains rank-16 residual parameters for all three typed cache families:

- full-attention K/V
- Gated DeltaNet convolution state
- Gated DeltaNet recurrent state

The production objective remains receiver-policy forward KL. The DeltaNet-aware ablations add normalized typed-state error, exact one-token receiver transition error, or both. The one-token transition objective maps the prefix cache, runs one native Qwen3.8 receiver token through the typed cache, and compares the resulting recurrent state with the native target transition.

## Frozen inputs

- Stage-one map: `/home/ubuntu/qwen35_campaign/artifacts/s1-nu8-a01-32x4096.safetensors`
- Stage-one digest: `c8549c7107802f58e9672aba18396084f3e80ed019f6ff6f6afe4b17768fac7f`
- Policy store: `/home/ubuntu/qwen35_component_campaign/policy-store-20261021`
- Policy rows: 1,380 unique rows, exact indices 0 through 1,379
- Policy configuration hash: `405d6feb65430ee06d9f2e96871a532924a3bba9241eeabccc8147d1cfacd278`
- Token-ID digest: `1827845cb3dc4a50d8ac4dc748589cadba245b45493b3a96ed322719c1667978`
- Train/heldout split: 1,280 / 100

## Live state-aware training

Host: `209.20.157.40`, eight H100s. Each arm uses two H100s, rank 16, effective batch 8, 640-step cap, learning rate 3e-4, and attention+conv+recurrent correction families.

| Arm | Objective | Step 0 | Latest observed | Latest step | Gradient norm |
|---|---|---:|---:|---:|---:|
| `deltanet-state-w003-v2` | KL + 0.03 state | 0.62363 | 0.24276 | 40 | 0.35778 |
| `deltanet-state-w010-v2` | KL + 0.10 state | 0.76159 | 0.41313 | 35 | 0.39427 |
| `deltanet-state-w030-v2` | KL + 0.30 state | 1.15575 | 0.77574 | 40 | 0.34770 |
| `lily-kl-control` | KL only | 0.56451 | 0.16030 | 50 | 0.26127 |

These values are each arm's selected objective. Because the state weights differ, absolute values are not directly comparable across rows. The nonzero gradients, advancing checkpoints, and improving heldout objectives confirm that mapper parameters are being optimized rather than only evaluated.

Remote root: `/home/ubuntu/qwen35_component_campaign/training-20261021`

## Exact transition-aware training

Host: `192.222.53.65`, four H100s.

Active runs:

- `/home/ubuntu/qwen35_component_campaign/transition-training-20261021/work/deltanet-transition-w010-v5`
- `/home/ubuntu/qwen35_component_campaign/transition-training-20261021/work/deltanet-transition-state-w010-v5`

Objectives:

- `kl_transition`: KL + 0.10 exact one-step recurrent transition loss
- `kl_transition_state`: KL + 0.10 typed-state loss + 0.10 exact one-step recurrent transition loss

Observed heldout objectives and gradients:

| Arm | Step 0 | Step 5 | Step 10 | Step-10 gradient norm |
|---|---:|---:|---:|---:|
| transition | 0.673022 | 0.668962 | 0.656760 | 0.510890 |
| transition + state | 0.870102 | 0.866295 | 0.853844 | 0.542374 |

Both processes remain live with four GPUs occupied. They completed ten real optimizer steps with nonzero gradients and improving heldout objectives. TileLang kernels compiled successfully, GPU memory is approximately 20 GB on each source GPU and 78 GB on each receiver GPU, and resumable checkpoints are advancing.

## Repairs required to make exact transition training runnable

1. Added recursive typed-cache teacher memoization.
2. Added differentiable typed-cache one-step receiver replay.
3. Limited DeltaNet transition loss to recurrent states, rather than historical attention slots.
4. Replaced the unsupported fused recurrent backward path with the supported chunk path.
5. Made recurrent cache updates functional to avoid autograd in-place version errors.
6. Installed TileLang 0.1.15 for correct Hopper backward kernels with Triton 3.5.1.

Relevant commits:

- `34b36097` typed-state memoization
- `8528a049` one-step DeltaNet replay wiring
- `b9bf05a0` supported transition replay backward kernel
- `1e49dbe3` functional transition cache updates

## Current limitation

The full-state and exact transition-aware arms have both passed real optimization steps. This report records training acceptance, not final mapper selection. Final promotion still requires completed heldout curves and downstream benchmark comparison against the KL-only control. Live logs are under `/home/ubuntu/qwen35_component_campaign/transition-training-20261021/logs`.
