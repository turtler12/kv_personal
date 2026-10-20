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

- The initial sequential full-KL launch on Hannah was stopped before optimization because generating 1,380 receiver-policy continuations on one GPU pair was the dominant bottleneck. No checkpoint was lost because training had not begun.
- Policy generation is now sharded deterministically across 17 idle accelerators: 16 H100s across Hannah, Nipun, Megha, David, and safe Deepseek slots, plus one GH200. Every shard uses identical code, corpus digest, pinned receiver model, global row keys, and a 17-way modulo partition.
- The merge path fails closed unless it observes every global row exactly once. The merged policy store will feed both the Lily KL control and the `KL + state` arms, ensuring their continuation targets are identical.
- Three independent 32/8/8 document, 1,024-token real-weight component-replay ablations are running on the three-H200 pod with source-band widths 4, 8, and 12.
- The transition-loss modes remain intentionally unavailable for full training until a serving-path transition-replay callback is integrated. The CLI rejects those modes rather than silently omitting the requested loss.
- Existing jobs on occupied Deepseek GPUs 1, 2, 3, and 7 were not interrupted.

## Promotion gates

A candidate is promoted only after:

1. held-out full-vocabulary KL improves over the stage-1 parent;
2. recurrent replay has finite, bounded terminal-state NRMSE and transition error;
3. the real `kvt` mapped-continuation path succeeds;
4. the same artifact is evaluated on frozen downstream benchmarks;
5. quality exceeds native Qwen3.5 on aggregate, with TTFT reported separately.

## Existing component evidence

The prior whole-document-disjoint probe found ridge NRMSE values of `k=0.5191`, `v=0.4981`, `beta=0.1347`, and `g=0.1972`, compared with `0.8412` for direct terminal recurrent-state mapping. These results justify replay testing but are not themselves end-to-end acceptance evidence.

## First real-weight recurrence replay diagnostic

A document-disjoint `16 train / 4 selection / 8 test`, 512-token diagnostic fit `q`, `k`, `v`, `beta`, and `g` independently with affine ridge maps and then replayed the exact target recurrence in FP32. It completed on the GH200 using representative target DeltaNet layers 0, 32, and 62.

| target layer | replayed state NRMSE | replayed DeltaNet output NRMSE |
|---:|---:|---:|
| 0 | 0.7680 | 0.4480 |
| 32 | 0.8411 | 0.5926 |
| 62 | 0.8232 | 0.5080 |

The gate maps remained strongest, but errors in `k` and `v` accumulated through recurrence. This first pure-ridge replay did **not** materially beat the prior direct-state NRMSE at the middle and late layers. It therefore confirms that component-level linear comparability alone is insufficient. The next arms must optimize transition/state error through the recurrence, rather than fitting each variable independently. Raw result SHA-256: `6d86332cf6780a9cfbca1ec4683808784096b7bf405d0e3b1300c41b3ccab2ec`.

## Larger 1,024-token component-replay ablation

Three document-identical `32 train / 8 selection / 8 test` diagnostics compared source-layer band widths 4, 8, and 12 on 1,024-token sequences. Selection remained document-disjoint, and all arms used token manifest SHA-256 `028ac7692fe1066cf249ee7dd066b215d4e590a39c0c0a1a83ba1927744d5caf`.

| requested width | mean replayed-state NRMSE | mean replayed-output NRMSE | result SHA-256 |
|---:|---:|---:|---|
| 4 | 0.8624 | 0.5658 | `5bcaa54aeca572a12503b3af1fdf0da9efe2453533381cf83845f2f61b257f40` |
| 8 | **0.8294** | **0.5433** | `979713fdebd647b39055fc7b9bd2d9411f69f4392a8d03dfd67c6dd4afeb2af1` |
| 12 | **0.8294** | **0.5433** | `70cb99aab05bf3a3790b196949366a1c27966d03bb08cb1e4e5f6c930840a840` |

Width 8 improves both aggregate replay metrics over width 4. Width 12 is numerically identical to width 8 because Qwen3.5 contributes only eight eligible linear-attention source layers, so the requested band clips at eight. The promoted structural width is therefore 8. This is a real-weight mapper diagnostic, not a downstream benchmark, and it still does not establish that mapped generation beats native Qwen3.5.

## Scale and horizon checks

Three follow-up width-8 runs tested more calibration documents and longer recurrence horizons.

| run | mean state NRMSE | mean output NRMSE | result SHA-256 |
|---|---:|---:|---|
| 64/16/16 docs, 1,024 tokens, seed 1 | **0.8268** | **0.5394** | `7f300a1a4b0ca634a0af52610c0068f8452e7b13233c8a659cea299e0a496e20` |
| 32/8/8 docs, 2,048 tokens | 0.8340 | 0.5568 | `dc7e3b276090254569ae8cf96c86cf4140fb72986d3eb14bc4bc1cad2628e16e` |
| 32/8/8 docs, 4,096 tokens | 0.8479 | 0.5835 | `a80ff83878c3fa862b460ec6909e62a6eb902a5f7c815f75ce885a0751054375` |

Doubling the calibration documents produces only a small improvement over the 32-document width-8 result. Increasing the replay horizon progressively worsens both state and output error, which directly confirms recurrence-error accumulation. The component variables are individually mappable, but independent affine fitting is not sufficient for long-horizon cache transfer. The full training comparison must therefore retain the Lily KL control and test a recurrence-aware state-loss arm rather than promoting the pure component replay as a serving artifact.
