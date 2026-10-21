# Qwen3 Instruct to Coder adapter campaign

Date: 2026-10-21

## Pair

- Source: `Qwen/Qwen3-30B-A3B-Instruct-2507` at `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`
- Target: `Qwen/Qwen3-Coder-30B-A3B-Instruct` at `b2cff646eb4bb1d68355c01b18ae02e7cf42d120`
- Training host: 4 NVIDIA H100 80GB GPUs, with one source and one target model per arm
- Training repository head: `9990a0a2f4d5bb23d4220a2743e83ffc502ac9f9`

## Result

A directional adapter was trained successfully. The selected model is a per-layer, per-KV-head **gated rank-8 residual** over direct source-cache transfer:

- 1,179,648 trainable parameters
- 128 pinned, repository-disjoint Python training samples
- 64 optimizer steps
- 32-token target-native rollout objective
- 512-token maximum training prefix
- Selected checkpoint: step 64, residual scale 1.0
- Checkpoint SHA-256: `f5c16410e93ce525e14ad899cbec2b745aa735e9654ced893db00f8377017e15`

The adapter learned strong representation alignment, but it did not recover enough task information for general routing. The decision remains **NO-GO for exposing Instruct to Coder KV transfer to users**.

## Pilot selection

| Arm | Base KL | Adapted KL | KL reduction | Top-1 | Sample wins |
|---|---:|---:|---:|---:|---:|
| Direct linear rank 8 | 0.6926 | 0.6353 | 8.3% | 0.8164 | 14/16 |
| Direct linear rank 16 | 0.6926 | 0.6087 | 12.1% | 0.8203 | 14/16 |
| **Direct gated rank 8** | **0.6926** | **0.5389** | **22.2%** | **0.8359** | 11/16 |
| Ridge linear rank 8 | 5.4541 | 5.4053 | 0.9% | 0.2031 | 7/16 |

The gated rank-8 arm was promoted because it had the lowest validation KL, a statistically separated paired delta, and improved top-1 agreement.

## Long training and validation

The selected arm improved monotonically across validation checkpoints:

| Step | Target-native KL32 | Top-1 agreement |
|---:|---:|---:|
| 8 | 0.7157 | 0.7832 |
| 16 | 0.5304 | 0.8076 |
| 24 | 0.4309 | 0.8320 |
| 32 | 0.3805 | 0.8516 |
| 40 | 0.3610 | 0.8535 |
| 48 | 0.3591 | 0.8525 |
| 56 | 0.3543 | 0.8555 |
| 64 | **0.3487** | **0.8574** |

On the 32-sample selection set, scale 1.0 reduced KL from `0.7384` to `0.3487`, a **52.8% reduction**, with 31/32 sample wins.

## Untouched acceptance results

### Fresh code continuations

On 32 untouched repositories:

- Direct-cache KL32: `0.6219`
- Adapted KL32: `0.3072`
- KL reduction: **50.6%**
- Paired delta: `-0.3147 ± 0.0469 SE`
- Teacher-forced top-1: `0.8096` to **`0.8760`**
- Sample wins: **30/32**

This is strong evidence that the adapter generalized to unseen code continuations.

### Fresh agent-handoff lookup tasks

On a new 24-case lookup set:

| Variant | Accuracy | Native agreement | Sunk-source p50 speedup | Full p50 speedup |
|---|---:|---:|---:|---:|
| Native Coder | 95.8% | 100% by definition | 1.00x | 1.00x |
| Direct source cache | 12.5% | 8.3% | 2.33x | 1.013x |
| Gated adapter | **29.2%** | **29.2%** | **2.33x** | **1.013x** |

The adapter more than doubled direct-transfer task accuracy, but it retained only about 30% of native task accuracy. This fails the frozen requirement of at least 90% of native.

### Packaged-checkpoint reload

The exact committed checkpoint bytes were copied back to the H100 host, digest-checked, loaded, and exercised with both pinned models. Metadata matched the selected gated rank-8 step-64 adapter. A separate four-case smoke completed without mechanical errors, but the adapter scored 0/4 while direct cache scored 2/4. This very small post-packaging smoke was not used for selection. It confirms that the artifact works mechanically and also reinforces the **NO-GO** conclusion because task transfer remains unstable across fresh seeds.

## Interpretation

- **What worked:** the ordered-pair adapter learned a large and repeatable correction for code-domain cache representations.
- **What did not:** lower teacher-forced KL did not translate into native-level long-context lookup behavior.
- **Current use:** research on multi-agent state transfer, representation diagnostics, and adapter architecture iteration.
- **Not yet suitable for:** production routing from a general Instruct agent into a Coder agent without target prefill.

The next credible iteration should add task-shaped training examples such as issue-to-patch, tool-result continuation, repository navigation, and explicit agent handoff records. It should then train and confirm multiple seeds before any serving harness is enabled.

## Artifacts

- `checkpoint/adapter-step64.pt`: selected trained adapter checkpoint, SHA-256 `f5c16410e93ce525e14ad899cbec2b745aa735e9654ced893db00f8377017e15`
- `protocol.json`: frozen experiment protocol and gates
- `summary.json`: concise final metrics and decision
- `data/`: pinned code-curriculum manifest
- `remote-artifacts/pilots/`: four-arm training evidence
- `remote-artifacts/pilot-eval/`: pilot scale sweeps
- `remote-artifacts/long-gated-r8-seed20261022/`: long-run metrics and manifests
- `remote-artifacts/long-selection-eval/`: validation-only checkpoint and scale selection
- `remote-artifacts/fresh-code-eval/`: untouched code-domain evaluation
- `remote-artifacts/fresh-lookup-eval/`: fresh task and latency evaluation
- `verification/packaged-lookup-smoke/`: end-to-end reload and inference smoke using the exact committed checkpoint bytes
- `repro/`: dataset, training, selection, and evaluation scripts

The selected checkpoint is packaged locally at:

`checkpoint/adapter-step64.pt`

The original copy remains on the experiment host at:

`/home/ubuntu/instruct-coder-run-20261020/adapter-campaign-v1/long-gated-r8-seed20261022/checkpoint-step-00064.pt`
