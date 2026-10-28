# Task-specific KV adapter SDK results

Date: 2026-10-27 (US Pacific)

## Setup

- Model pair: frozen Qwen3-1.7B prefill to frozen Qwen3-8B decode.
- Tasks: QuALITY and ContractNLI.
- Evaluation: first 100 fixed held-out questions, 50 documents per task, identical items and seed across arms.
- Confidence intervals: 10,000 bootstrap resamples of whole documents.
- Baseline map: task-document ridge map without response-trace fine-tuning.
- Fine-tuned map: rank-16 KVLingo residual trained by forward KL to native-8B teacher logits.
- Teacher data: 1,280 train rollouts plus 99 QuALITY or 85 ContractNLI validation rollouts, seed 0, up to 1,088 generated tokens, with 1,024 response tokens consumed by training.

## n=100 results

| Benchmark | Native 1.7B | Ridge mapped | Fine-tuned map | Native 8B | Fine-tuned gap closed | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| QuALITY | 0.630 | 0.460 | **0.720** | 0.840 | **42.9%** | Fine-tuning adds 0.260 over ridge and 0.090 over native small, but remains 0.120 below native 8B. |
| ContractNLI | 0.640 | 0.680 | **0.730** | 0.770 | **69.2%** | Fine-tuning reaches within 0.040 of native 8B and improves 0.090 over native small. |

Grouped 95% confidence intervals:

- QuALITY: small 0.630 [0.540, 0.720], ridge 0.460 [0.370, 0.550], fine-tuned 0.720 [0.630, 0.800], big 0.840 [0.770, 0.910]. Fine-tuned minus small is +0.090 [-0.010, +0.190], fine-tuned minus big is -0.120 [-0.190, -0.050], and gap closure is 42.9% [-5.9%, 74.1%]. Fine-tuned minus ridge is +0.260 [+0.150, +0.380].
- ContractNLI: small 0.640 [0.550, 0.730], ridge 0.680 [0.600, 0.760], fine-tuned 0.730 [0.640, 0.810], big 0.770 [0.690, 0.850]. Fine-tuned minus small is +0.090 [-0.010, +0.190], fine-tuned minus big is -0.040 [-0.110, +0.030], and gap closure is 69.2% [-16.7%, 150.0%].

## Engineering validation

- 35 focused CPU tests and 19 subtests pass.
- Real GPU-host lifecycle smoke passed: init, validation, exact 100-item group-disjoint split, native taskdata publication, five-command training plan, and package creation.
- The SDK's own `evaluate(generic_cfg=...)` reproduced every reported n=100 number for both tasks, including gap-closed intervals, and wrote `reports/evaluation.{json,md}` per project.
- SDK `package()` embedded both final rank-16 mappers with SHA-256 manifests. Fresh-process `generate_from_package` answered correctly for both tasks (ContractNLI `Contradiction`, QuALITY a correct one-sentence why answer).
- The initial `lily` host was rejected after CUDA error 802 persisted across reset and reboot. All reported measurements use the healthy `hannah` 4x H100 host.

## Iteration result

- ContractNLI rank 32 early-stopped at step 120 with best validation trace KL 0.0926, worse than rank 16's 0.0890, so it was rejected without touching the held-out test set.
- QuALITY rank 32 early-stopped at step 115 with best validation trace KL 0.2266, worse than rank 16's 0.2201, so rank 16 remains selected. Rank 16 achieved 0.720 held-out accuracy.
