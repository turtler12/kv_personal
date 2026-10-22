# Qwen3.5-9B → Qwen3.8-27B mapper improvement campaign

Date: 2026-10-22

## Acceptance target

A mapped deployment point must satisfy both conditions on matched downstream evaluation:

1. Lower TTFT than native Qwen3.5-9B.
2. Higher aggregate benchmark quality than native Qwen3.5-9B.

Native Qwen3.8-27B remains the upper quality reference.

## Diagnosis

The previous attention-oriented stage-2 mapper delivered substantial TTFT savings but did not clear the native-9B quality bar at the fastest settings. Two likely causes are being tested:

- The continuation KL objective averaged too far past the handoff boundary, allowing early transition errors to be diluted by later native receiver tokens.
- DeltaNet recurrent state currently receives head/layer mixing corrections, but no learned transform across its 128×128 recurrent coordinates. Prior linearity diagnostics showed high residual error for the shared-coordinate mixer.

## First 18-H100 sweep

All available Lambda H100s were assigned to nine two-GPU training arms. Each arm uses the canonical stage-1 artifact, 1,280 training documents, 100 held-out documents, rank 16 corrections over attention, convolution, and recurrent slots, and the native downstream-compatible policy corpus.

| Host | GPUs | Arm | Continuation cap | Objective |
|---|---:|---|---:|---|
| 209.20.157.40 | 0-1 | cap8-kl | 8 | KL |
| 209.20.157.40 | 2-3 | cap32-kl | 32 | KL |
| 209.20.157.40 | 4-5 | cap8-state001 | 8 | KL + 0.01 state |
| 209.20.157.40 | 6-7 | cap32-transition001 | 32 | KL + 0.01 transition |
| 192.222.53.65 | 0-1 | cap16-kl-seed0 | 16 | KL |
| 192.222.53.65 | 2-3 | cap16-transition001 | 16 | KL + 0.01 transition |
| 192.222.53.87 | 0-1 | cap4-kl-v3 | 4 | KL |
| 192.222.53.87 | 2-3 | cap64-kl-v3 | 64 | KL |
| 68.209.73.165 | 0-1 | cap1-kl | 1 | KL |

Campaign root on each host:

`/home/ubuntu/qwen35_improvement_campaign/cap-sweep-20261022`

## Verified launch state

At the first post-launch inspection, all nine trainer processes were alive and the receiver GPUs had loaded Qwen3.8-27B with approximately 52 GiB allocated while policy continuations were being prepared. Initial launch failures caused by missing corpus paths, an unsupported seed, and one stale remote CLI were repaired before this recorded sweep.

## Iteration rule

Held-out KL and objective metrics are only screening signals. Surviving artifacts must run through the real benchmark generation/scoring path and matched TTFT measurement. Weak arms will be stopped and their GPUs recycled into coordinate-aware recurrent-state variants or stronger boundary-loss variants.

## Coordinate-aware promotion

The first cap-only launch exposed two operational issues before optimization began: continuation caps below the chat-tail length were invalid, and exact-cap policy keys caused redundant receiver sampling even though compatible longer on-policy samples already existed. Both were fixed rather than carried into evaluation.

Three implementation commits now support the promoted sweep:

- `a9877710`: learn near-identity bilateral low-rank transforms over both 128-dimensional recurrent-state coordinates.
- `27ba623e`: fit convolution and recurrent mappings at multiple long-document boundaries, with legacy final-cache behavior preserved by default.
- `5269571b`: safely truncate a canonical larger-cap natural-policy sample into a matching shorter-cap store entry after verifying every other cache-key field.

The promoted campaign root is:

`/home/ubuntu/qwen35_improvement_campaign/coord-sweep-20261022`

Its nine arms use all 18 H100s and vary boundary cap plus state/transition supervision while enabling the coordinate-aware recurrent mapper in every arm:

| Arm | Cap | Auxiliary objective |
|---|---:|---|
| `coord-cap10-kl` | 10 | none |
| `coord-cap16-kl` | 16 | none |
| `coord-cap32-kl` | 32 | none |
| `coord-cap64-kl` | 64 | none |
| `coord-cap10-transition001` | 10 | transition 0.01 |
| `coord-cap16-transition003` | 16 | transition 0.03 |
| `coord-cap32-transition001` | 32 | transition 0.01 |
| `coord-cap16-state001` | 16 | state 0.01 |
| `coord-cap10-state003` | 10 | state 0.03 |

Policy reuse was observed through the real training CLI. For example, cap-32 arms created exact cap-27 thinking and cap-23 non-thinking entries by truncating the previously frozen cap-1019 and cap-1015 samples, then emitted `policy_ready` for all 1,380 documents without resampling them.
