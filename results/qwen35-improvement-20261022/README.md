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

## 06:18 UTC iteration checkpoint

The coordinate-aware parameters are learning materially rather than remaining at their near-identity initialization. These are screening metrics only, measured within each arm's continuation protocol:

| Arm | Initial held-out KL | Best observed held-out KL | Step |
|---|---:|---:|---:|
| `coord-cap16-kl` | 0.7436 | **0.3435** | 35 |
| `coord-cap32-kl` | 0.6827 | **0.3469** | 30 |
| `coord-cap10-state003` | 0.9279 | **0.4340** | 25 |
| `coord-cap16-transition003` | 0.7762 | **0.4705** | 20 |
| `coord-cap32-transition001` | 0.6936 | **0.5510** | 15 |

The cap-10 KL arm repeatedly hit a CUDA illegal-memory-access failure after beginning optimization. Its transition retry remains alive with smaller chunks and effective batch size, which separates the short-cap protocol from the original launch's memory behavior. No failed cap-10 artifact will be promoted.

A richer stage-1 fit is also running at:

`/home/ubuntu/qwen35_improvement_campaign/stage1-200x4096-s1024-20261022`

It uses 200 cached mixed-domain documents of 4,096 tokens each and captures convolution/recurrent state at 1,024-token boundaries. At this checkpoint it had captured 144 documents, four snapshots per document. The source corpus is the existing frozen self-study mixture rather than an unavailable online FineWeb stream, so the exact token IDs are archived in `tokens.json` beside the run.

Commit `912a88c7` adds an opt-in multi-step receiver replay objective through `--transition-horizon`, including 16/64/256-token horizons, while retaining the legacy one-step default and resume-manifest compatibility. The focused Qwen tests pass (`107 passed, 1 skipped, 2 subtests passed`). The code is synchronized and syntax-validated on every Lambda host, ready for the next freed GPU pair.

## Next feedback cycle

1. Finish and checksum the strongest coordinate-aware artifacts.
2. Run a small real downstream screen before trusting the KL ranking.
3. Fit stage 2 from the richer multi-boundary stage-1 artifact and compare layer/data effects directly.
4. Launch multi-step transition horizons on freed pairs and compare them against matched KL-only controls.
5. Measure TTFT against both native 9B and native 27B on the same hardware. The acceptance claim is not satisfied until the mapped point is faster and higher quality than native 9B.

## 06:32 UTC real-feedback checkpoint

The first real benchmark screen invalidated the held-out-KL ranking as a sufficient promotion signal. A provisional `coord-cap16-kl` checkpoint that had reduced held-out KL from 0.7436 to 0.3113 scored as follows on the canonical generation path with 100 examples per benchmark and zero native replay:

| Benchmark | Native 9B | Coordinate mapper M0 | Native 27B |
|---|---:|---:|---:|
| QuALITY | 0.83 | **0.42** | 0.83 |
| ContractNLI | 0.76 | **0.34** | 0.77 |

The mapper therefore failed the real acceptance path despite its strong continuation-KL improvement. This is concrete evidence that the current policy KL is learning a local continuation surrogate that does not preserve the task-relevant cache geometry. The cap-16 KL arm was stopped and its GPU pair was recycled rather than spending further compute on a misleading objective.

The richer multi-boundary stage-1 fit completed successfully:

- artifact: `/home/ubuntu/qwen35_improvement_campaign/stage1-200x4096-s1024-20261022/s1-nu8-a01-200x4096-s1024.safetensors`
- file SHA-256: `5191dbfb4557326448834a2caa420570ba72d02f2165799cf5c642bc6af8539a`
- artifact digest: `15916a9b3d58a0674b4ff7357f05e4be9345ea9a9094f76a10594f116cdd03f7`
- evidence: 200 documents, 4,096 tokens each, four 1,024-token boundary snapshots per document, 224 fitted weights

Two additional implementation commits broaden the stage-1 hypothesis space while preserving legacy defaults:

- `4e720631`: selectable local monotone same-type layer alignment (`--layer-alignment local-monotone-topk`).
- `2f3d0610`: explicit attention-coordinate fitting, including content-space keys with model-specific RoPE removal/reapplication and joint cross-head maps.

Remote focused verification passed (`16 passed`). Three matched stage-1 experiments now occupy the recycled H100 pairs using the identical frozen 200-document token list:

1. local-monotone top-4 + joint cross-head + content-space keys;
2. same-phase + head-preserving + content-space keys;
3. local-monotone top-4 + head-preserving + legacy cache-space keys.

A KL-only coordinate refinement from the completed richer stage-1 base is also running. The next promotion gate is unchanged: real downstream generation first, then canonical timing. Lower held-out KL alone is no longer accepted as evidence of improvement.

The completed five-benchmark M0 screen confirms the failure is broad rather than limited to the two initial datasets:

| Benchmark | Native 9B | Coordinate mapper M0 | Native 27B |
|---|---:|---:|---:|
| QuALITY | 0.830 | 0.420 | 0.830 |
| ContractNLI | 0.760 | 0.340 | 0.770 |
| LongHealth | 0.850 | 0.410 | 0.900 |
| LongBench v2 | 0.505 | 0.351 | 0.557 |
| BAMBOO PaperQA | 0.857 | 0.583 | 0.881 |

A matched 1,024-token replay screen recovered QuALITY to 0.60 and ContractNLI to 0.65, but both remained below native 9B and replay carries the already-measured TTFT penalty. This reinforces the decision to change the fitted cache geometry rather than compensate with longer receiver replay.

## 06:49 UTC cache-geometry factorial checkpoint

The first three matched stage-1 geometry candidates have completed the real 100-example QuALITY + ContractNLI screen at zero replay:

| Candidate | Layer alignment | Attention transform | Key space | QuALITY | ContractNLI |
|---|---|---|---|---:|---:|
| previous coordinate stage-2 | same-phase top-8 | head-preserving | cache | 0.42 | 0.34 |
| `local4-joint-content` | local monotone top-4 | joint cross-head | content | **0.63** | **0.52** |
| `same8-head-content` | same-phase top-8 | head-preserving | content | 0.35 | 0.30 |
| `local4-head-cache` | local monotone top-4 | head-preserving | cache | 0.43 | 0.38 |
| native Qwen3.5-9B | n/a | n/a | n/a | 0.83 | 0.76 |

This closes several causal questions with downstream evidence:

- Content-space key fitting alone is harmful.
- Local layer alignment alone produces only a small gain over the prior mapper.
- Local alignment and joint cross-head fitting are strongly synergistic: together they recover 21 QuALITY points and 18 ContractNLI points versus the previous coordinate mapper.
- The best candidate is materially improved but still below native 9B, so it is not promoted as a successful endpoint.

Four additional completed factorial cells are now running the same canonical screen: `local8-joint-content`, `same8-joint-cache`, `local4-head-content`, and `same8-joint-content`. Six missing cells are fitting from the identical frozen 200-document, four-boundary token list on six additional H100s. A 16-token exact receiver-transition refinement is also running on a separate pair. This fills the interaction table instead of inferring a winner from training NRMSE or continuation KL.

Commit `8e778c6c` removes the unused source LM-head projection from cache-transfer prefill. The production fused timing CLI is being rerun on two H100s with this cache-only path and writable local result roots. This optimization can reduce overhead versus native 27B, but it cannot by itself make sequential source prefill faster than running the 9B source model alone. The realistic acceptance target remains quality above native 9B with useful TTFT speedup versus native 27B.

## 07:03 UTC expanded factorial and timing result

Four more matched candidates completed the same real screen:

| Candidate | Layer alignment | Attention transform | Key space | QuALITY | ContractNLI |
|---|---|---|---|---:|---:|
| `local8-joint-content` | local monotone top-8 | joint cross-head | content | **0.69** | **0.56** |
| `same8-joint-content` | same-phase top-8 | joint cross-head | content | 0.56 | 0.43 |
| `same8-joint-cache` | same-phase top-8 | joint cross-head | cache | 0.56 | 0.44 |
| `local4-head-content` | local monotone top-4 | head-preserving | content | 0.41 | 0.36 |

The best interaction is now unambiguous: local monotone layer neighborhoods, a joint cross-head attention transform, content-space key fitting, and a wider top-8 source band. `local8-joint-content` improves over `local4-joint-content` by 6 QuALITY points and 4 ContractNLI points, while removing either local alignment or cross-head mixing loses 13 to 28 points. It is promoted to a five-benchmark M0 screen and a matched 1,024-token replay screen. It still has not cleared native 9B on the two completed benchmarks.

The production two-H100 timing run completed with fused mapping and cache-only source prefill on a 7,353-token QuALITY item:

| Mode | Median TTFT | Speed versus native 27B |
|---|---:|---:|
| native Qwen3.5-9B | 255.2 ms | 3.17x |
| mapped M0, context split | 407.9 ms | **1.98x** |
| mapped M0, full split | 383.0 ms | **2.11x** |
| native Qwen3.8-27B | 809.3 ms | 1.00x |

For the context split, the measured median components were 250.6 ms source prefill, 54.2 ms mapping, 1.9 ms transfer, and 86.8 ms receiver decode. Cache-only prefill therefore preserves an almost 2x speedup versus native 27B, but the sequential architecture remains 152.7 ms slower than native 9B because the source prefill alone approximately equals the native-9B request. Meeting a literal faster-than-native-9B TTFT target requires overlapping or avoiding source prefill, not only improving mapper quality.

## 07:11 UTC full stage-1 factorial

All remaining matched stage-1 cells completed and were evaluated through the same canonical 100-example downstream path:

| Candidate | QuALITY | ContractNLI |
|---|---:|---:|
| `local8-joint-content` | **0.69** | **0.56** |
| `local8-joint-cache` | 0.64 | 0.55 |
| `same4-joint-content` | 0.63 | **0.56** |
| `same4-joint-cache` | 0.64 | 0.55 |
| `local4-joint-content` | 0.63 | 0.52 |
| `local4-joint-cache` | 0.61 | 0.50 |
| `same8-joint-content` | 0.56 | 0.43 |
| `same8-joint-cache` | 0.56 | 0.44 |
| `local8-head-content` | 0.45 | 0.32 |
| `local4-head-cache` | 0.43 | 0.38 |
| `local4-head-content` | 0.41 | 0.36 |
| `same8-head-cache` | 0.37 | 0.29 |
| `same8-head-content` | 0.35 | 0.30 |
| native Qwen3.5-9B | 0.83 | 0.76 |

The interaction is not explained by any single switch. Joint cross-head attention fitting is necessary. Local monotone alignment is most useful with the wider top-8 band. Content-space keys then add 5 QuALITY points and 1 ContractNLI point over the matched `local8-joint-cache` arm. The completed table supports `local8-joint-content` as the stage-1 winner, but it remains 14 and 20 points below native 9B on the two primary screens.

Receiver replay improves the promoted mapper but does not close the gap: at 1,024 replay tokens it reaches 0.72 QuALITY and 0.66 ContractNLI, still below native 9B at 0.83 and 0.76.

The promoted mapper's larger joint attention maps increase fused M0 TTFT to 456.1 ms for the context split and 434.3 ms for the full split. This is 1.77x and 1.86x faster than native 27B respectively, but slower than the smaller attention-oriented mapper because joint maps increase mapping cost. Quality and speed therefore both enter the final promotion decision.

Raw benchmark and timing logs are archived under `raw/` in this result directory. `SHA256SUMS` currently covers 17 evidence files and can be verified from the repository root with `shasum -a 256 -c results/qwen35-improvement-20261022/SHA256SUMS`.

## 07:16 UTC promoted five-benchmark screen

The promoted `local8-joint-content` stage-1 artifact completed the full canonical long-context screen:

| Benchmark | native 9B | mapped M0 | native 27B |
|---|---:|---:|---:|
| QuALITY | 0.830 | 0.690 | 0.830 |
| ContractNLI | 0.760 | 0.560 | 0.770 |
| LongHealth | 0.850 | 0.720 | 0.900 |
| LongBench v2 | 0.505 | 0.371 | 0.557 |
| BAMBOO PaperQA | 0.857 | **0.893** | 0.881 |
| simple mean | 0.760 | 0.647 | 0.788 |

This is a real but task-specific success: the transferred cache beats both native 9B and native 27B on BAMBOO PaperQA, while the five-benchmark mean remains 11.4 points below native 9B. The result rules out a universal failure of the handoff, but also shows that the remaining discrepancy is concentrated in tasks requiring exact entailment, answer-option discrimination, and long-horizon state preservation. The next iteration therefore starts from this promoted layer/coordinate mapper and trains matched KL, multi-step transition, and transition-plus-state corrections before another downstream promotion decision.

## 08:28 UTC exact cache-reuse probe

The promoted mapper also passed an exact typed-cache reuse probe on two H100s with a 7,512-token prompt, 32 greedy receiver tokens, 3 warmups, and 30 measured repetitions:

| Arm | Median end-to-end latency | Reduction versus cold transfer |
|---|---:|---:|
| cold source prefill + map + receiver continuation | 2,103.7 ms | baseline |
| source-cache hit + map + receiver continuation | 1,853.2 ms | 250.6 ms |
| mapped-cache hit + receiver continuation | **1,700.0 ms** | **403.7 ms** |

All three transfer arms produced identical mapped states, first receiver token, and 32-token continuation. The resident source and mapped parent caches were unchanged, and the probe recorded per-device resident and peak HBM. This validates exact reuse and quantifies the avoidable source-prefill and mapping costs.

The version-2 probe added a directly matched native-Qwen3.5-9B arm and separate one-token TTFT measurements:

| Arm | Median TTFT | Speed versus native 9B | Median 32-token request |
|---|---:|---:|---:|
| native Qwen3.5-9B | 264.6 ms | 1.00x | **1,090.2 ms** |
| cold transfer | 449.9 ms | 0.59x | 2,074.2 ms |
| source-cache hit | 203.0 ms | **1.30x** | 1,825.5 ms |
| mapped-cache hit | **51.9 ms** | **5.09x** | 1,676.4 ms |

This closes the latency question precisely. Reusing a source cache already beats native 9B on TTFT, and reusing a mapped cache is 5.09x faster, with identical mapped state, first receiver token, and receiver continuation across all transfer arms. Cold sequential transfer remains slower than native 9B because it still performs source prefill and mapping on the request path. The 27B receiver is also slower over a full 32-token generation, so the transfer system is a TTFT Pareto optimization, not a throughput win. Quality must still reach the native-9B frontier before the combined target is met.

## 09:00 UTC task-matched stage-2 breakthrough

The first document-boundary, task-choice stage-2 artifact completed at held-out choice KL 0.1417 on step 104. Artifact SHA-256: `1f49680b9d0252739773556f4d1d6f1accf2e171e152918a2db904efdf98ee30`.

| Benchmark | stage-1 mapped | task-choice mapped | native 9B | native 27B |
|---|---:|---:|---:|---:|
| QuALITY | 0.69 | **0.70** | 0.83 | 0.83 |
| ContractNLI | 0.56 | **0.81** | 0.76 | 0.77 |

This is the first transferred artifact in the campaign to beat both native models on ContractNLI, by 5 points over native 9B and 4 points over native 27B. It validates the root-cause diagnosis: mapping only the document boundary, replaying the question/options natively, and optimizing choice-restricted answer KL fixes a failure that generic continuation KL did not.

The completed five-benchmark screen shows that the improvement generalizes beyond the two training pools:

| Benchmark | stage-1 mapped | task-choice mapped | native 9B | native 27B |
|---|---:|---:|---:|---:|
| QuALITY | 0.690 | 0.700 | 0.830 | 0.830 |
| ContractNLI | 0.560 | **0.810** | 0.760 | 0.770 |
| LongHealth | 0.720 | **0.860** | 0.850 | 0.900 |
| LongBench v2 | 0.371 | 0.433 | 0.505 | 0.557 |
| BAMBOO PaperQA | **0.893** | 0.857 | 0.857 | 0.881 |
| simple mean | 0.647 | **0.732** | 0.760 | 0.788 |

The task-choice mapper gains 8.5 macro points over the promoted stage-1 base and comes within 2.8 points of native 9B. It beats native 9B on ContractNLI and LongHealth, ties it on BAMBOO, and remains below it on QuALITY and LongBench v2. Combined with mapped-cache-hit TTFT at 5.09x native-9B speed, this is a much stronger quality-speed Pareto point, but it does not yet satisfy the user's requirement of matching or beating native-9B quality overall. Grouped recurrent-coordinate, transition, and rank-32 task-choice arms remain active.

The consolidated quality-speed frontier and canonical benchmark screen are rendered in `qwen35-task-choice-pareto.png` and `qwen35-task-choice-pareto.pdf`. The mapped-cache-hit point uses the exact cache-reuse TTFT probe. Its quality is the task-choice artifact's canonical five-benchmark mean because cache materialization is outside the measured request path and does not alter the mapped state.

## 09:20 UTC grouped recurrent-coordinate breakthrough

The QK-group/value-head-specific recurrent-coordinate arm reached held-out choice KL 0.1191 at step 96. Its initial save exposed a real artifact-assembly bug: finalization copied the stage-1 base metadata instead of the initialized grouped artifact metadata, causing rank-3 coordinate factors to be validated as shared rank-2 factors. Commit `671c03d9` fixes this and adds an end-to-end regression assertion. The completed best checkpoint was recovered without retraining and saved as SHA-256 `bea776a82d680e2112491c9e3860a8aa32d6ef63b28deec1d2cde89fe6a123b4`.

Canonical 100-example acceptance:

| Benchmark | shared task-choice | grouped task-choice | native 9B | native 27B |
|---|---:|---:|---:|---:|
| QuALITY | 0.70 | **0.81** | 0.83 | 0.83 |
| ContractNLI | **0.81** | 0.79 | 0.76 | 0.77 |
| two-benchmark mean | 0.755 | **0.800** | 0.795 | 0.800 |

The grouped mapper is the first transfer candidate to exceed native 9B on the primary two-benchmark mean, while matching native 27B's mean. It trades 2 ContractNLI points for 11 QuALITY points relative to the shared task-choice mapper.

The full canonical screen completed as follows:

| Benchmark | grouped task-choice | native 9B | native 27B |
|---|---:|---:|---:|
| QuALITY | 0.810 | 0.830 | 0.830 |
| ContractNLI | **0.790** | 0.760 | 0.770 |
| LongHealth | **0.860** | 0.850 | 0.900 |
| LongBench v2 | 0.423 | 0.505 | 0.557 |
| BAMBOO PaperQA | **0.893** | 0.857 | 0.881 |
| simple mean | **0.755** | 0.760 | 0.788 |

This is within 0.54 accuracy points of native 9B on the five-benchmark mean and beats native 9B on three of five benchmarks. LongBench v2 is now the dominant remaining quality gap. At the previously validated mapped-cache-hit deployment point, the grouped artifact therefore delivers 5.09x native-9B TTFT speed at near-native aggregate quality. It is promoted as the current Pareto winner, while LongBench-focused and broader-data iterations continue.

The matched shared-coordinate rank-32 arm stopped at held-out choice KL 0.1578 and scored only 0.70 QuALITY and 0.78 ContractNLI. It is dominated by both the rank-16 shared arm and the rank-16 grouped arm, so additional unstructured rank is not the limiting factor. Its H100 pair was immediately recycled into grouped QuALITY-focused training.

## 10:01 UTC targeted refinements

Two additional task-matched candidates completed and were rejected by canonical 100-example screening:

| Candidate | held-out choice KL | QuALITY | ContractNLI | two-benchmark mean |
|---|---:|---:|---:|---:|
| grouped Pareto winner | 0.1191 | **0.81** | 0.79 | **0.800** |
| QuALITY-only shared | 0.1538 | 0.76 | 0.62 | 0.690 |
| choice KL + 64-token transition | 0.1718 | 0.69 | **0.80** | 0.745 |

The QuALITY-only arm overfit its narrow task pool and lost 17 ContractNLI points versus native 9B. Adding a 64-token transition term preserved ContractNLI but reduced QuALITY by 12 points versus the grouped winner. Neither is Pareto competitive, confirming that task breadth and grouped recurrent coordinates matter more than these isolated objective changes.

The first LongBench-inclusive launch exposed two separate integration limits. Full prompts above 32,768 tokens are now skipped without truncation by commit `b067daa5`, matching the benchmark's no-truncation policy. The next 30,720-token runs exposed peak-memory growth in content-space RoPE conversion: every long source-band key tensor was materialized at once before the already chunked joint projection. Commit `6fbb2010` now performs inverse source RoPE, joint mapping, and target RoPE in position-correct sequence chunks. The LongBench-only and mixed-pool retries are active at the 30,720-token cap.

## 10:25 UTC grouped QuALITY-only rejection

The recovered grouped-coordinate QuALITY-only checkpoint reached held-out choice KL 0.1845 at step 104 and was saved as SHA-256 `9ee3bd4de331ed76a3d824fae9f72ae692c4dbdbcde3ef65b2e5330cdad41366`. Canonical screening scored 0.74 QuALITY and 0.67 ContractNLI, for a 0.705 two-benchmark mean. This is below the grouped Pareto winner's 0.81, 0.79, and 0.800 respectively. The narrow arm is rejected because its lower training loss did not translate into downstream retention and it lost 12.5 points of primary-task mean.

## 11:06 UTC long-context training memory diagnosis

The 30,720-token LongBench arms exposed three distinct peak-memory sources in sequence: full-band content-space RoPE conversion, a 4,096-token joint-map scratch tensor, and eager full-band cross-GPU cache copies. Commits `6fbb2010`, `3f074216`, `faf1755b`, and `fd575535` now stream RoPE and cross-GPU transfer in 128-token chunks and activation-checkpoint the joint projections. The fixes pass 42 focused map/refinement tests.

Even after those changes, training all attention, convolution, and recurrent corrections retains too much differentiable receiver-cache state for an 80 GB H100 at 30K tokens. The active experiment therefore freezes the already promoted attention and convolution maps and trains only the grouped recurrent correction, which directly targets the measured long-horizon state drift. The LongBench-only recurrent arm has completed its first optimizer evaluation without an OOM: step 4 held-out choice KL is 0.0635 versus 0.0591 at initialization. A balanced QuALITY, ContractNLI, and LongBench recurrent arm is running in parallel. Neither arm is promotable until canonical downstream screening completes.

An interim artifact recovered at the improved step-8 held-out KL of 0.0555 was screened immediately. It preserved the grouped winner's QuALITY, ContractNLI, LongHealth, and BAMBOO scores exactly at 0.81, 0.79, 0.86, and 0.893, but LongBench v2 fell from 0.423 to 0.412. Its five-benchmark mean is 0.753, so the checkpoint is rejected rather than promoted. This is important negative evidence: lower choice KL on five very long training documents is not sufficient, and narrow LongBench-only recurrent fitting can overfit without improving the canonical 97-example LongBench screen. The balanced recurrent arm remains the higher-value active candidate.

The balanced QuALITY, ContractNLI, and LongBench recurrent checkpoint at step 8 also failed the downstream gate despite improving held-out choice KL from 0.1131 to 0.1026. Its canonical scores were 0.80, 0.79, 0.86, 0.412, and 0.881, for a 0.749 mean. Relative to the promoted grouped mapper, it lost one point on QuALITY, 1.03 points on LongBench v2, and 1.19 points on BAMBOO while leaving ContractNLI and LongHealth unchanged. It is rejected. The evidence now shows that early recurrent-only choice-KL improvements are not a reliable proxy for the remaining LongBench gap; later checkpoints and the task-matched transition arm must beat the fixed canonical screen before promotion.

A later LongBench-only checkpoint reduced its three-document held-out KL further to 0.0499 at step 36, but canonical accuracy still did not improve. It scored 0.79 QuALITY, 0.79 ContractNLI, 0.86 LongHealth, 0.412 LongBench v2, and 0.893 BAMBOO, mean 0.749. LongBench remained exactly at the rejected step-8 value while QuALITY fell another point. This confirms the proxy discrepancy rather than a lack of optimizer convergence: recurrent-only fitting on the narrow LongBench split lowers its validation loss but does not generalize to the 97-example canonical screen. The run early-stopped at step 56 with step 36 still best; its final artifact SHA-256 is `e5457c9f1cd0717698e854d204d82853f062f5697b35c5161d598242731b6dcb`.

## 13:13 UTC balanced recurrent materiality gate

The smaller balanced recurrent sweep also plateaued. The 2e-5 arm early-stopped at step 44 with held-out loss 0.1092 versus 0.1117 at initialization, only a 2.2% reduction, and final artifact SHA-256 `7edd64149ae7f5a7d9b392bb989f0d9534cc68b6092bdbb0e85036a1cea362e8`. The larger 150-document arm improved from 0.11312 to 0.10252 by step 48, but that is effectively unchanged from its already screened and rejected step-16/step-8 neighborhood; subsequent evaluations regressed. It was stopped and its GPUs were reassigned rather than spending another multi-hour canonical screen on a proxy plateau. The freed pair now runs the second pre-registered task-matched transition setting, horizon 16 with weight 0.03, alongside horizon 16 weight 0.01 and horizon 64 weight 0.01.

## 13:35 UTC horizon-16 transition rejection

The first balanced task-matched transition arm, horizon 16 with loss weight 0.01, early-stopped with held-out composite loss 0.12093 versus 0.12391 at initialization. Its artifact SHA-256 is `cf99ff8aaca2d7be30fd8900a31e02fef52163abbad1b9c50694b7c61d898fda`. Canonical screening scored 0.80 QuALITY, 0.79 ContractNLI, 0.86 LongHealth, 0.42268 LongBench v2, and 0.88095 BAMBOO PaperQA, for a 0.75073 simple mean. It preserved the promoted mapper's LongBench score but lost one QuALITY point and 1.19 BAMBOO points, so it is rejected.

The horizon-64 weight-0.01 arm then early-stopped at step 32 with best held-out composite loss 0.12028 at step 12 versus 0.12404 initially. Its artifact SHA-256 is `0e3122703bb27a6d9d87a8c29c8b4ea71e53f90ba0bdc3a075d5baab6541aa7b`. Canonical scores were 0.81 QuALITY, 0.79 ContractNLI, 0.86 LongHealth, 0.42268 LongBench v2, and 0.88095 BAMBOO PaperQA, mean 0.75273. The longer transition horizon restored QuALITY but did not improve LongBench and remained 0.24 accuracy points below the promoted mapper's mean, so it is also rejected.

The final horizon-16 weight-0.03 arm early-stopped at step 28 with best composite loss 0.14534 at step 8 versus 0.14830 initially, a 2.0% reduction. Its artifact SHA-256 is `d18a35237f51e2b37cc09bf6189e082b85e334ae6b512075c070678209aea45a`. This is weaker proxy progress than both transition arms already screened, and those screens showed no LongBench gain, so the pre-registered materiality gate rejected it without another five-benchmark GPU sweep.

## Final campaign result

The promoted artifact remains the grouped-coordinate task-choice mapper, SHA-256 `bea776a82d680e2112491c9e3860a8aa32d6ef63b28deec1d2cde89fe6a123b4`. It reaches a canonical five-benchmark mean of 0.75511 versus 0.76046 for native Qwen3.5-9B, a remaining gap of 0.00535, while beating native 9B on ContractNLI, LongHealth, and BAMBOO PaperQA. With a mapped-cache hit, TTFT is 51.94 ms versus 264.56 ms for native 9B, a 5.09x speedup. The Pareto graph is unchanged because none of the recurrent-only or transition refinements improved the promoted quality-speed point.

The unresolved limitation is concentrated in LongBench v2: 0.42268 mapped versus 0.50515 native 9B. Multiple lower-loss LongBench, balanced recurrent, and transition objectives failed to improve that canonical score, showing that the remaining discrepancy is not fixed by more optimizer steps or a short recurrent transition penalty alone. A future campaign should change the representation or supervision signal rather than continue local refinement of this mapper.

## Whole-result acceptance recheck

The final acceptance loop was rerun over the archived raw outputs and live artifact rather than inferred from the report. The production five-benchmark evaluator shows the promoted mapper improved the original stage-1 result from 0.64680 to 0.75511 mean accuracy, a gain of 0.10831. It is therefore concretely better than the mapper that began this campaign. It does **not** fully satisfy the user's stricter quality requirement: native Qwen3.5-9B is 0.76046, leaving the promoted mapper 0.00535 lower overall.

The production cache-hit probe passed all integrity checks, including identical mapped state, identical top-1 and 32-token continuation, immutable parent caches, HBM accounting, and p50 coverage. Its public deployment path measured 51.94 ms mapped-cache-hit TTFT versus 264.56 ms native-9B TTFT, a 5.093x speedup. Cold transfer remains slower at 449.88 ms, so the speed requirement is satisfied specifically for mapped-cache reuse, not an uncached request.

All 48 archived evidence files passed SHA-256 verification, the promoted artifact retained SHA-256 `bea776a82d680e2112491c9e3860a8aa32d6ef63b28deec1d2cde89fe6a123b4` on both live Lambda hosts, both public CLI entry points loaded successfully, and 51 mapper/refinement/cache-hit integration tests passed. The acceptance conclusion is therefore: substantial and deployment-valid improvement, cache-hit latency target passed, aggregate native-9B quality target narrowly missed.
