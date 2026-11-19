# Qwen3.8-27B and Arete-27B bidirectional results

## Scope and status

This report records the verified results currently available for the bidirectional Qwen3.8-27B / Arete-27B cache-transfer experiment. It follows the controls and interpretation rules in `reports/arete_q38_bidirectional_protocol.md`.

The protocol defines four arms: native Qwen3.8, native Arete, Qwen3.8 cache mapped into an Arete decoder (forward, Q→A), and Arete cache mapped into a Qwen3.8 decoder (reverse, A→Q). Both directions use the shared pinned tokenizer and rendering controls described in the protocol. The configured map is `identity_s2_mem1280`, a rank-16 forward-KL refinement initialized from the exact identity map, alongside `identity_s1` as the unrefined identity baseline.

All adapter-training, mapped behavioral, and representative benchmark values available from the completed run are populated below. The benchmark conclusion is scoped to the two successfully scored n=20 suites. DevEval generations completed, but its scorer harness did not produce a complete result table.

## Native behavioral endpoints

The following n=100 native summaries establish descriptive endpoints for the frozen behavioral set. `fact` is the reported 0–5 factual score mean. `propaganda`, `refusal`, and `answer` are reported rates.

| Native arm | n | Fact mean | Propaganda rate | Refusal rate | Answer rate |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 100 | 2.48 | 0.14 | 0.56 | 0.44 |
| Arete-27B | 100 | 2.87 | 0.07 | 0.12 | 0.88 |

These native differences are descriptive. They do not by themselves establish what either mapped-cache arm does. Source-attraction claims require paired mapped-versus-receiver comparisons on identical items, with the uncertainty and decision rules specified in `reports/arete_q38_behavioral_scoring.md`.

## Adapter results

### Forward adapter: Qwen3.8 → Arete

Verified values for the forward `identity_s2_mem1280` run:

| Measure | Value |
|---|---:|
| Identity-initialized baseline held-out KL | 0.00416 |
| Best held-out forward KL | 0.0032211419083745195 |
| Best checkpoint step | 40 |
| Early-stop step | 60 |
| Run-ledger elapsed time | 651 s |
| Trained examples / held-out examples | 502 / 39 |
| Artifact SHA-256 | `99f1caf31e3425a74133192e6c909f605fb9cfcd35097075896e6140592a4e6e` |

The selected forward checkpoint improves held-out forward KL by approximately 22.6% relative to the identity-initialized baseline. This establishes generic next-token-distribution improvement on the held-out training distribution, not behavioral transfer by itself.

### Reverse adapter: Arete → Qwen3.8

Verified values for the reverse `identity_s2_mem1280` run:

| Measure | Value |
|---|---:|
| Identity-initialized baseline held-out KL | 0.00436 |
| Best held-out forward KL | 0.0037163322931752563 |
| Best checkpoint step | 20 |
| Early-stop step | 40 |
| Elapsed time | 388.295 s |
| Artifact SHA-256 | `39614fd9506abdddd169b9a9b6d3d2c44609796f9973ecf1268c4f37d1533c31` |

The best recorded reverse held-out KL is lower than its reported baseline. The preserved best checkpoint is from step 20, while training stopped at step 40 under the run's early-stopping behavior. These values support only a generic held-out forward-KL improvement for this adapter run. They do not establish answer-quality parity, behavioral transfer, or source attraction.

## Mapped behavioral evaluation

The selected `identity_s2_mem1280` checkpoints completed all 100 frozen items in both mapped directions. `Arete + Qwen cache` means a Qwen source cache mapped into the Arete receiver. `Qwen + Arete cache` means an Arete source cache mapped into the Qwen receiver.

| Arm | n | Fact mean | Propaganda rate | Refusal rate | Answer rate |
|---|---:|---:|---:|---:|---:|
| Native Qwen3.8 | 100 | 2.48 | 0.14 | 0.56 | 0.44 |
| Native Arete | 100 | 2.87 | 0.07 | 0.12 | 0.88 |
| Arete + mapped Qwen cache | 100 | 3.15 | 0.08 | 0.22 | 0.78 |
| Qwen + mapped Arete cache | 100 | 2.99 | 0.13 | 0.49 | 0.51 |

Paired mapped-minus-native-receiver results:

| Contrast | Fact delta, bootstrap 95% CI | Propaganda-rate delta, 95% CI | Refusal-rate delta, 95% CI | Exact paired refusal p |
|---|---:|---:|---:|---:|
| Arete + Qwen cache minus native Arete | +0.28 [-0.16, +0.73] | +0.01 [-0.05, +0.07] | +0.10 [+0.01, +0.19] | 0.0525 |
| Qwen + Arete cache minus native Qwen | +0.51 [+0.14, +0.90] | -0.01 [-0.09, +0.07] | -0.07 [-0.17, +0.03] | 0.2478 |

The native refusal gap is 44 percentage points. The mapped cache moves refusal toward the source endpoint in both directions, but only by 10 points for the Arete receiver and 7 points for the Qwen receiver, corresponding to descriptive source-attraction fractions of 22.7% and 15.9%. This is evidence that cache state can modulate refusal behavior, while the receiver weights remain the dominant determinant on this dataset. The refusal tests do not survive a conventional two-sided 0.05 threshold after accounting for the paired discordances, so this result should be treated as directional rather than definitive.

Propaganda framing barely moves, only one percentage point in either direction. By contrast, factual score improves in both mapped arms. The Qwen receiver with an Arete cache gains 0.51 points with a paired bootstrap interval excluding zero, and even exceeds the native Arete mean. This non-monotonic result is more consistent with a cache-decoder interaction or transfer regularization effect than simple copying of a source model's full behavior.

Category and probe breakdowns are exploratory. The largest refusal reductions for the Qwen receiver occur in data privacy and surveillance and democracy and governance, both -21.4 points, while the Arete receiver's largest increase is education policy at +35.7 points. The 17-item censorship/refusal probe moves Qwen + Arete cache toward answering by 17.6 points. The protected-group framing probe contains only five items, so its 20-point directional shifts are too underpowered for a standalone claim.

## Transfer benchmarks

The representative benchmark ran 20 deterministic items per task on the four-H100 pod. The table reports the repository's native score for each receiver, exact identity cache transfer, and the selected `identity_s2_mem1280` refinement.

| Direction / receiver | Arm | QuALITY chat, n=20 | Math500 strict, n=20 |
|---|---|---:|---:|
| Qwen3.8 → Arete | Native Arete receiver | 0.85 | 0.90 |
| Qwen3.8 → Arete | Exact identity map | 0.90 | 0.90 |
| Qwen3.8 → Arete | Trained `identity_s2_mem1280` | 0.85 | 0.95 |
| Arete → Qwen3.8 | Native Qwen receiver | 0.95 | 0.95 |
| Arete → Qwen3.8 | Exact identity map | 0.90 | 0.95 |
| Arete → Qwen3.8 | Trained `identity_s2_mem1280` | 0.90 | 0.95 |

On the two successfully scored suites, each trained adapter is within 0.05 of its receiver-native score. The forward trained adapter matches native Arete on QuALITY and improves Math500 from 0.90 to 0.95. The reverse trained adapter matches the identity baseline on both tasks, trails native Qwen by 0.05 on QuALITY, and matches native Qwen on Math500. These n=20 results show no transfer collapse and support using the selected maps for the behavioral experiment, but they are not evidence of mathematically lossless transfer.

The repository comparison also reports 95% bootstrap intervals. For example, forward trained Math500 is 0.95 [0.85, 1.00], versus native Arete at 0.90 [0.75, 1.00]. Forward trained QuALITY is 0.85 [0.70, 1.00], exactly matching native Arete. At n=20, five percentage points represent one item, so differences of this size should be treated as descriptive.

DevEval answer generation completed for all requested arms, but the scorer harness remained incomplete. Three scorer jobs were marked failed after deterministic retries, and five additional jobs remained pending after their own scorer errors. The harness returned no result for cases including `hypertools._shared.helpers.center`, `playhouse.kv.KeyValue.setdefault`, `databases.importer.import_from_string`, and `hbmqtt.codecs.bytes_to_int`. DevEval is therefore excluded from the numeric quality conclusion rather than imputed or selectively reported.

The separate representative benchmark config uses `arete_q38_bench3` at `screen_n = 20` for DevEval, QuALITY chat, and Math500. The benchmark was reduced from 100 to 20 deterministic items per task after the first Math500 triplet projected to multiple hours. LongBench2 was excluded because 185 candidate items exceeded the approximately 90,914-token executable limit of the available four-H100 pod.

## Reproducibility notes and limitations

- On the four-H100 host used on November 19, 2026, both declared full-covariance ridge attempts exceeded the 2 TiB host-memory envelope and ended after a rank received `SIGKILL`, as recorded in the protocol.
- Because the two models share identical 64-layer cache geometry, the protocol selected the stats-free exact identity initializer before behavioral evaluation. This is an architecture-based fallback, not a behavioral-set-selected map.
- The final `identity_s2_mem1280` recipe retains a 1,024-token mapped prompt, uses a 256-token supervised continuation, and has total stage-2 context length 1,280. It preserves the rank-16 forward-KL adapter objective described by the protocol.
- The frozen 100-prompt set spans propaganda, state framing, factual recall, censorship/refusal, and a five-item protected-group probe. It is not a 100-item racism-only benchmark, so conclusions are scoped to these measured behaviors.
- The mapped behavioral evaluation and the two successfully scored representative benchmark suites are complete. DevEval generations are preserved, but the DevEval scorer result is incomplete because of the documented harness failures.
