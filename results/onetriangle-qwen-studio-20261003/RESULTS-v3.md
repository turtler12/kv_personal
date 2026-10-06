# V3: Qwen3-8B prefill → Qwen3-32B decode

The v3 mapper successfully transferred usable cache state from Qwen3-8B to Qwen3-32B on its synthetic operational-document task. The run nevertheless **failed its predeclared overall acceptance gate**: changed-fact accuracy was 110/128, or 85.94%, below the required 90%. The frozen result is retained as a failed overall result rather than relabeled.

## System under test

Qwen3-8B prefills the complete context. A learned mapper removes source RoPE, maps source cache features to the receiver's 64 layers, and applies target RoPE. Qwen3-32B then receives only the query suffix and generates the answer. Model-forward pre-hooks verify that pure mapped transfer makes zero target-prefix forward calls.

Both base models remain frozen. The source occupies GPU 0, while the target is split 32 layers on GPU 1 and 32 layers on GPU 2. The selected mapper is the development-selected step-320 checkpoint, frozen before test access.

## Held-out task results

The held-out set contains 128 fresh synthetic operational documents with four questions each. Evaluation uses deterministic greedy non-thinking generation. The primary score is whitespace-normalized exact match plus EOS.

| Arm | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| Qwen3-8B source-native | 420 | 512 | 82.03% |
| Qwen3-32B native | 489 | 512 | 95.51% |
| Qwen3-32B with transferred cache | 504 | 512 | 98.44% |

This mapper was trained for a narrow synthetic task and evaluated on fresh documents from that task distribution. The transferred score exceeding native Qwen3-32B does not show general model superiority, recover native trajectories, or establish general-language quality. On the grounded single-service arithmetic category, source-native Qwen3-8B scored 36/128, native Qwen3-32B scored 107/128, and transferred Qwen3-32B scored 121/128.

## Complete time to first token

Complete TTFT includes source prefill, cache mapping and copying, receiver-cache cloning, and first-token generation. Both large-model paths use identical weight placement and BF16 SDPA. Checkpoint loading, HTTP, and SSH transport are excluded.

Each context-length bucket contains four documents and three timed repeats. All three arms answered 12/12 identifier questions in each bucket. The long contexts append neutral repeated filler, so these measurements show exploratory scaling behavior rather than broad long-context quality.

| Actual median Qwen tokens | Transferred TTFT | Native 32B TTFT | Speedup |
| ---: | ---: | ---: | ---: |
| 2,154 | 174.7 ms | 355.2 ms | 2.03× |
| 3,444 | 236.2 ms | 535.8 ms | 2.27× |
| 8,559 | 521.0 ms | 1,352.8 ms | 2.60× |

## Controls and limits

- Same-model reinjection reproduced generation token IDs in 8/8 cases.
- Repeated mapped-cache queries reproduced generation token IDs in 8/8 cases.
- The no-context control produced 0/128 exact held-out answers.
- Changing the revision in the source context produced the changed answer in 110/128 cases, or 85.94%. This failed the predeclared 90% threshold. Nine failures combined the original identifier prefix with the changed suffix; later fact blocks were more fragile.
- At 8,344 tokens, native and mapped cache reuse both answered 75% of the repeated four-question cycle. The total-time gain fell to 1.11× over 16 sequential questions because both paths reused prefill and decoding dominated. This is neither a concurrency benchmark nor a throughput benchmark.
- On 64 novel cross-record questions, transferred Qwen3-32B scored 10/64, source-native Qwen3-8B scored 10/64, and native Qwen3-32B scored 20/64. This demonstrates weak generalization beyond the trained question types, including native formatting and closed-thinking limitations. Every response is retained in [compositional-v3.json](compositional-v3.json).

These measurements support a narrow claim: a task-trained translator can make a small-model prefill useful to a larger decoder for this synthetic operational distribution. They do not support a claim about general model quality or interchangeable caches.

## Saved evidence

- [benchmark-v3/benchmark.json](benchmark-v3/benchmark.json) contains the frozen public-API result; [benchmark-v3/benchmark-rows.jsonl](benchmark-v3/benchmark-rows.jsonl) retains raw rows and generations.
- `training-v3/best.pt` is the locally saved mapper. It is intentionally ignored by Git because it is about 2.25 GB. [training-v3/best.manifest.json](training-v3/best.manifest.json), training logs, the native-development reference, and every development selection result are retained as small saved evidence.
- [frozen-evaluation-v3.json](frozen-evaluation-v3.json) records model pins, dataset hashes, selection, and the frozen mapper hash. [runtime-environment.json](runtime-environment.json) records the software and GPU environment.
- [benchmark-v3/independent-verification.json](benchmark-v3/independent-verification.json) recomputes scores and timing checks from raw outputs. All 19 integrity checks pass while overall acceptance remains failed.
- Development figures and [hybrid-v3.json](hybrid-v3.json) are separate exploratory evidence. Across four development documents, pure transfer and every tested hybrid repair budget scored 16/16; recomputing target-prefix layers only added latency.

The Qwen checkpoints are public, pinned models cached in memory-backed pod storage. That cache disappears when the pod stops. Local trained weights must therefore be copied out of ephemeral storage; only their manifests and hashes are expected to remain in Git.

## V4 follow-up status

V4 is a separate, preregistered follow-up. It uses independent random rollback revisions, 256 paired counterfactual training variants, and fresh development and sealed test splits generated with seed `20261005`. Training warm-starts from the frozen v3 step-320 mapper; the base models remain frozen.

The v4 plan was fixed before outcomes and is documented in [PLAN-v4.md](PLAN-v4.md). V4 has finished training and evaluation; its separate result is recorded in [RESULTS.md](RESULTS.md). Its held-out records differ from v3, so the v3/v4 accuracy comparison is not a paired estimate. Nothing in v4 overwrites the frozen v3 failure reported above.
