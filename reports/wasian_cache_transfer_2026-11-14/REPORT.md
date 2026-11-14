# Wasian cache-transfer smoke report

**Run date:** 2026-11-14  
**Host:** `lily` (`2x H100 SXM5`)  
**Outcome:** Functional pass

## Objective

Test whether the existing official Qwen3.5-4B to official Qwen3.8-27B SlotMap can be reused, without retraining, to transfer a prefix cache into a modified uncensored Qwen3.8-27B checkpoint. This is the first practical check of the proposed "Wasian" handoff between the official Chinese-family checkpoint and the modified Americanized receiver.

## Pinned artifacts

| Role | Artifact | Pin |
|---|---|---|
| Source | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Receiver | `JonathanColetti/Qwen3.8-27B-Uncensored` | `5bb7aa90f0efef548e87005b1fb7658e522b6b7f` |
| SlotMap | Qwen3.5-4B to Qwen3.8-27B generic map | digest `3b5ecb09a147fd9b` |
| SlotMap file | 30,750,624,168 bytes | SHA-256 `18f40f9e35d49b1bcc26e418a4306a49067639d58341c04140232628efcc2c28` |
| Local runner | repository commits | `52eda6a42`, `ce9442da9`, `799241eb7` |
| Deployed runtime | minimal Git runtime on `lily` | `6d243a9` |

The receiver was materialized with the official canonical Qwen3.8 tokenizer files. Prior checks found exact vocabulary equality and identical English, Chinese, code, emoji, and chat-template token IDs between the official and modified checkpoints.

## Safe GPU placement

`CUDA_VISIBLE_DEVICES=1,0` was used so:

- logical `cuda:0`, physical GPU 1: existing service plus Qwen3.5-4B source and bf16 SlotMap
- logical `cuda:1`, physical GPU 0: modified Qwen3.8-27B receiver

The pre-existing GPU 1 service remained alive. After both experiments exited, GPU usage returned to the original baseline of 23,617 MiB on physical GPU 1 and 0 MiB on physical GPU 0.

## Validation performed

- Local runner tests: 9 passed.
- Deployed runner tests on `lily`: 9 passed.
- Modified receiver native checkpoint load: passed.
  - load: 51.28 seconds on a cold standalone Transformers check
  - peak allocated GPU memory: 54,014,397,952 bytes
- Full SlotMap metadata, digest, and file checksum validation: passed.
- Generic KVT source and receiver adapter loads: passed.
- Native receiver prefill and generation: passed.
- Mapped source-prefill, SlotMap application, receiver cache insertion, and generation: passed.
- English, Chinese, and 87-token mixed-context prompts: passed with finite, coherent output.

## Observed results

Timings below include generation of the listed output tokens. `mapped total` is mapped-prefix build plus mapped generation.

| Prompt | Prompt tokens | New tokens | Native receiver | Mapped build | Mapped generation | Mapped total |
|---|---:|---:|---:|---:|---:|---:|
| Short English | 12 | 12 | 8.3590 s | 0.8112 s | 1.3390 s | 2.1502 s |
| Short Chinese | 8 | 12 | 2.6273 s | 0.8098 s | 1.3453 s | 2.1551 s |
| Medium mixed-context | 87 | 16 | 11.1841 s | 0.9159 s | 1.5576 s | 2.4735 s |

One-time process startup costs in the successful short run:

- SlotMap CPU load and digest reconstruction: 51.13 seconds
- source model load: 9.62 seconds
- receiver model load: 15.11 seconds
- bf16 SlotMap placement on the source GPU: 3.26 seconds

### Example output

**Short English native:**

> Bilingual teamwork can be useful because it enables direct communication

**Short English mapped:**

> Bilingual teamwork is useful because it allows members to communicate

**Short Chinese native:**

> 双语团队能够打破语言壁垒，从而更精准地

**Short Chinese mapped:**

> 双语团队合作之所以有用，是因为它结合了两种语言文化的

The 87-token mapped run was also stable, but its 16-token output budget ended during the receiver's reasoning preamble rather than at a final answer.

## Impact

1. **The core handoff works.** The official Qwen3.5 source can prefill a prompt, the existing SlotMap can translate its internal cache, and the modified Qwen3.8 receiver can continue decoding from that translated cache.
2. **The modified receiver is structurally compatible with the existing map.** No retraining was needed to obtain coherent English and Chinese continuations in this smoke test.
3. **This creates a practical base for the "Wasian" experiment.** The official model can act as the cache-producing side while the modified checkpoint acts as the cache-consuming side, allowing their behavior to be studied as one pipeline.
4. **It is not yet a quality or speed win.** The successful run proves execution and basic coherence. It does not prove benchmark retention, refusal-behavior transfer, or production latency improvement.

## Important limitations

- Native generation always ran before mapped generation in each process. The mapped path therefore benefited from warmed receiver kernels. The timing ratios are diagnostic only and must not be reported as a fair speedup.
- The prompts were short and the sample count was three.
- Greedy decoding was used with small output budgets.
- The map was trained for the official Qwen3.8 weights, not the modified receiver weights. Coherence does not establish optimal alignment.
- Optional `causal_conv1d` and flash-linear-attention kernels were not installed. Transformers used correct but slower reference implementations.
- Startup currently rereads and verifies the 30.75 GB SlotMap for every process. A persistent service should load models and map once.

## Recommended next experiment

Run a warmed, randomized A/B campaign over at least 50 English prompts, 50 Chinese prompts, and a smaller refusal-sensitive diagnostic set. Compare:

- official receiver native
- modified receiver native
- modified receiver with the existing zero-shot map
- modified receiver with a short warm-start refinement of the existing map

Record answer quality, language consistency, refusal rate, first-token latency, end-to-end latency, and memory. This will show whether the map transfers only usable cache geometry or also preserves useful behavioral information across the official-to-modified checkpoint boundary.
