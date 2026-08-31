# B2 overnight KV-transfer speculative optimization

## Goal

Improve the verified B1 two-H100 speed-quality frontier for Qwen3-8B → Qwen3-32B-FP8 mapped-cache speculative decoding. Promote only results that are measured with free-running outputs, compared with both native baselines, repeated on held-out prompts, and fully reproducible.

## Starting checkpoint

B1 final policy:

- 8B prompt prefill on GPU 0.
- 50/50 direct-plus-ridge KV mapping into the 32B-FP8 cache on GPU 1.
- Exact target recomputation of the newest 256 prompt tokens.
- Constant 32-token proposals.
- Mapped/draft confidence-ratio threshold 100 with draft-top-2 guard.
- Known-mismatch bypass and bonus commits.

Verified B1 medians over four approximately 8K-token prompts and three repetitions:

| Method | TTFT | Total | End-to-end TPS | Decode TPS | Native-32B NLL |
|---|---:|---:|---:|---:|---:|
| Native 8B | 313 ms | 1,539 ms | 41.59 | 52.22 | 0.8008 |
| B1 mapped 8B→32B | 1,457 ms | 2,249 ms | 28.46 | 42.42 | 0.7697 |
| Native 32B-FP8 | 1,836 ms | 6,129 ms | 10.44 | 14.91 | 0.5400 |

B1 accepted 753/831 proposals (90.61%), matched native 8B in 9/12 runs, and matched native 32B in 0/12. Its NLL improvement over native 8B came from one of four policy-selected prompts, so this is a preliminary model-relative quality signal rather than a general quality result.

## Baseline bottleneck decomposition

Median or mean phase measurements from the final B1 artifact:

- 8B source prefill: 310 ms.
- Cache transfer and map: 178 ms.
- Exact 256-token target suffix repair: 164 ms.
- Boundary decode: 88 ms.
- Draft proposal work: median 1,222 ms.
- Target block verification: median 178 ms.
- Target rollback/replay: median 68 ms.
- Draft state synchronization: median 20 ms.

The three easy prompts accepted 189/189 proposals over three repetitions and required two verifier calls per run. The difficult prompt accepted 186/264 and required three verifier calls per run. The largest removable decode overhead is serialized verifier work on the second GPU while the draft GPU is idle. The largest TTFT costs are first-block drafting plus the 740 ms mapping/repair initialization path.

## Promotion gates

A B2 candidate must satisfy all applicable gates:

1. Preserve deterministic free-running output across repeated runs.
2. Report exact matches and common prefixes against both native 8B and native 32B.
3. Report native-32B continuation NLL, not coherence by inspection alone.
4. Improve at least one of TTFT, total latency, effective TPS, decode TPS, or target NLL versus B1 without an unbounded regression elsewhere.
5. Survive broader held-out prompts after policy selection.
6. Retain raw JSON, exact commands, model/config/mapper hashes, hardware, code revision, and failure notes.

## Experiment queue

1. **Optimistic next-block pipeline.** Overlap 32B verification of block `n` with 8B proposal generation for block `n+1`; reuse the speculative block only if block `n` is fully accepted, otherwise crop and discard. Disable bonus commits in the initial correctness gate.
2. **Small-first pipelined schedule.** Reduce TTFT with a short first block, then ramp immediately to 32 after acceptance.
3. **Policy calibration on held-out prompts.** Fit a lightweight mapped-versus-draft selector from margin, rank, and disagreement features, then freeze it before confirmation.
4. **Asymmetric K/V blend and repair.** Preserve stronger mapped keys while making values more conservative; select using free-running NLL and acceptance rather than cache cosine alone.
5. **Prompt-adaptive suffix repair.** Use boundary disagreement/confidence to select the smallest repair width that passes a frozen quality gate.
6. **Scale-up.** If an 8B→32B optimization promotes, apply it to 14B→32B and same-geometry FP8→BF16 controls.

## Live log

- 2026-08-31 06:42: campaign initialized. Both H100 80GB GPUs are idle with approximately 81 GB free each; 4.6 TB disk remains.
- 2026-08-31 06:42: B1 phase decomposition completed. The first implementation target is optimistic cross-GPU next-block pipelining because it can hide verifier latency without changing the selected model or mapping policy.
