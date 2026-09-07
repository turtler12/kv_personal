# DeepSeek V4 Full-Prompt KV/State-Transfer Campaign

**Dates:** 2026-09-06 to 2026-09-07
**Target:** `deepseek-ai/DeepSeek-V4-Flash-0731`
**Hardware:** 8 x NVIDIA H100 80GB
**Serving engine:** vLLM 0.25.0
**Production control:** DP4 x TP2, expert parallel, FP8 KV, block 256, DSpark width 7

## Goal and acceptance rules

Reduce DeepSeek time to first token without BM25, truncation, summarization, or
any other prompt compression. The real OpenAI-compatible streaming endpoint
must receive the full prompt. Quality must be measured from generated rollouts,
not hidden-state cosine or teacher-forced loss.

The campaign separates two problems:

1. **Exact repeated-prefix transfer.** Compute the target KV once, then move it
to another DeepSeek data-parallel rank.
2. **Cold first-touch synthesis.** Build approximate upper target cache/state
from cheaper full-prompt target computation, then decode with the full target.

DSpark only accelerates decode proposals. It verifies candidates against the
prompt state it receives. It cannot prove that approximate prompt state is
correct.

## Final result

### Promoted exact path: same-target LMCache transfer

This is the successful no-compression result. The full 13,338-token prompt is
prefilled once by DeepSeek V4. Its target-native KV is transferred to another
DeepSeek rank instead of recomputing the prefix there.

| Serial 13,338-token prefix | TTFT p50 | TTFT p95 | Relative |
|---|---:|---:|---:|
| Other-rank target recompute | 713.55 ms | 785.77 ms | 1.00x |
| Exact LMCache rank transfer | 252.24 ms | 285.73 ms | **2.83x faster** |

All five held-out seeds won, from 2.80x to 3.28x. The exact long-decode and
acceptance artifacts contain one output-hash group and no request errors. The
larger acceptance campaign recorded 127/127 deterministic rows with matching
outputs. At concurrency 8, cold versus shared-cache TTFT p50 was 1,672.48 ms
versus 471.74 ms, a 3.54x reduction.

This optimization applies after one request has paid the first target prefill.
It is useful for shared system prompts, documents, conversations, and fan-out.
It does not make a never-before-seen cold prompt cheaper.

**Operational limit:** LMCache 0.5.1 did not recover safely from an independent
cache-server restart. Coordinated model/cache restart worked, but the stack was
not promoted to production. Cache-aware rank affinity and single-flight fill
remain the preferred product design, with cross-rank transfer as spill.

### Research cold-prefill path: upper target-state surrogate

The best cold candidate keeps every prompt token. DeepSeek V4 native attention
still creates the model's real MLA, CSA/HCA, RoPE, and sparse-indexer state.
During prefill only, the final two routed FFN contributions are replaced with
zero. Decode and DSpark width 7 then use the complete target.

This is approximate state synthesis, not exact KV transfer.

| Matched serial 16-case LongBench v2 subset | Native DP4 x TP2 | Candidate TP8 | Change |
|---|---:|---:|---:|
| Accuracy | 8/16 (50.0%) | 9/16 (56.25%) | +1 item |
| Answer agreement | authority | 13/16 (81.25%) | 3 changed |
| TTFT p50 | 2,028.33 ms | 1,935.86 ms | **1.048x** |
| Median paired TTFT speedup | 1.00x | **1.156x** | 15.6% |
| Wall p50 | 2,059.95 ms | 2,016.83 ms | 1.021x |

On the frozen 60-item public LongBench v2 comparison, native scored 31/60 and
the candidate scored 33/60. Answers agreed on 49/60. There was one native-only
correct answer and three candidate-only correct answers. This single run does
not establish that the approximation improves quality. It establishes that no
aggregate accuracy loss was observed in this sample.

The candidate is not a production win. TP8 removes the four data-parallel
replicas. At concurrency 8, TTFT p50 was 9,020 ms versus 5,426 ms for native
DP4 x TP2, a 1.66x regression. The ratio-of-medians serial improvement was also
only 4.8%.

## Experiment log

### F00: architecture and baseline

The target has 43 layers and dedicated vLLM V4 code. Its state is not a generic
Transformer KV tuple. It includes compressed MLA state, hybrid CSA/HCA state,
sparse-indexer state, mHC residual streams, and routed-expert execution.

The production service was measured through the real streaming endpoint. A
representative 28,916-token control produced answer `B` in 8/8 trials. Native
TP8 TTFT p50 was 1,311.22 ms. A separate production DP4 measurement was
1,555.87 ms on that case.

### F01: initial hook, rejected as invalid

The first Python patch targeted
`vllm.model_executor.models.deepseek_v2`. DeepSeek V4 actually loads
`vllm.models.deepseek_v4.nvidia.model.DeepseekV4ForCausalLM`. Runs labeled
`f02-cutoff*.json` and `f03-projection-cutoff*.json` did not exercise the
intended V4 path and are retained only as negative diagnostic artifacts. They
must not be cited as algorithm results.

**Next decision:** insert a source-level hook in the actual V4 decoder.

### F02: actual V4 source hook

A derived vLLM image inserts one guarded call before the V4 decoder's native
attention path. The mounted hook records actual V4 layer entry and can run a
prefill-only target-state surrogate.

The first working mode preserved native attention/cache construction and
bypassed selected upper routed FFNs. With TP8 x DP1, all expert-parallel ranks
followed the same branch.

| Candidate | Representative TTFT p50 | Repeated answer |
|---|---:|---:|
| Native TP8 | 1,311.22 ms | B, 8/8 |
| Skip final 4 prefill FFNs | 1,228.81 ms | B 4/8, D 4/8 |
| Skip final 2 prefill FFNs | 1,270.57 ms | B 7/8, D 1/8 |

Skipping four FFNs was faster but unstable. Skipping two was selected for
held-out evaluation.

**Next decision:** evaluate cutoff 41 on public LongBench and a matched serial
subset. Reject if throughput or quality fails.

### F03: direct frozen cache projection, rejected

A more aggressive path projected a lower-layer hidden stream through upper
V4 compressed-KV, RoPE, compressor, and indexer projections, then attempted to
write the native cache without upper attention reads or FFNs. Parallel-stream
and sequential variants both stalled inside the V4 distributed runtime.

The failure was not a quality result. No valid rollout was produced. The likely
boundary is interaction among V4 cache compressors, indexer streams, mHC state,
and global expert-parallel synchronization. The candidate was stopped and the
baseline restored after each attempt.

**Next decision:** do not claim direct cold KV mapping until it can be integrated
inside the engine scheduler rather than injected from a Python hook.

### F04: DP4 expert-parallel branch synchronization

Under DP4 x TP2, only the active data-parallel rank initially entered the
surrogate branch. Other ranks entered routed-expert collectives, producing a
deadlock. A research-only global prefill decision made every expert-parallel
rank follow the same branch during an isolated serial request.

The synchronized cutoff-41 arm completed, but regressed matched TTFT p50 to
2,273.55 ms. It scored 9/16. Because this global decision is unsafe when decode
and prefill coexist on different DP ranks, and because latency regressed, the
mode was rejected.

### F05: held-out quality and latency confirmation

The TP8 cutoff-41 candidate and native production were run serially on the same
16 LongBench v2 cases with unique cache salts. Candidate answers agreed with
native on 13/16. Candidate-only correct count was 2 and native-only correct
count was 1. Median paired TTFT speedup was 1.156x, but three long cases had
large regressions and the aggregate p50 ratio was only 1.048x.

The broader 60-item candidate run completed with no request failures and scored
33/60. Its C8 latency regression rejects it as a production topology.

### F06: rollback and final decision

After every failed or completed arm, the experimental transient service was
stopped, HBM release was checked, and the original `deepseek-v4.service` was
restarted. The final check returned the expected model ID from `/v1/models`.

## What worked, and what did not

- **Worked well:** exact same-target KV transfer for repeated full prefixes.
  It gave 2.83x serial and 3.54x C8 TTFT reductions with no observed output
  degradation.
- **Worked modestly:** cold upper-state approximation. It retained sampled
  aggregate accuracy and gave a 15.6% median paired serial speedup, but only a
  4.8% ratio-of-medians gain.
- **Did not work:** Python-level direct projection into V4 upper caches. It
  stalled in the distributed serving runtime.
- **Did not work:** DP4 global surrogate branching. It was slower and unsafe
  under mixed concurrent request phases.
- **Not used:** prompt compression, BM25, truncation, or summarization.

## Reproduction artifacts

- Exact transfer campaign: `DEEPSEEK_V4_KV_TRANSFER_CAMPAIGN.md`
- Cold-state implementation: `research/kv-transfer/deepseek_v4_fullkv/`
- Cold-state raw results: `results/deepseek-v4-full-kv-transfer-20260906/`
- Exact-transfer raw results: `results/deepseek-v4-kv-transfer-20260904/`
- Figures: `results/deepseek-v4-full-kv-transfer-20260906/figures/`

## Recommended next engineering step

Productionize exact prefix affinity and single-flight fill first. Route a
prefix hash to the DP rank already holding its target-native cache. Replicate
through LMCache only when the owner is overloaded. For never-before-seen cold
prompts, move the V4 projection experiment into vLLM's C++/CUDA scheduler and
preserve all compressor/indexer stream dependencies before spending on mapper
training.
