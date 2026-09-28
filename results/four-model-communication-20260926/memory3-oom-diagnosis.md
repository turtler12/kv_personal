# Memory3 backward OOM diagnosis

The seeded schedule reconstructs update 974 as `mesh-relation-32-2f0b917ef0c8106fcfaf15e3`, visit 1. Every one of the 973 completed case IDs matches the replay, and their logged query counts sum to 2,709. The failed update had eight factual queries with suffix lengths 37–39 tokens. The run records query metrics only after an update completes, so the failed query index is not recoverable from the preserved evidence.

The failed case has 1,219 Qwen source tokens, 1,289 Phi target-prefix tokens, and 1,307 sparse alignment edges. Its largest query has 39 suffix tokens, `P+Q=1328`, and attention proxy `Q*(P+Q)=51,792`.

The allocation size again matches the target-content shape exactly:

`32 layers * 1,289 tokens * 6,144 content width * 4 bytes = 1,013,710,848 bytes = 966.75 MiB`.

Because the traceback is at `query_loss.backward()`, the strongest bounded identity is one full fp32 target-content-shaped backward gradient or temporary. The evidence does not identify the precise autograd or MPS operation. Both the receiver CE/KL branch and cache-MSE branch meet at mapped target content, so naming either branch as the allocator would exceed the trace.

The stronger memory2 probe already covered larger static dimensions. Its target-maximum case had 1,321 target tokens, 1,336 edges, maximum query length 40, `P+Q=1361`, and attention proxy 54,440. It completed four visits at steps 5, 13, 27, and 33. The failed full-run case is 97.6% of its prefix length, 97.8% of its edge count, 97.5% of its maximum query length, and 95.1% of its attention proxy. Thus maximum prefix, suffix, alignment-edge count, and the simple attention proxy do not explain why update 974 failed after the larger cases passed.

The important coverage difference is duration and shape diversity. The probe completed 36 updates and 148 query backwards over nine repeated cases. The full run completed 973 updates and 2,709 query backwards across the much broader corpus before failing. Post-cleanup MPS allocated bytes were stable: 9,265,171,200 after update 1, 9,263,550,208 after update 973, with median 9,272,704,768. Driver bytes after cleanup also ended below their initial value. These counters do not support a simple monotonic live-tensor leak, but they do not measure backward peaks, contiguous free blocks, fragmentation, or retained backend graph/cache state.

Two explanations remain plausible and unproven. First, long-horizon shape diversity may alter allocator fragmentation or retained MPS graph/cache state even while post-cleanup counters remain stable. Second, query zero combines receiver CE/KL and cache-MSE at the full mapped cache, which may raise the backward peak. The latter is not sufficient by itself because the short probe performed the same combined backward on a larger prefix, and the failed query index is unknown.

A useful next stress panel should include the target-maximum case, the exact update-974 case, the source-maximum relation case, and a 64-token natural case. It should exercise every stored query of the failed case and record memory around receiver and cache-MSE backward phases separately. Any split or recomputed backward must preserve the scalar objective, query weighting, and parameter gradients in CPU tests. The decisive falsification is a replay through update 974 with per-query phase markers. A shorter shape-diversity soak is useful operational evidence but cannot establish long-horizon headroom.

The prepared follow-up expands this into 53 cases: the prior nine, both failure cases, all 42 training cases with Phi prefixes of at least 1,200 tokens, and deduplicated global alignment-density and source/target expansion extrema. Four complete visits produce 212 updates and 1,472 query losses. This materially broadens static-shape and repeated-backward coverage, but it remains shorter than the 973-update failure horizon.

This diagnosis used CPU tokenization and geometry-only alignment reconstruction. It loaded no model weights or capture tensors and makes no claim about transfer quality or retry success. Full hashes and measurements are recorded in `memory3-oom-diagnosis.json`.
