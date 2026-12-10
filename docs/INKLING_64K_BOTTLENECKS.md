# Why transfer was slower at 64K

The 17-layer route spends most of its critical path running early Small layers over the prefix. The compact route replaces that work with a shorter native Small prefix and a value correction from Mini. CPU-streamed projection passed the reference cache check and brought the genuine Mini route below native Small latency at every measured length.

All figures below come from three measured 65,536-token requests on DeepSeek's eight H100s, matched to native controls by the complete original token hash. The suffix is 1,024 document tokens plus the final boundary token. Native controls use tuned 16K chunks; the quality-bound Small service uses 2K chunks. Model startup is excluded. No new GPU work was run for this analysis.

## Exact Small17-assisted recipe

Recipe `1b1dee999d78886322f922344b1de3ebb23c6eecbbdcfe8284f1a2bc7d59c10f`: Mini6, Small completes blocks 0–16 over the full 64,511-token prefix and constructs global 17 K/V, exact early states, mixed affine map, fixed 1,024-token tail.

Measured median: **2.227 s transfer versus 1.881 s tuned native**, or 0.845×. The actual median-total trial contains:

| Sequential critical-path interval | Seconds |
|---|---:|
| Concurrent Small17 auxiliary and Mini6 | 1.629 |
| Map, scatter and handoff combined | 0.075 |
| Native opening | 0.142 |
| Receiver suffix through first token | 0.330 |
| Allocation and request setup | 0.051 |

The same 2K-chunk native service takes 2.851 s, so transfer is 1.28× faster against that slower control. The tuned 16K-chunk native control reverses the comparison. Increasing the auxiliary service's chunk size is a separate candidate requiring fresh state/quality validation; its cost cannot be replaced by a faster standalone timing from another schedule.

Mini's call takes 0.779 s and Small's 1.623 s inside the 1.629 s concurrent interval. Therefore **0.772–0.779 s of their calls overlap**: 47.6–48.0% of Small's call, and nearly all Mini's call. This is wall-call overlap, not a GPU utilization measurement. Summing the two calls would double-count that overlap. Small still contributes approximately 0.844 s beyond the entire Mini call.

Deleting the whole 75 ms map/scatter/handoff interval leaves **2.152 s** in that trial. A 3× speedup requires **0.627 s total**: another **1.525 s, or 70.9% of the remaining non-mapping time**, must disappear. Even the concurrent prefix phase alone exceeds the whole target budget by 1.002 s. Optimizing only the matrix multiplication cannot reach 3×.

The first trial has a 1.966 s map/handoff spike; it is retained, not silently discarded. Per-trial zero-bracket counterfactuals are 2.070 / 2.152 / 1.957 s, median 2.070 s. Subtracting unrelated medians would give a different answer. With an already-cached exact 12-token opening, measured median is 1.833 s; zeroing its 79 ms map bracket still leaves 1.753 s, requiring another 1.126 s reduction to reach 3×. That opening cache is a separate warm-template allowance.

## Genuine Mini compact reference route

Full 160 V-only index `72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`. Small processes 8,068 deterministic compact prefix tokens; Mini processes every original prefix token through five local blocks and the sixth block's K/V projections, skipping its global attention output.

Measured median: **2.400 s versus 1.885 s native**. The median trial's critical path is:

| Sequential interval | Seconds |
|---|---:|
| Concurrent compact Small and Mini feature capture | 1.130 |
| Raw feature export to CPU | 0.449 |
| CPU feature projection | 0.302 |
| Pool, correction, copy and handoff | 0.338 |
| Receiver through first token | 0.146 |
| Input preparation, allocation and setup | 0.035 |

The Small and Mini calls take 1.053 s and 1.129 s. Their overlap is 1.052–1.053 s, so **at least 99.88% of Small's call is hidden behind Mini**. This does not establish that concurrent execution is faster than serial execution: both share the same GPUs. The separately measured direct compact-native control is 0.404 s for prefix plus suffix, illustrating the substantial serving/contended-path cost without proving its cause.

Optimistically deleting **both** projection and the entire correction/transport bracket saves 0.640 s, leaving **1.760 s** in the median trial. Reaching the 0.628 s budget still requires **1.132 s, or 64.3% of everything left**. Across all three trials, the zero-bracket median is 1.742 s. Copy/export and source delivery must improve alongside mapping.

## Newer in-place route: measured but separate

Actual genuine-Mini in-place GPU trials are 2.816 / 1.236 / 1.176 s. The median has a 1.102 s feature producer and only 5.27 ms maximum receiver-rank patch time. Deleting that final patch alone leaves approximately 1.230 s; 3× still needs about 0.602 s additional reduction. The producer includes Mini capture, projection and publication, so the receipts do **not** isolate the full mapping cost or exact Small-prefill overlap. Rank wait/setup is not a native-prefill timer.

This genuine GPU route matched 2,240/2,304 target tensors on each short canary; it cannot inherit the CPU-reference quality result. The CPU-streamed projection below passed the same check. The 0.485 s in-place CPU **distilled** route uses a vocabulary student and zero live Mini layers; its 3.89× timing is not a speed claim for genuine Mini.

The zero-bracket calculations hold all other measured intervals fixed and remove more than pure matrix arithmetic. They are optimistic diagnostic bounds, **not measured optimized runs**. Actual changes to concurrency, kernels or features require new paired timing and quality.

Raw per-trial calculations, original hashes and source-file SHA-256 values: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-speed/bottleneck-analysis/bottlenecks.json`. Reproduce with adjacent `analysis.py`; it asserts exact prompt-set matching, phase closure within 1 ms, and overlap bounds. Existing plots: `docs/inkling/figures/fixed-tail-window2-speed.html` and `docs/inkling/figures/compact-grid-speed.html`.

## Genuine Mini with verified CPU-streamed projection

Mini reads the full older prefix through five local blocks and the sixth block's K/V projections. Small reads the opening, eight of each 64 older tokens, and the final 1,024 document tokens plus the boundary token. The V-only checkpoint is the same one scored on 100 QuALITY questions. On two verification prompts, all 2,304 target tensors per prompt were numerically equal to their reference. The latency prompts are separate from the quality prompts.

| Original input | Requests | Tuned native Small | Mini → Small | Speedup | Feature producer on representative trial | Maximum rank patch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 3 | 1.885 s | 1.432 s | 1.32× | 1.178 s | 0.128 s |
| 131,072 | 3 | 4.668 s | 2.601 s | 1.80× | 2.191 s | 0.279 s |
| 262,144 | 1 | 12.069 s | 6.030 s | 2.00× | 5.200 s | 0.661 s |

Each total includes the first Small token. The producer includes Mini execution, feature projection and publication. The producer and receiver operations overlap, so the diagnostic columns cannot be added to obtain a time breakdown. At 64K the entire 3× budget was 0.628 s. Even if all other wall time disappeared, the feature producer alone would have to fall from 1.178 s to at most 0.628 s. The same method answered 57/100 QuALITY questions correctly, versus 82 for native Small and 86 for native Mini. [Per-trial timings and observed long-context controls](inkling/figures/compact-long-speed.html) · [Three-arm quality and output lengths](inkling/figures/compact-value-quality100.html)
