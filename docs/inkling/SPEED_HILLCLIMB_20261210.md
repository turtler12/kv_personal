# Selector-free speed lane — 10 December 2026

## Contract

DeepSeek (`209.20.157.40`, eight H100s) is reserved until **17:44 UTC**. Measure real single-request time to the first Small output token, including allocation, fresh Mini computation, native opening, all mapping/copies, receiver loading, and native suffix. Model/checkpoint startup is excluded. Prefix caching is disabled. Keep every original token position and all six state groups; use only a fixed opening and fixed suffix, never a selector. Quality is a separate gate: these timing results do not establish answer retention.

All new containers carry `inkling.speed.owner=20261210`. The remote supervisor and independent hard-stop guard live under `/home/ubuntu/inkling-speed-hillclimb-20261210`. The guard stops new work at the deadline and launches the recorded prior-job recovery helper. The previous long-context supervisor remains paused; its original checkpoints, prompts, and completed results are preserved. Peer recovery is coordinated by the Inkling owner rather than issuing cross-host commands from this lane.

## Changes under test

- `inkling_depth_transfer.py`: actual Mini execution stops after 6, 12, 24, or 48 logical visits. Every rank reports exactly which visit count ran over every input token. The mapper requires a checkpoint fitted for that depth; no untrained shallow proxy is accepted. Native Mini controls explicitly restore all 48 visits.
- `inkling_fused_copy_kernels.py`, `inkling_fused_io.py`, and `inkling_fused_connector.py`: copy retained paged states with three grouped Triton launches (global KV, local KV, convolution), instead of hundreds of individual tensor operations. Check geometry, absolute block ownership, complete packed extent, and receiver finiteness before writing native pages. The mapper and state values are unchanged.
- `inkling_fused_transfer.py`: opt-in service connecting the depth contract and fused transport. All eight receiver load receipts remain mandatory.
- `inkling_depth_parity.py`: untimed comparison of full-48 capture and early capture using the same TP8 models, BF16 map weights, and mapping batch size. Hash every retained source state and all eight full packed receiver buffers. Optional CPU exports support an independent disk-mapper comparison.

## Verified measurements so far

Three fixed real-text prompts per context size, identical token hashes across relevant controls. Strongest measured native Small controls:

| Prompt tokens | Small TP8 native | Native chunk size |
|---:|---:|---:|
| 32,768 | 0.8622 s | 16,384 |
| 65,536 | 1.8813 s | 16,384 |
| 131,072 | 4.6448 s | 8,192 |
| 262,144 | 12.1390 s | 8,192 |

The 16K-chunk native deployment could not reserve enough KV memory for a 262K maximum context, including a retry at utilization 0.98. It was measured successfully with a 65,537 maximum. Do not describe its short-context timing as a deployment that already supports 256K.

First fused **trained 24-visit** transfer, native opening 12 and fixed document tail 64 (65 actual native suffix tokens): median **0.8004 s at 32K**, **1.3994 s at 64K**. These are only about **1.08× / 1.34×** faster than the strongest native controls. The first-ever fused request took **9.08 s**, including Triton compilation; that sample is retained, not discarded. Matched co-resident native controls are also recorded but are slower than the optimized standalone controls and must not replace them in the headline comparison.

At warmed 32K, one representative full transfer spent 27 ms allocating arenas, 464 ms on concurrent Mini/opening, 86 ms mapping and handoff, and 194 ms in the receiver path. The fused restore itself was approximately 13 ms. At 64K the receiver generation call still took about 0.33 s despite a roughly 15 ms fused restore. Next tests separate suffix query count (1/9/65 actual tokens) from long-position overhead, using trained 6- and 12-visit maps.

## Verification and durable evidence

- GPU gate: eight fixtures spanning lengths 1/4/9/1031, strided cache storage, nonidentity physical pages, all six state groups, and untouched native pages. Gather and restore matched the reference bit-for-bit. A nonfinite last packed element was rejected before any native KV write.
- Full versus early24 audit: all retained source states and every complete receiver rank buffer matched bit-for-bit on the three frozen Math, QuALITY, and RULER canaries. This proves cache parity, not answer quality.
- Local tests cover depth/neighbor contracts, full-depth native controls, rank/token traces, and fused descriptor ownership/extent checks.

Remote results: `/home/ubuntu/inkling-speed-hillclimb-20261210/results/`.

Read-back-verified Cloudflare R2 root: `r2:onetriangle-research/inkling-2/mini-to-small/hillclimb-20261210-speed/`.

Key completed result directories: `native-small-tp8-c8192-32-256k`, `native-small-tp8-c16384-32-64k`, `donor-depth-floors-c8192-32-256k`, `fused-io-gate-v1`, `fused-early24-32-64k-v1`, `fused-early24-depth-parity-v1`. Each corresponding `jobs/<name>/archive-verified.json` records the backup read-back. Failed startup and materialization attempts remain separate records and are not speed evidence.

## Terminal-state and transport checks

At 64K, trained depth12 with actual native suffix lengths 65/9/1 measured median 1.349/0.981/0.962 seconds. Depth6 measured 0.983/0.888/0.927 seconds. These are latency-only candidates: the shorter donor does not establish native-quality retention. Reducing the suffix from nine queries to one did not remove most receiver cost. An instrumented one-query receiver forward took about 165 ms of GPU time; instrumentation is excluded from speed claims.

`inkling_terminal_cache.py` skips the final donor global attention/MLP on early chunks after native K/V and their convolution states have been written. The final two scheduled chunks run completely to refill the attention/MLP convolution rings. Full-depth versus six-visit capture matched every retained source byte and every target byte at 16,385, 32,769, and 65,535 prefix tokens, including final one-token chunk cases. Evidence: `terminal-depth6-parity-v1`.

`inkling_peer_scatter.py` writes each unchanged BF16 matrix result directly into the eight CUDA IPC target buffers. It removes the central packed target staging allocation (about 2.3 GiB at 64K), retaining original token positions and all state groups. Eight-GPU fixtures and the same three real-prefix full-state parity gates passed. Evidence: `peer-scatter-gate-v1` and `peer-scatter-depth6-parity-v1`. This paragraph establishes numerical equivalence; an end-to-end timing improvement still requires measurement.

The independent disk mapper also reproduced all 2,304 target tensors exactly for each of two fresh development prompts, including positions. The audit used the same BF16 weights and 8,192-row GEMM shapes. Those exports include frozen prompt, deployment, checkpoint index, and capped diagnostic continuations; capped continuations are not official quality scores.

The native Small auxiliary floor (five local blocks and first global K/V prologue, without its global attention) measured 0.314 s at 32K and 0.615 s at 64K using 2K chunks. It excludes Mini, mapping, and final Small decoding. An 8K-chunk Small startup with 3.5 GiB KV was rejected: the planner requires 12.44 GiB at a 65,537 maximum context. This is a deployment constraint, not a measured latency result.

## Single-pass embeddings and native auxiliary floors

`inkling_capture_embeddings.py` captures the normalized native Mini input embeddings during the same prefill that creates its states. At 16,385 tokens, both current/previous-token embedding features matched the original separate embedding pass exactly. Retained source states and all eight mapped target buffers also matched the full-depth reference. Evidence: `singlepass-depth6-parity-v3`.

The complete trained Mini6 path with terminal-cache optimization, single-pass embeddings, and direct peer writes measured the following at 65,536 original tokens. Mini uses 8K chunks and co-resident Small uses 4K chunks. Every sample is retained, including the first new-shape compilation in the 65- and 9-token suffix cases.

| Actual native suffix | Three transfer trials | Median | Versus strongest measured native (1.8813 s) |
|---:|---|---:|---:|
| 65 | 3.0916, 0.8502, 0.9299 s | 0.9299 s | 2.02× |
| 9 | 3.1738, 0.7951, 0.9109 s | 0.9109 s | 2.07× |
| 1 | 0.8451, 0.8014, 0.7812 s | 0.8014 s | 2.35× |

The one-token case's median stage times were approximately 38 ms allocation, 383 ms concurrent Mini/opening, 82 ms mapping/handoff, and 268 ms receiver-to-first-token. Stage medians need not sum to the median total. These are **latency-only results**; they do not inherit the quality scores of the separate native-auxiliary candidate. All 18 paired rows and the backup read-back receipt are in `singlepass-depth6-tails-64k-v4`.

Native auxiliary floors, with all original positions processed and no capture/map/receiver decode:

| Last native K/V bank (zero-based) | Small chunks | 32K median | 64K median |
|---:|---:|---:|---:|
| 5 | 8K | 0.1664 s | 0.3230 s |
| 11 | 8K | 0.2666 s | 0.5456 s |
| 5 | 4K | 0.1933 s | 0.3736 s |
| 11 | 4K | 0.3169 s | 0.6470 s |

Each cell has three fixed real-text prompts. The 8K deployment fits both models with 12.5 GiB Small KV and 6.5 GiB Mini KV, but loading the original full mapper then ran out of GPU4 memory. The auxiliary-specific mapper therefore needs separate memory and complete-target parity gates before its timing can be linked to the stronger quality candidate.

At 09:54:56 UTC, the speed queue was paused and both owned DeepSeek services stopped. All eight GPUs were verified empty and handed to the official evaluation lane. The independent 17:44 UTC guard remains active. Receipt: `official-handoff-0955.json`.

## Quality-linked native auxiliary transfer (10:22 UTC)

The complete aux17 recipe now has a measured CUDA path: Mini6 at every original position, exact Small states before visit17, exact Small global K/V at5/11/17, mapped later global K/V and convolution states, native opening12, fixed document tail64. Its frozen recipe digest is `0834d7e99906ae9739ced6355b2e6a092f7507c1807a23cc95e90dd309997dad`. This is the separate candidate that scored11/12 on synthetic development, not an official benchmark score.

The optimized implementation leaves overwritten base matrices on CPU, computes only retained base states, gathers auxiliary features in512-row GPU blocks, and scatters directly into all receiver ranks. With canonical Small2K/Mini8K execution, **all4,608 complete target tensors matched the frozen quality implementation exactly** across two prompts. Small8K booted with both models and the pruned mapper, but failed exact parity at native visit0 `conv_attn`; this alternate numerical execution requires its own quality validation.

Three original65,536-token prompts measured transfer times **5.4743,2.1101,2.0641seconds**. The first-use compilation sample is retained. Matched co-resident native Small2K took **2.8744,2.8179,2.8731seconds**. Median transfer2.1101seconds is1.36× faster than that matched native deployment, but **slower than the strongest independent native16K-chunk result of1.8813seconds**. This does not satisfy the optimized-native speed target.

The two warm transfer trials spent1.539–1.559seconds in concurrent auxiliary/Mini capture,120–121ms mapping and handoff,85–90ms native opening,242–248ms receiver-to-first-token, and76–92ms allocation. Mini completed in0.666–0.704seconds while Small's auxiliary occupied1.535–1.554seconds: native auxiliary work currently dominates, not mapping.

Inkling GPU work stopped at10:22:39UTC, before its10:23handoff; all eight GPUs were verified empty and released to the quality lane. Cloudflare read-back verified10result files and32control files with zero differences at10:23:43. Evidence root: `r2:onetriangle-research/inkling-2/mini-to-small/inkling-aux-speed-window-20261210/`. Local results: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-speed/aux17-window/`. Runtime commit: `881232490`.

## Next candidate and booked validation sequence

The next speed slot prioritizes the newly nominated **aux17-mixed-tail1024** checkpoint, recipe `1b1dee999d78886322f922344b1de3ebb23c6eecbbdcfe8284f1a2bc7d59c10f`. It must receive its own complete target-state gate and timings; the earlier tail64 numbers do not apply to it.

A separate experimental implementation keeps only a deterministic Mini tail aligned to original 8K chunk boundaries, processing at most 16,383 transformer tokens while retaining all-position normalized input embeddings. The first five local blocks have a conservative 6,184-token history requirement for their retained windows. Only their six state groups plus global5 raw key/value convolution histories are declared available. Full global5 K/V and post-attention/MLP convolution states are explicitly unavailable; no mapper may consume them. A dedicated gate compares all 256 available rank tensors and every embedding row against full48 Mini before timing is allowed.

This candidate replaces late global output-convolution states with a separately trained native-Small convolution mapper. Auxiliary11 requires completed native Small5 states; auxiliary17 can use completed Small11. A source at the auxiliary's own K/V stop boundary has not completed attention and is rejected. These are new learned recipes requiring actual answer evaluation, even if bounded Mini source parity passes.

Optional exact 12-token opening reuse has separate caches for native and mapped timing arms. Each arm pays its own first native fill, and every hit records the exact token hash. No timed prompt is precomputed. A separate receiver path omits optional synchronized-logit timing RPCs while preserving native computation, sampling, prompt validation, and all physical cache-load audits. These serving changes are locally tested but have not yet received a GPU speed claim.

The next approved slot is bounded to 35 minutes after the official lane releases DeepSeek. Priorities are nominee64K paired n=3, nominee128K n=1 feasibility then n=3 if feasible, bounded-source parity, original-budget development QA for the cheaper auxiliary11 candidate, its64K/128K timing, and strongest feasible native controls. An altered Small8K schedule is a separate numerical/quality candidate; full tensor max/RMS/relative-L2 drift will be recorded rather than interpreted as exact equivalence. Optional phases yield to the slot deadline.

`inkling_speed_curve_plan.py` freezes matched real-text inputs through128K,256K,512K and1,048,575 input tokens. Both pinned model configs declare a1,048,576-token limit; the final input leaves one token for output. Longer latency-only inputs repeat frozen real-text tokens deterministically and are labeled accordingly. No unmeasured curve point is extrapolated.

## Prepared execution tickets (11:30 UTC)

The 35-minute controller is staged on DeepSeek at `/home/ubuntu/inkling-speed-window2-20261210/window.py`. Its CPU-only waiter requires a fresh host-owner lease and the controller independently verifies that all GPUs are empty. The official evaluation owner grants that lease after its native controls, archive checks, and GPU lock release. An independent server guard stops only this window's GPU containers at its deadline. The current global cutoff remains17:44 UTC.

Its final native controls use the previously measured native-floor implementation with automatic KV budgeting:16K chunks at64K,8K chunks at128K, and exactly the same three prompt token hashes as the transfer arms. These direct generate-to-token measurements are identified separately from HTTP TTFT. The optional co-resident8K auxiliary reuses the previously feasible64K deployment with12.5GiB Small KV and6.5GiB Mini KV;8GiB Small KV is below the observed native planner requirement. The new checkpoint still receives its own feasibility check.

A separate next-window entry point is prepared at `/home/ubuntu/inkling-speed-window3-20261210/window.py`, with a `PREPARED.md` and an unconfigured `ticket-template.json`. It requires a pinned candidate, its actual quality evidence, matching auxiliary chunk size, and a new lease before any GPU work. It covers32K–1M feasibility and measured repetitions, explicit faster-native controls, and fresh state gates per deployment. A candidate designated only for measuring its speed ceiling is restricted to at most64K and n=1. Neither this ticket nor its proposed memory reservations establishes a new performance result.

## Normalized Mini vocabulary helper

`inkling_embedding_table.py` captures Mini's pinned native embedding lookup and normalization for each vocabulary token once, with all TP ranks participating. A request then gathers the original token's current/previous-token rows in bounded batches. The previous row is the actual preceding original token, including across batch boundaries; only position0 has a zero predecessor.

For Mini’s actual 201,024×2,304 BF16 table, vocabulary storage is approximately 0.863 GiB. The existing full paired embedding arena is 9 GiB at 1,048,576 tokens. This is a storage calculation, not a measured latency improvement. The helper's separate native GPU audit compares every paired row against native lookup, but it is not integrated into the timed mapper yet. Eighteen focused CPU tests cover original-position boundaries, native rank participation, full byte-count validation, and corruption rejection; native GPU equivalence remains pending. The helper and audit are excluded from window2's frozen runtime.

## Window2 completed: December10,12:29UTC

The nominated mixed-Small17 auxiliary, Mini6, fixed1024-document-tail recipe (`1b1dee999d78886322f922344b1de3ebb23c6eecbbdcfe8284f1a2bc7d59c10f`) passed exact equality for all4,608 target tensors on two frozen QuALITY prompts. On three distinct frozen prompts per length, complete client TTFT medians were2.227125s at64K and4.132544s at128K. Paired Small2K controls were2.851336s and6.735989s. Against the strongest measured exact-prompt native controls, these are0.845× at64K and1.124× at128K; this is not a3× result.

The deterministic bounded-Mini/Small11/native5-convolution candidate (`af2df3e35951c7cf9b4752b689b110e702a4c3fb174ed8b6e83340c69a43de7d`) passed all256 retained source tensors and every embedding row at16,385/32,769/65,535 tokens, then all4,608 final target tensors against its reference overlay. It processes16,319 Mini transformer tokens for the64K request, with original absolute positions and no Mini global attention. Its64K n=3 median was1.654532s, but original-budget development scores were[1,0,0,1] (mean0.50 versus nativeSmall0.75), including one2048-token cap. Keep it diagnostic. Its128K observation was first-use only,4.711980s, not a warm median.

First-use compilation is retained in raw trials. Warm map/handoff is about75ms for the nominee at64K; the concurrent Small17 auxiliary dominates at1.54–1.62s. A separately labeled exact-template opening-cache diagnostic measured1.832637s warm, with the same cache allowance in the native arm; it is not the cold-request result.

The fresh128K/8K native control measured4.655179s. Fresh64K/16K starts failed because the native utility omitted the earlier text-only loading flag and ran short of KV memory, including after a.96-utilization retry. No timing was inferred from those failures. The report includes earlier archived text-only controls on the same host after exact equality of the three prompt-hash multisets:64K1.881283s and128K4.644751s. These prior measurements are explicitly identified.

A client-only audit bug attempted a second immutable target publication. The corrected audit compares reference and optimized overlays inside one unpublished transaction, from identical saved base bytes. Two regression tests and the actual GPU comparisons passed. Production service/checkpoint hashes were not changed. The recovery retained the original hard deadline; all window GPU processes were stopped and the host released12:29:57UTC to the official evaluator.

Report: `docs/inkling/figures/fixed-tail-window2-speed.html`, with matchingPNG/SVG/JSON. Full controls, plans and results were R2 download-readback verified12:32:20UTC; all four report artifacts were verified12:33:35UTC under `r2:onetriangle-research/inkling-2/mini-to-small/inkling-speed-window2-20261210/figures`. Original rows, stage components, quality outputs, parity receipts and failed-start evidence remain archived.

## Compact-grid window3: staged, GPU validation pending

The next bounded slot uses `/home/ubuntu/inkling-grid-speed-20261210/compact-window.py`, with the current frozen ticket and sole waiter recorded in `compact-ticket.json` and `compact-waiter-ready.json`. This is separate from the unconfigured full-cache window3 directory above. The official evaluator grants its 30-minute lease only after its current complete chunk has been scored, archived and released. The new controller and independent deadline guard own only compact-window containers.

Small reads the exact opening and the last eight tokens of each fixed 64-token document block, using consecutive compact positions. Its original fixed1024 document tail and question suffix are unchanged. A full native compact Small pass supplies all local and convolution state. The learned correction changes only its eight global K/V banks. Every original document token contributes to the correction; there is no content selector.

The two learned arms use the full160 training checkpoints: true Mini readout index `72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`, distilled readout index `1e2b69f821a66ee16266a33f5f981ad099d3b141f6ebe9ce408f03b294ba55ff`, and projection student index `33d10fd8a0424482acda337e50ba1600170c33881e3b66d7d734a92afbad3fc4`. The true arm consumes Mini’s first five local blocks, global5 K/V prologue and exact normalized input embeddings. Its proposed early exit omits global5 attention, whose output is not consumed. The distilled arm uses precomputed whole-vocabulary feature entries and deterministic causal means, with zero live Mini transformer layers. Vocabulary construction is model setup; per-request lookup, means, mapping and copies remain timed.

The implementation initially preserves the CPU reference’s projection chunking, pooling and correction math. This is deliberate: a faster GPU numerical path must receive an independent byte-error audit and answer evaluation. The state gate compares all2,304 final tensors per prompt against the two frozen QuALITY reference results. A separate Mini gate compares all global5 K/V rows and paired embedding rows against a full six-block pass at2,049,16,385 and65,535 tokens. Native whole-vocabulary lookup and per-prompt feature equivalence are also mandatory before the distilled arm is timed.

Five arms isolate the effects: full native Small; direct native Small on the fixed grid; native compact cache capture/reload; true Mini correction; and distilled correction. Original input hashes are identical across arms. Planned lengths are64K/128K, first-use n=1 followed by n=3, plus standalone text-only native controls using the fastest tested scheduling. All native-cache restoration, CPU math, device copies and first target-token work are charged. The report generator `scripts/inkling_grid_speed_report.py` excludes audit runs from latency and refuses unmatched native speedup comparisons. No compact-grid GPU parity, latency or answer-quality result is established by this staging note.

After the required64K/128K measurements and native controls, the compact ticket permits one256K distilled/grid diagnostic only if at least480seconds remain. This phase unloads Mini and uses the already audited whole-vocabulary table. A separately measured full native256K/8K-chunk control follows only if180seconds remain. These are n=1 feasibility observations, not a repeated median; partial runs and OOMs remain evidence rather than inferred values. The original30-minute deadline is unchanged.

The final compact ticket also adds the separately trained query-K/V checkpoint `1a483ad97a93ea297d6b5a8a22eaba21b83370daf3130b7c8bfdba9500389bfe`, with its own two-prompt final-state gate and64K n=3 (128K if time remains). Its results must not be merged with the V-only or distilled checkpoints. All staged checkpoint and reference files were Cloudflare download-readback verified12:56:25UTC. The pure CPU helper/source-trace tests do not establish GPU parity.

A pre-run timing audit moved fixed-grid index/input construction inside each request clock. A mocked-clock regression verifies both its inclusion and the identical total/phase first-token endpoint. No GPU results existed before that correction. The prepared capture-only arena helper additionally omits the unused Mini destination without altering source slot layouts; three CPU tests pass, but it remains excluded from this frozen deployment pending a GPU byte gate. At1,048,575 tokens, actual layout arithmetic predicts45.19GiB total current arena versus13.02GiB capture-only; these are memory calculations, not measured speed or fit claims.
