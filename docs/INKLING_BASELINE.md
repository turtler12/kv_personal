# Inkling 2 transfer benchmark

**Decision.** Can Mini read a prompt for Small and preserve the answers Small gets right, at substantially lower prefill latency? Run the same inputs through native Mini, native Small and Mini → Small. Publish the first results with quality scores and speedups through 256K. Extend the timing curve overnight with 512K and 1M. Select on the mapped score gap to Small among candidates that reduce wall time. The previous 2× target was an engineering milestone. Report the observed ratios, crossover and fastest quality-preserving configuration.

**The day-one adapter finished training at 01:28 UTC on December 8.** All 24 Mini and 24 Small captures passed verification. Each of the 288 fitted maps used 49,152 training rows. The FP32 weight files total 21,546,007,916 bytes (20.07 GiB). All maps passed CPU readback and separate SHA-256 verification after download from Cloudflare R2. The checkpoint is under `r2:onetriangle-research/inkling-2/mini-to-small/day1-20261207T2035Z/ridge/`, index SHA-256 `485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80`.

On six held-out next tokens, the native Small mean negative log likelihood was **0.448 nats**, versus **2.674 nats** with the fitted mapper. One chat example accounted for 89% of the gap. Where the target token was `ω`, its predicted probability fell from 0.482 to 0.00000321. All eight receiver ranks loaded the mapped prefix and processed the correct suffix token. These six tokens diagnose the handoff. The 64-question evaluation measures answer quality across the eight tasks.

**Answer quality on all 64 questions.** The fitted Mini → Small adapter scored **23.44%**, versus **72.45% for native Small** and **71.38% for native Mini**. The gap to Small was 49.01 percentage points. Of Small’s 44 full-credit answers, 12 retained full credit. On 29 questions both native models received full credit and translation scored zero. The translated answer outscored Small on three questions. Mini, Small and translated generation reached the output limit on 8, 5 and 31 questions respectively.

| Eight questions per task | Native Mini | Native Small | Mini → Small |
| --- | ---: | ---: | ---: |
| ARC | 100% | 100% | 62.5% |
| BigCodeBench | 37.5% | 62.5% | 0% |
| LoCoMo | 33.57% | 29.61% | 0% |
| LongBench v2 | 50% | 37.5% | 25% |
| MATH-500 | 87.5% | 100% | 12.5% |
| QuALITY | 75% | 62.5% | 75% |
| RULER | 100% | 100% | 12.5% |
| ZebraLogic | 87.5% | 87.5% | 0% |

The run’s R2 directory `three-arm-quality/` contains `paired.jsonl` (64 questions and all three answers), `interesting.jsonl` (47 flagged comparisons), `all-answers.jsonl` (192 scored attempts) and `verified.json` (download checksums). The native controls were joined by frozen prompt, model configuration and original run keys. Their API responses did not echo the served model revision, reasoning setting, prompt hash or token IDs. Translated runs recorded exact input IDs and receiver-side receipts. These scores describe one small exploratory panel.

**Boundary repair.** With the checkpoint frozen, we moved the handoff 63 tokens earlier on the same six 32K documents. Mini recaptured the shorter prefix and Small read the final 64 tokens. Mean next-token loss fell to **0.494 nats**, 0.047 above native Small. On the chat example, the gold-token probability rose to 0.499. The test has one gold token per document. Evaluate complete answers before drawing a conclusion about quality retention. Raw evidence and scores are under `selection-tail64/` in the run’s R2 prefix.

We also selected three complete questions by hashing eligible question IDs before seeing the repair outputs. Native Mini and Small each scored 3/3. With the same fitted checkpoint and 64 native suffix tokens, the translated path scored **1/3**. It solved MATH-500 algebra/509 (9 of 58 document tokens translated), failed BigCodeBench/576’s empty-list test (243 of 286 translated), and hit the output limit on RULER’s 8K multi-key lookup (8,702 of 8,733 translated). Recomputing the suffix can restore a local prediction while leaving long-range retrieval unreliable. The three diagnostics have their own paired evidence under `tail64-public-diagnostic/`. [Measured 32K latency and mapper replay](INKLING_LIVE_32K_CANDIDATE.md)

Primary status files are `/home/ubuntu/inkling-day1/logs/inkling-day1-train-20261207T2140Z/status.json` for training and `/home/ubuntu/inkling-day1/eval-a4f0ea119/status.json` for evaluation. The timing driver on the secondary host writes `/home/ubuntu/inkling-mini-day1/online-manual-20261207/status.json`.

**Run sequence.** Bring the 24 verified Mini captures to `inkling` and capture the remaining 21 Small documents. The first real Small document produced the same 288 tensors under both merge implementations. Assemble the training features, fit the 288 ridge maps, freeze the checkpoint, and score the six held-out boundary tokens. Then run Small from translated state on the 64 benchmark questions, join the two archived native controls, and measure the end-to-end latency curve. Reserve 512K and 1M for a separate overnight run. [Training design](INKLING_TRANSFER_PLAN.md)

For the first resident timing trial, run Mini across four H100s and keep the FP32 mapper on a fifth H100 on `deepseek_host`. Send the translated state to Small on all eight H100s on `inkling`. This uses 13 GPUs for the translated path and eight for native Small. The hosts are in different regions. Include serialization, hashing, transfer and loading in the measured latency. Record the bytes sent and the first-token time even when the transfer is slower. A short training-prefix smoke test exercises this deployment before it sees a benchmark prompt.

**Why speedup changes with length.** Both models read the full prefix. Mini loops 24 physical layers into 48 logical visits. Both models execute eight global visits with quadratic attention and 40 local visits with 1,024-token windows. Small uses 48 query heads and Mini uses 24, with head width 128 in both. At a fixed length, Small’s leading global query–key and attention–value arithmetic is therefore about twice Mini’s. As the prompt grows, the quadratic factor applies to *both* sides of the speed ratio. The MoE layers tell a different story: Small has 594B total / 17B active parameters, versus Mini’s 26.4B total / 5.4B effective active with looping. The observed ratio can exceed 2× or fall below it depending on kernels, parallelism, memory traffic, and the cost of handing the state to Small. [Mini architecture](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Small configuration](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json) · [Small model card](https://huggingface.co/thinkingmachines/Inkling-2-Small)

## Proposed first GPU run

1. **Establish how far one node can serve.** Use `inkling` (8 × H100 SXM) for native Small at TP8 and the primary transfer comparison. Assuming the 80 GB SKU, it has 640 GB nominal aggregate VRAM. The vendor lists 500 GB minimum for the main NVFP4 checkpoint. vLLM documents Hopper weight-only expert kernels and a verified 131,072-token H200 configuration; its published full-window configuration uses GB200. Verify model load, usable VRAM per rank and the fitted cache size with batch 1, one output token, chunked prefill, local-window eviction and speculative decoding disabled. Keep the receiver’s TP, hardware and kernel path fixed. Attempt Mini plus mapper on the same node within its remaining per-rank headroom. Record peak memory for each arm as context grows. [Small hardware requirements](https://huggingface.co/thinkingmachines/Inkling-2-Small#required-hardware) · [vLLM serving configurations](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Small)
2. **Use the second node where it helps.** `deepseek_host` (8 × H100 SXM) handles independent Mini feature capture, offline training preparation and scoring while `inkling` handles the receiver. Save both native controls’ answers on the frozen 64. The hosts in the supplied inventory are in different regions. If Mini has to serve remotely, time the real inter-region handoff and label its GPU budget separately. In an ideal BF16 cache, each model retains approximately 32.16 GiB of K/V at the full window: `(8 × 1,048,576 + 40 × 1,024) × 2 × 8 × 128 × 2` bytes. This is the logical payload at batch 1. Runtime page allocation, workspaces, duplicated buffers, convolution histories, mapper weights and hidden-state capture affect the actual high-water mark. Free memory across the two hosts cannot be pooled as one local TP8 node.
3. **Validate the state bridge, then train the day-one map.** Export and restore Small’s *own* cache and convolution state. Check continuation logits against native inference around the 1,024-token sliding window and across chunks. Verify Mini’s repeated visits. Fit Lily’s per-visit ridge map on separate training documents, check selection loss and freeze it for the three-arm pilot. Use the observed misses to decide whether to train the rank-16 correction. The 64 public questions stay outside fitting and selection. [Adapter recipe](INKLING_TRANSFER_PLAN.md)
4. **Measure the real chat path as well as the controlled sweep.** Add first-token streaming and server prefill timing to the existing quality calls. Join these measurements to each question’s scores, mapped span and native suffix. This lets us see a specific 24K conversation where transfer saved time but lost the answer. Use the separate raw-text timing sweep for comparisons at exact lengths. The current scoring client records total request time; the GPU implementation must supply the chat-path timings.
5. **Choose the next experiment from the misses.** Prioritize losses of answers native Small got right, especially retrieval and long documents. Our proposed quality target is an equal-task-weight score within two percentage points of Small, while also reporting the fraction of Small’s full-credit answers retained. The sample size makes this a direction for iteration. Publish the higher-quality candidate at each measured speedup, including any 1.5× candidate that preserves more answers than a 2× configuration. See the per-state substitutions below before increasing mapper capacity.

**Cloudflare R2.** The repository’s previous GPU backup records the bucket `onetriangle-research`. After discussion, verify access and use a fresh prefix such as `r2:onetriangle-research/inkling-2/mini-to-small/<run-id>/`. Store the frozen inputs and token boundaries, model and code revisions, training configs, mapper checkpoints, split IDs, all three raw answer streams, scorer results, interesting-case views, timing traces and hardware metadata. Write per-file SHA-256s, verify readback and upload a completion manifest after the objects verify. Keep reproducible model downloads and temporary full activation caches on the nodes. The run uses its own prefix regardless of what else is in the bucket.

## Time to first results

**The first 24 hours target a measured ridge baseline.** Fit a real Mini → Small adapter and freeze it for a paired comparison of all three paths. Save all 192 answers and flags, report quality retention relative to Small, and measure cold prefill and first-token latency through 256K. The timetable below is a set of engineering time budgets. GPU throughput, state compatibility and final quality for this pair still require measurement.

| Hours from kickoff | Work and evidence |
| --- | --- |
| 0–4 | Stage the pinned Mini and Small checkpoints and the serving runtime. Render the six-family training documents with the Inkling tokenizer. Start native controls when the endpoints are ready. Log model revision, precision, template settings and GPU layout. |
| 0–8, in parallel | Confirm the receiver can export and restore its **own** state and reproduce continuation logits. Test both sides of the 1,024-token eviction boundary and chunk boundaries. Cover the global KV cache, local tails, four convolution histories and Mini’s distinct logical loop visits. Confirm it again on the deployed receiver before scoring a translated answer. |
| 8–14 | Capture 24 training documents and six disjoint selection documents, four train and one selection per family. At 32,768 tokens per document both models each read 983,040 tokens. Sampling every 16th training position yields 49,152 paired rows per map. Use two compatible Mini visits plus the current and previous Mini token embeddings. Fit one uncentered ridge map per Small visit and state with λ = 0.01 and no intercept. Freeze the 288-map checkpoint after inspecting continuation loss on selection documents. [Fitter](../scripts/inkling_ridge_fit.py) |
| 14–22 | Finish the frozen 64-question panel. Native outputs can be ready in advance. Run the eight daytime lengths with three prompts per length on each arm (72 timing requests). Include the donor, mapper, data movement and receiver tail. Show regressions alongside the percentage of native Small’s correct answers retained. Preserve per-arm errors and coverage. |
| 22–24 | Publish the checkpoint digest, all answers, interesting cases, scores, measured speedups and memory limits. Verify important objects under the run’s Cloudflare R2 prefix. Run 512K and 1M in the overnight window after the daytime checkpoint is frozen; publish those separately. |

The first quality checkpoint uses forward-only ridge training. Teacher-answer generation and rank-16 KL refinement are follow-up experiments. If the self-cache check or TP8 state injection is still failing at hour eight, record the failing case, continue bridge work and publish any completed native controls separately. A native-only result does not establish translation or quality retention. [Full canonical training recipe](INKLING_TRANSFER_PLAN.md)

**Executable reference path.** The day-one corpus contains 24 train and six selection documents rendered with Inkling’s tokenizer. Its document-file SHA-256 is `fc284ed9176352bb341a2f1ac74e53fb5c720b154c98fa72764363d29a613e3f`. Capture the two models on the same document IDs and token positions, assemble the feature manifest, then fit the adapter. The reference application restores Small’s own chat opening, maps the context and leaves the final question and generation to Small. Tiny native Hugging Face models exercise this flow through continuation logits. The released checkpoint and H100 serving measurements have their own results. [Document builder](../scripts/inkling_day1_documents.py) · [Feature capture and assembly](../scripts/inkling_ridge_capture.py) · [Ridge fit](../scripts/inkling_ridge_fit.py) · [State handoff](../scripts/inkling_ridge_apply.py)

**Hardware and provider scope.** Both eight-H100 nodes are available. On December 7, the previous receiver on `deepseek_host` was gracefully stopped with zero running or queued requests, and all eight GPUs showed zero memory in use. Use `deepseek_host` for Mini and `inkling` for Small so the two models can capture the same documents concurrently. Treat same-node and cross-region timing as different deployments. Include the full handoff and hardware count for each. The native controls ran locally with explicit thinking-off settings. OpenRouter's Small route requires reasoning. [OpenRouter model catalog](https://openrouter.ai/api/v1/models) · [Reasoning controls](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)

## First measurements on December 7

Native Mini scored **71.38%** and native Small **72.45%** across the eight equally weighted tasks, eight questions each. Each earned full credit on 44 of the 64 questions, with 41 in common. Small earned full credit where Mini fell short on two BigCodeBench tasks and one MATH-500 problem. Those three answers make an informative first check of whether translation preserves Small's advantage. The eight capped Mini responses without final text and the one such Small response received zero credit.

Both native arms completed the same 24 cold timing trials. Each cell is the median of three different real prompts with one generated token. Mini used one H100. Small used eight-way tensor parallelism on the same node.

| Prompt tokens | Mini prefill | Small prefill | Mini time to first token | Small time to first token |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 74 ms | 68 ms | 80 ms | 73 ms |
| 4,096 | 145 ms | 118 ms | 152 ms | 123 ms |
| 8,192 | 282 ms | 206 ms | 288 ms | 212 ms |
| 16,384 | 601 ms | 417 ms | 610 ms | 424 ms |
| 32,768 | 1.343 s | 0.861 s | 1.353 s | 0.870 s |
| 65,536 | 3.294 s | 1.879 s | 3.309 s | 1.895 s |
| 131,072 | 9.204 s | 4.421 s | 9.225 s | 4.448 s |
| 262,144 | 28.956 s | 11.707 s | 29.000 s | 11.752 s |

**Sharding Mini changed the result.** On the same 256K prompt, native Mini took 9.872 seconds on four GPUs and 8.010 seconds on eight. Native Small took 11.707 seconds on eight. In the pilot's four-GPU donor layout that leaves 1.835 seconds for capture, mapping, transfer and the receiver tail to break even. The one-GPU Mini median at this length was 28.956 seconds.

| Prompt tokens | Mini TP4 prefill | Mini TP8 prefill | Small TP8 prefill | Time available for handoff with Mini TP4 |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0.687 s | 0.597 s | 0.852 s | 0.165 s |
| 131,072 | 3.630 s | 3.003 s | 4.421 s | 0.791 s |
| 262,144 | 9.872 s | 8.010 s | 11.707 s | 1.835 s |

Each row uses one hash-matched, uncached prompt per layout. Mini and Small ran on separate H100 SXM hosts. All six additional Mini requests passed engine-counter verification. The raw data and comparison are under the run's `native-mini-sharded-diagnostic/` R2 prefix. The resident experiment measures what portion of that time the complete handoff consumes.

For Small, time six native requests with the same placement as the live translated service. Together with the 64 quality questions, 24 daytime timings and six overnight timings, that gives at most 100 primary requests per native arm. The frozen overnight inputs contain three prompts at 524,288 and three at 1,048,575 tokens. The longer input plus its one generated token fills the model's context limit. Report actual capacity failures and label any change in tensor parallelism or prefill chunk size.

For overnight scheduling, fitting separate linear-plus-quadratic time curves through each model's last two measured lengths gives about **100 seconds at 512K and six minutes at 1M for Mini**, and about **35 seconds and two minutes for Small**. Three trials at each length would take about 31 minutes for both native arms combined if the engines fit the longer contexts and maintain similar kernel efficiency. The transferred path and any changes needed to fit the larger caches require their own timing.

The frozen inputs, native answers and scorer receipts, engine counters, individual timings and deployment settings are under `r2:onetriangle-research/inkling-2/mini-to-small/day1-20261207T2035Z/`. The `native-controls/` directory pairs all 128 answers and flags score differences and truncations. Compare transferred and native Small outputs on these same IDs before reporting retention or speedup.

**Cache handoff passed on both released checkpoints.** Mini on one H100 and Small on eight H100s each restored their own native state after 16, 1,023, 1,024 and 1,025 prefix tokens. Across all eight cases, the continuation matched native cached decoding on all 200,058 vocabulary entries with a maximum absolute log-probability difference of zero. This validates injection on both sides of the local attention window. Cross-model prediction accuracy is measured with the trained adapter.

## Frozen pilot

**64 quality questions and 30 timing prompts, 94 distinct inputs.** Eight development items per quality task keeps a change in one answer visible. With eight items, one answer changes a binary task score by 12.5 percentage points. Use this set to find regressions and choose the next experiment. Reserve fresh documents and conversations for confirming a winner. The extended timing sweep supports latency/capacity conclusions only. Quality stays on the frozen questions, whose longest translated document span is 118,303 tokens.

| Task | What a transfer failure would reveal |
| --- | --- |
| ARC-Challenge, ZebraLogic | Can Small reason from translated question/options or puzzle clues? ARC uses the repository’s question split. Zebra spans four puzzle difficulties. |
| MATH-500, BigCodeBench | Does the handoff preserve literal constraints, symbols and function requirements? Use math equivalence and sandboxed executable tests respectively. |
| QuALITY, LongBench v2 | Can Small use the document to choose an answer? The sampled document spans are approximately 3K–8K and 16K–118K Inkling tokens respectively. |
| RULER, LoCoMo | Can Small recover exact values and use long dialogue history? RULER uses the repository’s historical nominal-8K retrieval set. LoCoMo covers eight conversations and all five categories, graded with the repository’s official-metric implementation. |

The GLM tab supplies six of these families. BigCodeBench and LoCoMo come from the Qwen comparisons. DevEval’s canonical v2 inputs were unavailable on the inspected project host. BigCodeBench is reported under its own name. MRCR, RULER’s other lengths/tasks, LongReason and DocMath are outside this first sample. The site varies tasks, sample counts and routing by pair. In particular, the GLM time curve projects from Qwen measurements. Only new Inkling measurements count here. [GLM profile](https://onetriangle.ai/blog/transfer-benchmarks?pair=glm-53) · [Qwen profile](https://onetriangle.ai/blog/transfer-benchmarks?pair=qwen-27) · [Repository scorer definitions](../BENCHMARKS.md)

The experiment directory holds `quality.json` (inputs, original IDs, history, gold and scorer), `merged_pools.json`, `PUBLIC_INPUTS.md` (source revisions, licences and selection) and `latency-1m/`. Quality manifest digest: `35dc1fac46757567dc659da9eadcf581bf3dfc49c9a8ba56bf4908c52e7fa083`. Run all three arms on every selected item. Record OOM, length overflow, empty answers, timeouts and scorer failures on their original rows. Never silently shorten a long document or replace a failed item.

## Quality and answer inspection

1. Pin model/mapper revisions, runtime, precision, chat template, reasoning effort and per-task generation budget. All eight evaluations here use thinking off. Inkling’s template defaults to high effort, so explicitly request `none`. The token ledger verifies that both releases render identical IDs on all 64 questions. It records a 12-token native opening on each, the exact translated span (20–118,303 tokens), and the remaining native tail. Prior LoCoMo dialogue turns account for 18,429–27,164 translated tokens. The template closes the final user turn and leaves the response header to the model. Validate native self-cache export/import before scoring any translated cache.
2. Use the unchanged free-generation prompt and scorer for each task. Provide the MATH and BigCodeBench scorer environments before reporting their scores. Raw answers remain available for rescoring. The structured response separates the final answer from reasoning. Preserve both where returned. Gold labels, evidence and code tests stay on the scoring side.
3. Report the three mean scores on identical scored IDs per task, with counts attempted and scored per arm. Show the absolute mapped-minus-Small gap, document-cluster bootstrap intervals, and how many of Small’s full-credit answers lost credit. Inspect that loss count even if other mapped wins offset it. The report also counts rows with verified prompt, revision and reasoning evidence. Check upstream model logs before using any unverified rows to select a winner.
4. Read `paired.jsonl` for every question and all three verbatim answers. `interesting.jsonl` highlights both natives right / transfer wrong, transfer recovered Small’s advantage, mapped beat Small, partial-score changes, truncations, unparseable replies and missing arms. A different wording alone carries no penalty. Each answer points to its raw attempt. Each question links back by ID to the frozen full passage or dialogue.

## Measured prefill and first-token latency

Use batch size 1, concurrency 1, resident weights, cold document caches and one generated token. Run **1,024, 4,096, 8,192, 16,384, 32,768, 65,536, 131,072 and 262,144** prompt tokens during the day. Publish those measurements with quality. The overnight invocation runs **524,288 and 1,048,575** prompt tokens. The final prompt plus one output token uses all **1,048,576** supported positions. Compare three real-text streams once at each length, randomizing arm order within matched trials. This gives 64 quality + 24 daytime timing + 6 overnight timing requests per arm, leaving six slots under the 100-request pilot budget. Keep the mapper, model revisions, hardware placement, engine configuration, input manifest and seed identical across windows. Preload weights before timing and verify residency on every sample.

Each new token in a global attention layer attends to every earlier token. The 512K and 1M prompts therefore account for **93.75% of the sweep’s quadratic attention work**, and **75.11% of its input tokens**. This explains why six deferred timing prompts per arm can remove most of the compute from the daytime run. The actual wall-clock fraction depends on the runtime and the handoff.

The timing sweep uses raw text completions to control length precisely. Mini maps the first `N−1` tokens and Small processes the final real token to produce next-token logits. Both native controls process all `N` IDs. The server reports the translated span, native head and tail counts, zero reused document tokens, and the actual mapper digest. Quality uses the full chat handoff, whose native tail can be longer. Before deployment, time that exact production path on the chosen quality prompts as a separate check.

- **Prefill to logits** measures elapsed time on the receiver host. Start the clock before invoking the donor, then synchronize each receiver GPU when its next-token logits projection finishes, before sampling. The interval includes the timing RPC, Mini prefill, capture, mapping, transfer, state assembly and receiver work. Use the same start and end points for a native comparison. Record a missing value if any rank, request or clock cannot be verified. The earlier native engine counters in the table above have a different start point and stay in a separate column. Calculate prefill speedup only from trials with matching timing boundaries.
- **TTFT** is client request start to the first content or reasoning token arriving in the stream. Keep network, queuing and receiver first-token work in this number. At every length report native Mini, native Small and mapped milliseconds, the median matched native-Small/mapped ratio, and milliseconds saved. Plot engine prefill and TTFT separately. Three observations per length support an exploratory median and individual timings. If an arm hits a capacity limit, report the failure and the other arms’ successful timings. Compute speedup only from successful matched native-Small and mapped trials.
- Record GPU SKU/count, tensor-parallel layout, placement, runtime/kernel build, dtype, batch, concurrency and cache settings for each route. Keep total hardware budget comparable and disclose donor hardware. An absent engine timing stays missing. Exclude unmatched, cached or failed observations from speedup and retain them in the raw log.

![Median time to first token for Mini, Small and the two-region translated path at ten context lengths.](inkling/day1-latency.png)

### Completed daytime sweep

Three mapped requests completed per length. The two-region route used Mini TP4, a dedicated FP32 mapper GPU and Small TP8. The second column is native Small’s standalone engine counter. The third includes the entire mapped pipeline through synchronized receiver logits. The last column uses one matched prompt in the **same** receiver deployment per indicated length. It divides mapped client TTFT by native Small client TTFT. Larger numbers mean translation took longer.

| Tokens | Standalone Small engine prefill (s) | Mapped start to logits (s) | Mapped client TTFT (s) | Paired TTFT slowdown |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.068 | 12.798 | 12.923 | 56.8× |
| 4,096 | 0.118 | 17.021 | 17.143 | 41.1× |
| 8,192 | 0.206 | 24.101 | 24.181 | — |
| 16,384 | 0.417 | 36.534 | 36.625 | — |
| 32,768 | 0.861 | 59.060 | 59.208 | 22.8× |
| 65,536 | 1.879 | 105.529 | 105.659 | 22.0× |
| 131,072 | 4.421 | 198.694 | 198.882 | 17.5× |
| 262,144 | 11.707 | 394.973 | 395.338 | 13.4× |

Only 1K yielded a paired receiver-clock prefill ratio (native/mapped **0.01284**). On longer native prompts the timing hook fired once per chunk but saved only its first timestamp. Those terminal prefill ratios are unavailable. Their paired client TTFT timestamps remain valid. Raw samples, per-length medians and strictly paired ratios are in the run’s R2 `timing-comparison/` snapshots. The faster single-node 32K route is reported separately.

### Completed overnight sweep

All three arms completed the same three frozen prompts at each length. Native Mini and Small ran separately, each on eight H100s with 4,096-token chunks. The mapped pipeline kept its two-host placement and 1,024-token chunks. The native engine counters verified the full number of uncached input tokens and one output per request. At the maximum length this used all 1,048,576 model positions. The table gives medians in seconds.

| Input tokens | Mini engine prefill | Small engine prefill | Mapped start to logits | Mini client TTFT | Small client TTFT | Mapped client TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 524,288 | 24.401 | 44.586 | 805.752 | 24.527 | 44.654 | 806.272 |
| 1,048,575 | 78.554 | 149.978 | 1,698.121 | 78.802 | 150.107 | 1,699.219 |

At maximum context, Mini’s native prefill with equal TP was 1.91× faster than Small’s. On the two-host path, the mapper wrote 34.55 GB of translated shards for transport. Upload, hashing and publication took a median **978.6 seconds**, and mapping itself took **153.0 seconds**. The measured translated TTFT was **11.3× longer** than standalone Small’s at that length. Across the pilot, all 30 scheduled mapped timings succeeded; none established a prefill speedup. See R2 `timing-figures/component-samples.csv` for each stage and request.

## Run from the repository root

The [training supervisor](../scripts/inkling_day1_supervisor.py) accepts separate `capture-small` and `assemble-fit` stages. It verifies the document, token positions, model identity and file hashes before fitting. The [staged evaluator](../kvt_vllm/inkling_pilot.py) runs held-out selection and mapped QA with explicit native suffixes. The [native answer importer](../scripts/inkling_reuse_natives.py) checks prompt and deployment provenance before joining the original native generations to the mapped output. The [resident timing client](../kvt_vllm/inkling_online.py) times a single cold request through the donor, mapper, handoff and Small's first output token. Disk-based staged generation has a separate timing record.

For the generic HTTP benchmark clients below, copy the two example configs into the experiment directory and fill in the deployed URLs, trained mapper digest and installed scorer paths. Native-only quality can run independently.

```sh
# On the development machine. Point this at the staged inputs on the GPU host.
PILOT=/Users/medha/Desktop/yc/inkling-baseline-input
python3 -m scripts.inkling_quality run --manifest "$PILOT/quality.json" \
  --token-ledger "$PILOT/quality-token-ledger.json" \
  --config "$PILOT/quality.config.json" --output "$PILOT/run/answers.jsonl"
python3 -m scripts.inkling_report --raw "$PILOT/run/answers.jsonl" \
  --output-dir "$PILOT/run/review"
python3 scripts/inkling_latency.py --config "$PILOT/latency.config.json" \
  --items "$PILOT/latency-1m/latency.jsonl" --output-dir "$PILOT/run/timing-daytime" \
  --window daytime --warmups 0 --repetitions 1 --require-prefill
```

In the overnight window, run only the two long lengths against the same deployment. Save their per-length results alongside the daytime report. The quality generations run once.

```sh
python3 scripts/inkling_latency.py --config "$PILOT/latency.config.json" \
  --items "$PILOT/latency-1m/latency.jsonl" --output-dir "$PILOT/run/timing-overnight" \
  --window overnight --warmups 0 --repetitions 1 --require-prefill
```

For native-only quality, add `--arm small --arm big`; append `--arm mapped` in a second invocation with the same config. Use a fresh run directory for a new mapper or deployment. [Quality config](inkling/quality.example.json) · [Latency config](inkling/latency.example.json) · [Timing input builder](../scripts/inkling_latency_inputs.py)

On this machine, use `$PILOT/scorer-python/bin/python` to include the LoCoMo stemmer, and set `scoring.math500.harness` in the quality config to the absolute path of `$PILOT/math500`. Those two scorers were checked with held-out gold references. BigCodeBench requires its separate Linux code-test sandbox. The local native Mini diagnostic records its model digest and runtime in each output. Keep those workstation results separate from matched deployment measurements.

## How to hill-climb

Start from the day-one ridge checkpoint. Test more training documents and rank-16 KL refinement separately. Fix the inputs, scorer and decoding settings while changing the mapper. If retrieval falls while document QA holds, inspect which expected values disappear. On separate development cases, substitute one receiver-native state group at a time, including global KV, local tails and convolution histories. Fit extra hidden-state features only for the group whose substitution restores Small’s answer. If both quality and exact recall hold but speed does not, inspect measured donor prefill, movement and receiver tail before tuning the map. Confirm the winning model on fresh documents with enough independent examples to resolve the desired quality margin. [Training recipe](INKLING_TRANSFER_PLAN.md)
