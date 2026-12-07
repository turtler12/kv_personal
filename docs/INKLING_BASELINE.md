# Inkling 2 transfer benchmark

**Decision.** Can Mini read a prompt for Small and preserve the answers Small gets right, at substantially lower prefill latency? Run the same inputs through native Mini, native Small and Mini → Small. Select on the mapped score gap to Small among candidates that actually reduce wall time. A 2× cold TTFT speedup at 16K and 32K is a proposed engineering target. Keep measured values even when they miss it.

## Proposed first GPU run

1. **Establish the native ceiling and the time budget.** Use the dedicated eight-H100 SXM node named `inkling`. Check usable VRAM per rank, the supported execution path for the released NVFP4 checkpoint, tensor parallelism and maximum usable context. Keep the Small serving stack and placement fixed. Aim to keep both models resident within the same eight GPUs for the primary comparison. Record peak memory and any conversion or fallback. If a separate donor node is needed, present it as an additional hardware configuration and include the actual network copy. The Small model card specifies at least 500 GB of aggregate VRAM for its main checkpoint. [Small model card](https://huggingface.co/thinkingmachines/Inkling-2-Small#required-hardware)
2. **Collect both native controls while building the handoff.** Save native Small’s and Mini’s answers on the frozen 64. Use another idle node for training-data preparation or isolated code scoring. Use the dedicated node during quiet windows for comparative latency. At each length, compare Mini’s measured time to read the mapped prefix with half of Small’s native TTFT. The difference is the time available for *additional work on the critical path* if we want 2×. This exposes a donor-speed limit separately from a mapping or cache-movement bottleneck.
3. **Validate the state bridge, then train a first map.** Export and restore Small’s *own* cache and convolution state. Check continuation logits against native inference around the 1,024-token sliding window, across chunks and at loop boundaries. Implement the same logical-state representation for Mini. On separate training documents, fit Lily’s per-visit ridge map, then train the rank-16 correction against frozen Small’s next-token distribution. Compare the ridge and refined checkpoints on a separate selection set, freeze one, and run the three-arm pilot. The 64 public questions remain outside gradient updates. [Adapter recipe](INKLING_TRANSFER_PLAN.md)
4. **Measure the real chat path as well as the controlled sweep.** Add first-token streaming and server prefill timing to the existing quality calls. Join these measurements to each question’s scores, mapped span and native suffix. This lets us see a specific 24K conversation where transfer saved time but lost the answer. Use the separate raw-text timing sweep for comparisons at exact lengths. The current scoring client records total request time; the GPU implementation must supply the chat-path timings.
5. **Choose the next experiment from the misses.** Prioritize losses of answers native Small got right, especially retrieval and long documents. Our proposed quality target is an equal-task-weight score within two percentage points of Small, while also reporting the fraction of Small’s full-credit answers retained. The sample size makes this a direction for iteration. Publish the higher-quality candidate at each measured speedup, including any 1.5× candidate that preserves more answers than a 2× configuration. See the per-state substitutions below before increasing mapper capacity.

**Cloudflare R2.** The repository’s previous GPU backup records the bucket `onetriangle-research`. After discussion, verify access and use a fresh prefix such as `r2:onetriangle-research/inkling-2/mini-to-small/<run-id>/`. Store the frozen inputs and token boundaries, model and code revisions, training configs, mapper checkpoints, split IDs, all three raw answer streams, scorer results, interesting-case views, timing traces and hardware metadata. Write per-file SHA-256s, verify readback and upload a completion manifest after the objects verify. Keep reproducible model downloads and temporary full activation caches on the nodes. The run uses its own prefix regardless of what else is in the bucket.

## Frozen pilot

**64 quality questions and 18 timing prompts, 82 distinct inputs.** Eight development items per quality task keeps a change in one answer visible. With eight items, one answer changes a binary task score by 12.5 percentage points. Use this set to find regressions and choose the next experiment. Reserve fresh documents and conversations for confirming a winner.

| Task | What a transfer failure would reveal |
| --- | --- |
| ARC-Challenge, ZebraLogic | Can Small reason from translated question/options or puzzle clues? ARC uses the repository’s question split. Zebra spans four puzzle difficulties. |
| MATH-500, BigCodeBench | Does the handoff preserve literal constraints, symbols and function requirements? Use math equivalence and sandboxed executable tests respectively. |
| QuALITY, LongBench v2 | Can Small use the document to choose an answer? The sampled document spans are approximately 3K–8K and 16K–118K Inkling tokens respectively. |
| RULER, LoCoMo | Can Small recover exact values and use long dialogue history? RULER uses the repository’s historical nominal-8K retrieval set. LoCoMo covers eight conversations and all five categories, graded with the repository’s official-metric implementation. |

The GLM tab supplies six of these families. BigCodeBench and LoCoMo come from the Qwen comparisons. DevEval’s canonical v2 inputs were unavailable on the inspected project host. BigCodeBench is reported under its own name. MRCR, RULER’s other lengths/tasks, LongReason and DocMath are outside this first sample. The site varies tasks, sample counts and routing by pair. In particular, the GLM time curve projects from Qwen measurements. Only new Inkling measurements count here. [GLM profile](https://onetriangle.ai/blog/transfer-benchmarks?pair=glm-53) · [Qwen profile](https://onetriangle.ai/blog/transfer-benchmarks?pair=qwen-27) · [Repository scorer definitions](../BENCHMARKS.md)

The experiment directory holds `quality.json` (inputs, original IDs, history, gold and scorer), `merged_pools.json`, `PUBLIC_INPUTS.md` (source revisions, licences and selection) and `latency/`. Quality manifest digest: `35dc1fac46757567dc659da9eadcf581bf3dfc49c9a8ba56bf4908c52e7fa083`. Run all three arms on every selected item. Record OOM, length overflow, empty answers, timeouts and scorer failures on their original rows. Never silently shorten a long document or replace a failed item.

## Quality and answer inspection

1. Pin model/mapper revisions, runtime, precision, chat template, reasoning effort and per-task generation budget. All eight evaluations here use thinking off. Inkling’s template defaults to high effort, so explicitly request `none`. The token ledger verifies that both releases render identical IDs on all 64 questions. It records a 12-token native opening on each, the exact translated span (20–118,303 tokens), and the remaining native tail. Prior LoCoMo dialogue turns account for 18,429–27,164 translated tokens. The template closes the final user turn and leaves the response header to the model. Validate native self-cache export/import before scoring any translated cache.
2. Use the unchanged free-generation prompt and scorer for each task. Provide the MATH and BigCodeBench scorer environments before reporting their scores. Raw answers remain available for rescoring. The structured response separates the final answer from reasoning. Preserve both where returned. Gold labels, evidence and code tests stay on the scoring side.
3. Report the three mean scores on identical scored IDs per task, with counts attempted and scored per arm. Show the absolute mapped-minus-Small gap, document-cluster bootstrap intervals, and how many of Small’s full-credit answers lost credit. Inspect that loss count even if other mapped wins offset it. The report also counts rows with verified prompt, revision and reasoning evidence. Check upstream model logs before using any unverified rows to select a winner.
4. Read `paired.jsonl` for every question and all three verbatim answers. `interesting.jsonl` highlights both natives right / transfer wrong, transfer recovered Small’s advantage, mapped beat Small, partial-score changes, truncations, unparseable replies and missing arms. A different wording alone carries no penalty. Each answer points to its raw attempt. Each question links back by ID to the frozen full passage or dialogue.

## Measured prefill and first-token latency

Use batch size 1, concurrency 1, warm weights, cold document caches and one generated token. Randomize arm order within each paired trial. Use three distinct real-text streams, sampled at exactly **1,024, 4,096, 8,192, 16,384, 32,768 and 65,536** tokens. Two repetitions yield six observations per arm per length. That makes 64 quality generations and 36 measured timing requests per arm, plus separate warmups. The tokenizer files from both pinned releases produce identical IDs on these prompts.

The timing sweep uses raw text completions to control length precisely. Mini maps the first `N−1` tokens and Small processes the final real token to produce next-token logits. Both native controls process all `N` IDs. The server reports the translated span, native head and tail counts, zero reused document tokens, and the actual mapper digest. Quality uses the full chat handoff, whose native tail can be longer. Before deployment, time that exact production path on the chosen quality prompts as a separate check.

- **Engine prefill** is elapsed critical-path time from beginning the prompt through ready-to-decode state, including Mini, hidden capture, mapping, movement, assembly and receiver work. Use synchronized GPU/engine events across stages. Timings for overlapping phases must not be added up to estimate elapsed time.
- **TTFT** is client request start to the first content or reasoning token arriving in the stream. Keep network, queuing and receiver first-token work in this number. Record both native and mapped milliseconds and the median of the per-input native-Small/mapped ratios. Find the shortest measured length with consistent gains. Six observations per length support an exploratory median, not a stable tail estimate.
- Record GPU SKU/count, tensor-parallel layout, placement, runtime/kernel build, dtype, batch, concurrency and cache settings for each route. Keep total hardware budget comparable and disclose donor hardware. An absent engine timing stays missing. Exclude unmatched, cached or failed observations from speedup and retain them in the raw log.

## Run from the repository root

Copy the two example configs into the experiment directory. Fill the actual URLs and trained mapper digest and supply the scorer harness options for the installed environments. The mapped HTTP endpoints shown are a serving contract for an Inkling integration. The branch supplies the benchmark clients. A deployment must implement the state injection, metrics and capability response. Native-only quality can run independently.

```sh
# On the development machine. Point this at the staged inputs on the GPU host.
PILOT=/Users/medha/Desktop/yc/inkling-baseline-input
python3 -m scripts.inkling_quality run --manifest "$PILOT/quality.json" \
  --token-ledger "$PILOT/quality-token-ledger.json" \
  --config "$PILOT/quality.config.json" --output "$PILOT/run/answers.jsonl"
python3 -m scripts.inkling_report --raw "$PILOT/run/answers.jsonl" \
  --output-dir "$PILOT/run/review"
python3 scripts/inkling_latency.py --config "$PILOT/latency.config.json" \
  --items "$PILOT/latency/latency.jsonl" --output-dir "$PILOT/run/timing" \
  --warmups 1 --repetitions 2 --require-prefill
```

For native-only quality, add `--arm small --arm big`; append `--arm mapped` in a second invocation with the same config. Use a fresh run directory for a new mapper or deployment. [Quality config](inkling/quality.example.json) · [Latency config](inkling/latency.example.json) · [Timing input builder](../scripts/inkling_latency_inputs.py)

On this machine, use `$PILOT/scorer-python/bin/python` to include the LoCoMo stemmer, and set `scoring.math500.harness` in the quality config to the absolute path of `$PILOT/math500`. Those two scorers were checked with held-out gold references. BigCodeBench requires its separate Linux code-test sandbox. The local native Mini diagnostic records its model digest and runtime in each output. Keep those workstation results separate from matched deployment measurements.

## How to hill-climb

Start with Lily’s ridge and rank-16 KL refinement on frozen models. Fix the inputs, scorer and decoding settings while changing the mapper. If retrieval falls while document QA holds, inspect which expected values disappear. On separate development cases, substitute one receiver-native state group at a time, including global KV, local tails and convolution histories. Fit extra hidden-state features only for the group whose substitution restores Small’s answer. If both quality and exact recall hold but speed does not, inspect measured donor prefill, movement and receiver tail before tuning the map. Confirm the winning model on fresh documents with enough independent examples to resolve the desired quality margin. [Training recipe](INKLING_TRANSFER_PLAN.md)
