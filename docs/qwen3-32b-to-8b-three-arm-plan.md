# Qwen3 8B/32B three-arm prefill-decode experiment

## Preliminary execution result

Executed on two H100 80GB GPUs on 2026-08-25. The compact evidence bundle is
[`results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z`](../results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/three-arm-summary.md).

This mapper **did not support the quality-transfer hypothesis**. Relative to
native 8B, mapped 32B-to-8B lost 10.5 percentage points on HellaSwag (paired
95% CI -12.9 to -8.2 points) and 2.0 points on PIQA (CI -4.0 to +0.1). It kept
8B-like decode speed, about 47-48 tokens/s versus 24-29 tokens/s for native
32B, but added 32B prefill and mapping to TTFT. Treat this as a negative pilot,
not evidence that large-model prefill improves small-model output.

## Decision to make

Test whether letting Qwen3-32B read a long prefix and then letting Qwen3-8B
decode from a mapped cache provides a useful quality/cost point between native
8B and native 32B inference.

The three headline arms are:

| Arm | Prefix prefill | Cache used for decoding | Probe + decode model |
|---|---|---|---|
| `8b_native` | Qwen3-8B | native 8B KV | Qwen3-8B |
| `32b_to_8b` | Qwen3-32B | mapped 32B KV -> 8B KV | Qwen3-8B |
| `32b_native` | Qwen3-32B | native 32B KV | Qwen3-32B |

Use `Qwen/Qwen3-8B` at revision
`b968826d9c46dd6066d109eabc6255188de91218` and `Qwen/Qwen3-32B` at
revision `9216db5781bf21249d130ec9da846c4624c16137`. Both are dense,
post-trained Qwen3 checkpoints with the same tokenizer, eight KV heads,
128-dimensional heads, and RoPE theta 1,000,000. Run BF16 SDPA with thinking
explicitly disabled for every arm.

The prefix is the document or accumulated conversation. The probe is the
question or instruction presented after the cache has been created. Only the
prefix is transferred. Every arm consumes the exact same canonical prefix and
probe token IDs at the same absolute positions.

## Hypotheses and evidence boundary

1. `32b_to_8b` may beat `8b_native` on prefix-dependent recall and
   comprehension if the mapped 32B cache preserves useful information that the
   native 8B prefill misses.
2. `32b_to_8b` will not inherit all of 32B's reasoning or writing ability because
   every probe and output token still runs through the 8B decoder.
3. From a cold start, `32b_to_8b` TTFT should be in the same broad regime as
   `32b_native`: both pay the 32B prefill. The handoff adds mapping, while the
   first decoded token runs on the faster 8B model, so the measured difference
   can have either sign. Do not make a TTFT-speedup claim unless end-to-end data
   supports it.
4. `32b_to_8b` should not beat `8b_native` on cost. It is useful relative to 8B
   only if quality improves, or if a 32B cache already exists for another reason.
5. A mapper trained only to reconstruct native 8B KV is primarily a fidelity
   mechanism, not guaranteed capability transfer. Therefore report both a
   closed-form fidelity mapper and, only after the fidelity result is frozen, an
   optional teacher-logit residual mapper as a separate follow-up.

Do not claim that large prefilling helps small-model quality unless the paired
held-out task interval for `32b_to_8b - 8b_native` supports that conclusion.

The intended headline, if supported, is not "large prefill is faster." It is:

> A large model can do the reading during parallel prefill, then a small model
> can produce a materially better answer at small-model decode speed without a
> long autoregressive reasoning trace.

This claim requires all three observations: `32b_to_8b` materially beats
`8b_native` on held-out answer quality, approaches `32b_native` quality on the
declared tasks, and retains 8B-like output-token latency/TPS and response length.
Prefill latency, mapper latency, and the absence or length of reasoning tokens
must be reported separately rather than folded into one number.

## Required controls

Keep the three headline arms in every public table. Add these diagnostic arms:

- `32b_to_8b_direct`: normalized-depth layer copy without a learned map;
- `8b_no_context`: 8B receives the probe without the prefix;
- `8b_shuffled_cache`: 8B receives a deterministic position-destroyed cache;
- `8b_reinjected`: extract and reinject native 8B KV;
- `32b_reinjected`: extract and reinject native 32B KV.

The reinjection arms must match their native arms within the architecture-specific
same-model numerical tolerance. Negative controls must fail prefix-dependent
tasks. Otherwise the campaign is invalid.

## Data partitions

No final evaluation item may be used to fit or select the mapper.

### Mapper fitting and selection

- **Fit:** pinned `HuggingFaceFW/fineweb-edu`, `sample-10BT`, revision
  `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, 500 usable sequences of
  1,024 tokens, stride-4 capture. This matches the scale in the NVIDIA paper.
- **Selection:** 64 disjoint FineWeb-Edu sequences. Select `k` from
  `{1,2,4,6,8,12,16,20,24,all}` using 8B-target next-token NLL, then
  attention-output cosine, mapping latency, and smaller mapper size.
- **Diagnostic test:** 128 untouched WikiText-2 test chunks, 1,024-token prefix
  and 32 oracle-forced tokens. This measures KL32, top-1 agreement,
  continuation agreement, perplexity ratio, attention-output cosine, and KV
  error. It cannot establish application quality by itself.

Fit keys in RoPE-stripped content space, fit values directly, and reapply target
RoPE. Freeze mapper digest, selected `k`, token hashes, and thresholds before
loading task-test results.

### Stage 1: functional integration smoke

Use all 40 cases in `benchmarks/kv_transfer_functional_v1/cases.jsonl`.
This exercises exact recall, semantic recall, needle retrieval, instruction
execution, reasoning, distractor resistance, native-cache agreement, and end-task
quality through the real cache-injection and generation path.

This stage is an integration gate, not publishable quality evidence.

### Stage 2: controlled long-context recall

Use official NVIDIA RULER rows at four prefix lengths:

- 4,096, 8,192, 16,384, and 32,768 tokens;
- tasks `niah_single_2`, `niah_multivalue`, and `niah_multiquery`;
- 50 frozen cases per task-length cell;
- 12 cells and 600 unique cases per arm;
- balanced answer positions near the beginning, middle, and end.

RULER is the primary test of whether information in the large-prefilled cache is
usable by the 8B decoder. Report exact-set match, atom precision/recall/F1,
official containment, missing answers, hallucinated answers, and results by task,
length, and needle position.

### Stage 3: realistic long-context quality

Use the pinned `THUDM/LongBench-v2` revision
`2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`.

First run the existing 60-item no-judge pilot:

- ten items from each of the six official categories when exact-fit availability
  permits;
- deterministic redistribution when a category has fewer than ten eligible
  items;
- only examples fitting both checkpoints without truncation;
- stratify results into <=8K, 8-16K, and 16-32K actual prefix-token bins;
- constrained A/B/C/D scoring with one generated answer token.

If the pilot is valid, confirm on every exact-fit LongBench-v2 item at or below
32,768 prefix tokens. Report accuracy overall, by category, by length, and for
all arm disagreements. The frozen final test is opened once.

### Stage 4: paper comparability sanity check

Run 1,000 frozen HellaSwag validation examples using log-likelihood scoring.
This is included because the NVIDIA paper reports large-to-small HellaSwag
retention. It is not evidence about long-context document use.

### Optional application slice, frozen before confirmation

If legal-document serving is the target application, add a separately reported
slice rather than selecting the mapper on it:

- ContractNLI for contract-level entailment, contradiction, and unknown;
- CUAD for clause identification and evidence-span extraction;
- only documents whose canonical prompt fits within 32,768 prefix tokens;
- freeze at least 200 questions from at least 50 distinct contracts;
- split by contract, never by question, to avoid document leakage.

Report task accuracy/F1, evidence-span token F1, citation correctness, abstention,
and unsupported-claim rate. This slice requires a dedicated frozen case builder
and scorer before GPU execution.

## Quality measurements

### Primary comparisons

For every task metric report absolute arm scores and paired differences:

1. `32b_to_8b - 8b_native`: does large prefilling improve the small decoder?
2. `32b_to_8b - 32b_native`: how much quality is lost by decoding on 8B?
3. `32b_native - 8b_native`: how much headroom exists for the method to capture?

Use paired prompt bootstrap 95% confidence intervals with at least 10,000
resamples. Also report:

- native-relative retention and no-context-floor-normalized retention;
- first-token KL and oracle-forced KL32;
- first-token top-1 and 32-token continuation agreement;
- common-prefix length and free-running disagreement rate;
- malformed output, non-finite output, repetition, truncation, and fallback rate;
- RULER missing/hallucinated answer atoms;
- LongBench category and context-length slices;
- attention-output cosine and its relationship to task failure.

The primary scientific endpoint is mean RULER exact-set F1 across the 12 frozen
cells. LongBench-v2 accuracy is the co-primary realistic-quality endpoint.

## Latency and throughput measurements

Measure on the same production hardware with CUDA synchronization, 20 warm-ups,
and 50 measured repetitions. Preserve raw repetitions and report p50, p95, and
p99.

Sweep prefix lengths `1K, 4K, 8K, 16K, 32K`. At each length measure:

- source prefill time;
- RoPE strip/reapply time;
- mapping time;
- device-transfer and cache-injection time;
- probe-processing time;
- cold TTFT from raw prefix to first generated token;
- warm TTFT from an already materialized reusable cache;
- time per output token and decode TPS for 8B and 32B;
- generated reasoning-token count, final-answer-token count, and time spent
  before the first final-answer token;
- end-to-end time for fixed 32, 128, 512, and 1,024-token continuations;
- peak allocated/reserved VRAM, cache bytes, mapper bytes, and bytes transferred.

For fixed-length throughput tests, suppress EOS and generate the declared number
of tokens so TPS is not confounded by different answer lengths. Report batch
sizes 1 and 4 separately. Quality runs retain normal EOS behavior.

The `32b_to_8b` timing boundary must be reported in two ways:

- **cold:** 32B prefill + mapping + transfer/injection + 8B probe + first token;
- **sunk-source:** mapping + transfer/injection + 8B probe + first token when the
  32B cache already exists.

Never present mapping-only speedup as cold end-to-end speedup.

## Cost and reuse economics

Derive cost from observed GPU-seconds, not parameter-count estimates. Report both
active compute and reserved two-GPU capacity using the frozen provider price.

For each arm report:

- cost to ingest one document;
- cost per query after ingestion;
- cost for one fixed-length answer;
- total and amortized cost per query at fan-out `N = 1, 2, 4, 8, 16, 64`;
- cost per 1,000 documents and per 1,000 queries;
- break-even output length and query fan-out for `32b_to_8b` versus
  `32b_native`;
- quality-adjusted cost, reported as cost at a declared minimum task score rather
  than a score/cost ratio that can hide low quality.

For fan-out, create the document cache once and branch each probe from an
immutable copy. All three arms receive the same reuse treatment.

## Predeclared interpretation

Classify the result into one of four outcomes:

1. **Quality-transfer win:** the lower 95% CI endpoint for
   `32b_to_8b - 8b_native` is above zero on RULER or LongBench-v2, no critical
   slice regresses by more than 5 percentage points, unsupported output does not
   increase, and `32b_to_8b` retains 8B-like decode TPS without a longer
   reasoning trace.
2. **Efficiency-only handoff:** `32b_to_8b` is non-inferior to `8b_native`
   within -3 percentage points and has a measured total-cost or latency regime
   that beats `32b_native`, but it does not beat 8B quality.
3. **Fidelity result only:** mapped behavior approximates `8b_native`, but no
   useful economics remain after cold source prefill and mapping.
4. **Reject:** controls fail, the aggregate quality interval crosses the -3
   point margin, any critical slice loses more than 5 points, hallucinations rise
   materially, or there is no reproducible systems regime.

A `32b_to_8b` quality score between the two native arms is interesting but does
not by itself prove that the large prefill caused an improvement. The paired
`32b_to_8b - 8b_native` interval is the required evidence.

## Execution order and stopping rules

1. Freeze this protocol, exact checkpoint files, tokenizer hashes, dataset
   revisions, cases, seeds, prices, and output schemas.
2. Run same-model boundary, reinjection, serialization, wrong-position,
   shuffled-cache, and corruption controls.
3. Fit ridge candidates without task-test access; select one candidate.
4. Run the 40-case functional smoke. Stop if invalid or rejected.
5. Run one RULER cell at 4K as an end-to-end systems pilot. Stop for OOM,
   non-finite output, invalid controls, or catastrophic quality.
6. Run the frozen 600-case RULER campaign.
7. Run the 60-item LongBench-v2 pilot, then the exact-fit confirmation only if
   the pilot is valid.
8. Run HellaSwag and the optional frozen application slice.
9. Benchmark systems independently from quality generation.
10. Produce one report containing all arms, failed attempts, confidence
    intervals, raw timing distributions, memory, and cost assumptions.

At 32K, one H100 may be tight for a resident BF16 Qwen3-32B plus KV and mapping
workspace. Measure memory at 1K first, stream mapper application by target layer,
and promote lengths sequentially. Do not silently quantize one arm. If 32K BF16
does not fit, record the memory failure and cap all paired arms at the largest
common valid length or provision additional identical GPUs.
