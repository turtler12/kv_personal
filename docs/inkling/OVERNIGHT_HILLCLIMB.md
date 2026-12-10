# Mini → Small transfer on 10 December

The session runs from 08:44 to 17:44 UTC on two eight-H100 hosts. Success requires the **same checkpoint and fixed native-tail policy** to produce a first token at least 3× faster than tuned native Small at 65,536 tokens and score within two absolute percentage points of Small across the 13 requested benchmarks. The quality tolerance is a working definition. Report the actual gap on each task and the measured speed curve even when the target is missed.

## What a request does

Mini reads every prefix position. A mapper supplies all 48 logical Small visits with keys, values and the four required convolution states. Small reads a fixed opening, a fixed document tail, and the question, then generates the response. Chat uses a 12-token opening. Likelihood tasks follow their frozen prompt boundaries. Every stage retains original token positions. The initial serving path uses Mini for prefix computation. The subsequent auxiliary experiments add a fixed number of native Small layers at every position. All arms use deterministic position boundaries.

Both models execute five 1,024-token local-attention visits followed by one global visit, eight times. Local K/V needs only the last window. The eight global K/V banks retain every prefix position. Small's query heads share eight KV heads of width 128. The early-donor experiments use the first six or twelve logical Mini visits, exposing one or two global donor representations respectively. The released checkpoints use mixed precision. For example, Small’s checkpoint declares NVFP4 and MXFP8 expert groups. The serving path uses BF16 attention/cache tensors. Both native and transfer arms pin the same model revisions.

## Experiments and interpretation

1. **Measure the speed budget.** Compare native Small on the same frozen input IDs at several scheduling chunk sizes. Time each learned path from request start through the first Small token, including allocation, Mini prefill, mapping, transfer and native completion. Record the actual donor visits on all eight ranks. Report startup separately. Donor-only runs establish how much time remains for the other stages.
2. **Fit independent depth and loss ablations.** Refit all affected state mappings at each donor depth. On matched training data, compare ridge, keys-only, values-only and joint attention/readout distillation. Compare global-only, local-only and all-layer changes. Preserve scores and output lengths even for candidates that worsen quality.
3. **Find the source of retrieval failures.** On separate synthetic binding, revision and two-hop questions, replace only global keys, only global values, both, or the local and convolution states with their exact native Small counterparts. Compare with both an entirely native-cache reload and unmodified native generation. These diagnostic teacher-assisted arms cannot qualify as accelerated routes.
4. **Train cross-state alternatives.** Fit a shared nonlinear residual on the global caches that can use both donor K and V, Mini token embeddings, and the previous token's embedding. Use separate output bases for the 16 target global K/V groups, with a frozen ridge skip. Separately capture native Small query vectors, sink logits, relative bias and kernel readouts on original question positions. This makes it possible to measure whether a candidate retrieves the correct context and delivers the correct value, directly on held-out retrieval questions.
5. **Freeze and validate.** Use disjoint development prompts to select candidates, then freeze the checkpoint and tail before opening confirmation. Score native Mini, native Small and learned transfer on identical inputs and original generation/choice budgets. Record raw answers or option likelihoods, answer lengths and eight-rank restore receipts. The first 11 tasks include historically exposed regression questions. The 200 MATH-500 and DevEval prompts were drawn separately.

## Evidence

The [quality experiment notes](QUALITY_HILLCLIMB_20261210.md) describe the attention objectives and sampling. The [official benchmark chart](figures/official-hillclimb.html) shows task-level results, sample counts and missing cells. The evaluation command below requires the same checkpoint identity in the speed and quality records.

```sh
python3 scripts/inkling_overnight_evaluate.py --run /Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb
```

The frozen 1,300-row panel is in `../inkling-results/2026-12-10/hillclimb-official/suite/membership.json`, relative to the repository root. Historical answer triples are in `../inkling-results/2026-12-10/hillclimb-official/frozen/baseline/paired.jsonl`. The baseline used a 1,024-token tail. It achieved 57.4% macro against 81.5% native Small on those 11 tasks, with particularly large gaps on MRCR and RULER.

### First-hour findings

Replacing the global keys alone or the global values alone failed on all three diagnostic questions. Replacing both across all eight global visits recovered all three native answers exactly, token for token. This motivated a joint map and an early native Small computation for each prefix position. That auxiliary is part of the candidate's serving cost. It reads every position for a fixed number of layers.

| Prefix computation | Correct on 12 retrieval development questions |
| --- | ---: |
| Native Mini and native Small, separately | 12 each |
| Mini only, with the fitted ridge or the causal attention-distilled map | 0 |
| Small through global K/V construction at visit 5, plus Mini6 | 3 |
| Small through global K/V construction at visit 11, plus Mini6 | 7 |
| Same visit 11 with exact early local and convolution states | 9 |
| Visit 17 with exact early states | 11 |

Visits in this table are zero-based. At visit 17, Small runs 17 complete blocks, then constructs the third global K/V bank. Mini supplies the other inputs, and the adapter predicts five later global banks. The one missed item was a binding question. At visit 11 the three missed items were two-hop questions. These twelve are separate from the official questions.

The first measured Mini6-only route took 0.888 s at 64K with an eight-token document tail, compared with 1.881 s for the fastest measured native Small on the same three inputs. The Small auxiliary alone, through visit 11, took 0.546 s at that length. The measured 2.12× speedup and 11/12 development score belong to different configurations.

The training-only query replay also found a specific failure. For the strongest native evidence-seeking query/head per training question, median attention mass near the correct fact was 98.46% with native keys and 6.74% with mapped Mini12 keys. This is a retrospective maximum over native heads. True native kernel readouts agreed with the full attention replay on the 32 checked cells, with maximum relative squared error below 0.000001.

### Transfer to real benchmark questions

On two separate development items per benchmark, the synthetic-trained visit-17 adapter scored 0.50 on ARC-Challenge, 0 on QuALITY, 0.25 on RULER and 0 on LongBench v2. Native Small scored 1.00, 0.50, 1.00 and 1.00 on those same questions. Five of the eight mapped answers reached their 2,048-token cap. Both additional MRCR development answers also reached the cap and scored zero. The 11/12 synthetic result overestimated performance on this sample.

We trained a second adapter on 24 varied documents and 36 synthetic retrieval documents, with equal training weight for the two domains. It uses the same three native global K/V banks and projection shapes. A separate version adds a causal attention residual with 3.67 million parameters. Their comparison holds prompt IDs, original positions, native opening and 64-token tail policy fixed. Testing a 1,024-token tail requires fresh prefix captures because the stored local and convolution states depend on the prefix boundary.

The four-question comparison used two QuALITY and two RULER development questions, all disjoint from the official suite. QuALITY awards 0 or 1. RULER also awards partial credit for retrieving some of the required values. All arms used the original response budget.

| Deterministic configuration | QuALITY (two scores) | RULER (two scores) | Four-question mean |
| --- | --- | --- | --- |
| Native Mini | 1, 0 | 1, 1 | 0.750 |
| Native Small | 1, 0 | 1, 1 | 0.750 |
| Synthetic fit, 64-token tail | 0, 0 | 0.25, 0 | 0.0625 |
| Mixed fit, 64-token tail | 0, 0 | 0.5, 1 | 0.375 |
| Mixed fit plus attention residual, 64-token tail | 1, 0 | 0.5, 1 | 0.625 |
| Mixed fit, 1,024-token tail | 1, 1 | 0.5, 1 | 0.875 |

The 1,024-token setting caps the fixed tail at half the document and leaves the question native. Both QuALITY answers finished within budget at 1,195 and 961 tokens. We froze that setting for all 1,300 official questions before examining its first official score. [Official benchmark coverage and scores](figures/official-hillclimb-current.html)

The fastest measured Mini6 base-ridge setting reached a median 0.801 seconds against 1.881 seconds for tuned native Small at 65,536 tokens, a 2.35× speedup on three prompts. It uses a one-token native suffix. The visit-17 quality configuration also computes the early Small blocks over the translated prefix. [Development graphs and paired answers](figures/overnight-development.html)

At 65,536 tokens the visit-17 transfer took **5.474, 2.110 and 2.064 seconds**, including first-use compilation. The median was **0.89×** the speed of tuned native Small. In the median request, concurrent Mini and early Small prefill took 1,559 ms, allocation 92 ms, the native opening 90 ms, mapping and handoff 121 ms, and the receiver 248 ms. The full cache matched the quality implementation on all 4,608 tensor comparisons across two held-out prefixes. A larger Small prefill chunk changed an early convolution state. These timings use the original 2,048-token Small chunk.

Two cheaper architectures are in development. The first uses a four-head, fixed-size causal memory to predict both K and V from one or two native Small global banks. Every prefix position updates the memory. The second adds a correction to pure Mini6 using the static Small vocabulary embedding of the current token and its three predecessors. Its 384-dimensional lookup table is computed once from Small's released weights. On separate calibration data the lexical correction lowered mean global-cache relative squared error from 0.775 to 0.395 on synthetic retrieval and raised it from 0.505 to 0.523 on varied text. These are reconstruction measurements. On the same four development questions with a 64-token native tail, pure Mini6 affine scored 0.25. The causal-memory and lexical corrections both scored zero. They hit the 2,048-token cap on three and two questions respectively. Reconstruction error alone would have favored a change that hurt the answers.


### Calibration changes across text domains

We also trained corrections that fit into the existing affine map. For each TP rank and later global layer, the training code tests a scalar key multiplier against Small’s native suffix queries. It then fits an affine value correction to the native attention output under the **mapped keys’ attention weights**. The fit accounts for probability on the fixed native opening, suffix and sink. Folding the parameters into the original K/V projection preserves its serving matrix dimensions. We verified the rounded BF16 matrices against Small’s captured kernel outputs.

| First five Small blocks plus first global K/V | Uncorrected | Synthetic-trained correction | Real-text-trained correction |
| --- | ---: | ---: | ---: |
| Native readout relative squared error, 12 synthetic calibration documents | 0.158 | 0.093 | 0.283 |
| Same error, six real-text calibration documents | 0.244 | 0.310 | 0.220 |

Each fit improved readout reconstruction on its own domain and worsened it on the other. A subsequent fit uses both domains with equal weight and selects by the worse of the two relative calibration scores. These numbers describe native-query readout error. The official LongBench v2 run uses the separately frozen three-global-bank mapper. Its first 16 questions scored 5/16 for transfer, 9/16 for native Mini and 10/16 for native Small. [Official per-task scores and raw-answer location](figures/official-hillclimb-current.html)

### Fixed-tail controls and additional training data

The next paired development comparison gives Small the exact opening, a fixed tail of up to 1,024 tokens and the question. Its suffix-only control removes the middle entirely and closes the position gap. The transfer arms keep every original position. Additional diagnostic arms can substitute native Small globals, keys alone, values alone or local/convolution states at the 64-token boundary. These substitutions require a full Small prefill and measure which errors affect the answers.

A second panel freezes 12 historical development questions before inspecting their scores. It takes one question per prompt-length quartile from QuALITY, RULER and LongBench v2. They are disjoint from the official suite and the first development screen. The new training input contains 128 fit documents and 32 calibration documents from QuALITY train, WikiText train and ContractNLI train. A prompt-overlap audit excluded 17 candidate documents. Half the inputs include a teacher-forced reference answer after the question. Cache inputs always stop in the document, before the question or answer.

### What failed and what recovered the answers

On the first 32 official LongBench v2 prompts, the frozen Small17 transfer answered 9 correctly. Native Mini got 18 and native Small got 19. Transfer lost 12 questions that Small got right and gained two. The 2,048-token cap affected 16 transfer answers and 11 native Small answers.

On the separate four-question development panel, Small reading only the fixed opening, the final 1,024 document tokens and the question averaged 0.3125. The cheaper Small5 affine transfer with its convolution map scored 0.0625 on those same questions. At the 64-token boundary, restoring all native Small global keys and values to the Small17 mapper recovered the native per-item scores of 1, 0, 1 and 1. The other states remained mapped. This diagnostic used expensive true Small states. Its result points to the global K/V prediction as a specific target for training.

Two candidates test that target. One trains full per-head transformations that mix predicted K and V against the native query distribution and attention output, then folds the corrections into the original weights. The other passes the opening and the last eight tokens of each 64-token document block through native Small in a single compressed sequence. It learns to predict every original position from the current and previous original Mini embeddings plus the most recent available compressed Small K/V. The token positions are fixed before reading the text. Its essential controls use the original embeddings alone or copy compressed states only into retained positions. [Development scores and diagnostics](figures/overnight-development.html)

On those four questions, the original mixed Small17 map with a 64-token tail averaged **0.375**. Replacing just its global K with native K gave **0.125**. Replacing just its global V with native V gave **0.625**. Replacing both gave **0.750**, matching native Small on each question. The global values recovered the first QuALITY answer, and the combination recovered both RULER answers completely. This makes matching the interaction between queries, keys and values a better training target than optimizing key reconstruction alone on this sample.

### Measuring the benefit of compressed memory

The fixed grid retains the opening and the last eight tokens in each complete block of 64. Small prefills that sequence at consecutive positions. Mini can still contribute information from every original token. We will compare these three routes on the same original questions and generation budgets.

- **Native compressed control.** Small gets only the grid tokens, fixed native tail and question. Restore the genuine compressed Small state and record its physical prompt length.
- **Expanded memory.** Predict a Small global key and value at every original prefix position, using Mini features and the last compressed observation available at that position. Compare conditioning on all-position Mini visit-5 K/V to conditioning on its token embeddings alone.
- **Compressed memory with Mini corrections.** Keep the compressed Small cache. Pool fixed groups of original Mini features into its slots. The adapter changes only global K/V after the opening. Each slot uses Mini’s pre-attention global K/V projections, two token embeddings, and its native compressed Small K/V. Train the key correction on the corresponding pooled native keys. Fit the value correction to recover native Small attention outputs on real suffix queries, accounting for the shortened positional distances and attention sink. Select correction strength on the 32 held-out training-corpus documents. The 12 development questions compare actual answers against the native compressed control.

Separate per-request hashes identify the full document Mini can read and the physical tokens consumed by Small. Compare native Small and transfer first-token time at equal **original** document lengths. A speed claim for compressed transfer includes Mini feature extraction, compression, Small prefill, correction, cache installation and native completion. The native compressed control measures the portion of quality attributable to the retained text alone.

An alternative deterministic tail-only deployment could let Small read the full document when it fits in 1,024 tokens. In this suite that would route 565 of 1,300 prompts to native Small, including every ARC, HellaSwag, PIQA, ZebraLogic and MATH-500 prompt. The other 735 would exercise transfer. These counts describe route membership. The original all-transfer evaluation continues, and any future mixed-route result must identify the two sets and their timings separately.

### What the timing and tensor checks establish

The frozen Small17 candidate reproduced every one of the 2,304 target tensors on each of two QuALITY prompts in the live GPU implementation. At 65,536 original tokens, three transfer requests took 4.035, 2.227 and 2.032 seconds. The median native Small run with matching inputs and a 2K scheduling chunk took 2.851 seconds. An earlier tuned 16K-chunk native run took 1.881 seconds. At 131,072 tokens the corresponding transfer median was 4.133 seconds and the 2K-chunk native median was 6.736 seconds. Compare to the fastest same-input native configuration before claiming a speedup.

The first mapping call in a fresh process included about 1.97 seconds of setup and compilation. In a warm 64K request the map took about 75 milliseconds. The larger cost was the 1.54–1.62 seconds spent on Small's native early layers across the full prefix. Independent CPU development mapping of this checkpoint had relative squared tensor errors around 3.1–3.3 × 10⁻⁸ versus the original CUDA mapping on four prompts. Those small numerical differences are one reason to verify nominated weights and actual answers on the serving path.

The quality-versus-length figure groups the same paired questions by their original translated prefix length and records the mean task score, native and transferred answer lengths, and generation-cap counts. Each benchmark is shown independently. [Quality by context length](figures/official-hillclimb-by-context.html)

### Fixed-grid experiments on the 160-document training corpus

The final capture contains 128 fit documents and 32 separate calibration documents. It includes genuine Small global K/V, the queries and outputs of all six Small query heads sharing each KV head, and native Small states after reading only the fixed opening and eight tokens per 64-token block. All 160 captures and their auxiliary states passed Cloudflare read-back verification. Twelve other development questions measure actual generation. Each native model earned 10 out of 12 on these questions.

The compressed mapper uses 6,307,840 fitted coefficients across eight global visits and eight KV heads, plus a fixed 425,984-parameter projection. On the 32 calibration documents, preserving the compressed keys and applying the learned value correction reduced native attention-output error from 0.2656 to 0.2077. Withholding the Mini transformer at inference and predicting its projected features from its vocabulary embeddings yielded 0.2071 after retraining the correction. The vocabulary student learns from Mini's actual contextual keys and values. Before precomputing the embedding lookup, it has 311,360 trained coefficients and a fixed 147,456-entry probe. All preceding windows are determined by token position.

A separate run fitted **keys and values jointly**. The loss measures both the probability Small's native attention assigns to each group of original tokens and the resulting attention output. Original suffix tokens and the attention sink keep their own probability. On six sampled queries per document, per native query head, the Mini-conditioned model's attention KL fell from 1.541 to 1.070, and normalized output error fell from 0.215 to 0.177. With the same training objective and only compressed Small features, KL was 1.130 and output error 0.175. With distilled Mini features the figures were 1.060 and 0.179. These are training-calibration measurements. The native compressed control and all three learned variants have separate development answer runs.

Another ablation repeats the compact memory across the original token positions. This restores the multiplicity of each slot and the original distance from each suffix query. Native Small still reads the same fixed eighth of the older text. The training replay uses the exact log-sum-exp of Small's native positional biases within each repeated group. An explicit dense-attention equivalence test checks that this gives the same readout as repeating the keys and values. This candidate requires a separate end-to-end latency measurement because its cache is longer.

### Generated answers on the independent 12-question panel

The panel has four QuALITY, four RULER and four LongBench v2 questions, all separate from the official 100 per benchmark. Each arm uses the original generation budget. Native Mini and native Small both scored 0.833. The following scores come from Small generating complete answers from the indicated caches.

| Prefix provided to Small | Mean question score |
| --- | ---: |
| Native Small on the fixed opening and eight tokens per 64, then the native suffix | 0.167 |
| Same Small tokens plus the Mini-conditioned value correction | 0.333 |
| Same Small tokens plus joint key/value attention distillation | 0.250 |
| Same joint objective using only compact Small features | 0.250 |
| Joint distillation using Mini vocabulary features | 0.250 |
| Same joint Mini map, copying each slot across its original positions | 0.167 |
| Mini plus the first 17 full Small blocks on the prefix, frozen mixed fit | 0.438 |
| Mini plus the first 11 Small blocks, native-query key fit and refitted values | 0.458 |

The value correction recovered one LongBench and one QuALITY answer over Small reading the same text. The joint mapper lowered held-out attention divergence and readout error, but lost one of those two gains. The full-position copy also lowered the observed answer score. Each comparison here has just twelve questions. [Individual scores, generations and truncations](figures/fixed-grid-development.html)

On the first completed official benchmark, LongBench v2, native Mini answered 51 of 100 correctly, native Small 48, and the frozen Small17 transfer 25. The transfer lost 23 percentage points against native Small, with a paired 95% bootstrap interval of −32 to −14 points. It reached the generation cap on 48 answers, compared with 39 for native Small. [Official paired results](figures/official-hillclimb-current.html)

Two further experiments hold token access explicit. The first gives Small the **same** native token budget using either contiguous beginning and ending spans or the final contiguous span of each 1,024-token block. Its paired control retains Small's native K/V on exactly those positions. The second learns a residual calibration from Mini and Small reading the same fixed opening of up to 256 tokens. It estimates an affine correction and a shrunk residual for token types observed in that opening, then applies the learned function to every remaining Mini position. Both candidates leave the original question and deterministic suffix with Small.

### Where retention fails on completed 100-question panels

With the 17-layer Small auxiliary and fixed tail, native Mini / transfer / native Small scored **84.0 / 71.9 / 95.0 on RULER**, **51 / 25 / 48 on LongBench v2**, **78.3 / 5.5 / 90.2 on MRCR**, and **79 / 61 / 87 on ZebraLogic**, on a 0–100 scale. MRCR uses sequence similarity and RULER gives partial credit. Every route used identical questions and its original generation budget. The complete response browser includes raw text, reasoning, scores and comparison flags. [Three-arm quality graph](figures/official-hillclimb-current.html) · [Paired response browser](../../../inkling-results/2026-12-10/hillclimb-official/candidates/aux17-mixed-tail1024/answers.html)

- On RULER, 64 questions had literal needle annotations usable for the audit. Of 88 distinct target strings in the translated region, the 17-layer route recovered 62, up from zero under the older full-depth Mini mapper. Both native models recovered all 88.
- On 63 MRCR prompts the native tail contained no unique eight-word sequence from the requested turn. Native Small reproduced at least half of that turn on 62 of the 63. Transfer did so on zero. Across all 100 items transfer reached its output limit 87 times, compared with 10 for native Small.
- On ZebraLogic the models agreed on 61 correct responses and 13 capped incorrect responses. On each of the remaining 26, native Small solved the puzzle while transfer reached the 4,096-token budget. This comparison uses the generated answers at the benchmark cap.
- At 64K and 128K the 17-layer route delivered **0.845× and 1.124×** the speed of tuned native Small. The fixed compressed route with distilled Mini features delivered **3.89× and 4.80×**, with 25% on its twelve-item development panel versus 83.3% for native Small. Each speed is paired only with answers from its verified numeric implementation. [Quality versus speed](figures/quality-speed-frontier.html)

### Training the translated passage to support retrieval

The new original-position experiment starts from the first six Mini visits. A 24-dimensional residual basis per global K/V tensor represents what the frozen ridge map misses. A shrunk lookup on the current token and preceding token adds separate K and V corrections. It uses no native Small auxiliary over the document. The lookup adds **10.80M coefficients, 22.0 MB on disk**, on top of the base. We fitted 96 documents, chose scalar gains on 32, and compared genuine Small queries on a separate 32. Full attention-readout normalized squared error fell from **0.2126 to 0.1868**. Changing keys alone gave 0.2017, values alone 0.1982, and shuffling the correction across positions gave 0.2013. These are activation metrics. The 12 development cache sets have been materialized for answer evaluation.

A follow-up explicitly trains the conditional distribution **within the transferred passage**. For keys, it estimates which changes to Mini features match native Small's relative attention logits at real queries. For values, it fits the native passage readout under the corrected keys. Every translated token remains available. Training and validation report full-attention error, passage-only readout error, passage-only KL and the native attention mass recovered by the predicted top eight positions. The latter is a diagnostic and does not select positions for inference.

### What the global keys and values learned

We measured all eight global Small attention visits on 32 held-out documents using the native Small queries, attention bias, sink and suffix. At each visit we compared the predicted attention probabilities and the vectors returned by attention against native Small. The same positions were translated for every method. [Global key errors by visit](figures/global-keys-calibration.html) · [Global value errors by visit](figures/global-values-calibration.html)

A per-head orthogonal alignment followed by four fitted gains reduced full-attention KL from **0.829 to 0.702** on the held-out documents. We then kept those keys fixed and refitted values to reproduce both the whole attention output and the output restricted to the transferred passage. The refit used the same 65 serving features per head as the previous value correction. Whole-readout normalized squared error fell **0.1725 → 0.1648**, and passage-only error fell **0.3090 → 0.2950**. Both improved on all 32 documents. Raw value-vector error rose **0.7932 → 0.8585**. Optimizing raw tensor distance would have picked the earlier values. Here the training target is what Small actually reads from the cache.

The fit used 128 separate documents. Both measurements are activation diagnostics. We materialized the calibrated-key and matched-value caches for the same 12 development prompts to check answer quality. Cloudflare contains the fitted weights, source, frozen prompt manifests and held-out per-document measurements under `inkling-2/mini-to-small/inkling-global-student-20261210/{key-geometry,joint-value}/`.

### What the completed compact QuALITY panel adds

All 100 QuALITY questions used the genuine Mini donor and fixed compressed prefix. Mini answered 86 correctly, transferred Small 57, and native Small 82. Transfer gained three and lost 28 relative to native Small. The paired 95% interval for the 25-point deficit spans 14.3–35.3 points, with resampling by document. The receiver processed a median 25.6% of the original prompt tokens. Generated answer length increased from a median 327.5 tokens for Small to 779 for transfer. The generation limit stopped 25 transfer outputs and one native Small output. [Quality chart](figures/compact-value-quality100.html) · [All 100 paired answers](../../../inkling-results/2026-12-10/hillclimb-official/candidates/compact-value-quality100/answers.html)

On the separate 17-layer path, LoCoMo100 scored **46.2 Mini, 20.0 transfer, 60.4 Small** in F1 points. At 64K, the 17-layer path's median trial spent 1.629 seconds running the overlapping Mini and early Small computations, 75 milliseconds mapping and handing off the cache, and 330 milliseconds reaching the first receiver token. Even eliminating the whole mapping stage leaves 2.152 seconds against a 0.627-second budget for a threefold speedup. [Per-trial speed breakdown](../INKLING_64K_BOTTLENECKS.md)

### How much native reading buys on the 12-question block test

Native Small with one continuous prefill scored **10/12**. Small reading all blocks independently scored **8.5/12**, with each block containing the same opening and up to 128 preceding tokens. The global cache placement retains original positions, but a block prefill cannot attend to the complete earlier document. The scores for one quarter, half and three quarters of blocks using Small were **5.5/12**, **4.75/12** and **7.25/12**. RULER awards partial credit. The independently trained mapper supplies K/V in every remaining block. These four scores come from the same original questions and 2,048-token answer budgets. [Native context access, scores and paired answers](../../reports/inkling/block-context-fraction/index.html)

The block fraction understates the text Small sees because it also reads the fixed native tail and the block overlaps. On these prompts the mean unique context coverage was **44.3%, 65.7%, 87.7% and 100%** respectively. The fourth column is a Small-only independent-block control. The half and quarter scores did not exceed the predeclared 5.5/12 promotion threshold. Their prepared 100-question RULER bases are preserved. The separate experimental quarter-block candidate changes only the learned K/V in the gaps and requires its own generation and serving measurements.

The LoCoMo evidence audit locates the source-annotated dialogue turns inside each rendered prompt and checks the exact Mini/Small token boundary. On **74 non-adversarial questions** for which every annotated turn was in the translated region, Mini scored **44.4**, transfer **9.5**, and Small **57.1** F1 points. The 100 questions cover ten conversations. Redundant clues can occur outside the annotated turns. [Per-question evidence spans and scores](../../../inkling-results/2026-12-10/hillclimb-official/candidates/aux17-mixed-tail1024/locomo-evidence-audit.json)

For a direct comparison, the fixed compact-value route and the 17-layer route answered the *same* 100 QuALITY questions with identical native Mini and Small answer token IDs. Compact scored **57**, the 17-layer route **55**. Compact gained ten questions and lost eight. The paired difference was +2 points, with a document-bootstrap 95% interval from −6.3 to +10.2. Both remained far below native Small's 82. The compact route hit the generation cap 25 times and the 17-layer route 33 times, against once for Small. [Matched per-question comparison](../../../inkling-results/2026-12-10/hillclimb-official/candidates/compact-value-quality100/paired-vs-17-layer.json)

### Letting Small refresh a fixed eighth of the global cache

Mini supplies an estimate of all original-position global keys and values. Small reads the opening and the final eight tokens in each older block of 64. At those fixed positions we independently blend each Small KV head's compact and Mini-derived keys and values. All other global rows keep their Mini-derived states. The fit selects a key gain and a value gain from 0, 0.5 and 1 for each of the 64 visit/head combinations, using the 128 training documents. The 64 stored choices have no dependence on a request's question or token content.

On 32 separate calibration documents, Small's actual suffix queries gave these full-attention results. Lower values are better.

| Update at the fixed positions | Readout normalized squared error | Attention KL |
| --- | ---: | ---: |
| Original-position Mini map with refitted values | 0.16476 | 0.70167 |
| Replace keys with compact Small keys | 0.18755 | 0.81215 |
| Replace values with compact Small values | 0.15891 | 0.70167 |
| Replace keys and values with compact Small states | 0.17506 | 0.81215 |
| Learn separate key and value gains per head | **0.15229** | 0.71697 |
| Diagnostic using full native Small K/V at those fixed positions | 0.13438 | 0.63872 |
| Diagnostic using full native Small K/V at all the other translated positions | 0.00851 | 0.08542 |

The fitted gains reduced readout error **7.6%**, with an improvement on all 32 documents. Attention divergence increased slightly. Replacing the keys outright made readout error worse on all 32. Small formed those keys after seeing a compressed history, even though we placed them at the correct original positions. Replacing just the values helped on all 32. The two diagnostic controls used full native Small to locate the remaining error. The fixed positions covered 17,451 of 140,402 older passage tokens. [Per-document values and frozen fitting objective](../../../inkling-results/2026-12-10/hillclimb/anchor-refresh/held.json) · [Fitting code](../../scripts/inkling_anchor_refresh_fit.py) · [Cache assembly](../../scripts/inkling_anchor_refresh_dev.py)

We also tested a larger learned value correction at those same sparse positions, holding the selected key and value gains fixed. Training it solely to reproduce full attention outputs made the anchor values too large. A model with both key and value input features had 10.97 times the parent’s anchor value energy and raised held-out readout error to 0.16283. Adding a penalty for disagreement with native Small values brought the energy ratio to 0.85 and error to 0.15155, versus 0.15229 for the 64 simpler head choices. This last improvement was 0.5% for 2.11 million additional coefficients. The simpler head choices were prepared for generation. [Held-out errors and value magnitudes for all five fits](../../../inkling-results/2026-12-10/hillclimb/anchor-readout/regularized/fit/held.json)
