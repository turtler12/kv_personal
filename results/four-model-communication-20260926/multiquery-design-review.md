# Independent review: source-only multiquery training experiment

## Verdict

The proposed experiment is a valid bounded next test after the failed scaled run and inconclusive functional-span oracle. It repairs a measured supervision-coverage gap while preserving the adapter, source captures, warm start, optimizer, loss weights, document schedule, development panel, and source-only inference contract. The frozen [multiquery hypothesis](iteration-multiquery-v1-hypothesis.json) correctly reuses all eight previously selected stress cases; no new subset is needed.

One implementation boundary remains material: distinguish checkpoint selection from promotion. The current trainer saves a lexicographically best development checkpoint even when the joint promotion screen fails. The new run may retain such checkpoints as development artifacts, but fresh held-out/source-zero evaluation must run only if a scheduled checkpoint passes all three predeclared promotion conditions. If none passes, the experiment ends as a failed development hypothesis without held-out evaluation. This does not change the proposed model, data, objective, schedule, or GPU workload.

## What is controlled

The experiment correctly restarts from `mps-qwen-phi-train-v2/best.pt`, the same pre-scale V2 warm start used by the larger-data run, rather than from the selected or final scaled checkpoint. The prior scale hypothesis also fixed that warm start, 6,144 updates, four epochs, learning rate `3e-5`, evaluation every 1,536 steps, KL weight 1.0, MSE weight 0.02, rank 256, residual rank 64, and seed 20260926 ([iteration-scale-v1-hypothesis.json](iteration-scale-v1-hypothesis.json)). The completed run configuration confirms those runtime values ([scaled config](mps-qwen-phi-train-scale-v1-memory1/config.json)).

Keeping 1,536 cases, four visits, the same shuffled-without-replacement document order, the 384-case development set, and evaluations at 0/1536/3072/4608/6144 isolates a combined change to:

- factual coverage: up to eight record questions instead of one per prefix visit;
- objective coupling: their CE and KL gradients are averaged before one optimizer update.

This is not compute-matched causality. Exact steps now perform up to eight frozen-target teacher forwards and eight mapped forward/backward graphs. The result can test whether the combined full-coverage/joint-query objective helps; it cannot distinguish extra supervision, multiple-query averaging, or extra frozen-model compute as the cause.

Natural and comparison cases remaining at one query is appropriate. Extending comparison with new ranking grammars would add a second data intervention. Natural continuation supervision is already multi-token and should remain unchanged.

## Objective and gradient semantics

For lookup, prose, and relation visit `v`, the frozen window should start at

`(original_record_index + 8 * (v - 1)) mod record_count`

and contain the next `min(8, record_count)` distinct records modulo the record count. The implementation must assert that every rendered view has the original prefix IDs and geometry, and log the selected record keys. Four visits then cover every fact in 8-, 16-, and 32-record documents.

For `Q` questions, the intended update is

`mean_q CE_q + kl_weight * mean_q KL_q + mse_weight * normalized_prefix_MSE`.

The proposed sequential implementation is equivalent to a joint query batch up to floating-point accumulation order if it does all of the following:

- zero gradients once before the first query;
- recompute the mapped graph at unchanged parameters for each query;
- reduce each query's CE and KL over that query's answer positions, including EOS;
- backpropagate `(CE_q + kl_weight * KL_q) / Q` for every query;
- backpropagate normalized MSE exactly once at full `mse_weight`, never once per query and never divided by `Q`;
- clip gradients once after all queries;
- call `optimizer.step()` once per prefix visit.

This preserves 6,144 optimizer updates and AdamW state transitions. A test should compare one physical query batch with sequential accumulation on a tiny frozen receiver using the same queries, allowing normal floating-point tolerance for parameter gradients and the post-step parameters.

Recomputing the mapped graph and immediately backpropagating each query is the conservative memory choice. It avoids retaining eight approximately prefix-sized autograd graphs. Frozen Phi full-prefix teacher supervision per query is expensive but does not change the deployed route; it should stay under `torch.no_grad`, and every returned redundant native target-content tensor after the one MSE use must be deleted before building the mapped graph. The implementation should also delete each output, teacher logits, translated cache, prediction, and query labels after its backward call. Existing step-level MPS cleanup remains sufficient for the predeclared probe unless telemetry shows live allocations increasing across query indices.

## Coverage and expected workload

The existing training set has 384 non-comparison exact cases with 7,128 stored facts. Four single-query visits expose 1,536 distinct facts (21.5%). Four eight-query windows expose all 7,128 facts:

- 129 eight-record cases: all 1,032 facts, repeated across later visits;
- 129 sixteen-record cases: all 2,064 facts by visit two, then repeated;
- 126 thirty-two-record cases: all 4,032 facts exactly once across four visits.

Across the unchanged full schedule, the new objective contains 12,288 lookup/prose/relation query losses, 512 unchanged comparison losses, and 4,096 unchanged natural losses: 16,896 query-level losses inside the same 6,144 optimizer updates. This is a 2.75× increase in query-level objectives overall and an 8× increase on non-comparison exact steps.

## Memory probe contract

The frozen hypothesis correctly reuses the complete existing eight-case capture subset: one longest prefix per exact category and four longest natural prefixes ([prepare-memory-probe-v1.py](prepare-memory-probe-v1.py), [capture config](mps-capture-qwen3-train-memory-probe-v1/config.json)). Its train metadata bindings are:

- `iteration-multiquery-v1-hypothesis.json`: `5dbb75c950a883a9e2fac635f606597cdfc9447f1f7825ed945a548ee0848b01`;
- `cases.json`: `e57f97d253c6e2c64a1412db37a03cff3fc8122b3f3d9880981e1bc75887ed39`;
- `index.json`: `7b5b187ee08223fc41f4d0de34eef3a82db7f565b0e1d8626e4e0227f3810b41`;
- `config.json`: `39e420aa5f9927209cb51770d17fe8627c0c6c336c46ae3b01593949b808aabb`;
- `DONE.json`: `8e13db86d5b0b391e9aafffa6d28c090ffed8c1b6e7652214e6538c8f55ada6f`.

The eight train case IDs and query counts are:

- `mesh-comparison-32-efc7c2e22d91fb684dcfde12` — 816 source tokens, one query;
- `mesh-lookup-32-56cd416719b21d9be8b0a3c2` — 460 source tokens, eight queries;
- `mesh-prose-32-d5d67258b4ec370f726e94ce` — 659 source tokens, eight queries;
- `mesh-relation-32-325b9d72d133c921cc7a505f` — 1,257 source tokens, eight queries and the peak stress case;
- `wikitext-train-55c05134846d47f5fe012c8d` — 357 source tokens, one query;
- `wikitext-train-847813aadf49425e79f3a1cc` — 344 source tokens, one query;
- `wikitext-train-a6c56dfc43158b68405fb045` — 333 source tokens, one query;
- `wikitext-train-acc6af1e2d5ce7a78bb85a98` — 331 source tokens, one query.

Replaying the actual `random.Random(20260926)` list-shuffle/`order.pop()` schedule produces this exact 20-update sequence:

1. lookup, comparison, prose, natural-a6c, relation, natural-55c, natural-acc, natural-847;
2. comparison, relation, natural-55c, natural-847, lookup, prose, natural-acc, natural-a6c;
3. prose, natural-acc, comparison, natural-55c.

The natural aliases above are the unique ID prefixes listed immediately before the schedule.

The first two complete eight-case passes contain 29 query objectives each. The third partial pass contains 11, for an exact total of **69 query forward/backward objectives over 20 optimizer updates**. Per-case visit counts are comparison/prose/natural-55c/natural-acc three; lookup/relation/natural-847/natural-a6c two. `--queries-per-prefix=8` denotes the non-comparison exact maximum; comparison and all natural cases remain one-query objectives.

The probe is execution evidence only. Require 20 completed finite updates, finite gradients, one clip/step, one optimizer step/prefix, exact selected-key windows, no rising live-allocation trend across query positions, and mapped traces with zero target-prefix forwarding. Preserve its checkpoint/logs but prohibit promotion, development conclusions, hyperparameter changes, or threshold changes from this probe.

## Development promotion rule

Recompute step 0 from the unchanged warm start and full 384-case development panel before training. Bind its row and summary hashes. Preserve the prior relative rules exactly:

- total native regressions at a scheduled checkpoint must be at most `floor(0.5 * step0_native_regressions)`; with the expected 111 baseline this is 55;
- mean paired native natural-NLL delta must be at most `0.7 * step0_mean_nll_delta`;
- at least 192 of 256 natural documents must have lower mapped NLL than their paired step-0 value;
- all three conditions must pass at the same scheduled checkpoint.

Writing only the absolute value 55 while calling the rule relative is avoidable ambiguity. Record both the formula and the derived value. If step-0 counts differ from the expected replay, preserve the evidence and derive the threshold from the frozen formula rather than silently forcing 55; investigate any material baseline drift before launch continuation.

Among checkpoints that pass the joint screen, use the existing frozen development selection ordering: minimize native regressions, then natural NLL delta, then maximize mapped exact correctness, with earliest exact tie. If no checkpoint passes, no checkpoint is promoted to held-out evaluation even if it is the best failed development checkpoint.

## Scientific interpretation and qualification boundary

The failed functional-span experiment does not establish a representational limit because its unrestricted comparator also failed: span scored 0/8 exact, unrestricted 1/8, native 8/8, with natural deltas +0.568/+0.561 ([functional-span summary](functional-span-oracle/mps-full-v1/summary.json)). That makes an objective-coverage intervention reasonable before widening the source-only mapper.

A positive multiquery development screen would support only the claim that the combined full-coverage/joint-query training objective improves this frozen Qwen→Phi development route. It would not prove that batching rather than coverage caused the change, that eight is optimal, or that other architecture pairs communicate.

Model-quality certification remains unchanged and separate. Only a development-promoted checkpoint may enter the fresh held-out evaluation. The held-out original/counterfactual/wrong-source/wrong-native/zero/no-context/source-zero controls, trace requirements, cache intervention provenance, exclusion manifests, and acceptance thresholds must remain frozen. Neither the 20-update memory probe nor development promotion qualifies the route.
