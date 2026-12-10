# Mini → Small transfer on 10 December

The session runs from 08:44 to 17:44 UTC on two eight-H100 hosts. Success requires the **same checkpoint and fixed native-tail policy** to produce a first token at least 3× faster than tuned native Small at 65,536 tokens and score within two absolute percentage points of Small across the 13 requested benchmarks. The quality tolerance is a working definition. Report the actual gap on each task and the measured speed curve even when the target is missed.

## What a request does

Mini reads every prefix position. A mapper supplies all 48 logical Small visits with keys, values and the four required convolution states. Small reads a fixed opening, a fixed document tail, and the question, then generates the response. Chat uses a 12-token opening. Likelihood tasks follow their frozen prompt boundaries. Every stage retains original token positions. The serving path uses no content selector or teacher prefix computation.

Both models execute five 1,024-token local-attention visits followed by one global visit, eight times. Local K/V needs only the last window. The eight global K/V banks retain every prefix position. Small's query heads share eight KV heads of width 128. The early-donor experiments use the first six or twelve logical Mini visits, exposing one or two global donor representations respectively. Inputs and teachers come from the pinned BF16 models.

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
