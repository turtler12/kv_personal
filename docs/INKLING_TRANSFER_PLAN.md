# Inkling 2 Mini → Inkling 2 Small cache transfer

**Goal.** Let Mini read a long text context once and let Small answer from translated state. Choose the translator that comes closest to native Small on real tasks while reducing cold-request time to first token (TTFT). The frozen routed service reached 48/49 retained native wins on independent confirmation. Genuine speedup depends on the input and on how much evidence Small must read. [Current results and paired controls](INKLING_RETENTION.md)

The [paired baseline](INKLING_BASELINE.md) uses 64 real quality questions and 24 daytime timing prompts through 256K. Six more timing prompts extend the curve to 512K and the full 1,048,576-token window overnight. It defines how to measure native prefill and transfer, archive all three answers and inspect individual regressions.

**What happens on a request.** Mini reads the chat opening and document or prior conversation. The translator constructs Small’s state for the context. Small supplies its own opening state, reads the remaining question and control tokens, then generates its response. Use the pinned Inkling template exactly. During training, native Small also reads the full input to provide reference states and predictions. [Existing prompt protocol](CANONICAL_RECIPE.md#2-the-mapping-protocol--what-the-source-does-vs-the-receiver)

## 1. Prove the handoff before fitting a map

Both models execute 48 attention steps with eight KV heads of width 128. Mini gets there by executing its middle 12 layers three times. Index state by **logical visit**, so each pass through shared weights has its own cache. Pin both checkpoints, tokenizer, chat template, runtime, and deployment precision. Verify identical rendered token IDs on representative prompts. [Mini configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) · [Small configuration](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json)

| State to export and reconstruct in Small | Representation at the handoff |
| --- | --- |
| Global keys and values | Retain the whole prefix at eight global visits. Use the stored K/V after the model’s convolutions and key clipping or value normalization. The text decoder uses relative attention, so skip rotary transforms. |
| Local keys and values | Retain the backend’s live tail for the 1,024-token window at 40 local visits. Preserve absolute position and cache-length metadata after eviction. |
| Four convolution histories at every visit | Capture raw K and V projections, attention outputs before the post-attention convolution, and MoE outputs before the post-MLP convolution. Record token-aligned training targets before buffers roll over. At handoff, assemble the retained rows in the receiver’s native order. |

Build the Inkling adapter at the existing [model interface](../kvt/models/base.py) and use the [mapping bridge](../kvt/maps/bridge.py). First export and reimport each model’s **own** state. Compare continuation logits against uninterrupted inference below, at, and above the local window, across chunk boundaries, and on repeated visits. Set tolerances from native split-prefill variation. Perturb each state group to verify that decode consumes it. On a two-example GPU run, verify finite gradients reach the translator through frozen Small at the intended precision.

## 2. Train a first adapter, then reproduce the full recipe

Keep Mini and Small frozen. For the 24-hour pilot, use the ridge stage below on 24 training documents (four per family) and six held-out selection documents (one per family). Freeze this adapter and measure its three-arm quality and latency before spending time on teacher generation or gradient-based refinement. The 200-document fit and KL refinement below describe the subsequent reproduction of [Lily’s canonical `sup1k_tok` recipe](CANONICAL_RECIPE.md#1-the-recipe).

- **Fit the initial map.** For each Small visit and state type, predict native Small rows from nearby same-type Mini visits and Mini’s input embeddings at tokens `t` and `t−1`. Fit uncentered ridge with λ = 0.01 and no intercept. Use 200 training and 32 selection documents from the six-family generic mix, 32,768 tokens per document, sampling every 16th training position and every selection position. Start with two neighboring visits and compare one and four using held-out boundary negative log-likelihood. Count individual visits explicitly because the existing [hybrid band rule](../kvt/methods/reldepth_ridge.py) can count six-layer blocks.
- **Refine the map against Small’s answers.** Freeze the ridge weights and train a rank-16 correction initialized to zero output. Generate self-study answers with native Small. On each identical answer prefix, minimize full-vocabulary forward KL, `KL(native Small || Small with translated state)`, averaging over supervised tokens and then examples. Use 1,536 training and 120 held-out examples, supervising up to 1,024 tokens. Keep the ridge-only checkpoint as a control.
- **Use the canonical optimizer.** AdamW, learning rate `3e-4`, 32 warmup steps, effective batch 8, gradient clip 1, cap 640 steps. Evaluate all 120 held-out examples at step zero and every five steps, stop after four checks without improvement and restore the best checkpoint. [Optimizer preset](../configs/methods/kvlingo.toml) · [32K data preset](../configs/methods/kvlingo-32k.toml) · [Elapsed-time estimate](INKLING_BASELINE.md#time-to-first-results)

### How large is this translator?

The fitted checkpoint contains 288 independent dense maps, one per Small visit and state type. Each reads two Mini vectors of the same state type plus two 2,304-wide Mini embeddings. Its FP32 weights occupy 20.0625 GiB in GPU memory. The final column describes the proposed rank-16 correction per map, with no bias or weight sharing across visits. The counts exclude the frozen base models and optional hidden features or MLPs.

| Predicted state | Number of maps | Inputs → outputs per map | Dense ridge weights | Rank-16 trainable weights |
| --- | ---: | ---: | ---: | ---: |
| Cached K, cached V, raw K-convolution history, raw V-convolution history | 192 | 6,656 → 1,024 | 1,308,622,848 | 23,592,960 |
| Post-attention and post-MoE convolution histories | 96 | 9,216 → 4,608 | 4,076,863,488 | 21,233,664 |
| **Total** | **288** | | **5,385,486,336** | **44,826,624** |

A dense matrix uses `in × out` weights and its rank-16 update uses `16 × (in + out)`. The repository folds that update into the ridge matrix for serving. The merged weights alone are **10.03 GiB at BF16** or **20.06 GiB at FP32**. The separate update alone is 85.5 MiB at BF16. Measure the serialized artifact and actual resident bytes when the checkpoint exists. Both post-sublayer convolutions operate on the hidden width after their output projections. The same row map serves each temporal tap. [Model implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2/modeling_inkling2.py) · [Repository low-rank implementation](../kvt/maps/adapters.py)

For the handoff, translate full-length K/V at eight global visits, only the retained 1,024-token tails at 40 local visits, and only the live convolution history at every visit. This lets most of the dense weights act on just a few boundary rows. Record any serving path that materializes predictions for discarded rows, since that affects measured latency.

## 3. Test what buys back Small’s quality

Run these comparisons on the same development prompts and training budget. Change one factor per comparison. All settings below are proposed for Inkling.

1. **Test capacity and information separately.** First compare rank-16 refinement with updating the full linear map on the same inputs. Then add Mini’s hidden vectors immediately before the relevant K or V projections to that linear predictor. These features expose information that Mini’s projections may discard. Stream the selected vectors into the predictor during prefill and measure their capture and movement costs.
2. **Spend nonlinear capacity where errors affect answers.** On development prompts only, substitute native Small state for one translated group at a time, such as global keys across a band of visits or convolution histories. Measure how much continuation quality recovers. For the most sensitive groups, test a two-layer residual MLP with bottleneck 256 and a zero-initialized output on top of the trained linear map. The native substitutions diagnose errors offline. Deployment uses predictions.
3. **Expand the data and test free generation.** Start with 4,096 training prompts split 2,048 / 1,536 / 512 across ≤8K, >8K–32K, and >32K–128K input tokens. Reserve 512 validation and 512 sealed test prompts in the same proportions. Split by original document, conversation or code repository before generating questions. Add exact copying, multi-hop retrieval, coding and tool histories to the generic mix. Compare against the baseline on the same expanded data. For the expanded run, try AdamW at `1e-4`, 100 warmup steps, effective batch 8, clip 1 and a 5,000-step cap. Check every 100 steps with patience eight.
4. **Address errors that appear after generation starts.** Sample continuations from Small using the translated cache. Score those *same token histories* with native Small and mix them with teacher-generated histories for another KL fit. If a quality gap persists, test a small causal context module or Mini-side LoRA separately. A final alternative is to have Small process a bounded contiguous suffix. Train and time that exact boundary, including its convolution state.

## 4. Decide on quality and speed together

**Quality.** Compare native Mini, native Small, Small with its own reimported state, ridge-only transfer, rank-16 transfer and the best richer translator. Select settings on development data, then freeze the candidate. Use identical prompts and decoding settings for paired free-generation tests. Report the absolute score gap to native Small by task and length, paired 95% confidence intervals, invalid tool calls and degenerate outputs. Include RULER and MRCR for long-context behavior alongside coding and reasoning. Use wrong-context injection as a negative control. [Benchmark protocol](../BENCHMARKS.md)

**Speed.** With weights warm and each request’s document cache cold, time request arrival to Small’s first generated token on the same hardware budget, prompts and concurrency as native Small. Include Mini prefill, hidden capture, mapping, inter-device transfer, cache assembly and Small’s native work. Report wall-clock p50/p95 by length alongside a component breakdown. Measure cache-resident reuse separately.

**Decision.** Before opening the sealed set, specify the workload mix and primary quality scores. Among candidates with a reproducible cold TTFT speedup above 1×, favor the smallest quality gap to native Small. Report task and length regressions beside the aggregate. If the winner changes with prompt length, publish the crossover and the quality/speed tradeoff for each range.

## What the first experiment changes

On the held-out chat example that caused most of the original loss gap, we held the donor prefix and the final native prompt token fixed. We restored native Small tensors in all eight combinations of three groups: global K/V, local K/V and convolution histories. Each read used all eight Small ranks. With everything translated, loss for the same next token was **12.650 nats**. Replacing global K/V alone gave **6.257**, convolution histories alone **8.574**, and local K/V alone **1.287**. Replacing both K/V groups while leaving all convolution histories translated gave **0.732**. Reloading the full native cache gave **0.652**; the earlier standalone native forward on the other host gave **0.729**. The all-translated endpoint reproduced the original loss exactly. This diagnostic uses native Small state as an oracle on one deliberately selected failure.

For the next trained adapter, start with the **local K/V maps**. On fresh development passages, compare better local maps against the frozen ridge model while holding global and convolution maps fixed. Train against Small’s attention output or continuation logits as well as tensor reconstruction. Include a distinct long-distance retrieval check for the global maps. Judge gains on full answers, particularly RULER and code, before paying for additional receiver-tail recomputation. [Ablation runner](../scripts/inkling_state_ablation.py) · [Benchmark results](INKLING_BASELINE.md)
