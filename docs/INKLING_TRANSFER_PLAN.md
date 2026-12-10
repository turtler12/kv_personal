# Inkling 2 Mini → Inkling 2 Small cache transfer

**Goal.** Improve Mini → Small cache translation at the original token positions. Measure answer quality against native Small and charge Mini prefill, mapping, cache movement and Small’s native work through the first output token.

## Current experiment — full-prefix transfer with a fixed native tail

Small keeps its native prompt opening. Mini processes the opening and every document token up to a fixed boundary. At the handoff, install one translated global K/V pair per original prefix position at all eight global visits, the live local K/V tails at the other 40 visits, and the live convolution histories at all 48. Small then reads the remaining consecutive document tokens, the question and the generation prompt. Every original ID and position is preserved. The boundary depends only on document length, so the translated document prefix can be reused across questions with the same opening and document.

- **Measure boundary placement with one checkpoint.** Use the original 5.39B-parameter full-state ridge as the control. Compare native document-tail budgets of 0, 64 and 1,024 tokens. For a document of length `L`, Small reads its final `min(budget, floor(L / 2))` document tokens, plus the ordinary prompt suffix. The half-document cap keeps at least half the document translated on short tasks. Record the actual split for each question. On the 2,726-token dental passage, the 64-token arm maps the first 2,662 document positions and Small reads the final 64 verbatim.
- **Measure the mapper with the boundary held fixed.** Compare the original ridge, the joint lexical K/V fit, and that same joint fit with a local K/V correction. The prepared rank-8 correction uses 1,474,560 parameters on top of the joint fit. It reuses the independently trained attention updates at the 40 local visits. Global K/V and convolution predictions come from the joint baseline in both arms. Compare the last two arms at the same boundary, including zero, to isolate the effect of the correction. For a fresh training run, add a continuation-logit loss to the native-attention loss on separate training documents. Track global retrieval on RULER and MRCR.
- **Select and confirm.** Start on a disjoint development panel. Measure boundary loss, paired full-answer scores, native Small full-credit retention and cold time to first token. For identical inputs, time Mini, mapping and data movement, then Small’s native suffix through its first output. Use the frozen 1,100 questions for comparison with earlier methods and save all answers and eight-rank cache-load receipts. This panel has already been inspected. Reserve fresh questions for final confirmation.

The original frozen mapper improved from 2.674 to 0.494 nats when Small processed the final 64 prompt tokens in a six-document next-token diagnostic. A separate three-question tail repair scored 1/3 on complete answers. Those earlier tests counted the **whole prompt suffix**. The new budgets above count **extra document tokens**, keeping the question and generation protocol fixed. [Baseline evidence](INKLING_BASELINE.md) · [Deterministic plan builder](../scripts/inkling_window_repair.py) · [Full-state handoff](../kvt_vllm/inkling_map.py)

**Frozen artifacts.** Under `r2://onetriangle-research/inkling-2/mini-to-small/full-prefix-fixed-tail/`, `inputs/index.json` lists the input plans, split sizes and hashes. The three boundaries use identical prompt IDs and decoding settings. `local-attention.tar.gz` contains the local-only update for the existing joint checkpoint. The CPU verification matched the parent correction at all 80 local K/V maps and the joint baseline at all 16 global K/V maps. The development results below come from separate GPU runs. [Checkpoint builder](../scripts/inkling_local_attention_checkpoint.py)

### First fixed-tail results

Each cell is the mean benchmark score on the same eight development questions, one per task. Native Mini scored **83.3%** and native Small **95.8%**. All 72 translated answers used each question's original token sequence and had verified loads on all eight Small ranks.

| Mapper | 0 native document tokens | Up to 64 | Up to 1,024 |
| --- | ---: | ---: | ---: |
| Full-state ridge | 25.0% | 12.5% | 50.0% |
| Joint K/V fit | 0.0% | 37.5% | 50.0% |
| Joint fit + local attention correction | 12.5% | 12.5% | 50.0% |

At the longest tail, all three maps answered the same four questions correctly and kept four of the seven answers on which native Small earned full credit. The RULER prompt still failed with 7,075 document tokens translated and 1,024 read by Small. At 64 tokens, the local correction lost the MATH and QuALITY answers that the joint mapper got right. These results favor testing the simpler ridge checkpoint with the 1,024-token cap as the reference on 100 questions per benchmark. The zero-tail arm remains the direct test of any new mapper. The paired answers and flags are in `scoring/comparison/questions-and-answers.jsonl` under the same R2 prefix.

**Cold latency.** With the ridge mapper and a 64-token document tail, median native Small / transfer time to first token was **0.270 / 5.543 s at 4K**, **1.485 / 11.455 s at 16K**, and **2.131 / 20.488 s at 32K**. Each length used three matched prompts with one output token, both models and mapper resident on the same eight H100s. The handoff wrote and loaded full BF16 state through host shared memory. At 32K the three runs averaged 5.74 s for Mini capture and embedding export, 5.13 s for mapping and device copies, 3.09 s for loading source and opening state, 1.84 s for serializing the target state, 4.89 s for Small load through first token, and 0.19 s for the native opening and handshake. A faster implementation needs to reduce these handoff costs. [Measured latency figure](inkling/figures/fixed-tail-latency.png)

**Next key mapper.** On top of the joint fit, train one rank-8 residual per global key map against Small's native attention distributions at the original positions. Freeze all values. A 147,456-parameter fit on 18 documents, calibrated on six, reduced mean attention KL from 0.536 to 0.430 on six held-out 8K documents. The normalized attention-output error fell from 0.325 to 0.288, while normalized key reconstruction error rose from 0.271 to 0.285. Compare full answers against the joint fit at the same native tail. [Fitting code](../scripts/inkling_attention_distill.py)

The separate [1,100-question passage-selection evaluation](inkling/chart100.md) measured pooled global memory plus retrieved passages. Its accuracy and timing belong to that serving policy.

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
