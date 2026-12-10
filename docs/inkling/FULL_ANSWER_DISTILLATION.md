# Full-answer distillation for Inkling Mini → Small

**Aim.** Increase the accuracy of the existing deterministic compact-cache transfer while keeping its serving computation fixed. Compare the new weights with the exact parent, native Mini and native Small on the same questions. A training-loss reduction alone cannot establish answer quality or a 3× prefill speedup.

## What changes

Start from the contextual Mini compact-grid-v4 parent (index SHA-256 `72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`). Mini runs its first six attention visits over the older prefix. Small reads the prompt opening, the final eight positions of each 64-token block in that prefix, the last 1,024 document tokens and the question. Within a block, the mapping pools Mini features from the original positions. Native compact Small supplies the local attention state and convolution histories.

Each of Small’s eight global layers learns one key correction and one value correction. Each correction has two matrices of shape `385 × 16` and `16 × 128`, shared across that layer’s eight KV heads. Each head keeps its own frozen base map. The 385 inputs are 64 pooled Mini features, 64 Mini features at the retained token, 128 native Small key coordinates, 128 native Small value coordinates and a bias. Training updates **131,328 parameters**. Export adds each learned matrix product to its base map. Serving uses the existing matrix multiplication and topology.

## What supplies the gradient

1. Freeze a source-group-disjoint corpus of 1,536 fit and 120 validation prompts. The first 256 fit prompts form the pilot. Exclude prompts where the native tail consumes the document and screen corpus text against the frozen evaluation and development questions.
2. Native Small generates a greedy answer from the original prompt, up to 1,024 tokens. For every answer position, the native Small teacher sees the complete original document and the preceding native answer tokens. Save its full output logits. Capture Mini features separately using only the older original prefix.
3. Small runs on the compact prefix. Replace its eight global K/V pairs with the mapper output, restore the local and convolution state, and feed the identical suffix and preceding answer tokens. The loss is the mean over answer positions of KL(native Small distribution ‖ translated distribution), across the entire output vocabulary. Each prompt gets equal weight in the effective batch. Both language models are frozen.
4. Initialize B to zero so the candidate starts at the parent. The first backward pass must reach every B. A begins receiving gradients after B moves. Train with AdamW, effective batch 8, learning rate 0.0003, 32 warmup updates and gradient clipping at 1. The pilot allows 160 updates and the full fit allows 640. Check held-out KL every 32 updates, stop after four evaluations without improvement and export the best checkpoint. The full fit starts from the same parent and includes the pilot examples.

## Execute on the 8×H100 Inkling host

The job uses the pinned vLLM runtime for native answers and genuine Mini capture. A separate native Transformers environment loads the same released Small weights with packed experts for differentiable answer scoring. The canary loads the actual checkpoint, compares direct versus restored-cache logits and proves the answer loss reaches all 16 corrections before the pilot. It uses one fit and one held-out prompt. Preparation records are reusable across phases, with per-row integrity checks.

On the host, unpack the private R2 source and data packages, place the two verified parent files in `parent/`, and decompress `data/prompts.jsonl.gz` beside `data/manifest.json`. Use the pinned Transformers checkout `4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0` and vLLM `0.35.0rc1.dev376+g899943466`. The following paths are container mount points. The source package includes a platform-independent Transformers wheel from that checkout. Install it into the training environment. When using the installed wheel in place of a source checkout, omit the optional `--hf-source` flag. Put `{"language_model_only":true}` in `/distill/engine.json`.

```bash
cd /work
python -m scripts.inkling_full_answer_job \
  --phase pilot --root /distill/job --repo /work \
  --data /distill/data/manifest.json --parent /distill/parent \
  --mini /models/Mini --small /models/Small \
  --vllm-python "$(command -v python)" --hf-python /distill/hf-env/bin/python \
  --hf-source /distill/transformers --engine-config /distill/engine.json
```

The supervisor runs native answers, donor capture, teacher-logit assembly and training sequentially on the same host. It automatically runs a canary before a pilot or full fit. Training progress, the selected adapter, native parity, gradients and before/after held-out generations live under `/distill/job/train/{phase}/`. The stage log is under `/distill/job/logs/`. Native answer IDs/text and original prompts are joinable by UID. Original inputs, logits and compact snapshots need substantial disk space. Full logits cost roughly 0.8 MB per answer token in FP32 before snapshots. Check actual GPU memory, free storage and throughput on the production canary and the first long example before estimating wall time.

## How to decide whether it improved

- On the 120 held-out prompts report paired per-document KL, next-token disagreement, answer NLL, greedy agreement with native Small, lengths and how many generations hit the diagnostic 128-token cap. Keep all per-example outputs. The official benchmarks use their own original generation budgets.
- For the independent development comparison, take the 12 frozen original prompts in `replication-dev12`. Replay the frozen evaluation policy, which caps its 1,024-token native tail at half the document on short examples. Use `scripts.inkling_dev_grid_memory` twice on the same Mini captures, once with the parent and once with the selected checkpoint. If using projected captures, pass `--projection-source-index` for the parent. Replay native-full, parent and candidate in the same `scripts.inkling_dev_decoder_queue` instance. Join the existing native Mini and native Small controls using `scripts.inkling_dev12_answers`. Report each task, paired wins/losses, aggregate and lengths. The historical query-true checkpoint is a different parent.
- Advance to 1,536 fit prompts when the pilot improves held-out KL and scored development answers. Treat a tie on 12 as inconclusive and evaluate additional disjoint development items before promotion. After selecting a checkpoint, run the existing official compact queue and collector on the frozen 100 examples per benchmark. Archive all answers, including native successes lost and native failures recovered.
- Validate the folded checkpoint on the GPU serving path against its reference state. Measure cold-request time to first token on the same warm engines and identical original token IDs. Time native Mini, native Small and transfer separately, with synchronized donor, projection, cache handling and target-first-token measurements. Report medians, repeated samples and speedup per length. Keep observed speedups and accuracy tied to the same deployed checkpoint.
