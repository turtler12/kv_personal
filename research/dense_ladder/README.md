# Expanded Qwen KV-transfer ladder

This is an independent **pilot**, extending the two-phase Dense Latent
Communication implementation in `research/dense_latent_replication`. It does
not replace or resume the full 30,000/2,000-update paper replication.

## Models and comparisons

Six post-trained Qwen3 sizes: **0.6B, 1.7B, 4B, 8B, 14B, 32B**. The five
published corresponding Base checkpoints and 4B-Instruct-2507 bring the total
to **12 pinned models**. There is no official 32B-Base checkpoint in this
registry. Registry revisions and downloaded weight SHA256 hashes are fixed.

Train both directions of every adjacent rung: 10 independent adapters. For
each, substitute all available same-size endpoint weight variants at evaluation
time. This produces **44 directed comparisons: 10 trained pairs and 34 zero-shot
weight substitutions**. Substituting Base or Instruct weights does not train a
new adapter. The remaining all-pairs cells are unmeasured, not zero. These are
single-hop translations; chained routing accuracy is not measured here.

## Pilot protocol

* Phase I: 256 updates on 128 distinct public OpenHermes training examples,
  capped at 256 tokens. Same input IDs for both frozen models; summed K/V
  reconstruction loss using saved receiver RoPE angles.
* Phase II: 32 updates on 16 correct, nontruncated receiver-self training traces,
  selected from 64 separate ARC-Challenge training questions. Prefix cap 256; teacher
  generation cap 1024. Gold is used only to create/check training traces. A
  seeded 50/50 aware/unaware receiver-prompt mixture supervises trace+EOS.
* Evaluation: 32 held-out questions each from ARC-Challenge, MMLU-Redux,
  MedQA, and OpenBookQA (128 total). The deterministic sample excludes ambiguous
  annotations and questions exceeding 512 source tokens. Questions are never
  truncated. This is a short-context benchmark subset, not full benchmark scores.
* All models use the original hybrid Qwen chat wire, with thinking disabled,
  through one vocabulary-checked canonical tokenizer. This holds token IDs
  fixed across weight variants. Base results therefore measure transfer under
  this common chat protocol, **not optimal native Base prompting**.
* Multiple-choice accuracy selects the highest summed conditional log
  probability of `Answer: <label>`. Full contextual tokenization is verified;
  complete label sequences are scored. No answer labels or options enter the
  receiver's unaware prompt; the source prefix contains the question/options.
* The native control uses the receiver's own cache for the same question,
  followed by the same unaware suffix. Other controls use no prefix and a
  different question's cache, cyclically deranged within task.
* Results are equal-task macro accuracy with micro accuracy alongside it,
  paired mapped-minus-native differences, and deterministic task-stratified
  bootstrap confidence intervals. The recovered signal ratio is unclamped and
  undefined when the native-minus-no-source denominator is zero.

The small pilot budget can establish whether the implementation transfers useful
task information. It cannot establish the method's converged quality or support
fine-grained rankings between close scores. Free-form GSM8K/MATH accuracy and
the full paper training budget remain separate experiments.

## Memory and reproducibility

Capture one frozen model at a time to CPU/disk. Phase I needs only the adapter
and paired cached examples; Phase II needs only the receiver and adapter.
Receiver layers and the adapter forward use activation checkpointing. During
evaluation, one receiver and one adapter are resident. This avoids loading two
large language models concurrently and includes 32B on an 80GB H100.

Each run binds code, model revisions, sample bytes, cached artifact bytes,
adapter weights, optimizer state, RNG state, and actual update budgets. A
changed code or sample configuration requires a new run directory. Checkpoints
and observations are written atomically. The campaign completes one rung before
advancing and can resume intact artifacts.

```bash
export PYTHONPATH=research
python -m dense_ladder.bootstrap --root /path/to/ladder --reuse /path/to/models-scientific.json
python -m dense_ladder.campaign --root /path/to/ladder/campaign-pilot-v001 \
  --models /path/to/ladder/models.json --data /path/to/pinned/data-v004
python -m dense_ladder.plot /path/to/ladder/campaign-pilot-v001/evaluation/*.jsonl \
  --planned-edges /path/to/ladder/campaign-pilot-v001/planned-edges.json \
  --output-dir /path/to/plots
python -m dense_ladder.audit /path/to/ladder/campaign-pilot-v001/evaluation \
  --sample /path/to/ladder/campaign-pilot-v001/sample/eval.jsonl \
  --manifest /path/to/ladder/campaign-pilot-v001/manifest.json --require-full
python -m dense_ladder.overview /path/to/ladder/campaign-pilot-v001/evaluation/*.jsonl \
  --output-dir /path/to/overview
python -m dense_ladder.task_plots /path/to/ladder/campaign-pilot-v001/evaluation/*.jsonl \
  --output-dir /path/to/task-plots
```

Run the GPU command under the existing host GPU lock wrapper. The campaign
does not allocate or preempt GPUs itself. Plotting runs on CPU and exports
PNG, SVG, CSV, and JSON. Different prompt/metric/sample/budget cohorts are
plotted separately. Accuracy plots never substitute engineering smoke results
for measured pilot results.

The overview includes native, translated, no-source, and wrong-cache controls
with 95% intervals. Per-task matrices show accuracy and paired differences from
the native receiver, with trained directions distinguished from zero-shot
weight substitutions. `audit --require-full` checks all 44 planned edges and
12 native/no-source baselines, exact question membership, finite candidate
scores, argmax predictions, gold labels, model revisions, and cache derangements.
The audit and plotting commands are CPU postprocessing and do not change a
running experiment's frozen source snapshot.
