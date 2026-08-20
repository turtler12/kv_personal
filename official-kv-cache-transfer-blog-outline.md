# The Small Model Already Did the Reading

> **Status:** Editorial outline for review  
> **Format:** Official research blog with short, Twitter-style findings  
> **Subtitle:** Making context portable across AI models

## Story in one sentence

Model routers move requests, but they usually discard the computation already spent understanding them. KV-cache transfer creates a path toward prefilling once, moving the resulting state, and letting the right model continue.

## Editorial direction

- Present this as an official research preview of a cache-native router.
- Lead with the strongest verified scientific result.
- Keep every section short: one claim, one result, one visual, and one transition.
- Describe each new experiment as a response to evidence from the previous one.
- Focus on what each experiment established rather than listing unsuccessful configurations.
- Keep measured results, scoped metrics, and planning projections clearly separated.

---

# 1. Introduction: computation should move with the request

## Opening hook

> Model routing usually starts the new model from scratch. Every escalation means reading the entire prompt again. We asked a different question: can the first model hand over the work it already completed?

### What this section should establish

- Prefilling long context is increasingly expensive.
- Traditional prompt caching helps when the same model sees the same prefix again.
- Cross-model KV transfer targets a different workflow: one model processes the current request, then another model continues from its internal state.
- The long-term product idea is simple: **prefill once, route later.**

## Hero result

> On Qwen3-4B Instruct to Thinking, our ridge plus rank-8 adapter closed **41.4% of the quality gap** between direct cache reuse and native target prefill, improving KL32 by **11.5% over ridge regression**.

### Numbers to show

| Method | KL32, lower is better |
|---|---:|
| Direct cache reuse | 0.0617 |
| Ridge regression | 0.0408 |
| Ridge plus rank-8 adapter | **0.0361** |

Evaluation scope: 20 untouched confirmation windows and a 32-token oracle-forced rollout.

## Hero graph

Create a simplified three-bar chart using the quality data from:

- `results/best-results-summary-20260817/data.json`
- Existing source figure: `results/best-results-summary-20260817/best-kv-cache-results.png`

The new chart should show only the three KL32 bars and two annotations:

> **41.4% of the direct-to-native gap closed**  
> **11.5% lower KL32 than ridge**

Do not use the latency panel from the existing figure in the hero. The opening should make the strongest scientific result immediately legible.

## Transition

> That result came from a sequence of experiments that changed how we understood the problem: first as portable memory, then as behavioral correction, and finally as a complete routing decision.

---

# 2. Present state: caching stops at the model boundary

## Twitter-style finding

> Prompt caching remembers what one model read. We want that work to survive when the model changes.

## What this section should explain

### Prompt caching

Reuses an exact or shared prefix within the same model. It is valuable when a previous request or shared prefix already produced a compatible cache.

### Model routing

Selects the best model for a request, but the selected model normally rebuilds the prompt state from the beginning.

### Cross-model KV transfer

Moves the current request's internal context state from one model to another. It addresses model transitions that ordinary same-model cache hits cannot serve.

## Simple diagram

```text
TODAY
Prompt -> Small model -> Route -> Large model rereads everything

CACHE-NATIVE ROUTING
Prompt -> Small model + KV cache -> Adapter -> Large model continues
```

## Why this is technically difficult

A KV cache is not raw text. It is checkpoint-specific internal state. A useful handoff must preserve the information in the prompt while translating how that state affects the target model's future predictions.

## Product thesis

> The next generation of routers should choose not only the model, but also the cache, adapter, and handoff point.

---

# 3. Idea one: a KV cache is portable memory

## A. Introduce the idea

> We initially treated cache transfer as a representation-matching problem. The more important discovery was that a transferred cache could retain useful information even when it did not reproduce every token of the native trajectory.

Use the Qwen3-4B Instruct to Thinking prompt-memory experiment to show that model state can carry the substance of a prompt across a handoff.

## B. Result

| Cache path | Mean answer evidence | Complete evidence |
|---|---:|---:|
| Native Thinking prefill | 99.4% | 39/40 |
| Ridge-mapped Instruct cache | 91.9% | 36/40 |
| Direct Instruct cache | 91.9% | 36/40 |
| No cached context | 5.6% | 2/40 |

After accounting for the measured no-context floor, both transfer paths retained approximately **92% of native answer evidence**.

### Suggested visual

`results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z/figures/prompt-memory-answer-evidence.png`

Public-site equivalent:

`../trytrust.ai/public/research/kv-transfer/overnight/prompt-memory-evidence.png`

## C. Feedback and iteration

> This changed the question. Instead of asking only whether every target token could be reproduced, we began separating two objectives: preserving the prompt's useful information and shaping how the target model uses it.

## Transition

> Once we knew the memory was present, we could focus adapter capacity on the remaining behavioral difference.

---

# 4. Idea two: learn the behavioral correction

## A. Introduce the idea

The strongest Qwen3-4B method separated the handoff into two compact jobs:

1. Align the source cache with the target representation.
2. Apply a small residual adapter trained through the target model's 32-step rollout.

> Tensor similarity tells us whether two caches look alike. Rollout loss tells us whether the target model behaves alike.

The adapter remained deliberately small:

- Rank 8
- Per layer and per KV head
- Frozen source and target models
- Trained to correct the cache rather than retrain either model

## B. Result

### Primary confirmation result

| Method | KL32 |
|---|---:|
| Direct reuse | 0.0617 |
| Ridge | 0.0408 |
| Ridge plus adapter | **0.0361** |

- **11.5% lower KL32 than ridge**
- **41.4% of the direct-to-native gap closed**

### Supporting paired result

On an earlier 28-sample evaluation window:

- Ridge KL32: 0.04287
- Ridge plus residual KL32: 0.03813
- Relative reduction: **11.1%**
- Paired samples improved: **24 of 28**
- Paired 95% interval for the KL change: `[-0.00696, -0.00251]`

The residual gain correlated with the error left by ridge at `r = 0.72`, indicating that the adapter concentrated its capacity where the aligned cache still caused the largest behavioral difference.

### Suggested visual

`results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/figures/why-ridge-plus-residual-works.png`

Public-site equivalent:

`../trytrust.ai/public/research/kv-transfer/overnight/ridge-linear-residual.png`

## C. Feedback and iteration

> The correction worked best when its starting representation matched the model pair. Qwen siblings benefited from alignment followed by correction. The Minitron-to-Llama pair benefited from correcting the direct cache itself.

This becomes the next design rule:

> **There should not be one universal mapper. The adapter should be selected for the ordered model pair.**

## Transition

> That moved the project from a single mapping algorithm toward a pair-aware routing system.

---

# 5. Idea three: co-design the model pair, adapter, and router

## A. Introduce the idea

The product is the complete handoff path:

- Which small model performs the first read
- Which larger model receives the cache
- Which adapter translates or corrects it
- Whether the source cache is already resident
- Whether the prefix is long enough to justify transfer
- What quality budget the request requires

> The best handoff is not simply the best mapper. It is the best operating point across quality, latency, and cost.

## B. Result

Use Minitron 4B to Llama 3.1 8B as the strongest integrated product example.

### Held-out behavior

- Direct top-1 agreement: **81.84%**
- Learned direct plus residual: **82.52%**
- KL32 improvement over direct: **9.54%**
- Paired prompts improved: **54 of 64**

### End-to-end performance at a 16K prefix

- Native cold TTFT: **700.5 ms**
- Source plus adapter TTFT: **576.0 ms**
- End-to-end time saved: **17.8%**
- Active H100 cost: **$681 to $560 per million requests**
- Savings: **$121 per million requests**

### Resident-cache performance at an 8K prefix

- Native target prefill: **302.69 ms**
- Learned handoff: **38.25 ms**
- Target-side speedup with the source cache already resident: **7.91x**
- Cold-context path including Minitron prefill: **241.56 ms**, or **1.25x faster** than native target prefill

### Product characteristics

- Adapter parameters: approximately **1.05 million**
- Checkpoint size: approximately **12 MiB**
- Successful tuning and selection: **2.32 H100-hours**

### Suggested visual

Use or adapt:

`launch_1/minitron_llama_summary.png`

Before publication, replace the label `82.5% quality maintained` with:

> **82.5% 32-step top-1 agreement**

The current public-site quality figure is:

`../trytrust.ai/public/research/kv-transfer/minitron-llama/minitron-llama-quality.svg`

## C. Feedback and product direction

> The economic value grows with context length, while the learned correction remains compact. This suggests a router that activates transfer only when the model pair, prefix length, cache location, and quality budget make it worthwhile.

## Transition

> The router's decision becomes: model plus cache plus adapter plus handoff policy.

---

# 6. Product potential: prefill once, route throughout the workflow

## Twitter-style finding

> Model routing currently decides who should answer. Cache-native routing also preserves what has already been understood.

## Workflows to highlight

### Agent escalation

A small model handles routine turns, then hands accumulated long context to a stronger model for a difficult step.

### Thinking-mode handoff

An instruction model collects and structures context before transferring it to a reasoning model.

### Fallback routing

A request moves to a larger model without discarding the internal state accumulated so far.

### Cost-aware serving

Long prompts begin on lower-cost compute, with selective escalation when the quality budget requires it.

### Cache-aware scheduling

The router prefers workers where the source cache and compatible adapter are already resident.

## Product architecture

```text
Request
  |
  v
Small model prefill
  |
  +--> Response is sufficient --> Continue normally
  |
  +--> Escalation needed
          |
          v
     Compatibility policy
          |
          v
     Pair-specific adapter
          |
          v
     Target model continues
```

The compatibility policy should consider:

- Model pair and checkpoint identity
- Tokenizer and attention compatibility
- Prefix length
- Source-cache location
- Adapter availability
- Expected quality retention
- Latency and GPU cost
- Safe native-prefill fallback

---

# 7. Next steps

## 1. Train models to export compatible state

Add a KV-transfer objective when distilling smaller models from larger models. The source should learn not only to produce useful outputs, but also to export target-compatible internal state.

## 2. Optimize directly for product behavior

Combine rollout KL with free-generation quality, long-context recall, tool-use, and task-level objectives.

## 3. Build a registry of pair-specific adapters

Select direct, aligned, nonlinear, or recompute-assisted transfer based on the ordered model pair rather than assuming one universal transformation.

## 4. Fuse the runtime path

Integrate mapping, transfer, and cache injection into serving runtimes such as vLLM or SGLang. Fuse dominant operations and overlap transfer with the target boundary-token path.

## 5. Expand real-world evaluation

Run corrected RULER, LongBench, agent, retrieval, and tool-use evaluations on untouched prompts with explicit validity controls.

## 6. Make routing cache-aware

Choose each handoff using prefix length, cache location, compatibility, expected quality, latency, and GPU cost.

## 7. Scale to larger targets

Test whether purpose-trained source models can preserve behavior while realizing the larger systems savings suggested by wide model-size gaps.

## Closing line

> Our goal is a model router that never throws useful computation away: the right model, with the right context, at the right moment.

---

# Recommended Twitter-style presentation

Each major idea should use three short blocks:

1. **Finding:** One sentence that can stand alone as a post.
2. **Evidence:** One graph and no more than three headline numbers.
3. **Iteration:** One sentence beginning with “This taught us…” that leads directly to the next idea.

## Suggested sequence

1. The problem: model switches discard completed prefill work.
2. Hero result: 41.4% of the quality gap closed.
3. Present state: prompt caching stops at the model boundary.
4. Finding one: transferred caches preserve prompt memory.
5. Evidence one: approximately 92% of native answer evidence.
6. Finding two: align representations, then correct behavior.
7. Evidence two: 11.5% lower KL32 than ridge.
8. Finding three: design the model pair and router together.
9. Evidence three: 82.52% top-1 agreement plus 17.8% end-to-end TTFT savings at 16K.
10. Product potential: prefill once, route throughout the workflow.
11. Next steps and closing vision.

---

# Publication guardrails

These notes should guide editing without interrupting the main positive storyline.

- Describe `82.52%` as **32-step held-out top-1 agreement**, not general model quality.
- Keep resident-cache latency and cold end-to-end latency distinct.
- Keep provider prompt-caching claims separate from cross-model KV-transfer measurements. They are related mechanisms, not an apples-to-apples benchmark.
- Label 70B, 405B, and other larger-target values as planning projections until measured.
- Do not use descriptive RULER values as an acceptance claim.
- If the Qwen3 8B to 32B systems result appears, pair the **72.6% TTFT savings** with its scoped **41.7% top-1 agreement** and present it as a speed-quality frontier point.
- Prefer paired, held-out, and end-to-end results in headlines.
- Preserve the evidence boundary in figure captions even when the main prose remains concise.

# Primary evidence sources

- `results/best-results-summary-20260817/data.json`
- `results/best-results-summary-20260817/README.md`
- `kv-cache-transfer-overnight-research-blog.md`
- `results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/RESULTS.md`
- `results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/RESULTS.md`
- `results/minitron-llama-four-way-20260818T012200Z/artifacts/report/RESULTS_SUMMARY.md`
- `results/minitron-llama-blog-20260819T000500Z/report/BLOG_RESULTS.md`
- `results/qwen3-8b-to-32b-20260819T030800Z/report/RESULTS.md`
- `launch_1/inference_provider_comparison_sources.md`
