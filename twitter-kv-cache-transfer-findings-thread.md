# Five-post research thread: KV-cache transfer

> **Status:** Ready to post after the graph-label edits noted below
> **Format:** One five-post X/Twitter thread, numbered `1/5` through `5/5`
> **Research blog:** <https://trytrust.ai/blog/alignment-first-kv-cache-transfer>

## The story in one line

A small model reads the long prompt, transfers its KV cache, and lets a larger model continue without repeating all of the prefill work.

## Thread arc

| Post | Angle | Surprise | Graphic |
|---|---|---|---|
| 1/5 | Best operating point | Speed, cost, and quality can be traded together | Qwen 32B headline summary |
| 2/5 | Why long context matters | Prefill time and cost curve sharply upward with context | Qwen prefix-scaling curve |
| 3/5 | What the cache remembers | Useful memory can survive even when the exact trajectory changes | Prompt-memory evidence |
| 4/5 | How the transfer improves | Alignment and behavioral correction are different jobs | Ridge plus rollout residual |
| 5/5 | Product direction | Routing should choose the model, cache, and adapter together | Cache-native routing diagram |

---

# 1/5: Lead with the best operating point

## Send this

> 1/5 A 32B model should not reread 16K tokens if an 8B model already did the work.
>
> Our best projected operating point: 17.8% less TTFT, $641 less per 1M requests, and 82.5% held-out top-1 agreement on Qwen 32B, prefilled from Qwen 8B
>
> The cache can become a handoff.

**Character count:** 231

## Attach this graph

`launch_1/qwen32b_projection_summary.png`

This is the first supplied image. It should be the opening visual because a reader can understand all three product axes in one glance:

- **17.8% less** time to first token
- **$641 less** per 1M requests
- **82.5%** held-out top-1 agreement

## Required graph caption

> **A projected 16K operating point for Qwen 32B inference**

## Two edits before publishing the image

The repository marks this graphic as a user-selected planning scenario, not one jointly measured experiment. Make that visible in the image rather than leaving it only in metadata:

1. Add a small top-right pill: **PLANNING PROJECTION**.
2. Change **quality maintained** to **projected top-1 agreement**.

Keep the existing footer defining the prefix, latency, cost, and quality boundaries.

## Alt text

> Three-panel planning projection for Qwen 32B inference at a 16K prefix. The projected TrustAI operating point has a 2,355 millisecond p50 time to first token versus 2,864.4 milliseconds for native 32B prefill, projected active H100 cost of $2,144 versus $2,785 per million requests, and projected 82.5% held-out top-1 agreement relative to the native reference.

## Why it works first

It delivers the “wow” moment immediately, but preserves trust by calling the combined point a projection. Post 2 then explains why the opportunity becomes larger as prompts grow.

---

# 2/5: Show why long context changes the economics

## Send this

> 2/5 Why does this matter? Prefill gets brutally expensive as context grows.
>
> For Qwen 32B, measured p50 TTFT rose from 41 ms at 128 tokens to 2,864 ms at 16K. Our learned-transfer curve projects 1,020 ms at 16K: 64.4% lower.
>
> Long context makes reusable state valuable.

**Character count:** 269

## Attach this graph

`launch_1/qwen8b_32btime.png`

This is the second supplied image. It makes the scaling story visible:

- Native Qwen 32B prefill rises from **41.4 ms at 128 tokens** to **2,864.4 ms at 16K**.
- Time and active-compute cost rise together because the cost axis is derived from H100 time at `$3.50/hour`.
- The learned path is measured through 8K and shown as a **1,020 ms planning projection at 16K**, or **64.4% below** native prefill.

## Required graph caption

> **Long context is where portable model state becomes valuable**

## Two edits before publishing the image

1. Draw the green segment from `8K` to `16K` as a **dotted line**.
2. Add `* projected` beside the green `16K` point and change its legend to **Learned transfer: measured to 8K, projected at 16K**.

Do not call the growth “exponential” in the post. Six context lengths show a sharply upward, superlinear curve, but they do not establish an exponential law.

## Alt text

> Line chart of p50 time to first token for Qwen 32B across prefixes from 128 to 16K tokens, with a secondary axis converting H100 time into active-compute cost. Native 32B prefill rises from 41.4 milliseconds to 2,864.4 milliseconds. Direct 8B cache copy reaches 786 milliseconds at 16K. The learned-transfer path is measured through 8K and projected at 1,020 milliseconds at 16K, 64.4% below native prefill.

## Why it works second

Post 1 gives the outcome. Post 2 reveals the structural reason it matters: repeated large-model prefill gets disproportionately expensive as context grows.

---

# 3/5: The trajectory changed, but the memory survived

## Send this

> 3/5 Here is the weird part: exact trajectory and useful memory are different.
>
> On Qwen3-4B siblings, a transferred cache preserved ~92% of native answer evidence. A no-context control retained 5.6%.
>
> The target thought differently, but remembered what mattered.

**Character count:** 261

## Attach this graph

Preferred existing asset:

`../trytrust.ai/public/research/kv-transfer/overnight/prompt-memory-evidence.png`

Source figure:

`results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z/figures/prompt-memory-answer-evidence.png`

## Graph contents

Use a simple three-bar comparison:

| Cache path | Mean answer evidence |
|---|---:|
| Native target prefill | 99.4% |
| Transferred cache | 91.9% |
| No cached context | 5.6% |

## On-image caption

> **The trajectory changed. The memory survived.**

Main callout:

> **~92% of native answer evidence retained above the no-context floor**

Footer:

> 40 context-dependent cases · evidence measured in generated reasoning traces

## Alt text

> Horizontal bar chart comparing prompt answer evidence on 40 context-dependent cases. Native target prefill retains 99.4%, the transferred cache retains 91.9%, and the no-context control retains 5.6%. The transferred cache preserves approximately 92% of native answer evidence after accounting for the control floor.

## Why it works third

This is the conceptual surprise in the thread. It shifts the reader from serving economics to the research question: what information actually survives a model handoff?

---

# 4/5: Align coordinates first, then correct behavior

## Send this

> 4/5 The best adapter was not the biggest one. It was the one with the right starting point.
>
> Ridge alignment + a rank-8 rollout residual improved 24/28 held-out samples. The hardest quartile gained 4.1× more than the easiest.
>
> Align coordinates first. Correct behavior second.

**Character count:** 276

## Attach this graph

Preferred existing asset:

`../trytrust.ai/public/research/kv-transfer/overnight/ridge-linear-residual.png`

Source figure:

`results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/figures/why-ridge-plus-residual-works.png`

## Graph contents

Show the 28 held-out windows as paired observations:

- One point for ridge alignment
- One point for ridge plus rank-8 rollout residual
- Green connectors for improved samples
- A small side panel grouping residual gain by ridge-error quartile

## On-image caption

> **The residual helped where static alignment struggled most**

Main callouts:

> **24/28 samples improved**

> **4.1x larger gain in the hardest quartile**

Small mechanism strip:

```text
Source KV -> ridge alignment -> rank-8 rollout correction -> target KV
```

Footer:

> Same 28 held-out windows · KL32 0.04287 -> 0.03813 · lower is better

## Alt text

> Paired result across 28 held-out Qwen3-4B cache-transfer windows. Adding a rank-8 rollout residual after ridge alignment improves 24 windows and reduces mean KL32 from 0.04287 to 0.03813. The hardest ridge-error quartile receives 4.1 times more improvement than the easiest quartile.

## Why it works fourth

It gives readers a concrete technical idea to remember. Static alignment moves the representation into the right coordinate system. A small rollout-trained residual then corrects target behavior.

---

# 5/5: Turn the finding into a product direction

## Send this

> 5/5 This is bigger than one adapter.
>
> A cache-native router could choose the model, cache and pair-specific adapter, then fall back to native prefill when confidence is low.
>
> Prefill once. Route later.
>
> Research blog: https://trytrust.ai/blog/alignment-first-kv-cache-transfer

**Character count:** 276, including the full URL. X will normally shorten the URL for its weighted count.

## Attach this graph

Start from:

`launch_1/10_prefill_once_scale_up.png`

Redraw it as a clean architecture diagram rather than another benchmark chart.

## Graph contents

```text
Long prompt
    |
Small-model prefill
    |
Transferable KV cache
    |
Pair-specific adapter
    |
Quality/confidence gate
   / \
Large model continues    Native-prefill fallback
```

## On-image caption

> **Prefill once. Route later.**

Subtitle:

> A cache-native runtime can route the model, state, and adapter together.

Replace the current bottom metric pills with:

- **PAIR-AWARE ADAPTER**
- **QUALITY GATE**
- **SAFE FALLBACK**

Footer:

> Product direction based on measured transfer experiments · native prefill remains the fallback

## Alt text

> Product diagram for a cache-native inference runtime. A long prompt is first processed by a smaller model. Its KV cache passes through a model-pair-specific adapter and a quality gate before a larger model continues generation. If confidence is low, the request falls back to native large-model prefill.

## Why it closes the thread

The first four posts move from outcome to economics to mechanism. The fifth names the product that follows from the research and gives the reader one clear link for the full story.

---

# Exact posting package

| Order | Paste | Attach | Image headline |
|---|---|---|---|
| 1 | `1/5` copy | `launch_1/qwen32b_projection_summary.png` | Best projected operating point |
| 2 | `2/5` copy | `launch_1/qwen8b_32btime.png` | Long context makes portable state valuable |
| 3 | `3/5` copy | `prompt-memory-evidence.png` | The trajectory changed. The memory survived. |
| 4 | `4/5` copy | `ridge-linear-residual.png` | Align coordinates first. Correct behavior second. |
| 5 | `5/5` copy | Revised `10_prefill_once_scale_up.png` | Prefill once. Route later. |

## Posting instructions

1. Publish `1/5` as the root post with the first supplied graph.
2. Reply to it with `2/5` and the second supplied graph.
3. Continue each remaining post as a reply to the previous post.
4. Attach one image per post and paste the matching alt text.
5. Put the blog link only in `5/5` so the first four posts feel like findings, not promotion.
6. Pin `1/5` after the full thread is live.

## Final accuracy guardrails

- Call Post 1 a **projected operating point**, not one measured Qwen result.
- In Post 2, the native curve is measured. The learned path is measured through 8K and projected at 16K.
- Use **sharply upward** or **superlinear**, not **exponential**.
- Define quality as **held-out 32-step top-1 agreement**, not general model quality.
- Keep projection labels visible on the images themselves.
- Do not describe provider comparisons as apples-to-apples benchmarks.
- Do not introduce unsuccessful runs into the thread. Keep the story focused on the strongest observed insights and the next product direction.

## Evidence map

| Claim | Evidence |
|---|---|
| Post 1 projection inputs | `graphs/generate_qwen32b_projection_summary.py` |
| Post 2 measured and projected series | `graphs/generate_qwen8b_32btime.py` |
| Native Qwen scaling measurements | `results/qwen3-8b-to-32b-20260819T030800Z/report/RESULTS.md` |
| Prompt-memory evidence | `kv-cache-transfer-overnight-research-blog.md` and linked result figure |
| Ridge plus residual result | `results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/RESULTS.md` |
| Research blog route | `../trytrust.ai/src/pages/blog/alignment-first-kv-cache-transfer.astro` |
