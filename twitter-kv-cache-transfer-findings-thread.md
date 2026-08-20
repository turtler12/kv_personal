# Five-post research thread: KV-cache transfer findings

> **Status:** Ready-to-edit content and graph brief  
> **Format:** Five-post X/Twitter thread, numbered `1/5` through `5/5`  
> **Goal:** Make each post feel like a distinct, surprising research finding while building one coherent product story

## Thread thesis

> A model should not have to reread a long prompt just because the router chose a different model. Our experiments suggest that useful internal state can be transferred, corrected, and eventually routed.

## Story arc

| Post | Avenue | Core surprise | Graph takeaway |
|---|---|---|---|
| 1/5 | Representation | Model state is learnably portable | A small adapter closed 41.4% of the quality gap |
| 2/5 | Memory | Useful memory and exact trajectory are different axes | The transferred cache retained about 92% of native answer evidence |
| 3/5 | Learning objective | Where correction starts matters more than simply adding capacity | Alignment plus residual improved 24 of 28 samples |
| 4/5 | Model-pair design | There is no universal mapper | A different pair selected a different winning adapter base |
| 5/5 | Systems and product | Long context turns the idea into a latency and cost result | 7.91x resident-cache speedup and 17.8% cold TTFT savings |

---

# Visual system for all five graphs

Use the same design language so the thread feels like one research release.

- Canvas: `1600 x 900`, 16:9
- Background: near-black or very dark navy
- Native/reference color: muted gray
- Baseline color: cyan
- Learned method color: bright green
- Highlight/annotation color: warm orange
- One large number per graphic
- No more than three visual series per graphic
- Put the finding in the image title, not just the post text
- Put the evidence boundary in a small footer
- Add a small `TrustAI Research` mark, not a large sales logo
- Export both PNG and SVG
- Use the exact same margins, font sizes, and footer treatment across all five

## Naming convention

Create the final graphics as:

```text
launch_1/twitter-thread/01-quality-gap.png
launch_1/twitter-thread/02-portable-memory.png
launch_1/twitter-thread/03-align-then-correct.png
launch_1/twitter-thread/04-pair-aware-adapter.png
launch_1/twitter-thread/05-prefill-once-route-later.png
```

---

# 1/5: The state is learnably portable

## Interesting avenue

Treat the KV cache as a transferable internal representation, not merely a serving optimization.

## Post copy

> 1/5 We asked a simple question: if a small model already read the prompt, why should a larger model read it again?
>
> On Qwen3-4B siblings, a rank-8 adapter closed 41.4% of the gap to native prefill and cut held-out KL32 by 11.5% vs ridge. The state is learnably portable.

**Character count:** 270

## Graph to attach

### Graph type

A three-bar descending chart of held-out KL32. Lower is better.

### On-image title

> **A tiny adapter closed 41.4% of the quality gap**

### On-image subtitle

> Qwen3-4B Instruct to Thinking

### Bars

| Method | KL32 |
|---|---:|
| Direct cache reuse | 0.0617 |
| Ridge alignment | 0.0408 |
| Ridge plus rank-8 adapter | **0.0361** |

### Main annotation

Place a bracket from direct reuse to the learned adapter:

> **41.4% of gap closed**

Place a smaller annotation above ridge and the learned adapter:

> **11.5% lower than ridge**

### Image footer

> 20 untouched confirmation windows · 32-step oracle-forced rollout · lower KL32 is better

### Source material

- Data: `results/best-results-summary-20260817/data.json`
- Existing figure to simplify: `results/best-results-summary-20260817/best-kv-cache-results.png`
- Deterministic graph source: `results/best-results-summary-20260817/generate.py`

Do not use the latency panel from the existing figure. This first image should communicate one result in under two seconds.

## Caption for the graph

> A compact rollout-trained adapter improves on static alignment and moves the transferred state closer to native target behavior.

## Alt text

> Bar chart of held-out KL32 for Qwen3-4B Instruct-to-Thinking cache transfer. Direct reuse is 0.0617, ridge alignment is 0.0408, and ridge plus a rank-8 adapter is 0.0361. Lower is better. The adapter closes 41.4% of the direct-to-native gap and improves 11.5% over ridge.

## Why this earns the next swipe

It introduces the core possibility without explaining the entire mechanism. Post 2 then reveals that strict trajectory fidelity was not the only useful signal in the cache.

---

# 2/5: The cache remembered what mattered

## Interesting avenue

Separate useful prompt memory from exact token-by-token trajectory matching.

## Post copy

> 2/5 The strangest result: exact trajectory and useful memory are not the same thing.
>
> A transferred cache preserved ~92% of native answer evidence. A no-context control retained 5.6%. The target did not think identically, but it still remembered what mattered.

**Character count:** 260

## Graph to attach

### Graph type

A horizontal three-bar chart of mean answer evidence.

### On-image title

> **The trajectory changed. The memory survived.**

### Bars

| Cache path | Mean answer evidence |
|---|---:|
| Native target prefill | 99.4% |
| Transferred cache | 91.9% |
| No cached context | 5.6% |

Use one transferred-cache bar because direct and ridge both measured 91.9% in this experiment.

### Main annotation

> **~92% of native evidence retained above the no-context floor**

### Optional small annotation

> Native: 39/40 complete evidence  
> Transferred: 36/40 complete evidence

### Image footer

> 40 context-dependent cases · answer evidence measured in the generated reasoning trace

### Source material

- Original figure: `results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z/figures/prompt-memory-answer-evidence.png`
- Public-site version: `../trytrust.ai/public/research/kv-transfer/overnight/prompt-memory-evidence.png`
- Narrative and exact values: `kv-cache-transfer-overnight-research-blog.md`

The existing figure can be used directly, but a simplified three-bar redraw will read better in a mobile feed.

## Caption for the graph

> A transferred cache can preserve the substance of a prompt even when the target model does not reproduce the exact native trajectory.

## Alt text

> Horizontal bar chart comparing prompt answer evidence. Native target prefill retains 99.4%, a transferred cache retains 91.9%, and a no-context control retains 5.6%. The transferred cache retains approximately 92% of native answer evidence after accounting for the control floor.

## Why this earns the next swipe

It reframes the research problem. Once memory and trajectory are treated as separate axes, Post 3 can explain why the next adapter was trained on behavioral rollout loss.

---

# 3/5: Align coordinates first, then correct behavior

## Interesting avenue

Show that adapter placement and objective matter more than simply increasing model capacity.

## Post copy

> 3/5 Where the adapter starts mattered more than making it bigger.
>
> Aligning the cache with ridge, then training a tiny rollout-aware residual, improved 24/28 samples. The hardest-error quartile gained 4.1× more than the easiest.
>
> Align coordinates first. Correct behavior second.

**Character count:** 279

## Graph to attach

### Graph type

A paired sample chart for the 28 held-out windows.

Recommended design:

- X-axis: the 28 evaluation samples, sorted by ridge KL32
- Two dots per sample: ridge and ridge plus residual
- Connect each pair with a thin line
- Color improvements green and the remaining pairs gray
- Add a compact side panel showing residual gain by ridge-error quartile

### On-image title

> **The residual helped exactly where alignment struggled**

### Main callouts

> **24/28 samples improved**

and

> **4.1x larger gain in the hardest quartile**

### Small mechanism diagram

```text
Source KV -> Ridge alignment -> Rank-8 rollout residual -> Target KV
```

### Image footer

> Same 28-sample window · ridge KL32 0.04287 -> ridge plus residual 0.03813 · paired 95% interval below zero

### Source material

- Existing explanatory figure: `results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/figures/why-ridge-plus-residual-works.png`
- Public-site version: `../trytrust.ai/public/research/kv-transfer/overnight/ridge-linear-residual.png`
- Exact result: `results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/RESULTS.md`

Use the existing figure if speed matters. For maximum Twitter impact, redraw it as the paired sample chart above and keep the mechanism diagram as a small inset.

## Caption for the graph

> Static alignment and behavioral correction are different jobs. The small residual spent its capacity on the examples where ridge left the most target-behavior error.

## Alt text

> Paired chart across 28 held-out samples comparing ridge alignment with ridge plus a rank-8 rollout residual. The residual improves 24 samples. Mean KL32 decreases from 0.04287 to 0.03813, and the hardest ridge-error quartile improves 4.1 times more than the easiest quartile.

## Why this earns the next swipe

It gives the audience a reusable research principle. Post 4 then complicates that principle in an interesting way: the best starting representation changes with the ordered model pair.

---

# 4/5: The model pair is part of the algorithm

## Interesting avenue

Show that the correct adapter architecture depends on the relationship between the source and target checkpoints.

## Post copy

> 4/5 Then the winning recipe changed with the model pair.
>
> For Minitron 4B → Llama 8B, direct KV + a rank-8 residual improved 54/64 held-out prompts with a 12 MiB checkpoint.
>
> There may be no universal mapper. The ordered model pair is part of the algorithm.

**Character count:** 257

## Graph to attach

### Graph type

A two-part paired-quality graphic.

Left panel:

- Direct cache reuse KL32: 0.20051
- Direct plus residual KL32: **0.18138**
- Large arrow labeled **9.54% lower**

Right panel:

- A 64-dot win strip
- 54 green dots for prompts improved by the residual
- 10 gray dots for the remaining prompts
- Badge: **12 MiB checkpoint**

### On-image title

> **Same problem. Different pair. Different winning recipe.**

### On-image subtitle

> Minitron 4B to Llama 3.1 8B

### Main callouts

> **54/64 held-out prompts improved**

and

> **1.05M learned parameters · 12 MiB**

### Image footer

> 64 untouched WikiText-103 prompts · 32-step teacher-forced KL32 · lower is better

### Source material

- Quality report: `results/minitron-llama-four-way-20260818T012200Z/artifacts/report/RESULTS_SUMMARY.md`
- Full report: `results/minitron-llama-four-way-20260818T012200Z/artifacts/report/REPORT.md`
- Existing public figure: `../trytrust.ai/public/research/kv-transfer/minitron-llama/minitron-llama-quality.svg`

Do not title the figure `82.5% quality maintained`. If top-1 is included, label it precisely as **82.52% 32-step top-1 agreement**.

## Caption for the graph

> The Qwen sibling pair benefited from alignment first. The width-pruned Minitron-to-Llama pair selected direct KV plus a compact residual. Adapter design should be pair-aware.

## Alt text

> Two-panel result for Minitron 4B to Llama 3.1 8B. Direct cache reuse has KL32 of 0.20051 and direct plus a rank-8 residual has KL32 of 0.18138, a 9.54% reduction. A 64-dot strip shows the residual improving 54 of 64 held-out prompts. The checkpoint is 12 MiB with about 1.05 million learned parameters.

## Why this earns the next swipe

It turns a research method into a routing design rule. Post 5 then shows why a router should care: long-context handoff creates measurable systems value.

---

# 5/5: Prefill once, route later

## Interesting avenue

Connect representation research to the end-user systems boundary: time to first token, end-to-end accounting, and cost.

## Post copy

> 5/5 At long context, this becomes a systems result.
>
> At 8K, learned handoff was 7.91× faster with a resident source cache and 1.25× faster end-to-end including source prefill. At 16K, cold TTFT fell 17.8%.
>
> Prefill once. Route later.
>
> [LINK]

**Character count:** 241 before replacing `[LINK]`. X counts a normal URL as 23 characters, so the final post remains below 280 characters.

## Graph to attach

### Graph type

A two-panel latency comparison that makes the accounting boundary explicit.

### Left panel: resident source cache at 8K

| Path | p50 TTFT |
|---|---:|
| Native Llama prefill | 302.69 ms |
| Learned handoff | **38.25 ms** |

Large callout:

> **7.91x faster**

Label this panel clearly:

> Source cache already resident

### Right panel: cold end-to-end path at 16K

| Path | p50 TTFT |
|---|---:|
| Native Llama prefill | 700.5 ms |
| Minitron prefill plus learned handoff | **576.0 ms** |

Large callout:

> **17.8% less time to first token**

Optional cost badge:

> **$681 -> $560 per 1M requests**  
> Active H100 compute at $3.50/hour

### On-image title

> **The small model already did the reading**

### On-image closing line

> **Prefill once. Route later.**

### Image footer

> H100 measurements · p50 · resident-cache and cold-context results shown separately

### Source material

- 8K synchronized TTFT figure: `../trytrust.ai/public/research/kv-transfer/minitron-llama/minitron-llama-ttft.svg`
- 16K launch summary: `launch_1/minitron_llama_summary.png`
- 8K study: `results/minitron-llama-four-way-20260818T012200Z/artifacts/report/RESULTS_SUMMARY.md`
- 16K campaign data: `results/minitron-llama-blog-20260819T000500Z/ttft/final/ttft-cost.json`

Build a new two-panel graphic rather than posting `minitron_llama_summary.png` unchanged. The new version should distinguish resident-cache and cold end-to-end accounting directly in the panel titles.

## Caption for the graph

> Long prompts make the handoff worthwhile. A cache-aware router can use the resident path when state is already available and the cold path when the source model performs the initial read.

## Alt text

> Two-panel latency chart for Minitron 4B to Llama 3.1 8B. With a resident source cache at 8K tokens, native prefill takes 302.69 milliseconds and learned handoff takes 38.25 milliseconds, a 7.91-times speedup. In the cold end-to-end path at 16K, native prefill takes 700.5 milliseconds and Minitron prefill plus learned handoff takes 576.0 milliseconds, a 17.8% reduction.

## Link to use

Replace `[LINK]` with the final official blog URL. Put the link only in `5/5` so Posts 1 through 4 read as research findings rather than repeated promotion.

## Why this closes the thread

It converts the preceding representation, memory, training, and model-pair findings into a measurable systems result. The final line gives readers one product idea to remember and one link to follow.

---

# Exact posting package

## What to send

### Post 1

- Paste the `1/5` copy exactly.
- Attach `01-quality-gap.png`.
- Add the supplied alt text.

### Post 2

- Reply to Post 1.
- Paste the `2/5` copy exactly.
- Attach `02-portable-memory.png`.
- Add the supplied alt text.

### Post 3

- Reply to Post 2.
- Paste the `3/5` copy exactly.
- Attach `03-align-then-correct.png`.
- Add the supplied alt text.

### Post 4

- Reply to Post 3.
- Paste the `4/5` copy exactly.
- Attach `04-pair-aware-adapter.png`.
- Add the supplied alt text.

### Post 5

- Reply to Post 4.
- Replace `[LINK]` with the official blog URL.
- Paste the `5/5` copy.
- Attach `05-prefill-once-route-later.png`.
- Add the supplied alt text.

## Posting style

- Do not add hashtags inside the five-post thread.
- Do not add extra claims while posting.
- Keep the line breaks shown in the copy.
- Use one image per post.
- Upload PNGs directly rather than screenshots.
- Confirm that X preserves the thread order before sending `5/5`.
- Pin `1/5` after the full thread is live.

---

# Final preflight checklist

## Copy

- [ ] Every post begins with the correct `n/5` label.
- [ ] Every post is below 280 characters after adding the final URL.
- [ ] `41.4%` is described as direct-to-native KL32 gap closure.
- [ ] `~92%` is described as answer-evidence retention above the no-context floor.
- [ ] `82.52%`, if shown, is labeled as 32-step top-1 agreement.
- [ ] Resident-cache and cold end-to-end latency are never mixed.
- [ ] The final link resolves to the official blog.

## Graphs

- [ ] All five graphics use the same visual system.
- [ ] Each graphic has one dominant number or phrase.
- [ ] Every axis states whether higher or lower is better.
- [ ] Every footer states the evaluation boundary.
- [ ] All text is legible on a phone.
- [ ] PNG and SVG versions are saved.
- [ ] Alt text is added during upload.

## Tone

- [ ] Each post contains one surprising observation.
- [ ] The copy is confident without claiming general production readiness.
- [ ] The thread reads as research progression, not five advertisements.
- [ ] The closing line connects the findings to the product vision.

---

# Evidence sources

- `results/best-results-summary-20260817/data.json`
- `results/best-results-summary-20260817/README.md`
- `kv-cache-transfer-overnight-research-blog.md`
- `results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z/RESULTS.md`
- `results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/RESULTS.md`
- `results/minitron-llama-four-way-20260818T012200Z/artifacts/report/RESULTS_SUMMARY.md`
- `results/minitron-llama-blog-20260819T000500Z/report/BLOG_RESULTS.md`
- `results/minitron-llama-blog-20260819T000500Z/ttft/final/ttft-cost.json`
- `launch_1/inference_provider_comparison_sources.md`
