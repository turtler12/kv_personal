# X/Twitter package: What survived prospective evaluation

**Post date:** September 4, 2026  
**Internal label:** `Research update / honest negative result`  
**Public title:** **The benchmark win that did not generalize**  
**Recommended format:** One five-post thread. Do not publish the older `social-posts-ultravox-audio-results-20260831.md` draft as written because it predates the failed prospective evaluation.

> **Scope decision:** The repository contains several independent research projects. This package assumes “the findings” refers to the Ultravox audio KV-cache work because the repository already had a modified Ultravox social draft, finalized campaign evidence, and matching graph assets. If the intended subject was the still-running September 3 larger-model latency campaign or another subproject, use a separate package rather than mixing those results into this thread.

## Findings ranked by strength

1. **Strongest, prospective:** A subsequent locked 70B→8B candidate did not generalize. Its equal-subset macro was 38.54%, versus 55.21% for native 8B, a −16.67-point difference with paired-bootstrap 95% CI [−25.52, −7.81].
2. **Strong, prospective and diagnostic:** Performance was task-dependent. It improved MMSU by 6.25 points, but lost 9.38 points on BBH and 46.87 points on IFEval strict-prompt.
3. **Historical systems result:** On the one-time 71-example OpenBookQA evaluation, the handoff gained 12.7 accuracy points over native 8B and completed audio plus 128 tokens in 2.38 seconds, versus 8.85 seconds for native 70B.
4. **Measured bottleneck:** The 70B audio prefill took 179.7 ms, or about 78% of the 229.9 ms handoff TTFT. Selected-cache transfer took 5.2 ms and mapping took 22.9 ms.
5. **Development diagnostic:** A BF16-trained mapper applied to NF4 caches reached 46.9% development accuracy. Refitting on NF4 caches reached 87.5%, showing that mapper training must match the serving precision.

## Final thread

### 1/5 · Hook: the promising result

> 1/5 We built a co-resident 70B→8B audio KV-cache path. On one 71-example benchmark, it looked like a breakthrough: +12.7 accuracy points over 8B, with 2.38s vs 8.85s for audio + exactly 128 tokens.
>
> Then we ran a prospective test.

**Attach:** `01_historical_operating_point.png`  
**Why:** It shows the original reason to investigate without presenting that result as broad evidence.

### 2/5 · Reality check: the best finding

> 2/5 A subsequent locked candidate did not generalize.
>
> On a deterministic 192-row VoiceBench sample (64/domain), it beat 8B on MMSU (+6.25 pts), but fell on BBH (−9.38) and IFEval strict (−46.87). Macro: 38.54% vs 55.21%.
>
> We are not promoting it.

**Attach:** `02_prospective_generalization.png`  
**Why:** This is the key graph and the strongest quality evidence in this Ultravox campaign.

### 3/5 · Interpretation: what the failure means

> 3/5 Prospective failure is the finding.
>
> OpenBookQA rewarded transferred knowledge. In the updated candidate, instruction-following collapsed. Cache state can preserve task evidence without preserving behavior across domains.
>
> Benchmark diversity belongs in the research loop.

**Attach:** No image. Let the interpretation breathe. If every post needs an image, reuse `02_prospective_generalization.png`.

### 4/5 · Systems lesson: optimize the real bottleneck

> 4/5 The systems result still showed where latency went: 70B audio prefill was 179.7ms, or 78% of the 229.9ms time to first token.
>
> Cache transfer took 5.2ms. Mapping took 22.9ms.
>
> The next speedup has to attack the teacher, not the wire.

**Attach:** `03_ttft_bottleneck.png`

### 5/5 · Engineering lesson and next step

> 5/5 Another lesson: cache adapters are precision-specific.
>
> Applying a BF16-trained mapper to NF4 caches cut dev accuracy to 46.9%. Refitting on NF4 caches restored 87.5%.
>
> Next: broader training, instruction-following objectives, and prospective tests before claims.

**Attach:** `04_quantization_lesson.png`

## Graph order and alt text

1. **Historical operating point**  
   Alt: “Scatter plot of a one-time 71-example OpenBookQA evaluation. Native 8B reached 69.0% at 2.04 seconds, the 70B-to-8B cache handoff reached 81.7% at 2.38 seconds, and native 70B reached 90.1% at 8.85 seconds for audio plus 128 generated tokens.”
2. **Prospective generalization**  
   Alt: “Prospective VoiceBench comparison with 64 examples per domain. The cache handoff gained 6.25 points over native 8B on MMSU, lost 9.38 on BBH, lost 46.87 on IFEval strict-prompt, and lost 16.67 on the equal-subset macro.”
3. **TTFT bottleneck**  
   Alt: “Horizontal bar chart of handoff first-token latency. The 70B audio prefill took 179.7 milliseconds, mapping 22.9, the first 8B token 17.0, selected-cache transfer 5.2, and audio plus setup 3.7.”
4. **Quantization lesson**  
   Alt: “Development diagnostic showing 46.9% accuracy when a BF16-trained mapper was applied to NF4 caches and 87.5% after refitting the mapper on NF4 caches.”

## Claim boundaries

- Call the 71-example OpenBookQA result **historical**, **one-time**, or **benchmark-specific**. Those examples were later reused.
- Call the MMSU/BBH/IFEval evaluation a **locked deterministic 192-row prospective sample**, with 64 examples per domain. It is not the full registered suite.
- The historical co-resident path and the later locked mapper-plus-residual candidate are different configurations. Do not imply the exact historical configuration produced the prospective result.
- Do not say the transfer generally improves quality, is production-ready, or beats native 8B latency.
- The latency result uses one audio sample, one warmup, five measured repetitions, exactly 128 generated tokens, and excludes model loading.
- The mapper precision comparison is development-only diagnostic evidence.
- The cleanest public takeaway is not “KV transfer works.” It is: **systems gains can survive while behavioral generalization fails, so both must be gated independently.**

## Final X checklist

- Replace the `@your_handle` placeholder in `preview.html` only if the preview will be shared. It is not part of the post copy.
- All five messages fit X's typical 280-character post limit without requiring a Premium long post.
- Paste the supplied description into each image's **+ALT** field before posting. All four are below X's 1,000-character image-description limit and summarize the chart's trend and key values.
- Official boundary references checked September 3, 2026: [X post types](https://help.x.com/en/using-x/types-of-posts) and [X image descriptions](https://help.x.com/en/using-x/add-image-descriptions).

## Rebuild

```bash
python3 results/ultravox-audio-optimization-20260831/social-20260904/generate_graphs.py
python3 results/ultravox-audio-optimization-20260831/social-20260904/build_publication_manifest.py
python3 results/ultravox-audio-optimization-20260831/social-20260904/validate_publication.py
```

The graph generator writes both 1600×900 PNG files for posting and editable SVG files. PNG metadata includes alt descriptions and scope notes. The manifest builder creates a deterministic, explicitly non-publishing payload with thread order, reply chaining, text, media paths, and ALT descriptions. Open `preview.html` to review the exact thread and image order at desktop or mobile width. The validator fails if any public representation drifts, a post exceeds X's weighted limit, alt text is absent, or an attachment violates the expected PNG interface.
