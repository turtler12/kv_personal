# Mistral 256k: does stage 1 on FEWER, LONGER docs scale to long context? (Ministral-3B -> Mistral-128B)

2026-10-23, branch `datamix`, pipeline `configs/pipelines/mistral-longdoc-core.toml` (time-boxed core of the judged
plan `mistral-longdoc.toml`). Eval: RULER-Mistral (`ruler_mistral`, our NVIDIA/RULER build in the Mistral tokenizer, 13
tasks x 7 windows 4k..256k), screen = 5 items per (task, window) cell = 455 items, thinking off, paired by item.

**Contrast (one knob, doc length at fixed tokens):** stage-1-only maps on the SAME natural long-doc pool `longdoc-v1`
(code repos / PG19 books / Hansard volumes, one natural document per doc, never packed, >= 262,144 tokens, built with
the pair's own tokenizer; decontaminated against RULER / MRCR / QuALITY / LongBench v2 / DevEval):
* E1 `s1_ld200x32k`: 200 docs x 32,768 (the 32k heads; quotas code 72 / books 64 / dialogue 64)
* E2 `s1_ld25x256k`: 25 docs x 262,144 (E1's first 9 / 8 / 8 docs per family, whole 256k heads; nested)
Both 6,553,600 tokens, reldepth ridge nu 16, lam .01, uncentered, stride 16, `<s>`, seed 0, TP 4, host moments.

| window | E2 25 x 256k | E1 200 x 32k | E2 - E1 [95% CI] | native Mistral-128B (n) | current map sup1k_nu16, smoke (n) |
|---|---|---|---|---|---|
| 4k | .307 | .703 | -.396 [-.510, -.288]\* | .952 (26) | .923 (13) |
| 8k | .374 | .626 | -.252 [-.364, -.138]\* | .962 (26) | .915 (13) |
| 16k | .262 | .589 | -.327 [-.431, -.227]\* | .952 (26) | .787 (13) |
| 32k | .137 | .507 | -.369 [-.474, -.268]\* | .910 (26) | .746 (13) |
| 64k | .112 | .428 | -.316 [-.420, -.218]\* | .923 (26) | .615 (13) |
| 128k | .115 | .419 | -.303 [-.423, -.188]\* | .952 (26) | .596 (13) |
| 256k | .108 | .274 | -.166 [-.265, -.067]\* | .872 (19) | .333 (2) |
| all | .202 | .507 | **-.304 [-.345, -.264]\*** | .934 (175) | .753 (80) |

By category (all windows): retrieval E2 .242 / E1 .575 (native 1.00); multi-hop .006 / .217 (1.00); aggregation
.115 / .513 (.975); QA .229 / .371 (.639).

**Answer: no.** At fixed tokens, 25 whole 256k documents are clearly worse than 200 documents' 32k heads at EVERY
window, including 128k and 256k. Stage 1 needs document diversity more than document length; the stage-1 rule stays
"many docs at the training length" (reaching longer windows needs more tokens, not the same tokens in fewer docs).

**The Mistral gap is length decay:** native is flat (~.93 from 4k to 256k); every map decays with length (E1 .70 ->
.27; the current stage-2 map .92 -> .60 at 128k on the smoke). That is the "flat vs context length" target.

Caveats: stage-1-only arms, one seed; native has 175 of 455 screen items (paused for time; resumable, rows kept);
sup1k_nu16 numbers are the 80-item S0 smoke, not the screen; MRCR, native:source, qonly and the B0 stage-1-only
baseline (s1_nu16 on the packed generic-mix pool) were cut for time. Timings (4 x H200, TP 4): a 262,144-token capture
247 s (peak 97 GiB per GPU), E2 stats 68 min, E1 stats 22 min, closed-form solve ~5-8 min, a mapped 455-item screen
~65-80 min, native ~25 s per item. Next if pursued: more tokens at 256k (e.g. 200 x 256k = 8x the capture, ~14 h), or
E1's 32k stage 1 + long-context stage 2 / token features on Mistral.
