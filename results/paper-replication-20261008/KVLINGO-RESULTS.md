# KV-Lingo results — three-seed campaign complete

Completed 2026-10-09. Qwen3-0.6B → Qwen3-1.7B seeds 42, 43, and 44 each completed 5,000 training updates, 64-example held-out evaluation, and all 1,172 ARC-Challenge test questions. All original GPU pipelines and the aggregate queue exited successfully. Final local artifact verification passed at 09:35 UTC.

Transferred accuracy is **49.00% ± 1.36 percentage points**, versus **66.64% ± 1.38** for native target prefill. The uncertainty is one item-level standard error: average each question's correctness across the three training seeds, then compute sample standard deviation across those 1,172 item means divided by the square root of 1,172. It is not a confidence interval or training-seed standard deviation. The transferred-minus-native difference is **−17.63 percentage points**, with a paired item-bootstrap 95% interval of **−20.82 to −14.33 points** from 10,000 resamples.

Per-seed transferred accuracy was **49.91%** (585/1,172), **50.77%** (595/1,172), and **46.33%** (543/1,172), respectively. Their sample standard deviation is **2.35 percentage points**, reported separately from item uncertainty. Native accuracy was 781/1,172 for every seed, and all native generated token IDs and text matched across seeds. Every output parsed successfully.

The paper's Table 9 reports **50.9% ± 1.2 points** transferred and **77.0% ± 1.2 points** native accuracy. Our transferred mean is 1.90 points lower, and our native baseline is **10.36 points lower**. The complete published comparison has therefore not been reproduced. The author prompt, few-shot configuration, and answer parser are unpublished; this run freezes a zero-shot label prompt and explicit-label parser. No prompt or parser was tuned after seeing these scores. [KV-Lingo v1, Table 9](https://arxiv.org/html/2609.32610v1)

![Three-seed ARC accuracy and paper references](kvlingo-arc-three-seed.png)

[Aggregate JSON](kvlingo-three-seed-arc-v001.json) · [SVG figure](kvlingo-arc-three-seed.svg)

A separate H100 control ran stock Transformers `model.generate` on the same 1,172 frozen prompts. Every generated token ID and decoded answer matched the custom native greedy loop exactly; both scored 781/1,172. Outputs were at most 15 generated tokens, well below the 1,024-token cap. The custom decoder does not explain the native-baseline gap under these settings. This control does not identify which unpublished author setting causes the discrepancy. [Diagnostic and identities](kvlingo-native-generate-v001/conformance.json), [local verification](kvlingo-native-generate-v001/local-verification.json).

## Training and held-out behavior

The run uses the published 400-conversation least-squares fit, 5,000 distillation updates, effective batch eight, learning rate 1e-4, cosine schedule with 5% warm-up, zero weight decay, and gradient clipping at one. Source and receiver weights remain frozen. The translator maps pre-normalization, pre-RoPE source K and raw V at corresponding layers; receiver-native key normalization and RoPE follow translation.

The dataset is a frozen 10,400-row training pool with 64 dev and 64 held-out rows. Each seed makes 40,000 example presentations by cycling and reshuffling that pool. Packing and selected conversation turns remain fixed. Stage 1 contains 3,350,976 stored prefix tokens versus the paper's approximately 2.8 million. These are explicit reconstruction assumptions; the paper does not supply exact source IDs or its data-stream reuse semantics.

On the 64 held-out continuations, mean teacher-to-translator KL was **0.09609 / 0.09911 / 0.09650** for seeds 42/43/44. Token-weighted translated perplexity was **5.4343 / 5.4334 / 5.4221**, versus **5.8625** for native target continuations. These Instruct-model measurements are not compared with the paper's Base-model Nemotron KL/PPL cells.

All three seeds passed exact raw-cache reconstruction, identical native-versus-reconstructed suffix logits, cache advancement, and cache-consumption controls. Native reinjection KL was zero. Every mapped ARC case recorded zero receiver context prefill. Full-prefill versus split-prefill BF16 drift remains separately reported as a numerical diagnostic; it is not the exact native-reconstruction gate.

Every downloaded raw prediction was reparsed and rescored against the [frozen ARC cases](arc-challenge-v002.jsonl). Local verification checks case IDs/hashes/gold labels, decoding settings, zero receiver context prefill, model/code/data identities, checkpoint hashes and 5,000-update state, and held-out cache controls. Evidence is in [seed42 verification](kvlingo-paper-seed42-v002/local-verification.json), [seed43 verification](kvlingo-paper-seed43-v002/local-verification.json), and [seed44 verification](kvlingo-paper-seed44-v002/local-verification.json).

## Evidence and scope

- [Seed 42 ARC report](kvlingo-paper-seed42-v002/arc-report.json), [raw predictions](kvlingo-paper-seed42-v002/arc-predictions.jsonl), and [held-out report](kvlingo-paper-seed42-v002/evaluation.json).
- [Seed 43 ARC report](kvlingo-paper-seed43-v002/arc-report.json), [raw predictions](kvlingo-paper-seed43-v002/arc-predictions.jsonl), and [held-out report](kvlingo-paper-seed43-v002/evaluation.json).
- [Seed 44 ARC report](kvlingo-paper-seed44-v002/arc-report.json), [raw predictions](kvlingo-paper-seed44-v002/arc-predictions.jsonl), and [held-out report](kvlingo-paper-seed44-v002/evaluation.json).
- Local trained checkpoints: [seed 42](checkpoints/kvlingo-seed42.pt), [seed 43](checkpoints/kvlingo-seed43.pt), and [seed 44](checkpoints/kvlingo-seed44.pt). These include optimizer and RNG state for reproducibility; their model/data identities are frozen.
- [Exact ARC-overlap audit](kvlingo-arc-overlap-audit.json): no normalized full-question-plus-all-choices reuse in any prefix or continuation, and no matched question of six or more words. Seventeen short generic question-only matches were retained. This does not test paraphrases, translations, or semantic overlap.
- [Completion receipt](kvlingo-completion-v001/receipt.json) binds the successful source jobs, copied artifact hashes, all three seed verifications, and independently recomputed aggregate/bootstrap statistics.
- [Protocol corrections](PROTOCOL-CORRECTIONS.md) and [runbook](RUNBOOK.md) document assumptions and completed jobs.

The collector initially rejected a one-ULP standard-error difference between Python 3.10 and 3.11 (`3.47e-18` absolute). Scores, means, and bootstrap endpoints matched exactly. A targeted regression test now permits only an adjacent floating-point value for that standard error; every other comparison remains exact. Fresh collection and all verification passed. Original failure evidence and the corrected-source identity are retained in the [recovery record](kvlingo-collector-recovery.json). No experiment was rerun or modified for this correction.

The original experiment schedule was retained. No prepared cross-host handoff was used. Both KV-Lingo GPU leases were released; [final GPU checks](gpu-release-final.json) found no experiment processes or GPU compute processes on either campaign host.

This campaign covers one KV-Lingo model direction and ARC-Challenge. The learning-rate sweep, complete model/task matrix, and serving-engine latency remain outside this initial campaign.
