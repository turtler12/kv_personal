# Preserved dense-latent results

Historical observation: **2026-10-14T20:12:37.352594+00:00**. Extracted locally from [campaign-status.json](campaign-status.json); no new remote check. [Structured counts, protocol and timing](research-summary.json).

Two full-budget Qwen3 directions completed; a third had finished training and was partly evaluated. These are generation experiments with **30,000 reconstruction +2,000 generation updates**, one seed 20261008; they are separate from the small dense-ladder pilot.

Each completed direction contains **10,384 parseable question records**, including 1,172 ARC-Challenge,1,319 GSM8K,500 MATH500,1,273 MedQA,5,620 MMLU-Redux and 500 OpenBookQA. Original report counts are retained; this extraction did not re-score generated answers.

## Qwen/Qwen3-4B → Qwen/Qwen3-8B

Order below is **native / mapped-aware / mapped-unaware**; each fraction gives correct answers over the same task denominator.

- **arc_challenge:** 1096/1172 (93.52%) / 1095/1172 (93.43%) / 1077/1172 (91.89%).
- **gsm8k:** 1192/1319 (90.37%) / 1217/1319 (92.27%) / 1188/1319 (90.07%).
- **math500:** 253/500 (50.60%) / 330/500 (66.00%) / 322/500 (64.40%).
- **medqa:** 889/1273 (69.84%) / 892/1273 (70.07%) / 839/1273 (65.91%).
- **mmlu_redux:** 4521/5620 (80.44%) / 4564/5620 (81.21%) / 4429/5620 (78.81%).
- **openbookqa:** 457/500 (91.40%) / 455/500 (91.00%) / 446/500 (89.20%).

**Question-weighted aggregate:** 8408/10384 (80.97%) / 8553/10384 (82.37%) / 8301/10384 (79.94%). MMLU-Redux carries the largest weight.

**Controls:** no-source 0/10384 (0.00%); wrong-cache unaware 2176/10384 (20.96%).

## Qwen/Qwen3-8B → Qwen/Qwen3-4B

Order below is **native / mapped-aware / mapped-unaware**; each fraction gives correct answers over the same task denominator.

- **arc_challenge:** 1069/1172 (91.21%) / 1086/1172 (92.66%) / 1072/1172 (91.47%).
- **gsm8k:** 1154/1319 (87.49%) / 1150/1319 (87.19%) / 1159/1319 (87.87%).
- **math500:** 236/500 (47.20%) / 178/500 (35.60%) / 211/500 (42.20%).
- **medqa:** 805/1273 (63.24%) / 838/1273 (65.83%) / 820/1273 (64.41%).
- **mmlu_redux:** 4290/5620 (76.33%) / 4441/5620 (79.02%) / 4369/5620 (77.74%).
- **openbookqa:** 432/500 (86.40%) / 442/500 (88.40%) / 443/500 (88.60%).

**Question-weighted aggregate:** 7986/10384 (76.91%) / 8135/10384 (78.34%) / 8074/10384 (77.75%). MMLU-Redux carries the largest weight.

**Controls:** no-source 20/10384 (0.19%); wrong-cache unaware 2188/10384 (21.07%).

## Partial and unstarted directions

- **4B→14B:** last progress receipt 451/1,172 ARC questions at 20:10:31UTC; subsequent 20:12:37 snapshot found **457 valid JSONL records**, zero parse errors. Training checkpoint is **phase 2, step 2,000**. No final aggregate quality score was available; the count is historical and was sampled while writes continued.
- Resumable `latest.pt` was **4,043,271,557 bytes**; phase1/phase2final files **1,347,757,908 bytes each**. File presence and recorded metadata do not establish a tested restore.
- **8B→14B,14B→4B,14B→8B** were scheduled but their full-campaign pair directories did not yet exist.

## Interpretation and preservation limits

- Native and mapped-aware receiver prompts contain the question; mapped-unaware does not. Aware quality does not establish question-unaware transfer quality.
- Wrong-cache control uses cyclic reuse of another question’s deterministic unaware output. No-source is a task-only prompt reused within task. Neither should be interpreted as a broadly tuned baseline.
- MMLU-Redux excludes 80 ambiguous rows from 5,700. Truncation and invalid-answer counts remain in the JSON. No cases were dropped from reported denominators for these issues.
- No significance, equivalence, author-paper reproduction or seed-robustness conclusion is established here. Per-task timing medians are retained in JSON; a task-mix accuracy mean is not a serving-speed claim.
- Save complete checkpoints, raw answers and traces, manifest-bound code/data, model blobs and runtime provenance. [Graceful stop and resume review](campaign-review.md) identifies paths and source-supported row-boundary stopping. Actual backup integrity and restoration must be verified before deleting originals.
- Original process IDs and remote paths are historical. Do not use this document as evidence that the campaign is still running or that old paths survive later cleanup.
