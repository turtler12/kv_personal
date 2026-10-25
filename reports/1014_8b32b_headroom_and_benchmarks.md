# 1014 — Why 8B→32B shows little headroom, and which benchmarks would show it

**Question.** In the 1013 sweep the Qwen3-32B native barely beats the Qwen3-8B native on most benchmarks. Is that a
real narrowing of the gap, a lack of statistical power, or a bug? Which benchmarks would give 8B→32B a clear gap?

**Answer in short.**
- **Mostly real, not a bug.** The 32B is the pinned revision. Its thinking-on outputs are healthy and its gaps
  match the published Qwen3 numbers.
- **Power is enough to rule out a large gap on most benchmarks.** On 9 of the 14 benchmark × mode cells, the upper
  95% bound of B − A is at most +.09. Only LongBench v2 with thinking on (+.07 [−.04, +.18]) and LongHealth with
  thinking on are genuinely unresolved.
- **One real artefact.** In letter scoring with thinking off, the 32B puts only 6–51% of its next-token probability
  on the option letters (the 8B puts 73–96%). This depresses the 32B's thinking-off LongBench v2 score
  (.42 off vs .53 on). It does not explain the small thinking-on gaps.
- **The suite needs new benchmarks.** These are benchmarks that require multi-step computation or reasoning over the
  document (GSM-Infinite, DocMath-Eval, synthetic multi-hop needles), not reading comprehension.
- **Next step.** Pilot natives, about 12 GPU-hours on H200.

All numbers come from the pod (`/workspace/lambda_OT/dev1013/bench_research/`: `gate_*.json|md` from
`tools/reason_ci.py --native-gate`, plus `sanity.out`, `onoff.out` and `lb2.out`). They are CPU-only re-analyses of
the stored native rows.

---------------------------------------------------------------------------------------------------------------------
## Part 1 — real, chance, or bug?

### 1.1 Native gate, both pairs

The gate is paired. Its 95% CI comes from 10,000 bootstrap resamples of whole documents, which is the
`tools/reason_ci.py` scheme. MDE80 is the smallest gap detectable with 80% power at α = .05, taken as ≈ 0.714 × the
CI width. "Thinking on" means the first pass at 4,096 tokens merged with its out-of-budget retry.

| benchmark (mode) | n (clusters) | 8B | 32B | **32B − 8B [95% CI]** | MDE80 now | MDE80 at full set | 1.7B→8B B − A (same rows, full set) |
|---|---|---|---|---|---|---|---|
| hellaswag (off) | 500 (500) | .744 | .806 | **+.062 [+.034, +.090]*** | .040 | – | +.150* |
| piqa (off) | 500 | .790 | .808 | +.018 [−.012, +.048] | .043 | – | +.056* |
| arc_challenge (off) | 500 | .552 | .566 | +.014 [−.024, +.052] | .054 | – | +.170* |
| quality_d50q10 (off) | 500 (50) | .768 | .812 | **+.044 [+.012, +.076]*** | .046 | – | +.216* |
| contractnli_d50q10 (off) | 500 (50) | .636 | .764 | **+.128 [+.092, +.166]*** | .053 | – | +.158* |
| bamboo_paperqa_16k (off) | 84 (22) | .869 | .857 | −.012 [−.101, +.065] | .119 | (full) | +.190* |
| longhealth_test (off) | 200 (10) | .815 | .850 | +.035 [−.015, +.085] | .071 | (full) | +.140* |
| longbench2_28k (off) | 97 (96) | .443 | .423 | −.021 [−.122, +.082] | .146 | (full) | +.186* |
| zebralogic (on) | 100 (100) | .800 | .880 | **+.080 [+.020, +.150]*** | .093 | ≈.066 (200) | +.195* |
| quality_d50q10_think | 100 (50) | .850 | .870 | +.020 [−.050, +.090] | .100 | ≈.045 (500) | +.200* |
| contractnli_d50q10_think | 100 (50) | .780 | .790 | +.010 [−.060, +.070] | .093 | ≈.042 (500) | +.130* |
| bamboo_paperqa_16k_think | 84 (22) | .893 | .869 | −.024 [−.099, +.047] | .104 | (full) | +.095* |
| longhealth_test_think | 100 (10) | .850 | .890 | +.040 [−.010, +.110] | .086 | ≈.061 (200) | +.095* |
| longbench2_28k_think | 97 (96) | .454 | .526 | +.072 [−.041, +.184] | .161 | (full) | +.247* |

**Is it power or a real near-zero gap?**
- **Ruled out at about +.09 (well powered).** The upper CI bounds are ≤ .09 for PIQA, ARC, QuALITY (off and on),
  ContractNLI on, BAMBOO (off and on), LongHealth off (.085) and LongBench2 off (.082). On these benchmarks the
  1.7B→8B gap was +.06 to +.22. The 32B adds at most a fraction of that.
- **The gaps that exist are small.** HellaSwag (+.06), QuALITY off (+.04) and ZebraLogic (+.08) are significant but
  small. Under "winning = clearly winning", a map that closes half of them (+.02 to +.04) could never be detected.
- **ContractNLI off (+.13*) is the only clear long-QA gap. It is a letter-calibration gap, not a comprehension gap.**
  - With thinking on, the same questions give +.01.
  - With thinking off, the 8B over-predicts "No": 141 predictions vs 59 gold.
- **Genuinely unresolved: LongBench2 thinking on.**
  - The estimate is +.072 with MDE .16. The set cannot grow, because only 97 questions fit in 28k tokens.
  - The models disagree a lot: they give different answers on 31 of 97 items with thinking on, and 37% of
    predictions differ with thinking off.
  - With 97 items, a +.07 gap would never reach significance.
- **Ceiling compression.**
  - With thinking on, the 8B is already at .78–.89 on QuALITY, ContractNLI, BAMBOO and LongHealth.
  - Both models are wrong on only 7/100 (QuALITY), 16/100 (ContractNLI), 6/84 (BAMBOO) and 9/100 (LongHealth).
    Part of that residual is plausibly label noise or ambiguity.
  - So even a perfect 32B could add at most about .10–.15.
- **ZebraLogic: every error is a budget error, not a wrong answer.**
  - 8B: 80 correct / 1 wrong / 19 out of budget (OOB) at 8,192 tokens. 32B: 88 / 0 / 12.
  - The gap measures how efficiently each model uses its thinking tokens.
  - Medium and Large grids are effectively solved by both models given enough tokens.

### 1.2 Is the 32B result sane?

| check | result |
|---|---|
| Model revision used | Every thinking-off row carries `model_id` = `Qwen/Qwen3-32B`, `model_rev` = `9216db57…`. This is the pin in `kvt/registry.py`. The 8B rows carry `b968826d…` and the 1.7B rows `70d244cc…`, also as pinned. |
| Thinking-on health (32B) | **Healthy.** 0 unparseable answers. Thinking closes on ≥ .99 of items (ZebraLogic .89, because of OOB). Loops ≤ 1/97. OOB is only on ZebraLogic (12/100, vs the 8B's 19/100). The 32B writes *shorter* traces than the 8B: median tokens QuALITY 451 vs 558, ContractNLI 312 vs 436, LongHealth 514 vs 583, ZebraLogic 4,107 vs 4,952. Answer-letter distributions match gold. |
| Context matters for 32B | The question-only (Bq) floor is far below B everywhere. Thinking on: QuALITY .46 vs .87, ContractNLI .43 vs .79, LongHealth .48 vs .89, LongBench2 .32 vs .53, ZebraLogic .31 vs .88. Thinking off: QuALITY .45, ContractNLI .42, LongHealth .45, LongBench2 .29, BAMBOO .70 (vs .86). |
| Thinking-off answer distribution | Predictions are spread over the options like the gold labels on every benchmark. There is no collapse onto one letter. |
| **Thinking-off option mass** | **Anomalous for 32B.** The table below gives mean probability on the option letters. |
| Agreement with published Qwen3 8B→32B gaps | **Consistent.** Thinking-mode gaps in the Qwen3 tech report (arXiv 2505.09388) are small: ZebraLogic 84.8 → 88.8 (+4.0), MMLU-Redux 87.5 → 90.9 (+3.4), GPQA-D 62.0 → 68.4 (+6.4), AutoLogi 89.1 → 87.3 (−1.8). Our ZebraLogic numbers (.80 / .88 on Medium + Large) match. LongBench v2 leaderboard (longbench2.github.io): Qwen3-32B 49.2 with CoT on all 503 questions; ours is .526 on the shortest 97. |

Mean probability on the option letters, thinking off:

| benchmark | 8B | 32B |
|---|---|---|
| QuALITY | .95 | .51 |
| ContractNLI | .96 | .28 |
| BAMBOO | .96 | .31 |
| LongHealth | .73 | **.06** |
| LongBench2 | .88 | .16 |

**About the option-mass anomaly.**
- **What it is.** The raw-text `…⏎Answer:` cue is out of distribution for the post-trained 32B: most of its
  next-token mass goes to something other than ` A`…` D`.
- **When it hurts.** For the 8B, items with low option mass are much less accurate. For example, on LongHealth
  accuracy is .69 in the low-mass half vs .94 in the high-mass half. For the 32B the letter ranking stays informative
  on easy benchmarks (LongHealth .78 vs .92) but is uninformative on LongBench2 (.42 vs .43).
- **Effect on scores.** With thinking off, LongBench2 32B scores .423 (vs .526 with thinking on, +.10). The 8B scores
  .443 off vs .454 on.
- **Conclusion.** Thinking-off letter scores *understate* the 32B on the hardest benchmark. They do not explain the
  small gaps on QuALITY, ContractNLI, BAMBOO and LongHealth, because thinking on (free generation, answer parsed) gives
  equally small gaps there.
- **Cheap check (≈5 GPU-min, not run because GPUs are busy).** Print the 32B's top-5 next tokens after `Answer:` for
  about 20 LongBench2 items. If they are `\n`, ` The` or `**`, use a ` A`/`A`-insensitive letter set or a one-line
  chat wrapper for thinking-off evaluations on 32B pairs.

### 1.3 LongBench v2 ≤28k by difficulty (accuracy for 1.7B / 8B / 32B)

| subset | n | off | on |
|---|---|---|---|
| easy | 34 | .18 / .47 / .56 | .12 / .59 / .62 |
| hard | 63 | .30 / .43 / .35 | .25 / .38 / **.48** |

- With thinking on, the hard subset gives 32B − 8B = +.10 on 63 items. That is too few to confirm. It is not a usable
  eval on its own.
- The published 7B→72B gaps on LongBench v2 are similar for easy and hard. The "Short" length bucket shows the
  smallest model-size gap (about +5 for Qwen2.5-7B → 72B).

### Verdict

**The narrowing of the 8B→32B gap is real.**
- Qwen3-8B is close to the 32B on document reading comprehension. It is already near ceiling at ≤ 13k tokens.
- On short commonsense and ARC scored by option-text likelihood, the gap is also small.
- It is not a loading or scoring bug: the revision is correct, the thinking-on outputs are healthy, and the numbers
  agree with the Qwen3 report.
- It is mostly not a power problem: most gaps are ruled out above about +.09. The exceptions are LongBench2 thinking
  on and LongHealth thinking on, which are underpowered.
- One artefact matters: low letter option mass for the 32B with thinking off. Treat the 32B's thinking-off letter
  scores as lower bounds, especially on LongBench2.

---------------------------------------------------------------------------------------------------------------------
## Part 2 — candidate harder benchmarks

The headline pattern in the literature:
- On realistic reading-comprehension QA at 4–28k tokens, model size helps little. This holds on LongBench v2 Short,
  LongBench Pro, QuALITY and our data.
- Large gaps (+10 to +35) appear on:
  - (a) multi-step reasoning or computation over the document (GSM-Infinite, DocMath, multi-needle reasoning,
    LongReason);
  - (b) short hard multiple choice with thinking off (GPQA, LogiQA, BBH, MMLU-Pro);
  - (c) length: RULER with thinking on drops for the 8B at 32k tokens.
- Most long-context gaps are published only for Qwen2.5 7B → 32B/72B. Qwen3-8B is much stronger than Qwen2.5-7B, so
  every new candidate must be piloted natively.

Verification marks: [V] = number read from the source page; [S] = search snippet only.

| candidate | tests | size / doc length | answer | source / license | published small→big gap | does the doc matter? | train/val disjoint from eval? |
|---|---|---|---|---|---|---|---|
| **GSM-Infinite medium 16k** (already registered: `gsminf16k_op2..8`) | grade-school-math dependency graph hidden among distractor equations; reasoning *over* the context | about 1–3k rows per op count; context ≈ 10k tokens (16k split) | integer, exact | `InfiniAILab/gsm_infinite_medium_16k` @ `8cb9273a`; license not stated on the card (check) | Qwen2.5-7B vs 72B long-context AUC: 8k 248 vs 927, 16k 212 vs 682 [V] ([leaderboard csv](https://huggingface.co/spaces/InfiniAILab/GSM-Infinite-Leaderboard/raw/main/data/long_context.csv)). The 7B drops below 50% at 7 operations, the 72B at 21. No 32B or Qwen3 rows. | yes, by construction (the problem is in the context); Bq should be about 0 | unlimited: hold out other items or op counts; every item has its own context |
| **DocMath-Eval** SimpLong + CompLong (≤28k subset) | numeric reasoning over financial reports (text + tables) | SimpLong 500 q, median about 2.2k words + tables; CompLong 1,500 q, median 25k words, so only part of it fits ≤28k tokens | number (exact or tolerance) | `yale-nlp/DocMath-Eval`, MIT; test answers released [V] | Qwen2 7B → 72B with CoT (testmini): SimpLong 31 → 45 (+14), CompLong 10 → 27 (+17) [V] ([arXiv 2311.09805](https://arxiv.org/html/2311.09805v3)). Llama-3.1 8B → 70B shows a similar gap. | yes (answers are computed from the report) | yes: several questions per report, so hold out whole reports; the testmini/test splits are separate |
| **NeedleBench** multi-needle reasoning / Ancestral Trace Challenge (ATC), English | chained kinship reasoning over needles in a haystack | generated at any length (8–24k for us) | exact (`\boxed{}` name) | `opencompass/NeedleBench`, MIT [V] | Qwen2.5-7B vs 32B, 32k multi-needle reasoning: 12.7 vs 33.3 (+20.7). ATC at 4 needles: 37.5 vs 62.5; at 8 needles: 7.5 vs 27.5 [V] ([arXiv 2407.11963](https://arxiv.org/html/2407.11963v3)). QwQ-32B (thinking) scores 97.5 / 92.5, so this may saturate with thinking on. | needles yes, filler no | unlimited (procedural) |
| **LongReason** 8k / 16k (registered: `longreason_16k`) | short reasoning questions spread through a filler background | 794 q per split; one context per question | multiple choice A–E | `lz1bytedance/LongReason`, CC-BY-4.0 | Qwen2.5-7B vs 32B, 8k / 16k: 66.3 / 62.4 vs 78.4 / 74.9 (+12) [V] ([arXiv 2501.15089](https://arxiv.org/html/2501.15089v3)) | **weak**: our 1009 run had 8B question-only at .656 vs 8B .734 (64 items, `reports/1009_reasoning.md`). Rejected. | trivially |
| **LongBench Pro** (Jan 2026) | real bilingual long-document tasks | about 375 English samples ≤32k; mixed metrics (only 2 tasks are multiple choice) | mixed | HF id / license not stated | **Qwen3 8B vs 32B (the only Qwen3 long-context pair found):** overall +6.9 off / +6.8 on [V] ([arXiv 2601.02872](https://arxiv.org/html/2601.02872)) | real documents | thin (5 samples per cell). Rejected: small gap, mixed metrics. |
| **LongBench v2 hard ≤28k** (subset of current) | – | 63 q | multiple choice | in repo | ours with thinking on: +.10 (8B .38, 32B .48); published 7B→72B gap is similar for easy and hard [V] | yes | 19 non-eval docs; MDE about .2. Not a standalone eval. |
| **ZebraLogic X-Large** (5×5…6×6, currently TRAINING) | logic grids | 3,259 q / 991 puzzles total | multiple choice | `WildEval/ZebraLogic` | Qwen3 thinking, all sizes: 84.8 → 88.8 (+4) [V]. Our Medium + Large errors are all out-of-budget, so X-Large would need a 16–24k budget and would measure token efficiency. | yes (Bq .31) | `kvt/zebra_synth.py` can generate training puzzles. Not recommended: the published Qwen3 gap is +4. |
| **LogiQA 2.0** (short passage + 4-option question) | logical reasoning over a passage of a few hundred tokens | about 1.5k test, about 12k train | multiple choice (letter logits fit our thinking-off pipeline) | `datatune/LogiQA2.0` [S]; license possibly CC BY-NC-SA (check) | **Qwen3 report MLogiQA: thinking off 51.4 → 62.9 (+11.5), thinking on 69.0 → 76.3 (+7.3)** [V] | yes (passage = context, ZebraLogic-style split) | yes, large train split |
| GPQA-Diamond / MMLU-Pro / BBH subtasks | short hard multiple choice | 198 / 12k / about 250 per subtask | multiple choice | – | Qwen3 GPQA-D thinking off +15.3 [V]; base MMLU-Pro +8.8, BBH +9.0 [V]; Qwen2.5 BBH subtasks +25 to +35 [V] | **no document to transfer** (question only) | – |
| Rejected outright | NoCha, NovelQA, ∞Bench En.MC, DetectiveQA, Loong (documents ≫ 28k tokens or LLM-judged); MuSR (+2.4 for Qwen2.5); BABILong (8B ≤ 1.7B in our 1009 pilot); HELMET (no per-model tables) | | | | | | |

The Qwen3 report RULER table (thinking on) gives the 8B **80.8 at 32k vs the 32B's 92.5** (+11.7). At 16k it is
86.1 vs 91.6. The gap grows with context length, which suggests that new long candidates should sit at 16–28k tokens,
not at 2–13k like QuALITY, ContractNLI and LongHealth.

---------------------------------------------------------------------------------------------------------------------
## Part 3 — recommendation

### 3.1 How big must the eval set be (paired, document-clustered)?

- **Formula.** n ≈ 7.84 · d · DE / Δ², where:
  - d = the discordance rate between the two arms;
  - DE = the design effect of clustering (≈ 1.2 at about 10 questions per document);
  - Δ = the effect to detect (80% power, α = .05).
- **B − A itself is cheap to detect.** For B vs A with d ≈ .2 and Δ = .15, n ≈ 85.
- **The binding contrast is map − A.** We need to see a map close about half the gap. For Δ = .075 with d ≈ .25 (the
  1.7B→8B map arms) it needs **n ≈ 400 items over ≥ 40 documents**. For a gap of only .10, n ≈ 700.
- **Rule.** Adopt a benchmark for 8B→32B only if native **B − A ≥ .15** with the CI excluding 0 at the n = 100
  pilot, and **B − Bq ≥ .25**. Then evaluate maps on about 400 items.

### 3.2 Proposed 8B→32B suite (5 benchmarks)

| # | benchmark | mode | status | expected 32B − 8B | eval size | why |
|---|---|---|---|---|---|---|
| 1 | **GSM-Infinite medium 16k**, op count tuned so that the 8B scores ≈ .4–.6 (pilot op 6 / 8 / 10; ops > 8 need a one-line registration change) | on | new; loader exists | +.15 to +.30 (proxy; unverified on Qwen3) | 400 items (each its own context), from one op count | reasoning over a ~10k-token context, exact integer answers, unlimited disjoint training items, difficulty is tunable |
| 2 | **DocMath-Eval** SimpLong + CompLong ≤28k tokens | on | new loader | +.10 to +.17 (Qwen2 proxy) | about 400 q over ≥ 40 reports | real documents (finance, like FinDVer), numeric exact scoring, report-level holdout for train/val |
| 3 | **ContractNLI d50q10** | off | keep | +.128* (measured) | 500 / 50 (as now) | the only measured long-QA gap; cheap; existing generic and task pipelines. Caveat: it is a letter-calibration gap (+.01 with thinking on) and depends on the 32B option-mass issue |
| 4 | **LogiQA 2.0** (passage = prefill, question + options = B) | off (letters) and on | new loader | +.11 off, +.07 on (Qwen3 MLogiQA, verified) | 500 | replaces PIQA and ARC (no gap); short-context counterpart to ZebraLogic with a real 8B→32B gap and a big train split |
| 5 | **NeedleBench ATC, 4–8 needles, 16k (English)** *or* **LongBench2-28k thinking on** as a realism check | on | new / keep | ATC +.20 (Qwen2.5 proxy; may saturate with thinking); LongBench2 +.07 (measured, n.s.) | 400 / 97 | ATC: exact, synthetic, unlimited data, length-sensitive. LongBench2 cannot reach significance at 97 items; report it, do not gate on it. |

**Drop for 8B→32B:** PIQA, ARC (no gap), QuALITY (off +.04 / on +.02), BAMBOO, LongHealth (8B near ceiling,
≤ 22 papers / 10 patients), ZebraLogic Medium + Large (budget-limited; the Qwen3 report gap is +4). HellaSwag
(+.06*) can stay as a cheap sanity check but is too small to measure maps against. All of these stay in the 1.7B→8B
suite, where every one has headroom.

### 3.3 Pilot (natives only, before any map work)

Run 8B, 32B and 32B-question-only, thinking on, seed 0, at the canonical sampling and budget. ZebraLogic-style
retries need an 8k budget for GSM-Infinite. Per-item H200 times come from tonight's logs:
- 32B: 7.5 s per item (ContractNLI), 15 s (QuALITY), 19 s (LongHealth), 57 s (LongBench2, about 19k context).
- 32B with an 8k retry: 26 s per item.
- 8B: about 0.55× the 32B time.

| pilot | items | est. GPU-h (8B + 32B + 32B-Bq) |
|---|---|---|
| GSM-Infinite 16k: ops 6, 8, 10 × 100 items | 300 | about 5.5 (long traces; ≈ 40 s per item for 32B) |
| DocMath SimpLong 100 + CompLong ≤28k 100 | 200 | about 4 |
| LogiQA 2.0 test, letters (thinking off) 500 + thinking on 100 | 600 | about 0.7 |
| NeedleBench ATC 16k, 4 and 8 needles × 50 | 100 | about 1.5 |
| 32B option-mass check (top-5 tokens after `Answer:`, 20 LongBench2 items) | 20 | < 0.1 |
| **total** | | **≈ 12 GPU-h ≈ 2 h wall on 6 H200** |

**Go / no-go per candidate:** go if B − A ≥ .15 with the CI excluding 0 and B − Bq ≥ .25. Then build its task
train/val split (disjoint documents or items) and extend the eval to about 400 items.

**If nothing passes,** the 8B→32B pair is not worth a full map sweep on QA. Qwen3-8B is too close to Qwen3-32B
there, and the pair should be evaluated only for speed and fidelity (e.g. KL to B, agreement with B) rather than
accuracy headroom.

### 3.4 Harder variants of existing benchmarks?

- **LongBench v2 hard (≤28k).** With thinking on, +.10 on 63 items. It is not detectable and cannot grow.
- **ZebraLogic X-Large.** The published Qwen3 gap is +4. Our errors are all out-of-budget, so a bigger budget turns it
  into a token-efficiency test.
- **QuALITY hard subset (`difficult` = 1)** and longer ContractNLI documents. Plausible, but untested. The 8B is at
  .85 on QuALITY with thinking on, so the ceiling remains. A hard-only QuALITY native run (100 items, about 1 GPU-h)
  is a cheap optional add-on to the pilot.
