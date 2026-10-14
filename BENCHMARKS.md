# Benchmarks (kvt)

Code: `kvt/benchmarks/` (definitions), `kvt/evaluate_benchmark.py` (scoring), `kvt/decode.py` (`score_continuation`).

## Short QA, reasoning off

All three are multiple choice and scored the same way: **no generation, no chat template, no options shown in
the prompt.** The prompt is raw text (tokenized with `add_special_tokens=False`), and each option's text is scored
as a continuation of the prompt. The model **always picks one of the options**: there is no abstaining and no parse
failure. Eval set = a fixed 500-row subsample of each split: rows are ordered by a hash of (namespace, dataset,
split, row index, id, content) and the first 500 are kept (`load_benchmark_rows` → `kvt/data.py`
`select_deterministic_samples`), so it is a stable pseudo-random sample, identical on every run.

| benchmark | what it tests | original splits (train / val / test) | sampled from | n_final | options | example, exactly as fed to the model (`⏎` = newline) | options scored (each starts with a space) |
|---|---|---|---|---|---|---|---|
| **HellaSwag** (`hellaswag`, `Rowan/hellaswag`) | commonsense sentence completion: pick the most plausible ending of a short activity description | 39,905 / 10,042 / 10,003 (test labels hidden) | validation | 500 | 4 (chance .25) | `A lady licks an ice cream cone and holds a baby. The lady takes the pacifier from the baby and lets the baby eat ice cream. the baby` | ` eats pieces of the ice cream and mixes it in a bowl.` / ` makes a face and stare at the camera as she eats.` ✔ / ` isn't happy but he feeds it from the ice cream.` / ` is getting more ice cream, and the lady keeps licking his face.` |
| **PIQA** (`piqa`, `nthngdy/piqa`) | physical commonsense: pick the better of two solutions to a goal | 16,113 / 1,838 / 3,084 (test labels hidden) | validation | 500 | 2 (chance .5) | `How to improve your jaw in boxing` | ` Practice being hit in the head to develop a tolerance to being hit.` / ` Work on the muscles of the head and neck to make yourself stronger.` ✔ |
| **ARC-Challenge** (`arc_challenge`, `allenai/ai2_arc`) | grade-school science questions that retrieval / co-occurrence baselines got wrong | 1,119 / 299 / 1,172 | test | 500 | usually 4, a few 3 or 5 (chance .25) | `Question: A certain atom has 20 electrons, 21 neutrons, and 20 protons. What is the atomic mass of the atom?⏎Answer:` | ` 20` / ` 21` / ` 41` ✔ / ` 61` |

(Examples are row 1 of the actual 500-row eval sets; ✔ = gold. HellaSwag and PIQA use the bare dataset field as the
prompt; only ARC wraps it in `Question: … ⏎Answer:`. ARC-Easy is registered too but not used.)

### How the logits are scored

| step | what happens |
|---|---|
| 1. prompt | Run the prompt; keep the KV cache and the logits at the last prompt token. |
| 2. per option | For each option's tokens `t1 … tn`: `t1` is scored from the last-prompt-token logits; `t2 … tn` are fed on top of the prompt cache (teacher-forced) and scored from their own predicted distributions. The prompt cache is reused unchanged for every option. |
| 3. option score | **Mean** token NLL over the option's tokens: sum of `−log p(t_i)` ÷ n. Length-normalised, so long options are not penalised for having more tokens. |
| 4. prediction | `argmin` of the option scores, i.e. the option with the lowest mean NLL. `correct = (predicted == label)`; accuracy = mean over rows. |

## Short QA, reasoning on

| benchmark | what it tests | example question | original dataset | eval set | options | prompt length (Qwen3 tokens: min / median / max) |
|---|---|---|---|---|---|---|
| **ZebraLogic** (`zebralogic`, `WildEval/ZebraLogic` config `mc_mode`, test parquet, rev 0a473f5a; Lin et al., 2025) | logic-grid ("zebra") puzzles: N houses × M attributes plus clues; one question about the unique solution. Short input, long reasoning | What is Smoothie of the person who lives in House 5? (6×3 puzzle)<br>**Answer: D.** lime | **test only**: 3,259 questions over 991 puzzles, 25 grid sizes 2×2 … 6×6 | puzzles of the 12 Medium + Large sizes (3×4, 3×5, 3×6, 4×3, 4×4, 4×5, 4×6, 5×2, 5×3, 5×4, 6×2, 6×3), **one question per puzzle** (the question with the smallest hash of its id) → 474 items, in hash order; the eval scores the **first 200** | 3–6 options, A–F (3: 120, 4: 160, 5: 119, 6: 75 of the 474) | 232 / 357 / 547 |

Training items for task-specific maps (`zebralogic_train`): one question per puzzle from the sizes NOT in the eval
buckets (Small 2×2…2×6, 3×2, 3×3, 4×2 and X-Large 5×5, 5×6, 6×4, 6×5, 6×6) → 517 items, disjoint from every eval puzzle.

**Prompt, exactly as fed to the model** (Qwen3 chat template, thinking on):
```
<|im_start|>user
Solve the following logic puzzle.

There are 6 houses, numbered 1 to 6 from left to right, as seen from across the street. Each house is occupied by a different person. …
## Clues:
1. The person's child is named Fred and the Desert smoothie lover are next to each other.
…

Question: What is Smoothie of the person who lives in House 5?
A. watermelon
B. blueberry
C. dragonfruit
D. lime            ✔
E. cherry
F. desert

Answer with the letter of the correct option, in the form "Answer: X".<|im_end|>
<|im_start|>assistant
```
In the transfer arm the puzzle (everything up to and including the clues) is the prefill span; B runs the question,
options and instruction. **Scoring** is the reasoning-on scoring of the long-QA section below (sampled at temperature
0.6 / top-p 0.95 / top-k 20, one sample, outcome classes correct / wrong / unparseable / looped / out_of_budget), with a
**8,192-token** budget and letters A–J accepted.

## Long QA, reasoning off

All are multiple choice over a long document, in the **lettered** format (cache name `<bench>_abcd`):
document → question → options listed as `A. …` lines → `Answer:`. Still **no generation, no chat template**; the
model always picks one of the letters. Each document carries several questions; all questions of a document share
one context prefill (the document's KV cache is computed once and reused).

### Eval set (canonical)

| benchmark | benchmark id | eval set | why |
|---|---|---|---|
| QuALITY | `quality_d50q10` | **50 documents × 10 questions = 500** | twice the independent documents of the old selection at the same question count; every document weighs the same |
| ContractNLI | `contractnli_d50q10` | **50 documents × 10 questions = 500** | same |
| BAMBOO PaperQA-16k | `bamboo_paperqa_16k` | **all 84 questions** (22 papers) | only 84 clean rows exist, 1–5 per paper |
| LongHealth | `longhealth_test` | **the 10 TEST patients' 200 questions** of one fixed patient split (8 train / 2 val / 10 test; patients ordered by sha256 of `"longhealth-split-v1\0" + patient_id`; `kvt/benchmarks/longhealth.py` `patient_split`): **test** = patient_01, 03, 04, 09, 11, 13, 15, 16, 19, 20; **train** = patient_02, 05, 07, 08, 10, 12, 17, 18; **val** = patient_06, 14 | no native split exists; the train/val patients are reserved for task-specific training (`longhealth` = all 400, used by older runs). Same rows/ids/selection namespace as `longhealth`, filtered to the test patients; question-only floor `longhealth_test_qonly` |
| LongBench v2 ≤28k | `longbench2_28k` | **all 97 questions** (96 documents) | only 97 of 503 questions fit the 28k-token cap |

**Document length rule (all eval and training data):** every document a model reads is ≤ 32,768 Qwen3 tokens and is
never truncated.

**50 × 10 selection** (`with_doc_sampling` → `_sampled_documents` in `kvt/benchmarks/spec.py`; registered in
`kvt/benchmarks/doc_sampled.py`): documents are ordered by a hash of (namespace, document); documents with fewer than
10 questions are skipped (none are: QuALITY has 13–20 per article, ContractNLI 17 per contract); the first 50 are kept,
and from each the first 10 questions in the hash (selection-key) order. Rows come document by document. A smaller
`--examples N` takes a prefix (whole documents first).

**Old selection (week 0 only).** The results copied from RunPod to `~/orcd/pool/onetriangle_week0/` used the plain ids
`quality` / `contractnli`: whole documents in the same hash order, all their questions, until 500 questions
(QuALITY 28 articles × 13–20, ContractNLI 29 contracts × 7–34). The canonical sets start with the same documents, so
280 (QuALITY) / 287 (ContractNLI) of the 500 canonical questions are also in the old sets; the old ids stay
registered so those results remain readable. Do not compare old-selection and canonical numbers directly.
The week-0 ContractNLI prompt also differs: its question line read "…is the hypothesis true? Answer Yes, No, or Not
mentioned." before the lettered options. The canonical question drops that sentence (`contractnli.tail_options_only`),
so the answer format is stated once: by the `Answer:` cue (reasoning off) or by the answer-with-the-letter
instruction (reasoning on).

**No length filter.** Documents are not filtered to fit a context window: every document in the sampled split is
eligible, and all eval documents fit the 32k window as they are (longest: 12,182 tokens). The only guard is a 100k-character
cap on QuALITY articles, which no eval article reaches. BAMBOO's `16k` file is length-bounded by its authors
(4k–16k-token papers); our only BAMBOO filter is dropping malformed rows.

| benchmark | what it tests | example question | original dataset (train / val / test: questions / documents) | sampled from | eval set: questions (docs) | options | document length (Qwen3 tokens, eval docs: min / median / max) | questions per document (full split: min / median / max) |
|---|---|---|---|---|---|---|---|---|
| **QuALITY** (`quality_d50q10`, `tasksource/QuALITY`; Pang et al., NAACL 2022) | reading comprehension of long fiction and articles (mostly Project Gutenberg sci-fi short stories); questions written by annotators who read the whole text, many not answerable by skimming | What path did the ship Cleopatra take during the story?<br>**Answer: A.** Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space | 2,523 questions / 150 articles · 2,086 / 115 · none in this mirror (original test labels hidden) | validation | 500 (50 × 10) | 4 (chance .25) | 2,412 / 6,655 / 8,204 | 13 / 18 / 20 |
| **ContractNLI** (`contractnli_d50q10`, `kiddothe2b/contract-nli` config `contractnli_b`; Koreeda & Manning, EMNLP Findings 2021) | document-level NLI over real NDAs from SEC EDGAR: the same 17 lawyer-written hypotheses per contract, each entailed / contradicted / not mentioned | Hypothesis: *Receiving Party may share some Confidential Information with some third-parties (including consultants, agents and professional advisors).* Question: According to the contract, is the hypothesis true?<br>**Answer: B.** Yes | 7,191 pairs / 423 contracts · 1,037 / 61 · 2,091 / 122 | test | 500 (50 × 10) | 3: `No` / `Yes` / `Not mentioned` (chance .33; labels imbalanced, test split 46% Yes / 43% Not mentioned / 11% No) | 333 / 1,915 / 7,809 | 17 / 17 / 34 (always the same 17 hypotheses; 34 = a contract whose text appears twice in the split) |
| **BAMBOO PaperQA-16k** (`bamboo_paperqa_16k`, GitHub `RUCAIBox/BAMBOO`, not on the HF Hub; Dong et al., LREC-COLING 2024) | human-written questions about NLP research papers, from the BAMBOO long-context suite (its QA task; the suite also has MeetingQA, hallucination detection, sorting, prediction and code tasks) | How do models trained on a combination of synthetic and curated data perform compared to other models in Icelandic error correction task?<br>**Answer: B.** Perform well | **no train/val/test**: one 100-row file per task × length (`paperqa_16k.jsonl`: 100 questions on papers of 4k–16k tokens); 84 questions / 22 papers survive cleaning (exactly 4 options and one A–D answer) | the whole cleaned file | 84 (22), all of it | 4 (chance .25) | 5,500 / 6,600 / 12,182 | 1 / 4 / 5 (one paper has a single question) |
| **LongHealth** (`longhealth_test`, `HaimingW/ptb-longhealth` mirror rev 87527ac6, test split; Adams et al., 2024) | clinical reading comprehension over long fictional patient records (discharge letters, lab tables, reports); the prefill span is a fixed instruction header + the patient's whole record, identical for all of that patient's questions | After the detection of Aspergillus, for how long was Mr. Carter recommended to continue antifungal therapy?<br>**Answer: B.** 4-6 weeks | **test only**: 400 questions / 20 patients (no native train or validation split) | canonical `longhealth_test`: the 10 TEST patients of the fixed patient split (eval-set table above); the 8 train + 2 val patients are task-training data | `longhealth_test`: 200 (10), all of it (old `longhealth`: 400 (20)) | 5 (chance .20; `longhealth_test` answers A–E = 31/55/56/33/25, majority .28; all 400: 57/103/120/74/46, majority .30) | `longhealth_test`: 10,366 / 12,216 / 13,103 (all 20: 10,033 / 11,584 / 13,224) | 20 / 20 / 20 |
| **LongBench v2 ≤28k** (`longbench2_28k`, `THUDM/LongBench-v2` rev 2b48e494; Bai et al., 2024) | hard 4-option questions over long real documents (single- and multi-document QA, agent/dialogue history, user guides, tables, code); human experts 54%, best frontier model 63%. Kept: every question whose **whole** prefill span (all documents of a multi-document item are one concatenated context) is ≤ 28,000 Qwen3 tokens, so nothing is truncated in the 32k window. 11 sub-domains: Academic 32, Legal 17, Multi-news 12, Governmental 11, Agent history 8, User guide 5, Financial 5, Literary 4, other 3; difficulty easy 34 / hard 63 (all in LongBench's "short" bucket) | Which of the following is true about the tasks that Beijing Municipal Government plans to do? (Governmental)<br>**Answer: A.** The Beijing Municipal Government will focus on working in eleven primary areas, including economy, technology, … | **no train/val/test**: one `train` file of 503 questions / 446 distinct documents | the whole length-filtered set | 97 (96), all of it | 4 (chance .25; answers A/B/C/D = 16/21/34/26, majority .35) | 9,978 / 19,149 / 27,465 | 1 / 1 / 2 |

LongHealth's prefill span opens with: "You are a medical expert assistant analyzing clinical documents. Read the patient case carefully and answer the multiple-choice question by selecting exactly one option (A, B, C, D, or E)." followed by the record; the tail is "Question: … / A. … E. / Answer:" like the others.

**Examples, exactly as fed to the model** (row 1 of each eval set; `…` = document text cut here for display, ✔ = gold).
The document goes first, then the question, options and cue:

QuALITY (this story has 19 questions; the eval uses 10):
```
THE STARBUSTERS
By ALFRED COPPEL, JR.
A bunch of kids in bright new uniforms,
 …
 close at hand to probe. Anthropoid inquisitiveness prevailed.


Question: What path did the ship Cleopatra take during the story?
A. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space            ✔
B. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Mars
C. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space - 40 Eridani C II
D. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Tethys
Answer:
```

ContractNLI (this contract has 17 hypotheses; the eval uses 10):
```
Contract:
Exhibit (d)(3)
CONFIDENTIALITY, NON-DISCLOSURE AND NON-SOLICITATION AGREEMENT
This Confidentiality & Non-Disclosure Agreement (“Agreement”) is made and entered into as of May 1, 2013 …
 …
Title: Executive Vice President and Chief Financial
Officer Title: Chief Financial Officer


Hypothesis: Receiving Party may share some Confidential Information with some third-parties (including consultants, agents and professional advisors).
Question: According to the contract, is the hypothesis true?
A. No
B. Yes            ✔
C. Not mentioned
Answer:
```

BAMBOO PaperQA-16k (this paper has 3 questions, all used):
```
Paper:
Introduction
Spelling mistakes due to typos and rushed writing, nonstandard punctuation and spelling, and grammatical and stylistic issues are common to almost everyone who writes any kind of text. …
 …
l way of capturing a wide range of errors is to train on a combination of synthetic and curated data, particularly when the curated data is limited.

Question: How do models trained on a combination of synthetic and curated data perform compared to other models in Icelandic error correction task?
A. Perform the best
B. Perform well            ✔
C. Perform average
D. Perform poorly
Answer:
```
(The `✔` marks are for this doc only; they are not in the prompt. QuALITY articles longer than 100k characters
would be cut to their head as an overflow guard; none in the eval set are.)

### How the logits are scored

| step | what happens |
|---|---|
| 1. prompt | Run the document once (its KV cache is reused for all of the document's questions), then the question + options + `Answer:` on top; keep the logits at the last token (`:`). |
| 2. options | The scored continuations are the single tokens ` A`, ` B`, ` C`(, ` D`). Each option is one token, so its score is just `−log p(letter)` from those last-token logits. |
| 3. prediction | `argmin` of the scores = the letter with the highest next-token probability. `correct = (predicted == label)`. |
| 4. diagnostic | `option_mass` = total probability on the option letters (how much of the next-token distribution lands on a valid answer at all; want ≈ 1). Not used for the prediction. |

## Long QA, reasoning on

The long-QA benchmarks with Qwen3 thinking on: the model writes a reasoning trace and then an answer, and the
answer is **parsed from the generated text**. Defined in `kvt/reason_benches.py`, run with `python -m kvt.reason`.

| benchmark id | questions | difference from reasoning off |
|---|---|---|
| `quality_d50q10_think` | the same 500 questions (same ids and gold) as `quality_d50q10` | chat template + think-then-answer instruction; generated answer |
| `contractnli_d50q10_think` | the same 500 as `contractnli_d50q10` | chat template + think-then-answer instruction; generated answer |
| `bamboo_paperqa_16k_think` | the same 84 as `bamboo_paperqa_16k` | chat template + think-then-answer instruction; generated answer |
| `longhealth_test_think` | the same 200 as `longhealth_test` (10 test patients) | chat template + think-then-answer instruction; generated answer |
| `longbench2_28k_think` | the same 97 as `longbench2_28k` (96 documents) | chat template + think-then-answer instruction; generated answer |

All five load ALL rows of their eval (500 / 500 / 84 / 200 / 97; `_letters_think_items` asks for 500 ≥ every set).
(`longhealth_think` = all 400 questions with a shorter instruction line, older runs only.)

**Task-specific training items** (`kvt/taskdata.py`, 2026-10-14 sweep §3.2): per benchmark, training + val items in
exactly this thinking-on format (built through the same `build_row` + `letters_think_item` code), on documents disjoint
from the eval's (full-text and 2000-character-prefix keys), every document ≤ 32,768 tokens (counted on A's prefill span),
never truncated; val = 10% of the items (4–100) chosen by document (LongHealth: the 2 val patients); train order =
seed-0 shuffle, capped at 1,280. Pools: `zebralogic_train`; QuALITY train + validation articles minus the 50
`quality_d50q10` articles; ContractNLI `contractnli_b` train + validation contracts minus any whose text is a test
contract (question in the `contractnli_d50q10` format); LongHealth train/val patients; BAMBOO `paperqa_4k` (no paper of
the 16k eval); LongBench v2 questions outside `longbench2_28k` with context ≤ 32,768 tokens. Registered as
`<bench>_task_train` / `<bench>_task_val` (`python -m kvt.taskdata stats` prints the counts).

| task bench (eval) | pool items / docs | train items (used ≤ 1,280) / docs / prefill tokens | val items / docs | max doc tokens | passes per item at 1,280 |
|---|---|---|---|---|---|
| `zebralogic` (`zebralogic`) | 517 / 517 | 465 (465) / 465 / 0.150M | 52 / 52 | 767 | 2.75 |
| `quality` (`quality_d50q10_think`) | 3,705 / 215 | 3,606 (1,280) / 209 / 1.199M | 99 / 6 | 8,448 | 1.00 |
| `contractnli` (`contractnli_d50q10_think`) | 8,211 / 483 | 8,126 (1,280) / 478 / 1.034M | 85 / 5 | 11,537 | 1.00 |
| `longhealth` (`longhealth_test_think`) | 200 / 10 | 160 (160) / 8 / 0.092M | 40 / 2 (patient_06, 14) | 13,227 | 8.00 |
| `bamboo` (`bamboo_paperqa_16k_think`) | 74 / 25 | 67 (67) / 22 / 0.066M | 7 / 3 | 3,783 | 19.1 |
| `longbench2` (`longbench2_28k_think`) | 19 / 19 | 15 (15) / 15 / 0.452M | 4 / 4 | 31,759 | 85.3 |

(Built 2026-10-14 to `$HF_HOME/kvt-raw/taskdata/<bench>-v1.json`. ContractNLI: 1 train/validation contract dropped
because its text is a test contract; QuALITY: the 50 eval articles dropped; LongBench v2: 103 non-eval questions
dropped for a context > 32,768 tokens; every pool has 0 documents overlapping its eval.)

**Question order.** Items are interleaved round-robin across documents (question 1 of every document, then question 2
of every document, …), so a quick run on the first N items covers min(N, #docs) documents. For example, the first 100
QuALITY items are 2 questions on each of the 50 documents.

**Prompt, exactly as fed to the model** (Qwen3 chat template, thinking on; QuALITY row 1, document cut for display):
```
<|im_start|>user
THE STARBUSTERS
By ALFRED COPPEL, JR.
 …
 close at hand to probe. Anthropoid inquisitiveness prevailed.

Question: What path did the ship Cleopatra take during the story?
A. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space
B. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Mars
C. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space - 40 Eridani C II
D. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Tethys

Think it through, then answer with the letter of the correct option, in the form "Answer: X".<|im_end|>
<|im_start|>assistant
```
The model continues with `<think> … </think>` and then its visible answer. Compared with reasoning off: the
`Answer:` cue is replaced by the instruction line, the document and question sit in a user turn, and the document is
stripped of surrounding whitespace and followed by one blank line. ContractNLI and BAMBOO are built the same way
from their reasoning-off prompts (`Contract:` / `Paper:` header, hypothesis/question, lettered options, instruction).

### How it is scored

| step | what happens |
|---|---|
| 1. generate | Sampled decoding with Qwen3's recommended thinking settings: temperature 0.6, top-p 0.95, top-k 20, fixed seed; **one sample per question**. Budget: **4096 new tokens** (thinking and answer together). Stops at `<\|im_end\|>` / `<\|endoftext\|>`. Every 256 tokens the output is checked for a loop (its tail is one 4–256-token block repeated ≥ 3 times); a looping row is stopped early. |
| 2. answer text | Take the text after the **last** `</think>` (the whole text if thinking never closed), with special tokens removed. |
| 3. parse | The **last** match of `Answer:\s*\**\s*\(?([A-J])\b` (case-insensitive), so `Answer: B`, `**Answer:** B`, `Answer: (B)` all parse to `B`. If none, fall back to the last `\boxed{…}` whose content starts with a letter (`\boxed{B}`, `\boxed{\text{B}}`). Otherwise there is no answer. |
| 4. outcome | Each question gets exactly one outcome (table below). |
| 5. accuracy | `correct` = outcome `correct`; accuracy = `correct` / all questions. Loops, out-of-budget and unparseable answers all count as wrong. |

| outcome | meaning |
|---|---|
| `correct` | finished, an answer was parsed, and it equals the gold letter |
| `wrong` | finished, an answer was parsed, and it is a different letter |
| `unparseable` | finished, but no `Answer: X` or `\boxed{X}` was found |
| `looped` | stopped early because the output repeats one block ≥ 3 times |
| `out_of_budget` | used all 4096 tokens without a stop token |

Differences from reasoning off that matter when comparing the two: the answer is **sampled** (a rerun with another
seed differs; reasoning off is deterministic), a question can be lost without a wrong answer (`looped`,
`out_of_budget`, `unparseable`), and the prompt format changes (chat template + instruction) along with thinking.

**ContractNLI, reasoning off vs on.** Both use the same question and options; only the last line differs:
```
Hypothesis: Receiving Party may share some Confidential Information with some third-parties (including consultants, agents and professional advisors).
Question: According to the contract, is the hypothesis true?
A. No
B. Yes
C. Not mentioned
Answer:                                       <- reasoning off (then the letter logits are compared)

Think it through, then answer with the letter of the correct option, in the form "Answer: X".   <- reasoning on
```
