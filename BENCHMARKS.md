# Benchmarks (kvt)

## Canonical eval format (lily-merge 2026-10-23)

* **fair-evals is the canonical eval format** (user decision 3): the section right below is the protocol of every
  current and future result; suite `screen8` = `screen6` (ARC, QuALITY, LongBench v2, DevEval, MATH-500, ZebraLogic
  thinking on) + RULER + MRCR. Everything further down that describes length filters, Qwen3-token item limits or the
  `*_28k` / `*_16k` item sets is the **legacy** format: its results are read under the tag `legacy-evals-v1`
  (`lily` before the merge) and never compared with canonical results.
* **Every result key changed on the merge** (`[items] filter_tokenizer` removed, docs/MIGRATION.md): old result files
  stay on disk; canonical evals rerun.
* **No common tokenizer**: no item set depends on a tokenizer; every window and length is counted in each model's
  own tokenizer and chat format (`kvt/evals/lengths.py`); a generated eval set (RULER in the Mistral tokenizer,
  `ruler_mistral`) runs only on pairs with that tokenizer (`configs/data_tokenizers.toml`, plan-time guard).
* **MRCR is a real multi-turn chat** (decision 6d, lily-merge track B; loader v2, re-keyed MRCR): every message
  before the final ask is a real prior turn in the decoding model's own chat template (each template's own rules:
  Mistral merges the two opening user messages, Qwen3.5 / 3.8 strip contents, ...), the mapped piece = the opener and
  every prior turn with its markers, the ask = a new native user turn; qonly = the ask alone; an API backend receives
  the real messages (`kvt.models.chat.conversation_ids`, `kvt.evals.protocol`).
* **LoCoMo** (user 2026-10-24; eval `locomo`, suite `longchat` = MRCR + LoCoMo; decision log D42): the LoCoMo QA set
  (snap-research/locomo @ 3eb6f2c5, data pin `eval-locomo-v1`: 10 conversations of 19-32 sessions, 1,986 QA:
  282 multi-hop, 321 temporal, 96 open-domain, 841 single-hop, 446 adversarial) as a real multi-turn chat: every
  dialogue turn a prior chat turn in the decoding model's own template (the conversation's first speaker = user, the
  other = assistant; a session's first turn opens with `[<date_time>] `, a shared photo is its BLIP caption
  ` [shares a photo: ...]`), the question a new native user turn in the official `QA_PROMPT` with the official
  category additions; scorer `locomo` = the official post-processing + per-category F1; budget 50; thinking off. Every
  item fits a 32k Qwen3 window (conversations 13.7k-26.4k Qwen3 tokens). LoCoMo is never training data (decontaminated
  like MRCR).
* **DevEval v2** (lily-merge track C, decision 5; loader v2, re-keyed DevEval): the same selection (scorable items,
  repositories in hash order, <= 10 per repository, 500 items) with NO length rule, built by
  `python -m kvt.evals.benches.deveval_build --out-pin eval-deveval-v2` (data pin `eval-deveval-v2`,
  `deveval-eval-v2.json`). Against v1: `peewee.sort_models` (dropped by v1's 28k Qwen3 rule) is in, and
  `playhouse.signals.Signal.disconnect` (peewee's 10th item in hash order) is out; the other 499 items are byte-equal.
* Dropped: the synthetic FineWeb needle evals (`needle2s` / `needle2c`) and the FineWeb rows reserved as their
  haystacks (user, 2026-10-23); RULER / MRCR are the long-context retrieval measures.

## Eval item sets and context windows (fair-evals, 2026-10-22; supersedes every length rule below)

* **No eval set is filtered by length.** Each eval is its benchmark's items as published (the sampling below that is
  not about length stays: QuALITY / ContractNLI 50 documents x 10 questions, LongHealth's 10 test patients, DevEval's
  scorable items, BCB's library split, ZebraLogic one question per puzzle). Changed: **LongBench v2** = all 503
  questions (bench `longbench2`; was `longbench2_28k`, 97 questions <= 28k Qwen3 tokens); **QMSum** = all 281 test
  queries / 35 meetings (was 274 / 34 <= 28k); **ZebraLogic** = every grid size 2x2 ... 6x6, 991 puzzles (was 474 of 12
  "Medium + Large" sizes). Their old task pools are eval items now, so ZebraLogic and LongBench v2 have no task maps /
  task controls. DevEval: v2 (lily-merge track C) drops the 28k rule of v1's frozen file (which had dropped one
  scorable item, `peewee.sort_models`): see above.
* **Tokenizers**: never a common default (Qwen) tokenizer; every count uses the pair's own tokenizer and chat format.
  Training-data issues and their fix status: `docs/TOKENIZER_ISSUES.md`.
* **Windows** (`kvt/evals/lengths.py`): an item needs `prompt + the eval's largest decode` tokens (generate: the retry
  budget, never clipped; choice: the longest option), counted with the decoding model's tokenizer and chat format. A
  model's window = its `ModelSpec.context_max` (native windows, no YaRN; `globals runner.eval_window` can cap it, default
  none), so windows are pair-dependent (Qwen3 32k; Mistral, Qwen3.5 262k; GLM-5.3 1M); a pair's = the smaller of its two
  models'. Each eval step is sized for the longest item it runs (`kvt/pipeline/dag.py` `_Builder.eval_tokens`); on a pod
  too small for the longest items they stay pending (the plan warns how many). Training stays at 32k (the
  Qwen3 window the recipes were set on), so longer items measure how a map generalises beyond its training length. An
  arm runs only the items that fit; the others are **beyond the window**: never truncated, never run, never scored.
* **Plots** (`kvt/analysis/plot.py`): every bar averages the target items that fit every plotted pair's window, and each
  eval's label says how many were beyond it (`of 503: 387 beyond 32k window`). `<plot>-by-length[-<pair>].png` = one
  figure per pair: score against prefill length (powers of two), one colour per eval (solid map, dashed receiver
  native, dotted source native), the beyond-window region shaded and the map's training length marked. `[[plots]]`
  entries can set `max_prefill = L` (items with context <= L tokens) and `common = true` (every bar on the items every
  arm has) for cross-pair comparisons on identical items.
* LongBench v2's screen runs all 503 items (`screen_all`): at a 32k window 116 fit for Qwen3 (111 for the Qwen3.5
  tokenizer; thinking on: 74 / 70); every one of the old 97 is among them with the identical prompt. QMSum: 274 of 281 fit with
  thinking off, 260 with thinking on.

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
| LongBench v2 | `longbench2` | **all 503 questions** (446 documents; v1 `longbench2_28k` kept the 97 <= 28k tokens) | the items beyond a pair's window are counted, not run (top of this file) |

**Document length rule:** a document is never truncated. Eval items longer than a pair's window are beyond it (top of
this file); training documents (stage 1 / stage 2) have their own length settings.

**50 × 10 selection** (`with_doc_sampling` → `_sampled_documents` in `kvt/benchmarks/spec.py`; registered in
`kvt/benchmarks/doc_sampled.py`): documents are ordered by a hash of (namespace, document); documents with fewer than
10 questions are skipped (none are: QuALITY has 13–20 per article, ContractNLI 17 per contract); the first 50 are kept,
and from each the first 10 questions in the hash (selection-key) order. Rows come document by document. A smaller
`--examples N` takes a prefix (whole documents first).

**Old selection (week 0 only).** The week-0 results (archived; not on this VM) used the plain ids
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

## Generation, reasoning off: code (DevEval) and summarization (QMSum)

These test whether the decoding model can USE the transferred context to *write* something correct, not just pick an
option. Both split cleanly into **context** (prefilled by the small model; the only part that is transferred) and
**question** (read natively by the big model, which then generates). Thinking off (Qwen3 chat template with the empty
think block). Sweep spec: `instructions/1014_code_summ.md`.

| benchmark | what it tests | context (prefilled, transferred) | question (big model, native) | output and score | eval set (canonical) | clusters |
|---|---|---|---|---|---|---|
| **DevEval** (`deveval`; data `seketeam/DevEval` GitHub `data.tar.gz` + `LJ0815/DevEval` HF `Source_Code.tar.gz`; Li et al., 2024; CC-BY-4.0 per HF tag) | repository-level code generation: write the body of a real function from 115 PyPI repositories, given the code above it in its file | the target's file above the target function, fenced as Python | "Please complete the `<f>` function based on the code above." + the signature and docstring (requirement) + "Completed code:" | the function body (taken from the reply's code block; signature/docstring dropped), inserted at the reference position; **pass@1** = all of the item's own repository tests pass (DevEval `pass_k.py`, `python setup.py pytest`) | **scorable** items only (the reference body passes its tests in our harness; the set is computed once and frozen), context ≤ 28,000 tokens; repositories in a fixed hash order, **at most 10 items per repository**, until 500 items | repositories |
| **QMSum** (`qmsum`; original release `Yale-LILY/QMSum` GitHub, commit `83d7768c`, `data/ALL/{train,val,test}`; Zhong et al., 2021; MIT) | query-focused meeting summarization (product, academic and parliamentary meetings) | the meeting transcript (`speaker: utterance` lines) | "Answer the following query about the meeting above in about 80 words." + `Query: <query>` | a ~80-word answer; **key-fact recall**: key facts extracted once from the reference answer by Gemini 2.5 Flash (OpenRouter, temperature 0) and frozen; the judge marks which facts the answer states; per-item recall = supported / total, averaged | all **test** queries whose transcript ≤ 28,000 tokens: **274 of 281, 34 of 35 meetings** (one test meeting is 33.8k tokens) | meetings |

**Item selection.** DevEval: first restrict to scorable items (gold check, below), then the length rule, then at most 10
items per repository; no other filter. QMSum: the length rule only. Length rule (eval AND training): the prefill span
(chat header + context) ≤ 28,000 tokens, never truncated (room for the question and the output inside 32k). QMSum
transcripts are kept verbatim (`speaker: content` lines, markup such as `{disfmarker}` included); item ids are
positional (`<meeting file>#g<i>` / `#s<i>`), since one test meeting repeats a query text.

**DevEval gold check (scorability).** Every item's reference body is run through its own tests once in our harness
(`tools/gen_pilot.py gold`); items whose reference fails (Error / OOM / TimeOut after one low-parallelism retry) are
unscorable and excluded from eval AND training. Harness facts (verified 2026-10-14):
- Python 3.9 environment with DevEval's pins: `pytest==7.4.0`, `pytest-runner==6.0.0`, `setuptools==68.0.0` (newer
  setuptools lacks `pkg_resources`), **`pip==23.3`** (`setup.py pytest` fetches each repo's `install_requires` as
  eggs on its first run: needs pip and network), plus `requirement.txt`.
- On LOCAL disk: `/dev/shm` on RunPod is mounted noexec (compiled extensions fail) and `/workspace` (geesefs) is too slow
  for the per-item file swaps.
- Items of one repository must run sequentially (the harness swaps the file in place); repositories can run in parallel.
  Under heavy parallel load (48 repos at once) ~20% of items time out at DevEval's 60 s limit, so re-run TimeOut items
  once with ≤ 8 repos at a time.

**Scoring details.**
- DevEval: extract the reply's longest fenced code block (` ```python ` / ` ```py ` / ` ```python3 ` / bare), else the
  whole reply; if it defines the target function, keep its body without the docstring, else treat the block as the
  body (`tools/gen_pilot.py extract_body`). Report no-block / unparseable / empty completions and out-of-budget
  generations separately (they score 0).
- QMSum judge: a reply with no parsable list (or truncated) is MISSING and retried, never scored as 0; key facts are
  extracted once per eval reference (2–8 each) and frozen with the model id, reasoning setting and prompt hash.
- QMSum: also report ROUGE-L (`rouge-score`, stemmed) and mean answer length in words. ROUGE barely separates model sizes
  on QMSum (published LongBench ROUGE-L for very different models sits around .20–.25), so key-fact recall is the
  primary score. Answer length is held by the instruction; report it per arm, since longer answers cover more facts.

**Pilot (2026-10-14, 1.7B and 8B natives, thinking off, greedy; 20 items each; not the canonical sets).**

| arm | DevEval pass@1 (20 items, 18 repos; first 20 scorable in hash order) | QMSum key-fact recall (20 SCROLLS validation items; Gemini 2.5 Flash judge) | QMSum ROUGE-L |
|---|---|---|---|
| 1.7B (with context) | .25 | .27 | .200 |
| 8B (with context) | .45 | .38 | .216 |
| 8B without context (question only) | .15 | .00 | .172 |
| Gemini 2.5 Flash, same prompt (reference) | — | .50 | — |

8B − 1.7B: DevEval +.20 [−.05, +.46] (repo-clustered), QMSum +.13 [+.00, +.26]. Both need the context (the 8B
without it drops to .15 / .00). Pilot code and outputs: `tools/gen_pilot.py`, `/workspace/lambda_OT/pilot_gen_1014/`.

**Task-training data** (task-specific maps; disjoint from the eval set):
- DevEval: every scorable, length-fitting item of the repositories NOT used by the eval (an eval repository's leftover
  items are used nowhere); val = 10% of items (4–100), chosen by repository.
- QMSum: every length-fitting query of the release's train and val meetings (≈ 1,230 + 259; no meeting is shared with
  test); our val = 10% (4–100) of that pool, chosen by meeting.
- Targets for task-specific maps: the 8B's own thinking-off responses to these items (truncated responses kept), see
  `instructions/1014_code_summ.md` §3.

**QMSum data build (2026-10-15; `kvt/gen_qmsum.py`, `python -m kvt.gen_qmsum stats`, `python -m kvt.taskdata stats
qmsum`).** Release commit `83d7768c`, 232 meeting files pinned by a files digest (`97041251…`); prefill span counted
with the Qwen3 tokenizer (chat header + transcript + blank line).
- Eval (`qmsum`): **274 queries (36 general, 238 specific) on 34 meetings**, clusters = meetings; prefill span per item
  min / median / max 3,812 / 11,703 / 26,939 tokens. Excluded by the length rule: test meeting `Bmr006` (33,788 tokens,
  7 queries). Item order = sha256("qmsum-v1\0" + id); one test meeting asks a query text twice (positional ids keep both).
- Task pool (`qmsum_task_{train,val}`): 1,529 candidate queries of the 197 train + val meetings; 6 meetings over 28,000
  tokens dropped (`Bmr003` 35,703, `Buw001` 30,015, `covid_1` 31,087, `Bmr016` 29,265, `Bed015` 30,380, `covid_2`
  30,283), one repeated query on a meeting deduplicated, no eval-overlap meeting: **1,488 queries on 191 meetings
  (2.40M tokens)**. Val (by meeting) = **100 queries / 13 meetings** (170k tokens); train = **1,388 queries / 178
  meetings** (2.23M tokens; meeting length min / median / p90 / max 1,540 / 11,615 / 21,015 / 27,868), of which the
  first 1,280 in the seeded order are used (all 178 meetings; 1.00 pass per item at the 1,280-view cap).
- Task-map stage 1 = the 178 train meetings (stride 1, all within the 6,553,600-token cap); ridge k-selection = the 13
  val meetings. Targets = the 8B's responses at max_new 512 (`--max-new 512 --batch auto --seed 0`, no retry), T = 512.

**DevEval data build (2026-10-15; `kvt/gen_deveval.py`, `python -m kvt.gen_deveval stats`, `python -m kvt.taskdata stats
deveval`).** GitHub `seketeam/DevEval` @ `c1653455e0a1`, HF `LJ0815/DevEval` @ `16ff740d87f5` (sha256 of every file in
`$HF_HOME/kvt-raw/deveval/manifest.json`); harness on local disk (`/root/deveval`, Python 3.9 venv `/root/deveval-venv`,
`bash tools/deveval_harness.sh`).
- Harness environment: **dependency time pin** -- DevEval pins only its direct requirements and each repository's
  `setup.py pytest` fetches its `install_requires` as eggs, which pip would resolve to today's releases (2025-26
  releases break the 2024 harness). Every unpinned package is bounded ABOVE (`pkg<=v`, not `==`: exact pins broke
  repositories with their own ranges) by its newest release uploaded before the Source_Code upload (2024-06-20):
  `constraints-2024-06-20.txt` (535 packages, sha256 `f31ca6a5…`), `PIP_CONSTRAINT` for the venv and every egg fetch,
  read from the harness's local copy. Exceptions (`UNPINNED_EGG_REPOS`, chosen once on this gold check: pinned, their
  own ranges resolve to versions without py3.9 wheels or conflict; unpinned, their references pass): zulip-term,
  arctic-latest, bentoml, datasets, pandas-profiling, ydata-profiling, sacred, pycorrector, threatingestor. NLTK
  `punkt` (sumy's tests need it) from `nltk/nltk_data` at a pinned commit (`5db857e6`), `NLTK_DATA=<harness>/nltk_data`.
- Gold check (16 repos in parallel, TimeOut re-run once at 8): **1,672 / 1,825 scorable** (reference `Pass`); failure
  kinds Error 148, TimeOut 5 (19 TimeOuts re-run, 13 passed); 5 repositories have no scorable item (mongo-doc-manager,
  djangorestframework-simplejwt, pyramid, cupy, trailscraper). Frozen `deveval_scorable.json`, sha256 `4680a631…`.
- Length rule: 1 scorable item over 28,000 tokens (`peewee.sort_models`).
- Eval (`deveval`, `deveval-eval-v1.json`, sha256 `b0f7be2d…`): **500 items on 76 repositories** (37 repositories give
  the full 10 items; 9 give 1); prefill span per item min / p25 / median / p75 / p90 / max 8 / 339 / 914 / 2,278 /
  4,840 / 15,521 tokens (mean 1,803). The other 651 scorable items of the eval repositories are used nowhere.
- Task pool (`deveval_task_{train,val}`, task file sha256 `8881ecf0…`): the 34 remaining repositories, **520 items**
  (one context each; 1.59M tokens; context min / median / max 14 / 1,580 / 21,356 tokens). Val (by repository) = **66
  items / 2 repositories** (IMAPClient, datasette); train = **454 items / 32 repositories**, all used (2.82 passes per
  item at the 1,280-view cap).
- Task-map stage 1 = per file its longest train-item context: **209 files, 471,331 tokens** (stride 1, far below the
  6,553,600-token cap); ridge k-selection = 12 val-repository files (41,190 tokens). Targets = the 8B's responses at
  max_new 1,024 (`--max-new 1024 --batch auto --seed 0`, no retry), T = 1,024.

**Code with reasoning ON (1017): `deveval_think`, `bcb_think`.** The SAME items as `deveval` / `bcb` (ids, context,
question, meta, clusters = repositories / library groups; 500 eval items each), only the Qwen3 thinking template (no
empty think block, sampling 0.6 / 0.95 / 20) at the thinking benches' budget (registered max_new 4,096; runs
`--retry-oob-from 4096 --max-new 8192`). Score = the SAME scorers and scorer keys (`python -m kvt.gen_deveval score`
under `$KVT_DEVEVAL_SCORER_VERSION`; `python -m kvt.gen_bcb score`) applied to ONLY the text after `</think>`
(`kvt.reason.think_answer`; the scorers read `settings.bench` from the result header); a generation that never closes
`</think>` has no answer: fail (DevEval kind `unparseable`, BCB `no_code`, score row `think_closed: false`). Plug-ins
`kvt.gen_deveval_think` / `kvt.gen_bcb_think` (tools/gen_analyze.py); CPU test `tests/kvt/test_code_think.py`.

## 8B→32B suite (2026-10-14)

A separate, small suite for the **8B→32B** pair: the benchmarks above leave 8B→32B no headroom
(`reports/1014_8b32b_headroom_and_benchmarks.md`). Exactly three benchmarks; natives first, maps only for those that
pass the native gate. Sweep spec (eval sets, regimes, budgets, batch sizes, gate, pilot, map recipe):
**`instructions/1014_8b32b_suite.md`**.

| benchmark | what it adds | regimes (ids) | eval set | clusters |
|---|---|---|---|---|
| **GSM-Infinite medium 16k** | multi-step arithmetic **over** a ~9k-token context of distractor equations (the answer must be computed, not looked up) | on: `gsminf16k_op<N>` (N\* chosen by the pilot from 8 / 12 / 16 / 20) | first 400 items of op level N\* (400 problems) | problems (= items) |
| **LogiQA 2.0** | 4-option logical reasoning over a short passage (Qwen3 report MLogiQA 8B→32B: +11.5 off / +7.3 on) | off: `logiqa2` (letters), floor `logiqa2_qonly`; on: `logiqa2_think` | 500 test passages × 1 question | passages (= items) |
| **LongBench v2 ≤28k** | hard real long-document QA at 10–28k tokens (the only 1013 benchmark with an unresolved 8B→32B gap: +.07 [−.04, +.18] thinking on) | off: `longbench2_28k`; on: `longbench2_28k_think` | all 97 (96 documents), as defined above | documents |

Not in this suite: HellaSwag / PIQA / ARC, NeedleBench, and the other long-QA benchmarks (they remain the 1.7B→8B suite).

**32B and thinking off.** With the raw `Answer:` cue the 32B puts only 6–51% of its next-token probability on the option
letters (8B 73–96%; report 1014 §1.2), and its thinking-off LongBench v2 score (.42) is below its thinking-on score
(.53). For 32B, thinking on is the primary regime; its thinking-off letter scores are lower bounds.

### GSM-Infinite medium 16k (`gsminf16k_op<N>`)

| field | value |
|---|---|
| what it tests | GSM-Infinite (Zhou et al., 2025, arXiv 2502.05252) "realistic, medium": a grade-school word problem generated from a computation graph with N operations (animals in zoos `crazy_zootopia`, schools/teachers `teachers_in_school`, film festivals `movie_festival_awards`; forward or reverse mode), its sentences mixed into ~9k tokens of other, equally plausible equations about the same entities (the "16k" length bucket of the generator). The model must find the relevant equations and compute the queried quantity — reasoning over the context, not retrieval |
| source | `InfiniAILab/gsm_infinite_medium_16k` @ `8cb9273adcd16c648ce38de6e98dbe89b9c3cc55` (= the latest revision), one parquet per op level `data/ops_<N>-00000-of-00001.parquet`, N = 2…30; **license: not stated on the dataset card**. Leaderboard: `InfiniAILab/GSM-Infinite-Leaderboard` (no Qwen3, no thinking models at 16k) |
| original splits | no train/val/test: one split per op level (rows: op 8 1,417, op 12 904, op 16 878, op 20 1,000); every row is its own problem with its own context (no context is shared; all solutions distinct); every row has a gold answer, and the gold (last `Answer: <int>` of the reference solution) equals the solution's last computed value on every row of ops 8 / 12 / 16 / 20 (`tools/suite32_stats.py gsminf`) |
| eval set | `gsminf16k_op<N>` = the **first 400 items** of the level in the fixed hash order (sha256 of `"gsminf\0op<N>-<row>"`), i.e. a uniform pseudo-random sample of 400 independent problems; a first-N prefix (the n=100 pilot) is the first N of that order. Registered for N = 2…30; the op level N\* of the suite is chosen by the native pilot (spec §2) |
| task pool | the level's items after the first 400 (`gsminf_pool(N)`; `kvt/taskdata.py` `gsminf16k_op<N>` for N ∈ {8, 12, 16, 20}): val = 10% (≥ 4, ≤ 100) by problem, train = the rest in a seed-0 order; op 8: 917 train / 100 val, op 12: 454 / 50, op 16: 430 / 48, op 20: 540 / 60; no pool problem shares a document key with the eval |
| answer | a non-negative integer (eval answers: op 8 1–104, op 12 1–320, op 16 1–448, op 20 1–801); small values dominate: the most frequent eval answer covers .168 (op 8, "3") / .147 (op 12, "4") / .175 (op 16, "2") / .165 (op 20, "4") of items — the guess-the-mode floor |
| document length (Qwen3 tokens, eval prefill span min / median / max) | op 8: 7,749 / 9,470 / 10,986; op 12: 7,084 / 9,354 / 10,424; op 16: 7,478 / 8,805 / 10,019; op 20: 6,855 / 8,403 / 9,617 (whole prompt +29 tokens; question-only prompt 29–36) |
| questions per document | 1 |
| regimes | thinking on only (free-form numeric answer; no letter scoring) |

**Prompt, exactly as fed to the model** (Qwen3 chat template, thinking on). The context span (A prefills it) is the
dataset's own instruction — its first user message, which also asks for step-by-step work and the `Answer: xxx`
format — then `Problem:` and the problem; the tail (B) is the question and a format line. The dataset's system
message ("You are a helpful assistant") is not used; its instruction and problem messages are joined into one turn.
```
<|im_start|>user
Answer the questions below. Note: the total number of adult animals in one location refers to sum of all types of adult animals ever mentioned for the specific location throughout the problem EXCLUDING their number of newborn children. IMPORTANT: if the a type of animal is never mentioned for a location for that specific problem, assume its INEXISTENCE in that location (number in the location = 0). … Explain your calculation in the detailed step-by-step manner. Please first give out the arguments then the answer. Final answer needs to be presented in the format 'Answer: xxx', where xxx is the number you calculated.The following questions might be easier to solve by equations.

Problem: The number of adult brown recluse spider in Moonlit Grotto equals the number of adult bear in Oakridge Riverside. The number of adult rainbow lorikeet in Gleaming Hollows equals the number of adult bear in Oakridge Riverside. The number of adult african bush elephant in Gleaming Hollows equals the difference between the number of adult bear in Cedar Valley and the number of adult racoon in Oakridge Riverside. …
 … The number of adult parrotfish in Radiant Hollow equals the difference between the number of adult racoon in Cedar Valley and the number of adult racoon in Oakridge Riverside. The number of adult dragonfly in Aurora Depths equals the total number of adult animals in Oakridge Riverside.

Question: How many adult racoon does Cedar Valley have?
Present the final answer as 'Answer: xxx'.<|im_end|>
<|im_start|>assistant
```
(`gsminf16k_op12` row 1 = `op12-186`, `crazy_zootopia`, reverse mode, gold **2**; problem cut for display. The
instruction differs slightly by template and mode — reverse-mode problems add "The following questions might be easier
to solve by equations.")

| step | GSM-Infinite scoring (thinking on) |
|---|---|
| 1. generate | as the long-QA thinking-on scoring above: temperature 0.6, top-p 0.95, top-k 20, seed 0, one sample; first pass 4,096 new tokens, then the out-of-budget items once more at min(8,192, 32,768 − prompt); stop at `<\|im_end\|>` / `<\|endoftext\|>`; loop check every 256 tokens |
| 2. answer text | the text after the last `</think>` (special tokens removed) |
| 3. parse | the **last** match of `answer\s*(?:is)?\s*\**\s*[:：]\s*[*$\s]*(?:\\boxed\{\s*)?(?:\\text\{\s*)?(-?\d[\d,]*)` not followed by more digits / a decimal part (case-insensitive; `Answer: 11`, `**Answer:** 11`, `**Answer: 11**`, `Final Answer: $42$`, `answer: 1,234` → 1234, `Answer: \boxed{5}`); else the last `\boxed{…}` holding an integer; else no answer. `Answer: 3.5`, `The answer is 11` (no colon) → no answer (`tests/kvt/test_suite32.py`) |
| 4. outcome / accuracy | `correct` iff the parsed integer equals the gold exactly; outcome classes and accuracy as the long-QA thinking-on table above |

**Question-only floor (Bq).** The problem (context span) is dropped; the 32B sees only the question and the format
line, so it can at best guess; the guess-the-mode rate above (.15–.18) is the expected ceiling of the floor.

**How it differs from the other benchmarks:** exact integer answers (no options, no letter calibration), one
independent context per item (clusters = items), difficulty tunable by the op count, unlimited disjoint training
items from the same generator, and the context is needed by construction.

### LogiQA 2.0 (`logiqa2`, `logiqa2_qonly`, `logiqa2_think`)

| field | value |
|---|---|
| what it tests | LogiQA 2.0 (Liu et al., IEEE/ACM TASLP 31, 2023), MRC part: logical-reasoning multiple-choice questions from the Chinese Civil Service Entrance Examination and practice sets, re-translated to English by professional translators; each question asks what follows from, weakens, strengthens or summarises the reasoning of a short passage. Eval-set reasoning types (multi-label): sufficient-conditional 472, conjunctive 417, categorical 279, necessary-conditional 205, disjunctive 118 |
| source | `datatune/LogiQA2.0` @ `edbf6440d36a03f715c0c9d479f421f2ece87d6a` (Hub mirror of github.com/csitfun/LogiQA2.0), raw JSON-lines files `MRC/{train,dev,test}.txt` (fields `id`, `text`, `question`, `options`, `answer` 0–3, `type`); **license: CC BY-NC-SA 4.0** per the official repository (the mirror's card says MIT) |
| original splits | train 12,567 questions / 11,494 passages · dev 1,569 / 1,553 · test 1,572 / 1,547 (≤ 3 questions per passage); 4 options always; answers A/B/C/D test 347/384/417/424. The official train split repeats **205 test items verbatim** (and 222 test passages) |
| eval set | `logiqa2` = **500 test passages × 1 question**: test questions grouped by passage, passages in the stable hash order of the selection namespace (`qwen3-kv-transfer-logiqa2_test-v1`), the first 500 passages, the first question of each by selection key (`with_doc_sampling(logiqa2_test, 500, 1)`) → 500 independent items; `--examples N` = a prefix. `logiqa2_test` = all 1,572 (not used by the suite) |
| options / chance | 4 (chance .25); eval answers A/B/C/D = 104/121/142/133, majority .284 |
| task pool | `kvt/taskdata.py` `logiqa2`: the native **train** split minus every passage that is an eval passage (72 dropped, both document keys), duplicates of (passage, question) removed: 11,594 items / 11,434 passages; val = 100 items (96 passages), train = 11,494 items (11,338 passages; the first 1,280 of the seed-0 order are used); max passage 345 tokens |
| document length (Qwen3 tokens, eval) | passage (thinking-off prefill span `Passage:\n…\n\n`): 14 / 75 / 222 (min / median / max); whole prompt off: 64 / 186 / 380; thinking on: prefill 17 / 78 / 225, prompt 92 / 214 / 408, question-only prompt 56 / 130 / 310 |
| questions per document | 1 (eval) |
| regimes | thinking off (letters, all 500) and thinking on (the same 500 rows / ids / gold; pilot = first 100) |

**Prompts, exactly as fed to the model** (eval row 1; gold D). Thinking off (`logiqa2_abcd`; A prefills the
`Passage:` span, B the rest; the letter logits after `Answer:` are compared):
```
Passage:
People generally think that left-handed people are more likely to have operational accidents than right-handed people, which is a misunderstanding.In fact, most household chores range from fire burns to cut fingers from right-handed people.

Question: Which of the following best summarizes the loopholes in the above argument?
A. Make a substantive distinction between two types of phenomena without substantive distinction
B. Analogy between two types of objects that are not comparable
C. The proportion of domestic accidents in the whole operation accidents is not considered
D. The proportion of left-handed people in all people is not considered            ✔
Answer:
```
Question-only floor (`logiqa2_qonly_abcd`): the same, with the passage span replaced by `(document omitted)` + a blank
line. Thinking on (`logiqa2_think`; Qwen3 chat template; the context span = `<|im_start|>user\nPassage:\n…\n\n`):
```
<|im_start|>user
Passage:
People generally think that left-handed people are more likely to have operational accidents than right-handed people, which is a misunderstanding.In fact, most household chores range from fire burns to cut fingers from right-handed people.

Question: Which of the following best summarizes the loopholes in the above argument?
A. Make a substantive distinction between two types of phenomena without substantive distinction
B. Analogy between two types of objects that are not comparable
C. The proportion of domestic accidents in the whole operation accidents is not considered
D. The proportion of left-handed people in all people is not considered

Think it through, then answer with the letter of the correct option, in the form "Answer: X".<|im_end|>
<|im_start|>assistant
```
**Scoring:** thinking off = the long-QA letter scoring above (single-token letters ` A`…` D`, argmax, `option_mass`
diagnostic); thinking on = the long-QA thinking-on scoring above (last `Answer:\s*\**\s*\(?([A-J])\b`, `\boxed{}`
fallback; 4,096 tokens then the out-of-budget retry at 8,192). Question-only floor thinking on (`Bq`): the passage span
is dropped and the chat turn starts at `Question:`.

**How it differs from the long-QA benchmarks:** the "document" is a ~75-token passage (the prefill saves little; it
tests whether the map carries the premises a multi-step logical inference needs), every item has its own passage
(clusters = items), and the published Qwen3 8B→32B gap is large (MLogiQA +11.5 thinking off, +7.3 thinking on).

### LongBench v2 ≤28k in this suite

`longbench2_28k` / `longbench2_28k_think` exactly as defined in the long-QA sections above (97 questions, 96
documents, every prefill span ≤ 28,000 tokens; task pool `longbench2`, 15 + 4 items, tiny). The 8B and 32B natives
(A, B, Bq; thinking off all 97, thinking on all 97 with the 8,192 retry) were measured in the 1013 sweep and are
reused. Use the thinking-on regime as primary for the 32B (option-mass caveat above).
