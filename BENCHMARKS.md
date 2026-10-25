# Benchmarks (kvt)

The eval protocol of every current result. Definitions live in `configs/evals/*.toml` (one table per dataset, a
`[<dataset>.off]` / `[<dataset>.on]` table per thinking mode) and `configs/evals/suites.toml`; code in `kvt/evals/`
(items, prompts, lengths, arms) and `kvt/scoring/` (scorers). The legacy length-filtered format (`*_28k` sets, tag
`legacy-evals-v1`) and its per-benchmark walkthroughs: `reports/docs_history/BENCHMARKS_legacy.md`.

## Protocol

* **Eval id** = `<dataset>@<mode>` (`quality@off`, `zebralogic@on`). A pipeline selects datasets / pinned ids / suites
  (`evals`) and thinking modes (`think`); `python -m kvt list evals` / `kvt show evals <id>`.
* **Items as published**, no length filters. Each pair's window = the smaller `ModelSpec.context_max` of its two
  models (native windows; `globals [runner] eval_window` can cap it, default none), counted in each model's own
  tokenizer and chat format (`kvt/evals/lengths.py`). An item needs prompt + the eval's largest decode; items beyond
  the window are counted and never run, never truncated.
* **Size** (answered items per pair): screen = the first `screen_n` (100) answered items, full = `full_n` (500)
  (`globals [runner]`; a job's `n` / `n_all` override per eval). Filled by walking the canonical order past items
  beyond the window; the screen is a prefix of the full set; every arm of a pair answers the same items. Canonical
  orders are representative prefixes (RULER / MRCR round-robin over their cells, LoCoMo round-robin over
  conversations with categories in proportion). Plots report n answered and k skipped.
* **Arms**: `native:source|receiver|<model>`, `map:<recipe>`, `control:<recipe>`, `qonly:<model>` (question without
  the context; long-input datasets only). In a mapped arm the source prefills only the context piece (`split = "ctx"`;
  short QA `split = "full"` maps the whole prompt; `split = "question"` (`arc_chat`) maps question + options, the
  instruction native) and the receiver supplies the chat head natively. The `*_chat` QA evals ask the same items as
  a thinking-off chat question answered "Answer: X" (long: document mapped, question + options + instruction native).
* **Chats** are real multi-turn chats in the decoding model's own template (MRCR, LoCoMo: every prior turn mapped with
  its markers, the ask a new native user turn); an API backend receives the real messages.
* **Backends**: choice evals always run locally on HF (prompt logprobs); generate-eval natives may run on OpenRouter
  (`[backends]` of the pair, `"auto"` = the model card's pinned unquantised endpoint).
* **Comparisons**: paired by item, 95% cluster bootstrap (clusters = documents; `globals [plot]`), `kvt compare P`.
  Small / n.s. differences are ties.

## Modes and scoring

| mode | how | outcome |
|---|---|---|
| choice `option_nll` (short QA, raw text, no chat) | each option's text scored as a continuation of the prompt, mean token NLL | argmin; always answers |
| choice `letters` (long QA thinking off) | context + question + lettered options + `Answer:`; next-token logits of the letters | argmax; `option_mass` recorded |
| generate (chat) | sampled with the decoding model's `think` / `nothink` profile, seeded per item; first pass at `budget_first`, one retry of out-of-budget rows at `budget_retry`; loop detector (`globals [loop]`) | scorer outcome; `looped` / `out_of_budget` / `unparseable` count as wrong |

Scored text: thinking on = the text after the think block (an unclosed block = no answer). Score rows live in
`<result_key>.scores/<scorer>@<version>.jsonl`; a scorer change is a new version.

## Evals

| dataset | label | modes | input / output | mode (off / on) | scorer | budget first / retry |
|---|---|---|---|---|---|---|
| `hellaswag` | HellaSwag | off | short / short | option_nll | - | - |
| `piqa` | PIQA | off | short / short | option_nll | - | - |
| `arc` | ARC-Challenge | off | short / short | option_nll | - | - |
| `arc_chat` | ARC-Challenge (chat), split `question` | off | short / short | generate | `letter` | 256 / 512 |
| `quality` | QuALITY | off, on | long / short | letters / generate | `letter` (on) | 4096 / 8192 (on) |
| `contractnli` | ContractNLI | off, on | long / short | letters / generate | `letter` (on) | 4096 / 8192 (on) |
| `bamboo` | BAMBOO PaperQA | off, on | long / short | letters / generate | `letter` (on) | 4096 / 8192 (on) |
| `longhealth` | LongHealth | off, on | long / short | letters / generate | `letter` (on) | 4096 / 8192 (on) |
| `longbench2` | LongBench v2 (all 503) | off, on | long / short | letters / generate | `letter` (on) | 4096 / 8192 (on) |
| `quality_chat`, `longbench2_chat` | QuALITY / LongBench v2 (chat) | off | long / short | generate | `letter` | 256 / 512 |
| `zebralogic` | ZebraLogic | off, on | short / long | generate | `letter` | 4096 / 8192 |
| `deveval` | DevEval (code, `eval-deveval-v2`) | off, on | long / long | generate | `deveval` (pass@1, harness) | 1024 / 4096; on 4096 / 8192 |
| `qmsum` | QMSum (summarization) | off, on | long / long | generate | `qmsum_judge` (key-fact recall, paid judge) | 512 / 1024; on 4096 / 8192 |
| `math500` | MATH-500 | off, on | short / long | generate | `math500` (`math_verify`) | 4096 / 16384 |
| `bcb` | BigCodeBench | off, on | short / long | generate | `bcb` (unit tests) | 4096 / 16384; on 4096 / 8192 |
| `ruler` | RULER (4k-16k, 13 tasks) | off | long / short | generate | `ruler` (string match) | 128 |
| `ruler_vt` | RULER variable tracking | off, on | long / short | generate | `ruler` | 128; on 4096 / 8192 |
| `ruler_mistral` | RULER in the Mistral tokenizer (4k-256k) | off | long / short | generate | `ruler` | 128 |
| `mrcr` | OpenAI MRCR (multi-turn chat) | off | long / long | generate | `mrcr` (prefix + SequenceMatcher ratio) | 1280 |
| `locomo` | LoCoMo (multi-turn chat, QA F1) | off | long / short | generate | `locomo` (official F1, all categories) | 50 |

`ruler_fp32` = `ruler` with the map applied in fp32 (diagnostic). A generated eval set (`ruler_mistral`) runs only on
pairs with its tokenizer (`configs/data_tokenizers.toml`, plan-time guard). Benchmarks are never training data: every
training set is decontaminated against them (`docs/DATA.md`).

## Suites (`configs/evals/suites.toml`; list order = run order)

| suite | evals |
|---|---|
| `screen9chat` (canonical, D49: chat-formatted only) | deveval, ruler, mrcr, locomo, arc_chat, quality_chat, longbench2_chat, math500, zebralogic@on |
| `screen9` | `screen9chat` with the raw-prompt arc, quality, longbench2 |
| `screen8` | `screen9` without locomo |
| `longchat` | mrcr, locomo |
| `screen6` | arc, quality, longbench2, deveval, math500, zebralogic@on |
| `core13` / `mistral13` | the 13 datasets of the earlier studies (zebralogic@on pinned in `core13`) |
| `think_only` | the thinking-on datasets, for receivers without a thinking-off mode (GLM-5.3) |
| `off12` | thinking-off datasets without visible CoT |
