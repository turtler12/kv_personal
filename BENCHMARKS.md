# Benchmarks (kvt)

How every current eval is run. Definitions: `configs/evals/*.toml` (one table per dataset, `[<dataset>.off]` /
`[<dataset>.on]` per thinking mode), `configs/evals/suites.toml`, `configs/globals.toml` (`[benches.*]`, `[runner]`,
`[loop]`), `configs/models/*.toml` (chat format, sampling, window). Code: `kvt/evals/` (items, prompts, lengths, arms)
and `kvt/scoring/` (scorers). The legacy length-filtered format (`*_28k` sets, tag `legacy-evals-v1`) and its
per-benchmark walkthroughs: `reports/docs_history/BENCHMARKS_legacy.md`.

The canonical suite is **`screen9chat`** (D49: every eval chat-formatted), in run order: `deveval`, `ruler`, `mrcr`,
`locomo`, `arc_chat`, `quality_chat`, `longbench2_chat`, `math500`, `zebralogic@on`.

## 1. Arms: who prefills what, who decodes

Every prompt is ONE token sequence in the **decoding model's** chat format (for a mapped arm: the receiver's). It is cut
into three spans (`kvt/evals/protocol.py` `build_prompt`, `_chat_parts`):

| span | what it holds | mapped arm (`map:<recipe>`) | native arm (`native:source` / `native:receiver`) | `qonly:receiver` |
|---|---|---|---|---|
| **head** | the chat head up to the first user-turn body: Qwen `<\|im_start\|>user\n`; Gemma `<bos><\|turn>user\n`; thinking on, Qwen3.8 and Gemma heads add a system turn (Qwen3.5 does not; section 2) | receiver-native rows (D27): the receiver's own prefill of the head ids replaces the mapped head rows | the decoding model prefills the whole prompt | the decoding model prefills the whole prompt |
| **mapped span** = `ids[len(head):context_len]` | `split = "ctx"`: the context piece (document, code, puzzle, problem) + `"\n\n"`; multi-turn (MRCR, LoCoMo): the whole rendered history, every prior turn with its markers; `split = "question"` (`arc_chat`): question + lettered options + `"\n\n"` | the SOURCE prefills `ids[:context_len]` (head included, its rows then swapped), the map turns its KV into receiver KV | (same prefill) | absent: no context, no history |
| **native suffix** = `ids[context_len:]` | question (+ lettered options) + answer instruction, the closing user marker, the assistant opening incl. the thinking-off / -on opening; multi-turn: the final user turn + the assistant opening | the receiver prefills it on top of the mapped cache | (same prefill) | the question turn alone |
| **decode** | the reply | receiver, local HF | decoding model: local HF, or OpenRouter where the pair says `auto` (it receives the real chat messages, not ids) | receiver, same backend as its native arm |

* Source and receiver of every pair share one tokenizer; mapped rows are rendered once in the receiver's format and
  the source prefills those ids (`kvt/models/chat.py` module doc; `configs/pairs/qwen3.5-4b__qwen3.8-27b.toml`).
* Default arms of a job: `native:source`, `map:*` (when the job has maps), `control:*` (when it has controls),
  `native:receiver`, `qonly:receiver` (`kvt/config/load.py` `_job_defaults`).
  `qonly` runs only on `input = "long"` evals (deveval, ruler, mrcr, locomo, quality_chat, longbench2_chat).
* Native backends of the current pairs (`[backends] natives = "auto"`): Qwen3.8-27B on OpenRouter DeepInfra bf16,
  Gemma-4-31B on OpenRouter Crusoe bf16 (`configs/openrouter.toml`); the sources (Qwen3.5-2B / -4B, Gemma-4-E2B /
  -E4B: no OpenRouter endpoint, so `auto` = local HF) and every mapped arm on local HF.

## 2. Chat rendering per family

From `kvt/models/chat.py` `FORMATS` (byte-equal to each model's pinned `chat_template`, `tests/models/test_chat*.py`).
Encoding is `add_special_tokens=False`.

| | Qwen3.5 (`qwen3_5`: Qwen3.5-2B / -4B) | Qwen3.8 (`qwen3_8`: Qwen3.8-27B, `reasoning_effort = "xhigh"`) | Gemma-4-31B (`gemma4`) | Gemma-4-E2B / E4B (`gemma4_e2b`) |
|---|---|---|---|---|
| head, thinking off | `<\|im_start\|>user\n` | `<\|im_start\|>user\n` | `<bos><\|turn>user\n` | `<bos><\|turn>user\n` |
| head, thinking on | `<\|im_start\|>user\n` | `<\|im_start\|>system\nReasoning effort is set to xhigh. Please think carefully ...<\|im_end\|>\n<\|im_start\|>user\n` (45 tokens) | `<bos><\|turn>system\n<\|think\|>\n<turn\|>\n<\|turn>user\n` | as `gemma4` |
| end of user turn + assistant opening | `<\|im_end\|>\n<\|im_start\|>assistant\n` | same | `<turn\|>\n<\|turn>model\n` | same |
| thinking-off opening (prefilled) | `<think>\n\n</think>\n\n` | `<think>\n\n</think>\n\n` | `<\|channel>thought\n<channel\|>` | nothing |
| thinking-on opening (prefilled) | `<think>\n` | `<think>\n` | nothing (the model opens `<\|channel>thought\n`) | nothing |
| prior assistant turn in a history | `<\|im_start\|>assistant\n{text}<\|im_end\|>\n` (past reasoning dropped) | `<\|im_start\|>assistant\n<think>\n\n</think>\n\n{text}<\|im_end\|>\n` (empty block kept) | `<\|turn>model\n{text}<turn\|>\n` | same |
| stop tokens | `<\|im_end\|>`, `<\|endoftext\|>` | same | `<turn\|>`, `<eos>`, `<\|tool_response>` | same |

Consecutive user messages stay separate turns in all four (`merge_users = None`). Because the map's ids are the
receiver's, the Qwen3.5 source of a Qwen3.8 pair prefills Qwen3.8-format histories (empty think blocks in every
prior assistant turn); its own `native:source` arm renders the Qwen3.5 way. The Gemma E4B source's own format differs
from the 31B's only in the thinking-off opening (part of the native suffix).

## 3. Decoding

* **Thinking**: every screen9chat eval is thinking off except `zebralogic@on`; GLM-5.3 (always thinking) runs the
  suite with `think = ["on"]`: `ruler@on`, `mrcr@on`, `locomo@on`, `arc_chat@on`, `quality_chat@on` and
  `longbench2_chat@on` (D51) = the `@off` items in the same order and the same prompt, think profile, budget 4096 /
  retry 8192 (MRCR 16384), scored after `</think>` (`score_after_think = true`). Thinking off = the empty block above
  is prefilled and sampling uses the model's `nothink` profile; on = the `think` profile (OpenRouter: `reasoning`
  `{"enabled": false}` off, the endpoint's `effort` on; `kvt/gen/openrouter.py` `body`).
* **Sampling** (`configs/models/*.toml`, the model cards' best-practice values; temperature / top_p / top_k /
  min_p / presence_penalty), applied by the decoding model (a mapped arm samples with the receiver's profile):

  | model | nothink | think |
  |---|---|---|
  | Qwen3.8-27B | 0.7 / 0.8 / 20 / 0 / 1.5 | 1.0 / 0.95 / 20 / 0 / 0.0 |
  | Qwen3.5-4B | 0.7 / 0.8 / 20 / 0 / 1.5 | 1.0 / 0.95 / 20 / 0 / 1.5 |
  | Qwen3.5-2B | 1.0 / 1.0 / 20 / 0 / 2.0 | 1.0 / 0.95 / 20 / 0 / 1.5 |
  | Gemma-4-31B, -E4B, -E2B | 1.0 / 0.95 / 64 / 0 / 0.0 | 1.0 / 0.95 / 64 / 0 / 0.0 |
  | GLM-5.3 (always thinks; effort Max) | - | 1.0 / 0.95 / 154880 (= no top-k) / 0 / 0.0 |

* **Seeds**: row r samples from `item_seed(seed = 0, item id, salt)`, independent of batching; the retry uses salt
  `retry_of_max_new=<budget_first>` (`kvt/evals/generate.py`). OpenRouter gets the seed too; provider sampling is not
  reproducible.
* **Budgets**: a first pass at `budget_first`; rows that end without a stop token and without looping
  (`out_of_budget`) are re-run once at `budget_retry` (none for ruler / mrcr / locomo thinking off). Thinking-off first passes
  get >= 2048 tokens (D50). When only the budgets change, a new local (hf) result file starts from the old file's
  first-pass rows that stopped within the new `budget_first` (same seed, so the same rows; `kvt.evals.run._reused`);
  OpenRouter rows are regenerated (provider sampling is not seeded, so keeping only the short ones would bias).
* **Stops**: the format's stop tokens (section 2); the loop detector (`globals [loop]`: the tail is one block of
  4-256 tokens repeated 3 times, checked every 256 tokens) stops a local HF row and marks it `looped`; an OpenRouter
  row is not stopped early, but one that ends at the budget is checked with the same rule and marked `looped`.
* **Scored text** (`kvt/scoring/common.py` `Reply.cut`): thinking off = the whole reply minus stop strings; thinking
  on = the text after the first close marker, minus stop strings. A reply that hit a stop token without ever closing
  its block is scored whole when `score_after_think = false` (the case for `zebralogic@on`, set in
  `configs/evals/reasoning.toml`) and as no answer when `true`. Rows that looped or ran out of budget never reach the
  answer rule of `ruler`, `letter`, `math500` or `deveval` (they score 0); `mrcr` and `locomo` grade an out-of-budget
  reply as returned (section 9).

## 4. The screen9chat evals

| eval | items (fill order) | mapped span | native suffix | budget first / retry | scorer |
|---|---|---|---|---|---|
| `deveval` | 500 frozen items (`eval-deveval-v2`: repos and items in salted order, <= 10 per repo) | the code above the function (`{code_above}`) | `Please complete the {name} function based on the code above.\n\n` + signature / docstring + `Completed code:` | 2048 / 4096 | `deveval` |
| `ruler` | 507 = 13 tasks x 3 lengths x 13; round-robin over cells | haystack (`{context}`) | RULER question + `\n\nAnswer in the form: {answer_prefix} ...` | 2048 / - | `ruler` |
| `mrcr` | 1,440 = 3 needle counts x 8 length bins x 60; round-robin over cells | the whole prior conversation | the final user turn (the ask) | 2048 / - | `mrcr` |
| `locomo` | 1,986 QAs of 10 conversations; conversations round-robin, categories in proportion | the whole conversation | the final user turn (official QA prompt + question) | 2048 / - | `locomo` |
| `arc_chat` | ARC-Challenge test, all 1,172 in selection-key order | `Question: {text}` + lettered options | `Answer with the letter of the correct option, in the form "Answer: X".` | 2048 / 4096 | `letter` |
| `quality_chat` | QuALITY validation, 50 articles x 10 questions, article-contiguous (first 100 = 10 articles); article cut at 100,000 chars | `{article}` | `Question: {question}` + options + the instruction | 2048 / 4096 | `letter` |
| `longbench2_chat` | LongBench v2, all 503, documents in hash order, never cut | `Document:\n{document}` | `Question: {question}` + options + the instruction | 2048 / 4096 | `letter` |
| `math500` | MATH-500, 500 in sha256(`math500-v1`) order | `{problem}` | `Solve the problem above. Put your final answer within \boxed{}.` | 4096 / 16384 | `math500` |
| `zebralogic@on` | ZebraLogic mc_mode, one question per puzzle (the one with the lowest sha256(`zebra` NUL id)), 991 puzzles over all grid sizes, in sha256(`zebra-items` NUL id) order | `Solve the following logic puzzle.\n\n{puzzle}` | `Question: {question}` + options + the instruction | 4096 / 8192, thinking on | `letter` |

Lettered options are `\n{letter}. {option}`; the context piece is stripped and joined to the native part with
`"\n\n"` (`chat_joiner`).

### Rendered examples

Real prompts from `kvt.evals.protocol.build_prompt` on the first item of each eval that fits a 131k window, real
tokenizers. `⟪MAP⟫ ... ⟪/MAP⟫` = the mapped span (everything before it is the receiver-native head, everything after
it the receiver-native suffix); long spans are cut with `[...]`. In a mapped arm the Qwen3.5 / Gemma-E2B / -E4B source
prefills exactly the head + mapped span of these ids (the receiver's format); their own `native:source` arms render
in the source's format (section 2).

**`deveval@off`** (item `hypertools._shared.helpers.group_by_category`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 228 + native suffix 145 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫```Python
#!/usr/bin/env python

"""
Helper functions
"""

##PACKAGES##
import functools
import sys
import numpy as np
import copy
from scipy.interpolate import PchipInterpolator as pchip
import seaborn as sns
import itertools
import pandas [...]  = np.vstack(x)
    m1 = np.min(x_stacked)
    m2 = np.max(x_stacked - m1)
    f = lambda x: 2*(np.divide(x - m1, m2)) - 1
    return [f(i) for i in x]



```

⟪/MAP⟫Please complete the group_by_category function based on the code above.

The code to be completed is:
```Python
def group_by_category(vals):

    """
    This function groups the input values by category. It first checks if the input values contain any list. If so, it flattens the list. Then, it creates a sorted set of unique values and returns the index of each value in the sorted set.
    Input-Output Arguments
    :param vals: List. The input list of values.
    :return: List. The list of indices of the input values in the sorted set.
    """
```

Completed code:<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

<details><summary>Gemma-4-31B (gemma4): head 4 + mapped 251 + native suffix 151 tokens</summary>

~~~~text
<bos><|turn>user
⟪MAP⟫```Python
#!/usr/bin/env python

"""
Helper functions
"""

##PACKAGES##
import functools
import sys
import numpy as np
import copy
from scipy.interpolate import PchipInterpolator as pchip
import seaborn as sns
import itertools
import pandas [...]  = np.vstack(x)
    m1 = np.min(x_stacked)
    m2 = np.max(x_stacked - m1)
    f = lambda x: 2*(np.divide(x - m1, m2)) - 1
    return [f(i) for i in x]



```

⟪/MAP⟫Please complete the group_by_category function based on the code above.

The code to be completed is:
```Python
def group_by_category(vals):

    """
    This function groups the input values by category. It first checks if the input values contain any list. If so, it flattens the list. Then, it creates a sorted set of unique values and returns the index of each value in the sorted set.
    Input-Output Arguments
    :param vals: List. The input list of values.
    :return: List. The list of indices of the input values in the sorted set.
    """
```

Completed code:<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

</details>

**`ruler@off`** (item `4096-cwe-402`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 5177 + native suffix 49 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.
1. fang 2. moai 3. fang 4. walking 5. compliment 6. degree 7. limitation 8. carboxyl 9. mobster 10. mobster 11. [...] zyme 619. retrospect 620. accompanist 621. concentrate 622. theme 623. haste 624. zany 625. retrospect 626. vise 627. enzyme 628. painting 629. toot 630. zany

⟪/MAP⟫Question: What are the 10 most common words in the above list?

Answer in the form: Answer: The top 10 words that appear most often in the list are: ...<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

Gemma-4-31B (gemma4): head 4 + mapped 5041 + native suffix 49 tokens:

~~~~text
<bos><|turn>user
⟪MAP⟫Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.
1. fang 2. moai 3. fang 4. walking 5. compliment 6. degree 7. limitation 8. carboxyl 9. mobster 10. mobster 11. [...] zyme 619. retrospect 620. accompanist 621. concentrate 622. theme 623. haste 624. zany 625. retrospect 626. vise 627. enzyme 628. painting 629. toot 630. zany

⟪/MAP⟫Question: What are the 10 most common words in the above list?

Answer in the form: Answer: The top 10 words that appear most often in the list are: ...<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

**`mrcr@off`** (item `2needle_1-60`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 3818 + native suffix 50 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫Here are some examples of conversations succeeded by a follow-up question answered correctly:

======EXAMPLE======
User: write a short essay about knowledge
Assistant: Title: The Essence of Knowledge

Knowledge is a fundamental pillar of human existence, woven intricately into the fabric of our societies. It is both the light that illuminates the path of progress and the key that unlocks the door to understanding and [...] eady looking forward to next season, armed with new insights and techniques gleaned from this record-breaking year. As consumers continue to enjoy this healthy and delicious fruit, the hope is that next year will bring an equally successful harvest.<|im_end|>
⟪/MAP⟫<|im_start|>user
Prepend R3s91r3U81 to the 1st (1 indexed) short news article about plums. Do not include any other text in your response.<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

Gemma-4-31B (gemma4): head 4 + mapped 3739 + native suffix 49 tokens:

~~~~text
<bos><|turn>user
⟪MAP⟫Here are some examples of conversations succeeded by a follow-up question answered correctly:

======EXAMPLE======
User: write a short essay about knowledge
Assistant: Title: The Essence of Knowledge

Knowledge is a fundamental pillar of human existence, woven intricately into the fabric of our societies. It is both the light that illuminates the path of progress and the key that unlocks the door to understanding and [...] already looking forward to next season, armed with new insights and techniques gleaned from this record-breaking year. As consumers continue to enjoy this healthy and delicious fruit, the hope is that next year will bring an equally successful harvest.<turn|>
⟪/MAP⟫<|turn>user
Prepend R3s91r3U81 to the 1st (1 indexed) short news article about plums. Do not include any other text in your response.<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

**`locomo@off`** (item `conv-26-136`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 18413 + native suffix 65 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫[1:56 pm on 8 May, 2023] Hey Mel! Good to see you! How have you been?<|im_end|>
<|im_start|>assistant
<think>

</think>

Hey Caroline! Good to see you! I'm swamped with the kids & work. What's up with you? Anything new?<|im_end|>
<|im_start|>user
I went to a LGBTQ support group yesterday and it was so powerful.<|im_end|>
<|im_start|>assistant
<think>

</think>

Wow, that's cool, Caroline! What happened that was so aw [...] for each other.<|im_end|>
<|im_start|>user
Glad you agree, Caroline. Appreciate the support of those close to me. Their encouragement made me who I am.<|im_end|>
<|im_start|>assistant
<think>

</think>

Glad you had support. Being yourself is great!<|im_end|>
⟪/MAP⟫<|im_start|>user
Based on the above conversations, write a short answer for the following question in a few words. Do not write complete and lengthy sentences. Answer with exact words from the conversations whenever possible.

Question: What does Melanie do to keep herself busy during her pottery break?<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

Gemma-4-31B (gemma4): head 4 + mapped 17948 + native suffix 65 tokens:

~~~~text
<bos><|turn>user
⟪MAP⟫[1:56 pm on 8 May, 2023] Hey Mel! Good to see you! How have you been?<turn|>
<|turn>model
Hey Caroline! Good to see you! I'm swamped with the kids & work. What's up with you? Anything new?<turn|>
<|turn>user
I went to a LGBTQ support group yesterday and it was so powerful.<turn|>
<|turn>model
Wow, that's cool, Caroline! What happened that was so awesome? Did you hear any inspiring stories?<turn|>
<|turn>user
The tran [...] utely! I'm so glad we can always be there for each other.<turn|>
<|turn>user
Glad you agree, Caroline. Appreciate the support of those close to me. Their encouragement made me who I am.<turn|>
<|turn>model
Glad you had support. Being yourself is great!<turn|>
⟪/MAP⟫<|turn>user
Based on the above conversations, write a short answer for the following question in a few words. Do not write complete and lengthy sentences. Answer with exact words from the conversations whenever possible.

Question: What does Melanie do to keep herself busy during her pottery break?<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

**`arc_chat@off`** (item `allenai/ai2_arc:test:285:Mercury_407517:28bedc052b85a69f7b57f8f1730ce5c6ebfde9b6453c482e3567e3acb619a14d`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 58 + native suffix 26 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫Question: A certain atom has 20 electrons, 21 neutrons, and 20 protons. What is the atomic mass of the atom?
A. 20
B. 21
C. 41
D. 61

⟪/MAP⟫Answer with the letter of the correct option, in the form "Answer: X".<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

<details><summary>Gemma-4-31B (gemma4): head 4 + mapped 56 + native suffix 26 tokens</summary>

~~~~text
<bos><|turn>user
⟪MAP⟫Question: A certain atom has 20 electrons, 21 neutrons, and 20 protons. What is the atomic mass of the atom?
A. 20
B. 21
C. 41
D. 61

⟪/MAP⟫Answer with the letter of the correct option, in the form "Answer: X".<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

</details>

**`quality_chat@off`** (item `tasksource/QuALITY:validation:533:63855_OUVVRF81_3:0f1fa01a21150ab467970995a229c412ef0717d82d799dff952ebf3a6008d397`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 7224 + native suffix 153 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫THE STARBUSTERS
By ALFRED COPPEL, JR.
A bunch of kids in bright new uniforms,

 transiting the constellations in a disreputable

 old bucket of a space-shipâ€”why should the

 leathery-tentacled, chlorine-breathing

 Eridans take them serio [...]  space in which they found
 themselves. Curiosity took the place of fear and here was something
 close at hand to probe. Anthropoid inquisitiveness prevailed.

⟪/MAP⟫Question: What path did the ship Cleopatra take during the story?
A. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space
B. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Mars
C. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space - 40 Eridani C II
D. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Tethys

Answer with the letter of the correct option, in the form "Answer: X".<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

<details><summary>Gemma-4-31B (gemma4): head 4 + mapped 7076 + native suffix 147 tokens</summary>

~~~~text
<bos><|turn>user
⟪MAP⟫THE STARBUSTERS
By ALFRED COPPEL, JR.
A bunch of kids in bright new uniforms,

 transiting the constellations in a disreputable

 old bucket of a space-shipâ€”why should the

 leathery-tentacled, chlorine-breathing

 Eridans take them serio [...]  space in which they found
 themselves. Curiosity took the place of fear and here was something
 close at hand to probe. Anthropoid inquisitiveness prevailed.

⟪/MAP⟫Question: What path did the ship Cleopatra take during the story?
A. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space
B. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Mars
C. Cleopatra Fleet Base - Tethys - 40 Eridani C II - hyper-space - 40 Eridani C II
D. Tethys - Cleopatra Fleet Base - hyper-space - 40 Eridani C II - Tethys

Answer with the letter of the correct option, in the form "Answer: X".<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

</details>

**`longbench2_chat@off`** (item `THUDM/LongBench-v2:train:252:66f56c9c821e116aacb33a45:51488b4a7adac9d1d9fa618c545f379f10ea7d759b60089b81bd50a388b56e6f`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 25589 + native suffix 106 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫Document:
AutoLion Calibration
Tutorials
Version 2022
Telephone:        (630) 325-5848, Available Monday - Friday, 8 A.M. - 5:30 P.M. (GMT-6)
Fax:                    (630) 325-5849
Email:                support@gtisoft.com
 
   
Web Address [...]                                                                                                       © 2022 Gamma Technologies
AutoLion Calibration Tutorials

⟪/MAP⟫Question: According to this tutorial, for a cell being calibrated, if the current autolion battery capacity display does not match the experimental value, how to quickly and significantly adjust?
A. Change electrochemical materials in the GT library
B. Change the cathode and anode coating areas
C. Define different Cathode Loading cases
D. Change 7 properties related to battery balance

Answer with the letter of the correct option, in the form "Answer: X".<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

<details><summary>Gemma-4-31B (gemma4): head 4 + mapped 25694 + native suffix 103 tokens</summary>

~~~~text
<bos><|turn>user
⟪MAP⟫Document:
AutoLion Calibration
Tutorials
Version 2022
Telephone:        (630) 325-5848, Available Monday - Friday, 8 A.M. - 5:30 P.M. (GMT-6)
Fax:                    (630) 325-5849
Email:                support@gtisoft.com
 
   
Web Address [...]                                                                                                       © 2022 Gamma Technologies
AutoLion Calibration Tutorials

⟪/MAP⟫Question: According to this tutorial, for a cell being calibrated, if the current autolion battery capacity display does not match the experimental value, how to quickly and significantly adjust?
A. Change electrochemical materials in the GT library
B. Change the cathode and anode coating areas
C. Define different Cathode Loading cases
D. Change 7 properties related to battery balance

Answer with the letter of the correct option, in the form "Answer: X".<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

</details>

**`math500@off`** (item `test/algebra/849.json`)

Qwen3.8-27B (qwen3_8): head 3 + mapped 27 + native suffix 23 tokens:

~~~~text
<|im_start|>user
⟪MAP⟫If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

⟪/MAP⟫Solve the problem above. Put your final answer within \boxed{}.<|im_end|>
<|im_start|>assistant
<think>

</think>


~~~~

<details><summary>Gemma-4-31B (gemma4): head 4 + mapped 28 + native suffix 23 tokens</summary>

~~~~text
<bos><|turn>user
⟪MAP⟫If $f(x)=5x^2+3x+4$, what is the value of $f(-2)$?

⟪/MAP⟫Solve the problem above. Put your final answer within \boxed{}.<turn|>
<|turn>model
<|channel>thought
<channel|>
~~~~

</details>

**`zebralogic@on`** (item `lgp-test-6x5-28#mc-24`)

Qwen3.8-27B (qwen3_8): head 45 + mapped 537 + native suffix 64 tokens:

~~~~text
<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
⟪MAP⟫Solve the following logic puzzle.

There are 6 houses, numbered 1 to 6 from left to right, as seen from across the street. Each house is occupied by a different person. Each house has a unique attribute for each of the following characteris [...] rock music is the person who is an artist.
19. The person who enjoys mountain retreats is in the first house.
20. Bob is the person who loves classical music.

⟪/MAP⟫Question: What is Color of the person who lives in House 5?
A. blue
B. yellow
C. green
D. purple
E. red
F. white

Answer with the letter of the correct option, in the form "Answer: X".<|im_end|>
<|im_start|>assistant
<think>

~~~~

Gemma-4-31B (gemma4): head 11 + mapped 524 + native suffix 62 tokens:

~~~~text
<bos><|turn>system
<|think|>
<turn|>
<|turn>user
⟪MAP⟫Solve the following logic puzzle.

There are 6 houses, numbered 1 to 6 from left to right, as seen from across the street. Each house is occupied by a different person. Each house has a unique attribute for each of the following characteris [...] rock music is the person who is an artist.
19. The person who enjoys mountain retreats is in the first house.
20. Bob is the person who loves classical music.

⟪/MAP⟫Question: What is Color of the person who lives in House 5?
A. blue
B. yellow
C. green
D. purple
E. red
F. white

Answer with the letter of the correct option, in the form "Answer: X".<turn|>
<|turn>model

~~~~

## 5. RULER

Data pin `eval-longctx`: `simonjegou/ruler` @ `24adceac` (the kvpress RULER set), lengths 4,096 / 8,192 / 16,384
(the set's nominal buckets, counted in its generator's tokenizer; the first 100 prompts are 2.1k-22.4k Qwen3.8 tokens,
median 7.6k). Each row is already split into `context` / `question` / `answer_prefix`; the answer prefix is asked for
in the question, not prefilled in the reply. Items: `per_cell = 13` per (length, task) cell in sha256(`ruler-v1`
NUL id) order, round-robin over the 39 cells sorted by (length, task): round 1 takes one item of every cell (13 at
4k, then 13 at 8k, then 13 at 16k), round 2 the next one, and so on. Item ids are `{length}-{task}-{row}` (the
first is `4096-cwe-402`). So the first 100 = rounds 1-2 + 22 cells of round 3 = 39 / 35 / 26 items at 4k / 8k / 16k
and 63 retrieval / 16 aggregation / 14 QA / 7 multi-hop tracing.

| task | category | haystack | needles / question | gold |
|---|---|---|---|---|
| `niah_single_1` | retrieval | repeated noise ("The grass is green. The sky is blue. ...") | one 7-digit number for a word-pair key | 1 number |
| `niah_single_2` | retrieval | Paul Graham essays | one number | 1 number |
| `niah_single_3` | retrieval | essays | one UUID value | 1 UUID |
| `niah_multikey_1` | retrieval | essays | 4 key-value needles, one asked | 1 number |
| `niah_multikey_2` | retrieval | the haystack is needles (hundreds of "One of the special magic numbers for ..." lines) | one key asked | 1 number |
| `niah_multikey_3` | retrieval | needles only, UUID keys and UUID values | one UUID key asked | 1 UUID |
| `niah_multivalue` | retrieval | essays | 4 numbers for one key; "What are all the special magic numbers for X" | 4 numbers |
| `niah_multiquery` | retrieval | essays | 4 keys asked at once | 4 numbers |
| `vt` | multi-hop tracing | noise | `VAR X = Y` assignment chains; "Find all variables that are assigned the value N" | 5 variable names |
| `cwe` | aggregation | a numbered list of words | "What are the 10 most common words in the above list?" | 10 words |
| `fwe` | aggregation | coded words separated by `...` | "the three most frequently appeared words" | 3 words |
| `qa_1` | QA | SQuAD documents (~50 at 8k) | "Answer the question based on the given documents ..." | answer aliases |
| `qa_2` | QA | HotpotQA documents (~60 at 8k) | same | answer aliases |

Categories = Hsieh et al. 2024 section 3, `kvt/evals/benches/longctx.py` `RULER_CATEGORY` (item meta `category`,
`task`, `length`). One cluster per item in the bootstrap.

## 6. MRCR

Data pin `eval-longctx`: `openai/mrcr` @ `f4c69fae`, files `{2,4,8}needle/{k}needle_{0,1}.parquet`. Each row is a
real chat: a first user message with the dataset's few-shot preamble ("Here are some examples of conversations
succeeded by a follow-up question answered correctly: ..."), then, as a second consecutive user turn, the first of
many asks of the form "write a {type} about {topic}", each answered by an assistant turn, where the same ask occurs n_needles (2 / 4 / 8) times. The final user message
is the ask: `Prepend {random 10-char prefix} to the {k}th (1 indexed) {type} about {topic}. Do not include any other
text in your response.`; the gold is the prefix + the k-th of those replies (up to 3,886 chars; budget 2048, D50).

* Rendering: every prior message is a real turn of the decoding model's template (the mapped span, markers
  included); the ask is a new native user turn; an OpenRouter native gets the same messages list.
* Cells = (needles, bin), bin 0-7 = OpenAI's 4k-8k ... 512k-1M token bins estimated at 4 chars per token;
  `per_cell = 60` in sha256(`mrcr-v1` NUL id) order, round-robin over the sorted cells.
* Window: items beyond the pair window or refused by the OpenRouter gate are skipped by the walk (section 8): at n = 100 the Qwen pairs answer bins 0-5
  (34 skipped, all refused by the OpenRouter gate), Gemma-E4B -> 31B answers bins 0-4 + 2 of bin 5 (55 skipped:
  40 refused by the gate, 15 beyond 131,072 tokens). Prompts 3.9k-210k (Qwen3.8), 3.8k-129k (Gemma) tokens.

## 7. LoCoMo

Data pin `eval-locomo-v1`: `snap-research/locomo` @ `3eb6f2c5`, `locomo10.json` (10 conversations, 19-32 sessions,
369-689 turns each; 1,986 QAs). Rendering (`kvt/evals/benches/locomo.py`, `globals [benches.locomo]`):

* The speaker of the conversation's first turn = `user`, the other = `assistant`; every turn is its
  `text` (+ ` [shares a photo: {blip_caption}]` when it shares an image). The first turn of each session opens with
  `[{session_N_date_time}] ` (e.g. `[1:56 pm on 8 May, 2023] `). When the same speaker ends one session and opens the
  next, the two turns are joined into one with `"\n\n"` (the next session's date header then sits inside that turn);
  trailing turns of the `user` speaker are dropped so the history ends with an assistant turn (the loader checks that
  no QA's evidence cites them).
* The question is a new native user turn: the official `QA_PROMPT`, `Based on the above conversations, write a short
  answer for the following question in a few words. Do not write complete and lengthy sentences. Answer with exact
  words from the conversations whenever possible.\n\nQuestion: {question}`; budget 2048, not the official
  `ANS_TOKENS_PER_QUES` 50 (D50: the scorer keeps the first line, so only rows the 50 cap cut change).

| category | QAs | question form | gold / score |
|---|---|---|---|
| 1 multi-hop | 282 | as asked | comma-separated parts, multi-part F1 |
| 2 temporal | 321 | + ` Use DATE of CONVERSATION to answer with an approximate date.` | date string, F1 |
| 3 open-domain | 96 | as asked | first `;` alternative, F1 |
| 4 single-hop | 841 | as asked | F1 |
| 5 adversarial | 446 | + ` (a) {a} (b) {b}. Select the correct answer by writing (a) or (b).`, options = the adversarial answer and `No information available` in salted order (sha256(`locomo-v1` NUL id) first hex digit even -> not-available is (a)) | 1 iff the chosen option text contains "no information available" / "not mentioned" |

Order: conversations round-robin, each interleaving its categories in proportion (salt `locomo-order-v2`), so the
first 100 = 10 per conversation: 41 single-hop, 21 adversarial, 18 temporal, 16 multi-hop, 4 open-domain. All fit
every current window (14k-28k tokens). Clusters = conversations (10).

## 8. Item selection and windows

* **Size**: screen = the first `screen_n = 100` answered items of a pair, full = `full_n = 500` (`globals [runner]`;
  a job's `n[<eval>]` / `n_all` override it, `JobConfig.n_for`). The `n` field in an eval's TOML is not read by the
  runner: a full pass of `zebralogic@on` takes 500 of its 991 items, not the 200 its TOML comment names. The screen is
  a prefix of the full set (an eval with `strata` keeps n per stratum, section 11).
* **Window**: the pair window = min of the two models' `context_max` (Qwen pairs 262,144; Gemma-E4B -> 31B 131,072;
  `[runner] eval_window` can cap it, default none). An item runs when prompt + the eval's largest decode
  (`budget_retry`, else `budget_first`) fits in BOTH models' tokenizers and formats; never truncated
  (`kvt/evals/lengths.py`).
* **Endpoint gate**: an item an OpenRouter native endpoint would refuse (message chars / 3.8 + largest decode >
  262,144) is skipped too.
* **Walk**: the fill order is walked, skipping items beyond the window or refused, until n are kept; every arm of the
  pair answers exactly those items. At n = 100 only `mrcr` (section 6) and `longbench2_chat` skip (Qwen pairs about
  27, 24 of them refused; Gemma about 68, 29 refused); the rest answer the first 100 in order.
* **Too long for a backend**: a walked item whose prompt + largest decode exceeds an arm's backend (vLLM
  `max_model_len`, the model's `context_max`, an endpoint `context`; or the backend refuses it as too long, e.g.
  OpenRouter's own chars-based estimate) gets one terminal `too_long` row (no text, never scored or retried) and no
  request or exported prefix; the plots, `kvt compare` and the paired statistics drop it for every arm (n = k of N,
  "k too long"); `kvt status` counts it as a row: `100/100 0.512 (4 too long)`.
* **Comparisons**: paired by item, 95% cluster bootstrap (clusters = documents, `globals [plot]`), `kvt compare P`;
  small / n.s. differences are ties. Plots report n answered and k skipped.

## 9. Scoring (`kvt/scoring/`)

Score rows: `<result_key>.scores/<scorer>@<version>.jsonl`; a scorer change is a new version.

| scorer | rule | looped / out of budget |
|---|---|---|
| `ruler@v1` | reply: control chars -> newline, stripped, lower-cased; each gold string (lower-cased) a substring? `string_match_all` = share of golds contained (all tasks but qa); `string_match_part` = 1 if any contained (`qa_1`, `qa_2`); `correct` = score 1 | 0 |
| `mrcr@v1` | reply (left-stripped) must start with the item's random prefix, else 0; otherwise `difflib.SequenceMatcher(None, reply - prefix, gold - prefix).ratio()` (the dataset card's `grade`) | looped 0; out of budget graded as returned |
| `locomo@v1` | official post-processing (`hf_llm_utils.get_hf_answers`: the first line of the stripped reply; category 5 -> option a iff `(a)` appears, else b; others lower-cased, `(a)` / `(b)` / `a)` / `b)` / `answer:` removed), then `evaluation.eval_question_answering`: Porter-stemmed token F1 after lower-casing and removing commas, punctuation and a / an / the / and; per category as in section 7 | looped 0; out of budget graded as returned |
| `letter@v1` (arc_chat, quality_chat, longbench2_chat, zebralogic) | on a finished row: the last case-insensitive match of `Answer:\s*\**\s*\(?([A-J])\b`, else a leading letter inside the last `\boxed{}` (`\text{}` etc. unwrapped); outcomes `correct` / `wrong` / `unparseable` | 0 (outcomes `looped` / `out_of_budget`) |
| `math500@v1` | the last `\boxed{}` / `\fbox{}` verified against the reference with `math_verify` in its pinned env (60 s timeout); no box = wrong. Side score `math500_lenient@v1`: else the last math span / number in the last 2 non-empty lines, else the text after the last "answer is" / "Therefore" | wrong |
| `deveval@v2-clean` | code = the longest ``` fenced block (unlabelled or `python` / `py` / `python3`; else the whole reply), the body of the named function (docstring dropped) else the code; empty / unparseable body = fail; run through DevEval's `pass_k.py` in the harness env (TimeOuts re-run once); pass@1 | fail |

## 10. Other evals and suites

Not in `screen9chat` (earlier studies; same machinery):

| dataset | modes | protocol |
|---|---|---|
| `hellaswag`, `piqa`, `arc` | off | raw text (`seq_prefix`, no chat), each option's text scored as a continuation, mean token NLL, argmin; `split = "full"` maps all but the last token |
| `quality`, `contractnli`, `bamboo`, `longhealth`, `longbench2` | off, on | off: raw context + question + options + `\nAnswer:`, next-token logits of the letters (argmax); on: chat, thinking, `letter`, 4096 / 8192 |
| `zebralogic@off` | off | visible CoT of a never-thinking receiver, `think` profile, 4096 / 8192 |
| `deveval@on`, `math500@on`, `qmsum`, `bcb` | off, on | chat generate; `qmsum_judge` (key-fact recall, paid Gemini judge), `bcb` (unit tests) |
| `ruler_vt`, `ruler_fp32`, `ruler_mistral` | | RULER variable tracking (off / on), map in fp32 (diagnostic), RULER regenerated in the Mistral tokenizer 4k-256k |

Choice evals always run locally on HF (prompt logprobs). Benchmarks are never training data: every training set is
decontaminated against them (`docs/DATA.md`).

| suite (`configs/evals/suites.toml`, list order = run order) | evals |
|---|---|
| `screen9chat` (canonical, D49) | deveval, ruler, mrcr, locomo, arc_chat, quality_chat, longbench2_chat, math500, zebralogic@on |
| `screen9` | `screen9chat` with the raw-prompt arc, quality, longbench2 |
| `screen8` | `screen9` without locomo |
| `longchat` | mrcr, locomo |
| `screen6` | arc, quality, longbench2, deveval, math500, zebralogic@on |
| `core13` / `mistral13` | the 13 datasets of the earlier studies (zebralogic@on pinned in `core13`) |
| `think_only` | the thinking-on datasets, for receivers without a thinking-off mode (GLM-5.3) |
| `off12` | thinking-off datasets without visible CoT |
| `full18` / `ladder` | the 18-eval plot set of the earlier studies; `ladder` adds `deveval@on`, `bcb@on` |

## 11. reason4 (reasoning over the mapped context, n per bucket)

`reason4` = `gsminf`, `longreason`, `docmath`, `zebralogic_r@on` (`configs/evals/reason.toml`; decisions D66, D67).
Every arm thinks; replies are scored after `</think>` (ZebraLogic as `zebralogic@on`). Each eval has
`strata = plot_split = "bucket"`: a pass keeps n items PER bucket (`kvt.evals.lengths.pair_walk`), `-withbreakdown`
and `kvt compare --breakdown` report each bucket next to the overall score.

| eval | buckets (`meta.bucket`) | mapped span | native suffix | scorer | budget |
|---|---|---|---|---|---|
| `gsminf` | 0-16k / 16k-64k / 64k+ (nominal 16k / 32k / 64k; medium + hard, ops 5-10) | `Problem: {problem}` | `Question: {question}` + the official instruction | `gsminf` (official extraction, exact integer) | 16384, no retry |
| `longreason` | 0-16k / 16k-64k / 64k+ (splits 8k / 32k / 128k; the same base questions in each) | `### Background Information\n{background}` | the official question block + answer instruction | `letter` ("The answer is X") | 16384, no retry |
| `docmath` | 0-16k / 16k-64k / 64k+ (CompLong testmini + test) | the document (paragraphs joined by `\n`) | `Question: ...` + "Let's think step by step ..." + the official CoT system text | `docmath` (official `normalize` + `compare_two_numbers`) | 16384, no retry |
| `zebralogic_r@on` | small / medium / large / xlarge (search space (N!)^M < 1e3 / 1e6 / 1e10) | as `zebralogic@on` | as `zebralogic@on` | `letter` | 16384, no retry |

* Length buckets = the mapped text's characters / 4 (estimated tokens), so every pair answers the same items; real
  per-pair token counts gate the window (Gemma 131k skips LongReason 128k) and draw the by-length plot.
* Pins (`python -m kvt.evals.benches.reason build <bench>`, then `kvt push`): `eval-longreason-v1` (whole splits),
  `eval-gsminf-v1` (100 rows per (subset, length, op)), `eval-docmath-v1` (CompLong; the dataset is gated).
