# The data of every generic map

Every pair names its own data pins in the required `[data]` table of `configs/pairs/<pair>.toml` (`pool` = its stage-1
pool, `prompts` = its stage-2 self-study set); the presets read them as `"{pool}"` / `"{prompts}"`. A plan-time guard
(`kvt.config.validate.check_data_tokenizers`) refuses any pool, prompt set, task data or generated eval set counted
with another tokenizer than the pair's; the pool source refuses a mismatched pin at run time. Pins live under
`<durable>/data/<pin>/` with a `MANIFEST.json` (file shas, provenance); shas and build commands of the merge-era pins:
`reports/docs_history/MIGRATION.md`.

| pair(s) | `[data].pool` | `[data].prompts` |
|---|---|---|
| Qwen3 (ladder, 0.6B smoke) | `generic-mix-v4-qwen3` | `generic-selfstudy-v4-qwen3` |
| Ministral-3B -> Mistral-128B | `generic-mix-v4-mistral-128b` | `generic-selfstudy-v4-mistral-128b` |
| GLM-4.7-Flash -> GLM-5.3 | `generic-mix-v4-glm5.3-v2` (effort Max; `-v4-glm5.3` = effort High, legacy) | `generic-selfstudy-v4-glm5.3` |
| Qwen3.5 0.8B -> 4B, 2B -> 4B / 9B / 27B | `generic-mix-v4-qwen3.5` | `generic-selfstudy-v4-qwen3.5` |
| Qwen3.5-2B / 4B -> Qwen3.8-27B | `generic-mix-v4-qwen3.8` | `generic-selfstudy-v4-qwen3.8` |
| Gemma-4-E2B / E4B -> Gemma-4-31B | `generic-mix-v4-gemma4` | `generic-selfstudy-v4-gemma4` |
| Hunyuan-1.8B -> Hy3 | `generic-mix-v4-hy3` | `generic-selfstudy-v4-hy3` |

The canonical thing is the BUILD RULE, not one set of bytes: every pair's data is built from the same sources,
families, split, order and cut rule, with token counts and chat rendering in that pair's own tokenizer and template.
Source of truth: the configs named below and the builders in `kvt/data/`. Older pins (v1-v3) stay as legacy.

| | stage 1 (moments, solve, held-out NRMSE / nu) | stage 2 (KL adapter: train + held-out early stop) |
|---|---|---|
| pin | `generic-mix-v4-<tok>` (`configs/pools/generic-mix-v4.toml`) | `generic-selfstudy-v4-<receiver>` (`configs/prompts/generic-selfstudy-v4-*.toml`) |
| item | one document | one user turn (context + instruction, or a chat history + new user turn), then the receiver's own answer |
| size | 288 docs (48 per family); 200 train + 32 select in key order | 1,656 rows (276 per family); first 120 held out, 1,536 train |
| length | 32,768 tokens in the pair's tokenizer (the model's `seq_prefix` counted) | prompt <= 31,744 tokens; answer 1,024 tokens incl. the 2-3-token assistant-open tail |
| families | code, dialogue, web, puzzle, chat, multichat | the same six, interleaved (row i = family `i % 6`) |

## Stage 1 docs
- Units: `generic-mix-units-v1` (8,968 pool-side units of the five base families, with pinned HF sources, filters,
  decontamination and order in its provenance) + `wildchat-multichat-units-v2` (multichat). Pool side of the split:
  `sha256('generic-v1\0side\0' + group)[:8] % 10 == 0`.
- A doc concatenates units of one family (code files of a repo, meeting transcripts, web pages, puzzles, chats) until
  it reaches 32,768 tokens; stage 1 takes its first 32,768 tokens. Chat units are parsed back into messages and
  rendered in the build model's OWN template (`chat_render = "receiver"`, `kvt/data/chatunits.py`).
- multichat: the build's 48 LONGEST WildChat-4.8M conversations, one whole conversation per doc, rendered as real
  turns in the build model's template (`kvt.models.chat.unit_text`).
- Doc order = key order over the whole pool (no quotas); first 200 = train (stride 16), next 32 = select (stride 1:
  held-out NRMSE, the nu sweep, k selection).
- Build: `python -m kvt.data.pool build <pin> --rule generic-mix-v4 --cache-dir $HF_HUB_CACHE` (CPU, writes
  `data/<pin>/` on hot; `kvt push`). One build per tokenizer (`[builds]`); Qwen3.8 has its own (its template keeps an
  empty reasoning block on earlier assistant turns). A `[builds]` entry records the `chat_options` its chats are
  rendered with (`{}` if absent); `check_data_tokenizers` refuses a pool whose options differ from the receiver's.

## Stage 2 prompts
- Base rows: the self-study side of the same split (`... % 10 == 1`): same families and sources, never the same repo /
  meeting / page; the pair's stage-1 pool documents excluded by identity. Context = the unit's first <= 7,500 tokens,
  cut at the last newline (else the last ". ") in the second half; user turn <= 8,192 tokens, counted in the
  receiver's tokenizer and chat head (Qwen3: `generic-selfstudy-v1`'s 1,380 rows verbatim).
- Instruction: one template per row, `int(sha256("generic-v1\0template\0" + row_id), 16) % len(templates)`:

| family | thinking | instruction templates |
|---|---|---|
| code | off | implement (docstring + reimplement) / complete the truncated last file / explain / pytest tests / refactor + type hints |
| dialogue | off | summarize / what did {speaker} argue and what was decided / action items, decisions, votes / what was discussed about {topic} |
| web | off | summarize / main argument + evidence / central topic + key facts / continue the cut-off text |
| puzzle | on | "Solve the problem step by step." |
| chat | on | none: the context is the whole user turn |
| multichat | off | the history = first k exchanges (mapped incl. markers); new native user turn = the conversation's own next message (138 rows) or a refer-back question about user turn j (138 rows) |

  "thinking" passes through the receiver's rule: toggle (Qwen3) per row, always (GLM-5.3) on, never (Mistral) off.
- multichat rows: conversations disjoint (uid) from the pair's stage-1 pool; history tokens in five bins [128, 2k),
  [2k, 4k), [4k, 8k), [8k, 16k), [16k, 31,744) (56 / 55 / 55 / 55 / 55 rows), at most 3 rows per conversation.
- Target: the receiver's own answer to the prompt (sampled once, cap 1,024 tokens, reused across runs by prompt sha).
  Rows the answer endpoint refuses after its retries (provider error, content filter) are recorded in the set's
  `refused.json` and left out of stage 2 (counted) while they are <= 0.5% of the set; more fails the step (D63).
- Build: `python -m kvt.data.selfstudy_build add-multichat --model <receiver> --base <its v1 / v2 set> --pool-pin
  <its v4 pool> --context-len 32768 --answers-cap 1024 --out-pin generic-selfstudy-v4-<r>`; base sets:
  `selfstudy_build build --model <receiver> --context-len 9216 --answers-cap 1024 --length-rule v1 --pool-pin <pool>`.

## Multichat units (`kvt/data/multichat.py`)
`allenai/WildChat-4.8M` @ c827c6df (non-toxic release). Kept: >= 2 user turns, English (<= 5% non-Latin letters), no
moderation flag, no empty message, >= 16,000 chars, no AutoGPT logs, no one-paste chats (longest message <= 50% of
the chars), no junk (<= 10% of the chars in whitespace-free runs > 50 chars), unique word-13-gram ratio >= 0.5 and no
transcript echo, 13-gram decontamination vs every eval incl. MRCR and LoCoMo, one conversation per first user message.

## Long docs: `longdoc-v1` (natural mode)
`configs/pools/longdoc-v1.toml`: one row = ONE natural document (code repo, PG19 book, Hansard volume), never packed;
eligible when it reaches L1 = min(context_max of source, receiver) in the pair's tokenizer, stored as its head cut
just past L1. Units pin `longdoc-units-v1` (3,362 docs, 7.46 GB, hot only: over the 5 GB data limit); pool
`longdoc-v1-mistral-128b` (288 docs = 96 code / books / dialogue at 262,144 tokens). Recipes `s1_ld200x32k`,
`s1_ld25x256k` (stage 1 only). Results: `reports/1023_mistral_longdoc.md`.

## Fast data builds
Adding anything to a data mix, under any context constraint, takes minutes. Every builder under `kvt/data` (and the
eval length walk, `kvt/evals/lengths.py`) follows these rules (helpers `kvt/data/fastbuild.py`):
1. **Seeded order, stream, stop when the quotas fill**; never scan everything (`--max-units N`, bins stop when full,
   pool packing stops at `docs_per_family`, eval lengths built only for the items the walk reaches).
2. **Cheap filters first** (arrow prefilter on turn count / language / toxicity / chars); 13-gram decontamination,
   degeneracy, tokenization and special-token checks only on the survivors.
3. **Rank by a cheap length bound, tokenize only what can win**; stop when the quota-th pick beats the next bound.
   Count the chosen rows exactly and rebuild exactly on any miss.
4. **Parallelize what is left**: `--jobs` (default `min(cores, 32)`, `fastbuild.pmap`; same pins at any `--jobs`).

Same inputs + seed give the same pins; a fast path that could differ is checked and falls back to the exhaustive rule.
Existing pins are never rebuilt in place; manifests record `builder_version`. Tests: `tests/data/test_fast_builds.py`.

## Not part of the generic data
Eval benchmarks are never stage-1 or stage-2 data. Task maps (`kvlingo-task`) train on each task's own items and the
receiver's traces (`taskdata/<bench>-v1.json`, Qwen3-counted; non-Qwen3 task runs are refused at plan time).
