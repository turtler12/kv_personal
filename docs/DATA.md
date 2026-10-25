# The canonical data of every generic run

**lily-merge 2026-10-23 (decision 4: nothing defaults to a Qwen tokenizer).** Every pair names its own data pins in a
required `[data]` table of `configs/pairs/<pair>.toml` (`pool` = its stage-1 pool, `prompts` = its stage-2 self-study
set); the presets read them as `"{pool}"` / `"{prompts}"`. A plan-time guard (`kvt.config.validate.
check_data_tokenizers`) refuses any pool, prompt set, task data or generated eval set counted with another tokenizer
than the pair's receiver's, and the pool source refuses a mismatched pin at run time. The pins (lily-merge track C,
docs/MIGRATION.md has their shas and build commands):

| pair(s) | `[data].pool` | `[data].prompts` |
|---|---|---|
| Qwen3 (ladder, 0.6B smoke) | `generic-mix-v4-qwen3` | `generic-selfstudy-v4-qwen3` |
| Ministral-3B -> Mistral-128B | `generic-mix-v4-mistral-128b` | `generic-selfstudy-v4-mistral-128b` |
| GLM-4.7-Flash -> GLM-5.3 | `generic-mix-v4-glm5.3` | `generic-selfstudy-v4-glm5.3` |
| Qwen3.5 0.8B -> 4B, 2B -> 4B / 9B / 27B | `generic-mix-v4-qwen3.5` | `generic-selfstudy-v4-qwen3.5` |
| Qwen3.5-2B / 4B -> Qwen3.8-27B | `generic-mix-v4-qwen3.8` | `generic-selfstudy-v4-qwen3.8` |
| Gemma-4-E2B / E4B -> Gemma-4-31B | `generic-mix-v4-gemma4` | `generic-selfstudy-v4-gemma4` |

**v3 (2026-10-24, D43 / D44): the 6th family `multichat`, both stages.** Real multi-turn chats from WildChat-4.8M
(`allenai/WildChat-4.8M` @ c827c6df, the non-toxic release) in units pin `wildchat-multichat-units-v1`
(`kvt/data/multichat.py`: shape / English / moderation / no empty message / no AutoGPT logs / >= 16,000 chars /
degeneracy (unique word-13-gram ratio >= 0.5, no transcript echo) / no one-paste chats / 13-gram decontamination vs
every eval incl. MRCR and LoCoMo / one conversation per first user message; every count in its provenance), always
rendered as real turns in the receiver's (stage 2) or build model's (stage 1) own template.
* Stage 1 (`configs/pools/generic-mix-v3.toml` = the v2 rule + `multichat`): 48 docs = the build's 48 LONGEST
  conversations as whole chats (`kvt.models.chat.unit_text`), one conversation per doc, then the pool's `max_chars`
  cut; the five v2 families' docs are unchanged; 288 docs, stage 1 reads the first 200 + 32 in key order (38 multichat).
  Qwen3.8 has its own build (its template keeps an empty reasoning block on earlier assistant turns).
* Stage 2 (`python -m kvt.data.selfstudy_build add-multichat --model <receiver> --base <its v1 / v2 set> --pool-pin
  <its v3 pool> --context-len 32768 --answers-cap 1024 --out-pin generic-selfstudy-v3-<r>`): the base set's 1,380 rows
  verbatim + 276 multichat rows from conversations disjoint (uid) from the pair's stage-1 pool: history = the first k
  exchanges (mapped, markers included, exactly an MRCR v2 prompt layout: `tests/data/test_multichat_layout.py`), native
  final user turn = the conversation's own next user message (138 rows) or a refer-back template about user turn j
  (repeat / quote / summarize / continue / what did I ask; 138 rows); history tokens in five bins [128, 2k), [2k, 4k),
  [4k, 8k), [8k, 16k), [16k, 31,744) (56 / 55 / 55 / 55 / 55 rows), at most 3 rows per conversation (one per bin);
  thinking off; 1,656 rows interleaved over 6 families, the first 120 held out; whole prompts <= 31,744 tokens. The
  generic kvlingo recipes size stage 2 for it (n_train 1,536, n_heldout 120, prompt_cap 31,744, context_len 32,768).
* v3 picked 7 junk conversations per build first (the longest-first order: digit expansions, `\uXXXX`-escaped JSON) that
  the word-13-gram filter cannot see. **v4 = the pairs' data** (`configs/pools/generic-mix-v4.toml` = v3's rule on
  `wildchat-multichat-units-v2` = v1's filters + 8b, the junk filter: <= 10% of the chars in whitespace-free runs of
  > 50 chars; 456 conversations dropped); `generic-selfstudy-v4-*` = the same builder on the v4 pools (the builder reads
  the pool's own units pin). v3 stays as legacy.

The v2 pools = v1's rule with the chat units rendered in the receiver's own template (below). The v2 self-study sets =
v1's rule (contexts <= 7,500, user turn <= 8,192) counted in the receiver's own tokenizer and chat head
(`python -m kvt.data.selfstudy_build build --model <receiver> --context-len 9216 --answers-cap 1024 --length-rule v1
--pool-pin <its pool> --out-pin <pin>`), the documents of the pair's stage-1 pool pin excluded by identity (no
re-tokenizing; the old Qwen-counted `web_excluded_rows` rule is not applied), rows whose text encodes to special tokens
of the receiver skipped (none). No FineWeb rows are reserved any more (the synthetic needle evals were dropped).
Builders take an explicit rule and model (`python -m kvt.data.pool build <pin> --rule <rule>`). The sections below
describe the v1 data; v2 differs only as just said.

The canonical thing is the BUILD RULE, not one fixed set of bytes: every pair's data is built the same way (same
sources, same families, same split, same order, same cut rule), with token counts taken in that pair's own tokenizer,
so the resulting documents may differ slightly between tokenizers. Source of truth = the files named below (configs +
pinned data + the builder in `kvt/data`); this page only explains them. Anything not written here or there is not
part of the recipe.

| | stage 1 (base map: moments, solve, held-out NRMSE / nu knee) | stage 2 (KL adapter: train + held-out early stop) |
|---|---|---|
| name | `generic-mix-v1`, built per tokenizer | `generic-selfstudy-v1` (one set, identical for every pair) |
| defined in | `configs/methods/_generic-docs.toml` (+ the pool build, `kvt/data`) | `configs/prompts/generic-selfstudy-v1.toml` + `configs/methods/_selfstudy.toml` |
| what one item is | one document | one user turn = context + instruction, then the receiver's own answer |
| size | 200 train + 32 select docs | 1,280 train + 100 held-out prompts (1,380 rows) |
| length | exactly 32,768 tokens **in the pair's own tokenizer** | prompt <= 8,192 tokens; answer continuation 1,024 tokens (context_len 9,216) |
| families | code, dialogue, web, puzzle, chat (48 docs each in the 240-doc pool) | the same five, 276 rows each, interleaved |
| per-pair? | yes: one build per tokenizer (same sources, order and split; only cut points differ) | v1: one Qwen-counted set for every pair (legacy for non-Qwen3 pairs); v2: one build per receiver tokenizer + chat head (track C) |

## Fast data builds (every builder; user 2026-10-24: "this should never happen again")

Adding anything to a data mix, under any context constraint, must take minutes. The v4 multichat mix took hours on
2026-10-24: every WildChat row (3.2M) turned into Python, every conversation rendered and tokenized in six templates to
pick 48 docs, every cut point of every scanned conversation tokenized, one core per build. Every builder under
`kvt/data` (and the eval first plan, `kvt/evals/lengths.py`) follows these rules (helpers: `kvt/data/fastbuild.py`):

1. **Seeded order, stream, stop when the quotas fill**; never scan everything. (`multichat pin-units --max-units N
   --pin <new>`: seeded file order, early exit; stage-2 multichat rows stop when the bins are full and the history
   ladder stops at the longest open bin; pool packing stops at `docs_per_family`; D29 eval lengths: `LazyLengths`
   builds the prompts the walk reaches, not the eval.)
2. **Cheap filters first**; expensive ones (13-gram decontamination / degeneracy, tokenization, special-token checks)
   only on the survivors. (pin-units: an arrow prefilter on turn count / language / toxic / chars before any Python
   row, one-paste and junk before the 13-grams.)
3. **Length quotas rank by a cheap length and tokenize only what can win.** When the pick must stay exact, rank by an
   upper bound and stop when the quota-th pick beats the next bound (multichat docs: tokens <= utf-8 bytes + 4 per
   turn; ~1,300 of 7,196 candidates tokenized). A fixed "4 x quota by chars" is NOT exact here (dense chats reach 0.78
   tokens / char; it changed a v4 pick). Cut points / bins: count each turn once and add (exact at turn markers) or
   estimate from a measured chars-per-token, then count the chosen rows exactly and rebuild exactly on any miss.
4. **Parallelize what is left**: `--jobs`, default `min(cores, 32)` (`fastbuild.pmap`: forked workers, results in
   order; the same pins at any `--jobs`).
5. **Builds run concurrently; each step starts when its own input exists** (`python -m kvt.data.fastbuild run
   <plan.toml>`: `[[step]]` = `makes` / `needs` / `cmd`; pools of every model together, a model's stage-2 set as
   soon as its pool pin exists; a pool pin is all stage 1 needs).

Exactness: same inputs (+ seed) give the same pins; a fast path that could differ is checked and falls back to the
exhaustive rule. Existing pins are never rebuilt in place (the plan runner skips a pin that exists); new builds record
`builder_version` in their manifest. Measured on the pod CPU (2026-10-24, real inputs, scratch root, outputs compared
byte for byte with the pins):

| build | old path (wall) | fast path (wall, `taskset` 64 cores, `--jobs` 32) | output vs the pin |
|---|---|---|---|
| pool `generic-mix-v4-qwen3` | ~6 min | 39 s (multichat walk: 7,196 candidates, ~1,300 tokenized) | `.jsonl` byte-identical (sha256 c9bb5511...); manifest: only `multichat_build` (walk record, `builder_version`) |
| prompt set `generic-selfstudy-v4-qwen3` (add-multichat) | 175 s (`built_seconds` in its manifest; ~10-12 min wall end to end) | 25 s | `contexts.jsonl` + `multichat_rows.json` byte-identical (d1a89e99..., 1db6e8a9...); manifest: pin names, `builder_version`, seconds |

Not re-timed: the units pin (`multichat pin-units`, ~20 min old) and the eval first plan (D29 lengths, 25+ min old
single core); their fast paths are covered by the CPU tests (`tests/data/test_fast_builds.py`) only.

## Stage 1 docs: `generic-mix-v1`
- **v2 rule** (`configs/pools/generic-mix-v2.toml`, lily-merge track B): v1's rule + `chat_render = "receiver"`: the
  583 chat units (stored in Qwen3 markup) are parsed back into messages and rendered in each build model's OWN chat
  template (`kvt/data/chatunits.py`, `kvt.models.chat.unit_text`). Its Qwen3 build is byte-identical to
  `generic-mix-v1`; the non-Qwen pairs get `generic-mix-v2-<tokenizer>` (track C, docs/MIGRATION.md).
- Each doc concatenates units of one family (code files of a repo, meeting transcripts, web pages, puzzles, chats)
  until it reaches 32,768 tokens in the tokenizer of the pair (rule, 2026-10-21; before that the count was always the
  Qwen3-1.7B tokenizer, so Mistral / GLM had to use 31,500 / 31,488).
- Doc order = key order over the whole pool (`families = {}`, no quotas); the first 200 are the train docs, the next
  32 the select docs (held-out NRMSE, the nu knee, k selection). Stride 16 for the train docs (every 16th position),
  stride 1 for the select docs. seed 0.
- Units come from the POOL side of the split: `sha256('generic-v1\0side\0' + group)[:8] % 10 == 0`.
- The rule is written once in `configs/pools/generic-mix-v1.toml` (applied by `kvt/data/pool.py`). Every build reads
  the same units: the pin `generic-mix-units-v1`, the 8,968 pool-side candidate units of the original builder, with
  its pinned HF sources, filters, decontamination and order in its provenance. A doc gets one unit after another
  until the joined text reaches 32,768 tokens, so a doc is usually longer and stage 1 takes its first 32,768 tokens
  (with the model's `seq_prefix`, e.g. Mistral's `<s>`, counted in). 48 docs per family, 240 in all; their ids put key
  order equal to file order (first 200 = 40 per family).
- One pin per tokenizer (`builds` in that file), named in the pair config (`[data].pool`; until 2026-10-23
  `map_override "stage1.docs.name"`):
  `generic-mix-v1` (Qwen3-1.7B tokenizer, the Qwen pairs; byte-identical to the original 2026-10-16 file),
  `generic-mix-v1-mistral-128b` (Mistral pair), `generic-mix-v1-glm5.3` (GLM pair), `generic-mix-v1-qwen3.5` (Qwen3.5
  pair; Qwen3.5-4B tokenizer). A build is made once on CPU (`python -m kvt.data.pool build <pin> --rule generic-mix-v1 --cache-dir <HF hub
  cache>`, reads `generic-mix-units-v1`, writes `data/<pin>/` on hot) and pushed to durable; a pair whose pin is not
  there stops before any step with that command in the error. The maps fitted at 31,500 /
  31,488 tokens of the Qwen-cut pool are read-only legacy entries.

## Stage 1 long docs: `longdoc-v1` (natural mode)
- `configs/pools/longdoc-v1.toml`, `mode = "natural"` in `kvt/data/pool.py`: one row = ONE natural document (a code
  repo, a PG19 book, a Hansard bound volume), never packed, no char cap. Eligible when its natural length reaches
  `doc_tokens` = L1 = min(context_max of source, receiver) in the pair's own tokenizer (`doc_tokens = "L1"`, resolved
  per build: 262,144 for Ministral-3B -> Mistral-128B); the stored doc is its head, cut at a whitespace just past L1
  tokens. Families code / books / dialogue (chat and puzzle dropped), up to 96 docs each from the stream side; a
  family that falls short is reported (`provenance.shortfalls`), not raised, and the rows interleave the families in
  proportion to their docs.
- Units pin `longdoc-units-v1` (`kvt/data/longdoc.py`, `scripts/longdoc_units_export.py` + `python -m kvt.data.longdoc
  pin`): 3,362 whole documents, units.jsonl sha256 c6795734... (7.46 GB; on the pod's hot disk only, NOT on
  /workspace: it is over the 5 GB data limit). Stream side: code 1,269, books 1,185, dialogue 556. NOTE: this pin
  predates the fix of the exporter's special-file rebuild (it passed the raw `--max-repo-chars 0` instead of the
  resolved cap, so the 579 code repos that hold a file with a special-token string (`<s>`, `[INST]`, ...) were
  dropped WHOLE instead of losing only those files: a bias away from NLP / HTML-heavy repos). The code is fixed; a
  re-export would add such repos, which interleave by order key and change the nested selection, so it must be a new
  pin, never v1 rebuilt in place. Licences as the pin records them: code rows `meta.licenses` (a list), books none
  (the emozilla/pg19 mirror states none; deepmind/pg19 is apache-2.0), dialogue none per row (Hansard cc-by-4.0 in the
  units provenance).
- Pool pin `longdoc-v1-mistral-128b` (built 2026-10-23 on the pod, 495 s on 16 CPU threads): 288 rows = 96 code /
  96 books / 96 dialogue (no shortfall; the first 96 stream units of each family all reach L1), every doc 262,144 -
  262,199 content tokens (+ `<s>`), 0.33 GB, jsonl sha256 355bc9ba...; no Qwen chat markup in any row.
- Recipes `s1_ld200x32k` (E1: 200 x 32,768, quotas 72 / 64 / 64) and `s1_ld25x256k` (E2: 25 x 262,144, the first
  9 / 8 / 8 docs per family of the same pool), stage 1 only. Checked on the pod with the stage-1 reader: E2's 25 docs
  are E1's first 9 / 8 / 8 per family, E1's doc is the 32,768-token head of the same document, both 6,553,600 tokens,
  every doc opens with `<s>` (id 1) and holds no other special id.

## Mistral long-document round (`configs/pipelines/archive/mistral-longdoc.toml`)
- Rounds 0 + 1 of the judged plan: R0 natives (source + receiver) + receiver qonly, B0 `sup1k_nu16` / `s1_nu16`
  (generic-mix-v1-mistral-128b, 200 x 32,768), E1, E2; evals `ruler_mistral` (13 tasks x 7 windows 4k ... 256k;
  `screen_n = 455` = 5 per cell, `pass = "full"` = 10 per cell) + `mrcr`. `mistral-longdoc-r0.toml` = round 0 alone
  (the same keys; run it first and report).
- `[speed]`: `tensor_parallel = 4` (every step; the 262,144 capture and the 256k mapped evals only fit TP 4, and the
  mapped 262,071-token RULER items use the 12.5% memory reserve: 6.9 + 67.3 + 75.1 GB of 150.1 per GPU),
  `prefill_chunk = 8192`, `moments_device = "cpu"` (the fp64 sums on the hosts, sharded over the ranks; the stats
  step is sized for the capture alone and the plan warns under any other value), `moments_checkpoint_docs = 1000`
  (no mid-capture checkpoints: each would be another ~49.7 GB in `/root/kvt/resume`), `retries = 1`.
- Disk: every stats node writes ~49.7 GB of fp64 sums (any doc length). `/root/kvt/stats/ministral-3b__mistral-128b`
  is a symlink to `/dev/shm/kvt_stats/ministral-3b__mistral-128b`. B0's stats (`dfe561a8...`) are on durable and are
  restored (49.7 GB) for the `s1_nu16` fit; E1 and E2 write one each. All three at once = 149 GB of /dev/shm. Run
  round 0 first, delete the hot copy of the B0 stats once `s1_nu16` is fitted (durable keeps it; a fitted map's
  stats are never rebuilt), then round 1 needs 99.4 GB (E1 + E2); if /dev/shm has less than ~110 GB free then,
  delete each round-1 stats dir after its fit (49.7 GB peak).
- Slot cache: off by default (`KVT_SLOT_CACHE=on` enables it). A 262,144-token doc is ~7.6 GB of slots (both models), E1 / E2 ~190
  GB each, and the cache (on the root disk, budget half of free + held) would evict the other pipelines' entries; no
  entry would be reused in this round anyway.
- S0 smoke before the round (GPU, all 4 H200 free): `kvt perf --pair ministral-3b__mistral-128b --stage stage1 --map
  s1_ld25x256k --n 1 --speed-of configs/pipelines/archive/mistral-longdoc.toml` (one 262,144-token capture at TP 4 with host
  moments + the solve; prints s/doc and the peak GiB per GPU; writes no stats) and `kvt run
  configs/pipelines/archive/mistral-longdoc-s0.toml` (sup1k_nu16 mapped on the first 80 ruler_mistral items: 78 cells at 4k
  ... 128k + 2 at 262k, TP 4; these rows are the round's own).

## Stage 2 prompts: `generic-selfstudy-v1`
- Units come from the SELF-STUDY side of the same split (`... % 10 == 1`): same families and sources as stage 1, never
  the same repo / meeting / page.
- Context: the unit's first <= 7,500 tokens, cut at the last newline (else the last ". ") in the second half.
- Instruction: one template per row, `int(sha256("generic-v1\0template\0" + row_id), 16) % len(templates)`:

| family | thinking | instruction templates |
|---|---|---|
| code | off | implement (docstring + reimplement one function/class) / complete the truncated last file / explain / pytest tests / refactor + type hints |
| dialogue | off | summarize / what did {speaker} argue or propose and what was decided / action items, decisions, votes / what was discussed about {topic} |
| web | off | summarize / main argument + evidence / central topic + key facts / continue the cut-off text |
| puzzle | on | "Solve the problem step by step." |
| chat | on | none: the context is the whole user turn |

  Exact wording: `configs/prompts/generic-selfstudy-v1.toml`. "thinking" passes through the receiver's rule:
  toggle (Qwen3) = per row as above, always (GLM-5.3) = on, never (Mistral) = off.
- User turn = `context + "\n\n" + instruction` (chat: the context alone), wrapped in the receiver's chat template.
- Rows: 1,380 = 276 per family, row i of family `(code, dialogue, web, puzzle, chat)[i % 5]`; rows 0-99 (20 per
  family) are the held-out set, rows 100-1379 the train set. Rows whose prompt exceeds 8,192 receiver tokens are
  skipped (none for the Qwen / Mistral / GLM tokenizers: the cut was counted in Qwen3-8B tokens, which is the
  longest of the three).
- Stage-2 example: model A prefills the whole user turn (`mapped = "context+instruction"`), the map turns A's cache
  into B's, and B is trained by forward KL to its own stored answer to that prompt (sampled once, cap 1,024 tokens),
  over the first 1,024 tokens of the assistant turn including thinking (`supervise = "both"`).
- Identity: `prompt_sha = h16([[id, assembled_text, thinking], ...])`; a re-spelled but equal TOML keeps every key.

## Not part of the generic data
Eval benchmarks are never used for stage 1 or stage 2 docs (their own-doc / domain corpora are separate, per eval:
`evalmatched:<bench>`, `domain:<pool>`). Task maps (`kvlingo-task`) train on each task's own items instead.
