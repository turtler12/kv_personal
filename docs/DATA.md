# The canonical data of every generic run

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
| per-pair? | yes: one build per tokenizer (same sources, order and split; only cut points differ) | **no: byte-identical text for every pair** |

## Stage 1 docs: `generic-mix-v1`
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
- One pin per tokenizer (`builds` in that file), named in the pair config (`map_override "stage1.docs.name"`):
  `generic-mix-v1` (Qwen3-1.7B tokenizer, the Qwen pairs; byte-identical to the original 2026-10-16 file),
  `generic-mix-v1-mistral-128b` (Mistral pair), `generic-mix-v1-glm5.3` (GLM pair), `generic-mix-v1-qwen3.5` (Qwen3.5
  pair; Qwen3.5-4B tokenizer). A build is made once on CPU (`python -m kvt.data.pool build <pin> --cache-dir <HF hub
  cache>`, reads `generic-mix-units-v1`, writes `data/<pin>/` on hot) and pushed to durable; a pair whose pin is not
  there stops before any step with that command in the error. The maps fitted at 31,500 /
  31,488 tokens of the Qwen-cut pool are read-only legacy entries.

## Stage 1 long docs: `longdoc-v1` (natural mode; not built yet)
- `configs/pools/longdoc-v1.toml`, `mode = "natural"` in `kvt/data/pool.py`: one row = ONE natural document (a code
  repo, a PG19 book, a Hansard bound volume), never packed, no char cap. Eligible when its natural length reaches
  `doc_tokens` = L1 = min(context_max of source, receiver) in the pair's own tokenizer (`doc_tokens = "L1"`, resolved
  per build: 262,144 for Ministral-3B -> Mistral-128B); the stored doc is its head, cut at a whitespace just past L1
  tokens. Families code / books / dialogue (chat and puzzle dropped), up to 96 docs each from the stream side; a
  family that falls short is reported (`provenance.shortfalls`), not raised, and the rows interleave the families in
  proportion to their docs.
- The units pin `longdoc-units-v1` (one row per natural document, with its split `side`) does not exist yet; until it
  does, `python -m kvt.data.pool build longdoc-v1-mistral-128b --rule longdoc-v1 ...` and any stage-1 read of the pool
  stop with a message naming it.
- Recipes `s1_ld200x32k` (200 x 32,768) and `s1_ld25x256k` (25 x 262,144, the first 9 / 8 / 8 docs per family of the
  same pool: nested), stage 1 only; pipeline `configs/pipelines/mistral-longdoc.toml` (moments on the host:
  `speed.moments_device = "cpu"`; stats steps sized by the capture, fits by what they run:
  `kvt.models.placement.step_need`).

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
