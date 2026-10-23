# Tokenizer / chat-format problems (found 2026-10-22; fixed 2026-10-23 by lily-merge tracks A / B / C)

Fix status (user decision 5, 2026-10-23: fix EVERY item; docs/MIGRATION.md tracks A / B / C):

| item | status |
|---|---|
| 1 stage-1 chat units in Qwen3 markup | FIXED (track B code, track C pins): `configs/pools/generic-mix-v2.toml` (`chat_render = "receiver"`) parses each unit back into messages (`kvt/data/chatunits.py` + `chat.parse_unit` with the stored format named in `configs/data_tokenizers.toml [chat_units]`, lossless) and renders it in the build model's own template (`chat.unit_text`); a Qwen3 build reproduces `generic-mix-v1` byte for byte, so the Qwen3 pairs keep v1; pins `generic-mix-v2-mistral-128b`, `-glm5.3`, `-qwen3.5` (also the Qwen3.8 pair's), named in each pair's `[data].pool`; Gemma: its session builds `generic-mix-v2-gemma4` (docs/MIGRATION.md) |
| chat rows of the tasks family as plain "User:/Assistant:" text (`generic-selfstudy-tasks-qwen3-v2`) | FIXED (track B code, track C pin): chat rows store real turns (`messages`), rendered by the receiver's template as prior turns, the question a new native user turn; pin `generic-selfstudy-tasks-qwen3-v3` (the `sup1k_tok_tasks*` recipes; one position gate missed by one row, recorded: docs/MIGRATION.md) |
| MRCR flattened into a plain transcript | FIXED (track B): real multi-turn chat in each receiver's format (re-keyed MRCR) |
| 2 the Qwen-cut pool without an override | FIXED by removal (decision 8, lily-merge track A) |
| 3 stage-2 prompt set cut with Qwen counts | FIXED (track A guard, track C pins): v1's rule counted in each receiver's own tokenizer and chat head (`selfstudy_build build --length-rule v1`): `generic-selfstudy-v2-mistral-128b`, `-glm5.3`, `-qwen3.5`, `-qwen3.8`, named in each pair's `[data].prompts`; `check_data_tokenizers` refuses a set counted with another tokenizer |
| 4 web-unit exclusion in Qwen tokens | REPLACED (user, D19; track C): the v2 self-study pins exclude exactly the documents of the pair's stage-1 pool pin by identity (`--pool-pin`; no re-counting; 0 units for every v2 pool); the builder applies no web_excluded_rows rule. Residue kept: the frozen units pin's web candidates were drawn by the legacy builder without those 232 rows (5 self-study-side docs; docs/MIGRATION.md) |
| 5 DevEval eval file built with a 28k Qwen rule | FIXED (track C): `eval-deveval-v2` (`kvt/evals/benches/deveval_build.py`, no length rule; loader v2; `peewee.sort_models` in, `playhouse.signals.Signal.disconnect` out) |
| dormant `[items] filter_tokenizer` | FIXED (track A; re-keyed every result) |
| task data in Qwen3-1.7B counts | GUARDED (track A: `configs/data_tokenizers.toml taskdata`; a non-Qwen3 task map / control is refused at plan time); per-tokenizer task data deferred until a non-Qwen experiment needs it |

User rule (2026-10-22): **never use a common default (Qwen) tokenizer or chat format; every token count, length rule
and chat rendering of a model pair uses that pair's own tokenizer and chat format.** Training uses 32k because that was
Qwen3's window; evals are pair-dependent (`kvt/evals/lengths.py`: each model's own tokenizer, chat format and window).

History: on 2026-10-22 the user decided to keep using the existing maps for now and to record these problems; every
map listed under "affected" below was trained on the data described; do not treat a fix as done until the pools /
prompt sets are rebuilt and the maps refit (the table above says which are).

## Active (changes results today)

1. **Stage-1 documents contain Qwen3 chat markup, in EVERY pool.** The shared units pin `generic-mix-units-v1` holds 583
   chat units (of 8,968) pre-rendered by the old builder in the Qwen3 chat template (`~/kvt_ref/kvt/generic_data.py`
   `_chat_units` / `reasoning_corpus.render`: `<|im_start|>user ... <|im_end|> <|im_start|>assistant <think> ...`).
   `kvt/data/pool.py` only re-cuts units per tokenizer, so every pool inherits them: measured 48 of 240 docs (20%) with
   `<|im_start|>` / `<think>` in `generic-mix-v1`, `-mistral-128b`, `-glm5.3`, `-gemma4` (and the Qwen3.5 pool built
   the same way). Affected: every map's stage 1 (moments, nu knee, k selection) for Mistral, GLM, Gemma, Qwen3.5 /
   Qwen3.8 (another model's chat format as plain text / foreign special tokens) and, arguably, Qwen3 (its own format,
   but chat-templated text where plain documents were meant). Fix: store chat units as role / content and render each
   build with that model's own `ChatFormat` (or as plain text), rebuild the pools, refit.
2. **RESOLVED 2026-10-23 (lily-merge, decision 8): the pair that ran on the Qwen-cut pool without an override was
   removed from the repo** together with its model family (configs, recipes, suites, code paths; docs/MIGRATION.md).
   The plan-time / runtime check that refuses a pool whose `count_tokenizer` fingerprint differs from the pair's
   receiver is the A7 guard of the lily-merge plan (status in docs/MIGRATION.md).
3. **The stage-2 self-study prompt set was cut with Qwen counts.** `configs/prompts/generic-selfstudy-v1.toml` (contexts
   cut to 7,500 Qwen3-8B tokens, MIN_CONTEXT / max_prompt 8192 in Qwen3-8B tokens, code packing in Qwen3-1.7B counts);
   one byte-identical set for every pair (`docs/DATA.md`). The runtime `prompt_cap` uses the receiver's tokenizer, but
   the row set and its length rules are Qwen's. (Its 1,380 contexts carry NO chat markup: 0 `<|im_start|>` / `<think>`,
   checked 2026-10-22; stage-2 targets are each receiver's own answers in its own format.) Affected: stage 2 (answers, training, held-out) of every non-Qwen3
   pair. Fix: `generic-selfstudy-v1-<tokenizer>` builds with the same rule.
4. **Pool web-unit exclusion counted in Qwen tokens.** The units pin drops the first 232 FineWeb-long docs reaching
   32,768 Qwen3-1.7B tokens (`web_excluded_rows`), reused by the self-study set. Small effect (which web units are
   candidates); every pool inherits it.
5. **The frozen DevEval eval file** (`deveval/deveval-eval-v1.json`) was built with a 28k Qwen3 prefill rule (one
   scorable item, `peewee.sort_models`, dropped). Same item set for every pair, but chosen with Qwen counts. Fix:
   rebuild without the length rule (needs a new raw-pin file).

## Dormant / legacy (no effect today)

* `configs/globals.toml [items] filter_tokenizer = "qwen3-1.7b"` and the `uses_filter` / `filter_tok` plumbing
  (`kvt/evals/benches/core.py`, `sources.py`, `kvt/evals/run.py`, `kvt/pipeline/steps.py`, `kvt/analysis/results.py`,
  `kvt/analysis/plot.py`, `kvt/migrate/driver.py`): no bench filters by length since fair-evals, so nothing counts with
  it; it is still hashed into every result key, so removing it is a deliberate re-key of every result (do it at the
  next planned re-key).
* `taskdata/<bench>-v1.json` task pools and `configs/methods/_tasks.toml` counts were built with Qwen3-1.7B counts and
  the Qwen head; only Qwen3 pipelines run task maps / controls today (a non-Qwen pair would fail loudly). Rebuild per
  tokenizer before any non-Qwen task run.
* Legacy Mistral / GLM maps (`legacy_sup1k*`) were trained on the Qwen-cut pool; labelled legacy, never compare.
* Docs quoting lengths "in Qwen3 tokens" (BENCHMARKS.md, METHODS.md, `configs/evals/gen.toml` comments) are
  illustrative only.

## Checked and compliant

Eval item lengths, windows and the by-length plots (`kvt/evals/lengths.py`, `kvt/analysis/plot.py`) use each decoding
model's / pair receiver's tokenizer and chat format; `kvt/models/chat.py` has no default format; stage-1 selection,
`count_prefix` / `seq_prefix`, `answers_cap`, `prompt_cap` and `trace_tokens` count with the pair's tokenizer; the
Mistral, GLM, Gemma, Qwen3.5 and Qwen3.8 pairs select their own pool builds (cut with their tokenizers; issue 1 is
about the units' content, not the cut).
