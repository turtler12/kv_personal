# Tokenizer / chat-format problems (found 2026-10-22; open)

User rule (2026-10-22): **never use a common default (Qwen) tokenizer or chat format; every token count, length rule
and chat rendering of a model pair uses that pair's own tokenizer and chat format.** Training uses 32k because that was
Qwen3's window; evals are pair-dependent (`kvt/evals/lengths.py`: each model's own tokenizer, chat format and window).

Status: the user decided (2026-10-22) to keep using the existing maps for now; these problems are recorded here and are
NOT fixed. Every map listed under "affected" below was trained on the data described; do not treat a fix as done until
the pools / prompt sets are rebuilt and the maps refit.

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
2. **The ERNIE pair uses the Qwen-cut pool.** `configs/pairs/ernie-0.3b__ernie-21b.toml` has no
   `stage1.docs.name` override, so it gets `generic-mix-v1` (cut with Qwen3-1.7B, `configs/pools/generic-mix-v1.toml`);
   no `generic-mix-v1-ernie` build exists, and nothing checks that a pool's recorded `count_tokenizer` fingerprint
   matches the pair (`kvt/data/sources.py` `PoolSource._ranked`; `kvt/config/validate.py` only compares source vs
   receiver). Affected: the ERNIE smoke job and the migrated ERNIE `sup1k` map. Fix: an ERNIE build + override, and a
   fingerprint check that refuses a mismatched pool for any pair.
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
