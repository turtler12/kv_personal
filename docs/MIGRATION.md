# Migration notes

## lily-merge 2026-10-23

Branch `lily-merge` = `lily` fast-forwarded to `datamix` (fair-evals, the overnight datamix work, token features),
then the user decisions of 2026-10-23 (binding; the canonical recipe and its decision log are
`docs/CANONICAL_RECIPE.md`). The work is split in three tracks; this section is filled in as each lands.

| track | what | status |
|---|---|---|
| A | merge, canonical recipe, token features for `qwen3_5` / `mla_dsa` sources, ERNIE removal, `filter_tokenizer` removal, per-pair `[data]` + data-tokenizer guard, explicit-model builders, docs | done (this branch) |
| B | chat rendering: multi-turn chat API, stage-1 chat units in the receiver's template, stage-2 chat rows as real prior turns, MRCR as a real multi-turn chat | done (this branch; code + CPU tests, no pins) |
| C | per-pair pins on the pod (pools, self-study sets, tasks v3, DevEval v2), `[data]` of the non-Qwen3 pairs, removal of the `tests/pins_pending.py` marks | open |

Legacy eval format: the coordinator tags `lily` as `legacy-evals-v1` before pushing the merge; results of the old
eval format are read under that tag only (BENCHMARKS.md "Legacy").

### Canonical generic map per source adapter (decision 2)

| source adapter | pairs | canonical recipe (`configs/recipes.toml`) | note |
|---|---|---|---|
| `gqa` | Qwen3 ladder, qwen8b-task generic map | `sup1k_tok` = `sup1k` + `stage1.token_features = "embed_t_tm1"` | GPU-validated (reports/1023_*) |
| `gqa` | Ministral-3B -> Mistral-128B | `sup1k_nu16_tok` (its `sup1k_nu16` + token features; user F1) | to be refit |
| `qwen3_5` | Qwen3.5 / Qwen3.8 pairs | `sup1k_s2` (EXPLICIT non-token) | `sup1k_s2_tok` defined; switch after a GPU smoke |
| `mla_dsa` | GLM-4.7-Flash -> GLM-5.3 | `sup1k` (EXPLICIT non-token) | `sup1k_tok` works for it; switch after a GPU smoke |
| `gemma4_kv` | Gemma-4 pairs (branch gemma4) | the gemma4 branch's non-token recipe | token features not implemented for gemma4_kv (refused) |

Task-specific maps (`task_*` of qwen8b-task) keep the non-token recipe (user F2). Experiment pipelines (datamix-8b,
tokfeat-*, chainrev, selfstudy-*, mistral-longdoc*, vt-think, recipe-block) are unchanged records.
`tests/config/test_canonical_recipes.py` checks every production pipeline's generic map.

### Token features beyond GQA (decision 2)

`ModelAdapter.token_features` (True on `GqaAdapter`, `Qwen35Adapter`, `MlaDsaAdapter`) replaces the GQA-only refusal
of `kvt/fit.py`; any other adapter (incl. an unknown one) is refused by name (`kvt.fit.check_token_source`). Qwen3.5
= option A: the token block joins every feature group (k, v and the DeltaNet h); `tok` / `tokwin` are replicated slots
under DeltaNet head sharding (`kvt/dist/shard_deltanet.py REPLICATED_SLOTS`). CPU exactness tests:
`tests/models_qwen35/test_qwen35_tokfeat.py`, `tests/models_mla/test_mla_tokfeat.py` (shared checks
`tests/stage1/tokfeat_checks.py`).

GPU smoke list (before switching those canonical recipes): `sup1k_s2_tok` on a Qwen3.5 pair (stage 1 + stage 2 +
2 eval examples, incl. tensor-parallel stage 2 with the split source prefill: `tests/tp/test_tokfeat_tp.py` covers GQA
only), `sup1k_tok` on the GLM pair.

### Removed: ERNIE (decision 8)

Deleted: `configs/models/ernie-{0.3b,21b}.toml`, the pair `ernie-0.3b__ernie-21b`, the smoke job, the suite `ernie3`,
the `ernie4_5` chat format, `GqaFamily("ernie4_5" / "ernie4_5_moe")`, the `kvt/migrate/legacy.toml` entries, and the
ERNIE-only code paths: the even/odd `"interleaved"` RoPE convention (`RopeSpec` / `RotaryCodec` / the GQA rope check)
and the GQA expert-parallel MoE path of `kvt/dist/shard.py` (`shard_moe_block`, `moe_experts`, `moe_cuts`); a GQA MoE
block is now refused loudly (`refuse_moe`; user F7: the GQA expert-parallel TP coverage is gone; GLM's MoE sharding,
`kvt/dist/moe.py`, is untouched). Tests, fixtures and goldens no longer carry ERNIE (the ERNIE-only goldens were
deleted, the multi-model ones stripped); `tests/guards/test_no_ernie.py` keeps it that way. Results and maps on disk
are untouched; `reports/` and `scratchpads/` keep their history. `docs/TOKENIZER_ISSUES.md` item 2 is resolved by the
removal.

### Removed: the synthetic needle eval and its FineWeb reservation (user, D26)

The ALBATROSS-style key / value needle evals in FineWeb haystacks (`needle2s_*` / `needle2c_*`, legacy toolkit) and
the reservation of FineWeb rows [200k, 250k) as their haystacks (`registry.NEEDLE_PROTECTED_ROWS`) are dropped: no
FineWeb row is reserved for any new pin. Neither existed in the `kvt/` tree any more (they lived in the legacy toolkit,
`/root/kvt_ref`); their results on disk stay. New exporters (track C) must not skip that row range.

### Removed: `[items] filter_tokenizer` (decision 5) - RE-KEYS EVERY RESULT

The dormant Qwen3-1.7B filter tokenizer (no bench filtered by length since fair-evals) and its plumbing are gone:
`globals [items].filter_tokenizer`, `ItemRules.filter_tokenizer`, `sources.filter_tokenizer`, `BenchBase.uses_filter`,
the `filter_tok` parameter of every bench loader / `eval_items` / `EvalWork` / `run_loaded` / `item_list`, and the
migrate driver's Qwen tokenizer load. Every RESULT key changes (the items globals section is hashed into
`result_key`): natives, mapped / control arms, traces, and through the traces keys the task maps' stage-2 inputs.
Answer-set keys, stats keys and generic map keys do NOT change. Goldens recomputed: `tests/config/test_config_keys.py`
(PINNED_RESULTS, PINNED_ARMS), `tests/evals/test_longctx.py`.

### Per-pair data and the data-tokenizer guard (decision 4)

* Every pair TOML has a REQUIRED `[data]` table: `pool` (its stage-1 pool pin) and `prompts` (its stage-2 self-study
  set). The presets name them as the slots `"{pool}"` / `"{prompts}"` (`configs/methods/_generic-docs.toml`,
  `_selfstudy.toml`), filled from the pair (`kvt.config.load.PAIR_SLOTS`); a recipe's own override still wins
  (`sup1k_tok_copy` names its Qwen pin explicitly, and is refused on a non-Qwen3 pair).
* Plan time: `kvt.config.validate.check_data_tokenizers` refuses a pool (model of its `configs/pools/*.toml [builds]`
  entry), prompt set (`provenance.count_tokenizer`), task data or task control (`configs/data_tokenizers.toml
  taskdata`) or generated eval set (`[benches.ruler_gen]`) counted with another tokenizer than the receiver's.
  Run time: the pool source refuses a pin whose manifest fingerprint differs; `kvt.fit` refuses a prompt set whose
  recorded fingerprint differs.
* Qwen3 pairs: `generic-mix-v1` / `generic-selfstudy-v1`, byte-equal to the old defaults: every Qwen3 map key is
  unchanged (golden in `tests/config/test_data_tokenizer_guard.py`).
* Mistral, GLM, Qwen3.5 / Qwen3.8 pairs: `[data].pool` = their existing per-tokenizer pool (moved from
  `map_override "stage1.docs.name"`, same keys); `[data].prompts` is still the Qwen-counted `generic-selfstudy-v1`,
  so their plans are REFUSED until track C names their own v2 sets. Every test that plans them is marked
  `tests/pins_pending.py PINS_PENDING` (xfail strict): track C removes the marks and that file.
* Builders take an explicit rule and model: `python -m kvt.data.pool build <pin> --rule <rule>` (and `pin-units
  --rule`); `kvt.data.selfstudy_build check-v1` / `LegacyV1Fit` are the legacy v1 reproduction proof only.

### Chat rendering (track B, decision 6)

* **One multi-turn API** (`kvt/models/chat.py`): `Message(role, content, reasoning)`; `ChatFormat.render` lays out a
  whole conversation exactly as each pinned template does (fields `user_open` / `user_close` / `assistant_end`, the
  rendered reasoning block `turn_think`, strip rules, `block_when`, `no_think`, `past_reasoning`, `merge_users`);
  `conversation_ids` = real prior turns (the mapped prefix) + a NEW native final user turn, split asserted to be a token
  boundary; `unit_text` = a conversation as stage-1 document text; `check_plain` = no special tokens in message text.
  Past reasoning at each template's default kwargs: Qwen3 / Qwen3.5 / GLM-4.7-Flash DROP it before the last user
  message; Qwen3.8 (`preserve_thinking` defaults to true), Mistral (`[THINK]` chunks) and GLM-5 (`clear_thinking`
  defaults to false) KEEP it. Pinned by `tests/models/test_chat_multiturn.py` (text vs the vendored templates in
  `tests/models/data`, ids vs the pinned tokenizers).
* **B0 (F10)**: Qwen3.8's `think_system` became Gemma's `head_think` (option-substituted), `head_for(thinking: bool |
  None)`; one-turn byte goldens unchanged.
* **Stage-1 pools (6a)**: `configs/pools/generic-mix-v2.toml` = v1's rule + `chat_render = "receiver"` (chat units
  parsed back losslessly by `kvt/data/chatunits.py` and rendered with the build model's template, thinking-off opener,
  the final assistant turn's reasoning block as the template shows it, start tokens removed; units with special-token
  text dropped and counted: 0 of 583 for every current tokenizer). Its Qwen3 build reproduces `generic-mix-v1` byte for
  byte (pod test on the real pins), so the Qwen3 pairs keep v1. `[builds]` values may be `{model, units}`. Qwen3.5 and
  Qwen3.8 render a one-exchange unit identically: `generic-mix-v2-qwen3.5` serves the 2B -> Qwen3.8 pair (no
  `-qwen3.8` pool needed).
* **Stage-2 chat rows (6b, 6c, F3)**: a contexts row may carry `messages` (empty `context`): `PromptRow.history`; the
  example's prefix = the opener + the prior turns in the receiver's format, the self-study question = a new native
  user turn under either `mapped` value; answer sets / OpenRouter requests send the real turns (strict re-encode check
  through `conversation_ids`). `prompt_sha` adds the history only for such rows: every existing set keeps its sha
  (verified on the pod for v1, L32k, chain, copy, tasks v1 / v2). v1's chat family is single user prompts (no change).
* **tasks family (decision 7 code)**: chat rows store the packed conversations as real turns (`messages`: prompt and
  answer stripped, the answer's reasoning kept for the receiver's template to drop or keep); golds are generated and
  verified on the plain transcript (sidecar `plain`; quotable chat units no longer include a role label);
  `BudgetFit.chat_prompt_tokens` counts `conversation_ids` in the receiver tokenizer; MRCR decontamination by the
  receiver-window rule (F11: whole conversations of the bins that fit the receiver's window, user requests of the rest;
  Qwen3 = bins 0-2 as before) over message contents + reasoning. Track C builds `generic-selfstudy-tasks-qwen3-v3`.
  Not yet handled for a KEEP-reasoning receiver (Mistral / GLM-5 / Qwen3.8 tasks families, deferred): the visible
  reasoning is not checked for look-alikes of the quoted units.
* **MRCR (6d)**: loader v2 (`Record.history` / `BenchItem.history`; template `context = ""`), the history = real prior
  turns in each receiver's format (mapped), the ask a new native user turn; `Prompt.messages` replaces `Prompt.user`
  (what an API backend receives). Re-keys MRCR results only (RULER keys unchanged; goldens in
  `tests/evals/test_longctx.py`).

### What re-keys

* Every eval result (filter_tokenizer, track A); MRCR again (multi-turn, track B: loader v2); DevEval when its v2
  eval file lands (track C).
* Every map of the Mistral, GLM, Qwen3.5 / Qwen3.8 and Gemma pairs, through their new pools and prompt sets (track C;
  the user redoes the maps).
* `sup1k_tok_tasks*` (tasks v3, track C); task maps (their traces' result keys, this track).
* NOT: Qwen3 pools, `generic-selfstudy-v1` and the Qwen3 generic maps (`sup1k`, `sup1k_tok`): only their evals rerun.

### Pins (track C; new names, never overwrite an existing pin)

Self-study / stage-2 documents of a new pin exclude exactly the documents of the pair's stage-1 pool pin, matched by
document identity (uids read from the pool pin), with no re-tokenizing or re-counting of stage 1 (user, D19); the old
`web_excluded_rows` rule (first 232 FineWeb-long docs reaching 32,768 Qwen tokens) is not used for any new pin (old
pins untouched). No FineWeb rows are reserved (D26).

| pin | tokenizer | used by | status |
|---|---|---|---|
| `generic-mix-v1`, `generic-selfstudy-v1` | Qwen3 | Qwen3 pairs | unchanged |
| `generic-mix-v2-mistral-128b` / `generic-selfstudy-v2-mistral-128b` | mistral-128b | Ministral -> Mistral | track C |
| `generic-mix-v2-glm5.3` / `generic-selfstudy-v2-glm5.3` | glm5.3 | GLM (answers: paid OpenRouter, only when GLM is refit; F6) | track C |
| `generic-mix-v2-qwen3.5` / `generic-selfstudy-v2-qwen3.5` | qwen3.5-4b | Qwen3.5 pairs | track C |
| `generic-selfstudy-v2-qwen3.8` (+ `generic-mix-v2-qwen3.8` if its render differs) | qwen3.8-27b | Qwen3.5-2B -> Qwen3.8-27B | track C |
| `generic-selfstudy-tasks-qwen3-v3` | qwen3-8b | `sup1k_tok_tasks*` | track C |
| `eval-deveval-v2` | none | deveval, deveval_think | track C |
| `generic-mix-v2-gemma4`, `generic-selfstudy-v2-gemma4` | gemma-4-31b | the 4 Gemma pairs | Gemma session (below) |

### Gemma handoff

* After merging lily: add the Gemma build to the v2 pool rule (track C names it), build the pool and the self-study set
  with the commands track C records here, and set each Gemma pair's `[data]` (required: `load_pair` refuses a pair
  without it). The data-tokenizer guard refuses the Gemma pipelines until those pins exist.
* `gemma4_kv` adapters keep `token_features = False` (the default): a token-feature recipe on a Gemma source is refused.
* Chat format fields for `gemma4` (track B6, read from the pinned `google/gemma-4-31B-it@842da379` chat_template.jinja;
  verify `gemma4_e2b` against its own template): `user_open = "<|turn>user\n"`, `user_close = "<turn|>\n"`,
  `assistant_end = "<turn|>\n"` (assistant head `<|turn>model\n`), `turn_think = ("<|channel>thought\n",
  "\n<channel|>")` (NOTE the newline before `<channel|>` in a RENDERED history turn, unlike the generation layout of
  `join_turn`), `think_strip = "none"`, `content_strip = "space"` (`strip_thinking(...) | trim`), `user_strip =
  "space"` (`| trim`), `after_think_strip = "none"`, `block_when = "reasoning"`, `no_think = ""`, `past_reasoning =
  "drop"` (thinking gate: only turns after the last user message; `preserve_thinking` applies to tool calls only),
  `merge_users = None` (consecutive users are separate turns; consecutive assistant messages merge into one model
  turn, which `render` refuses). Add a `gemma4` case to `tests/models/test_chat_multiturn.py` (vendor the template).
  Its pool chat units then read `<|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n{think}\n<channel|>
  {answer}<turn|>` (thinking-off head; the Gemma session notes' render lacked the `\n` before `<channel|>`).
* Conflicts to expect (from the audit): `kvt/models/chat.py` (add `gemma4` / `gemma4_e2b`; the `ernie4_5` format is
  gone), `kvt/models/placement.py` (take Gemma's `_work` and `_gemma4_dims`, alias `work_bytes`), `kvt/pipeline/dag.py`
  (keep `eval_tokens` / `lay`, add `native_head`; `plan()` now also calls `check_data_tokenizers`), `kvt/evals/run.py`
  (union of imports; `filter_tok` is gone everywhere), `configs/recipes.toml` and the test registries / presets
  (union; the model count drops by the 2 ERNIE models), every other file either side.
