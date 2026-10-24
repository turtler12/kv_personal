# Migration notes

## lily-merge 2026-10-23

Branch `lily-merge` = `lily` fast-forwarded to `datamix` (fair-evals, the overnight datamix work, token features),
then the user decisions of 2026-10-23 (binding; the canonical recipe and its decision log are
`docs/CANONICAL_RECIPE.md`). The work is split in three tracks; this section is filled in as each lands.

| track | what | status |
|---|---|---|
| A | merge, canonical recipe, token features for `qwen3_5` / `mla_dsa` sources, ERNIE removal, `filter_tokenizer` removal, per-pair `[data]` + data-tokenizer guard, explicit-model builders, docs | done (this branch) |
| B | chat rendering: multi-turn chat API, stage-1 chat units in the receiver's template, stage-2 chat rows as real prior turns, MRCR as a real multi-turn chat | done (this branch; code + CPU tests, no pins) |
| C | per-pair pins on the pod (pools, self-study sets, tasks v3, DevEval v2), `[data]` of the non-Qwen3 pairs, removal of the `tests/pins_pending.py` marks | done (this branch; pins on the pod's hot disk, see Pins) |

Legacy eval format: the coordinator tags `lily` as `legacy-evals-v1` before pushing the merge; results of the old
eval format are read under that tag only (BENCHMARKS.md "Legacy").

### Canonical generic map per source adapter (decision 2)

| source adapter | pairs | canonical recipe (`configs/recipes.toml`) | note |
|---|---|---|---|
| `gqa` | Qwen3 ladder, qwen8b-task generic map | `sup1k_tok` = `sup1k` + `stage1.token_features = "embed_t_tm1"` | GPU-validated (reports/1023_*) |
| `gqa` | Ministral-3B -> Mistral-128B | `sup1k_nu16_tok` (its `sup1k_nu16` + token features; user F1) | to be refit |
| `qwen3_5` | Qwen3.5 / Qwen3.8 pairs | `sup1k_s2` (EXPLICIT non-token) | `sup1k_s2_tok` defined; switch after a GPU smoke |
| `mla_dsa` | GLM-4.7-Flash -> GLM-5.3 | `sup1k` (EXPLICIT non-token) | `sup1k_tok` works for it; switch after a GPU smoke |
| `gemma4_kv` | Gemma-4-E2B -> Gemma-4-31B | `sup1k_nu15_p128` (non-token; per pair) | token features not implemented for gemma4_kv (refused) |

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
* Mistral, GLM, Qwen3.5 / Qwen3.8 pairs: their own v2 pins (track C, table below). (Track A had moved their
  per-tokenizer v1 pools from `map_override "stage1.docs.name"` into `[data]` and left the Qwen-counted
  `generic-selfstudy-v1` refused, with `tests/pins_pending.py` xfail marks; track C removed both.)
* Builders take an explicit rule and model: `python -m kvt.data.pool build <pin> --rule <rule>` (and `pin-units
  --rule`); `python -m kvt.data.selfstudy_build build --model <receiver> --length-rule v1|budget --pool-pin <pool>`
  (`check-v1` stays the legacy v1 reproduction proof).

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

* Every eval result (filter_tokenizer, track A); MRCR again (multi-turn, track B: loader v2); DevEval again (track C:
  loader v2 on `eval-deveval-v2`).
* Every map of the Mistral, GLM, Qwen3.5 / Qwen3.8 pairs (track C: their pair `[data]`) and, once its pins exist, of
  the Gemma pairs; the user redoes the maps. This includes the EXPERIMENT pipelines of those pairs (mistral-longdoc*,
  the qwen3.5 ladders): their `{pool}` / `{prompts}` maps now plan on the v2 pins (their recipes are unchanged; their
  old results stay on disk under the old keys).
* `sup1k_tok_tasks*` (tasks v3, track C); task maps (their traces' result keys, track A).
* NOT: Qwen3 pools, `generic-selfstudy-v1` and the Qwen3 generic maps (`sup1k`, `sup1k_tok`): only their evals rerun.

### Pins (track C, built 2026-10-23 on the pod, CPU; new names, never overwrite an existing pin)

Rules (user): self-study / stage-2 documents exclude exactly the documents of the pair's stage-1 pool pin, matched by
document identity (`--pool-pin`: every self-study unit whose uid, or whose repo / meeting group, is a part of a pool
row; read from the pins, nothing re-tokenized or re-counted, D19); the old `web_excluded_rows` rule is not applied by
any new build. No FineWeb rows are reserved (D26). The self-study units are v1's frozen, tokenizer-free units pin
`generic-selfstudy-units-v1` (no re-export): its web candidates were drawn by the legacy builder, which had left the
232 docs of the old FineWeb 32k base out of the first 3,000 hash-ordered candidates (38 of them would fall inside; 5 on
the self-study side, 4 of which would reach v1's 276 web rows). That residue is kept (dropping it needs a legacy
re-export and re-scan; flagged for the user). Identity exclusion against every v2 pool: 0 units (the generic-v1 side
split already keeps the pool side apart). Self-study length rule = v1's own (contexts <= 7,500, user turn <= 8,192) in
the RECEIVER's tokenizer and chat head (`--length-rule v1`); a Qwen3 receiver reproduces `generic-selfstudy-v1` byte for
byte (pod test). Every build below was run twice (a /dev/shm scratch root and /root/kvt): equal sha256.

| pin | tokenizer / format | sha256 (data file) | built by (on the pod, `source scripts/env.sh`, `--cache-dir $HF_HUB_CACHE`) | used by |
|---|---|---|---|---|
| `generic-mix-v1`, `generic-selfstudy-v1` | Qwen3 | unchanged | - | Qwen3 pairs |
| `generic-mix-v2-mistral-128b` | mistral-128b / mistral3 | `f221e933ddba8e92...` | `python -m kvt.data.pool build generic-mix-v2-mistral-128b --rule generic-mix-v2` | Ministral -> Mistral |
| `generic-mix-v2-glm5.3` | glm5.3 / glm5 (effort high) | `95cdcec6f0fd1366...` | `python -m kvt.data.pool build generic-mix-v2-glm5.3 --rule generic-mix-v2` | GLM |
| `generic-mix-v2-qwen3.5` | qwen3.5-4b / qwen3_5 | `d138c0b103998a71...` | `python -m kvt.data.pool build generic-mix-v2-qwen3.5 --rule generic-mix-v2` | the 4 Qwen3.5 pairs + 2B -> Qwen3.8 (one tokenizer fingerprint, one unit render) |
| `generic-selfstudy-v2-mistral-128b` | mistral-128b | `90d36c68b9428fe2...` (prompt_sha `2ce700c871ec4a13`) | `python -m kvt.data.selfstudy_build build --model mistral-128b --context-len 9216 --answers-cap 1024 --length-rule v1 --pool-pin generic-mix-v2-mistral-128b --out-pin generic-selfstudy-v2-mistral-128b --config-out configs/prompts/generic-selfstudy-v2-mistral-128b.toml` | Ministral -> Mistral |
| `generic-selfstudy-v2-glm5.3` | glm5.3 | `956eb723b8712ff2...` (`7f66d2f6fa62bd1c`) | same with `--model glm5.3 --pool-pin generic-mix-v2-glm5.3` | GLM (its answers are paid OpenRouter generations: only when GLM is refit, F6) |
| `generic-selfstudy-v2-qwen3.5` | qwen3.5-4b | `d7c00f089169093c...` (`754e1c0792512e6a`) | same with `--model qwen3.5-4b --pool-pin generic-mix-v2-qwen3.5` (9B / 27B build the same bytes: pod test) | the 4 Qwen3.5 pairs |
| `generic-selfstudy-v2-qwen3.8` | qwen3.8-27b | `d7c00f089169093c...` (`754e1c0792512e6a`) | same with `--model qwen3.8-27b --pool-pin generic-mix-v2-qwen3.5` | 2B -> Qwen3.8 (built with Qwen3.8's own thinking-on head; its contexts came out byte-equal to the Qwen3.5 set's) |
| `generic-selfstudy-tasks-qwen3-v3` | qwen3-8b | `ab2849258db2d755...` (facts `e9a52180ac304e2a...`; `f87d5d1977ff8c5a`) | `python -m kvt.data.selfstudy_build build --model qwen3-8b --context-len 9216 --answers-cap 1024 --length-rule budget --add-family tasks --add-rows 590 --add-heldout 45 --add-salt generic-tasks-v1 --report-gates --out-pin generic-selfstudy-tasks-qwen3-v3 --config-out configs/prompts/generic-selfstudy-tasks-qwen3-v3.toml` | `sup1k_tok_tasks`, `sup1k_tok_tasks_qn` |
| `eval-deveval-v2` | none | `b97be573601ad002...` | `python -m kvt.evals.benches.deveval_build --out-pin eval-deveval-v2` | deveval (loader v2) |
| `eval-locomo-v1` | none | `79fa87e90f040813...` (`locomo10.json` of snap-research/locomo @ 3eb6f2c5, fetched with curl on the lead VM) | `python -m kvt.evals.benches.locomo build <locomo10.json>` (refuses another sha256), then `kvt push data/eval-locomo-v1` | locomo (2026-10-24) |
| `generic-mix-v2-gemma4` | gemma-4-31b / gemma4 (fingerprint `cb7cebd439ad854e`) | `2630a07fa20d1252...` | `python -m kvt.data.pool build generic-mix-v2-gemma4 --rule generic-mix-v2 --cache-dir /dev/shm/hf-hub` | both Gemma pairs |
| `generic-selfstudy-v2-gemma4` | gemma-4-31b | `e10e2f19e61b31e3...` (prompt_sha `6f4253989980f49c`) | `python -m kvt.data.selfstudy_build build --model gemma-4-31b --context-len 9216 --answers-cap 1024 --length-rule v1 --pool-pin generic-mix-v2-gemma4 --out-pin generic-selfstudy-v2-gemma4 --cache-dir /dev/shm/hf-hub --config-out configs/prompts/generic-selfstudy-v2-gemma4.toml` | both Gemma pairs (E2B / E4B: same tokenizer, same receiver) |

Checks (pod, 2026-10-23): every v2 pool has 240 docs (48 per family, >= 32,768 tokens), its 48 chat docs in the
receiver's own template (Mistral `[INST]` / `[THINK]`, GLM `<|user|>` / `<|assistant|>`, Qwen3.5 `<|im_start|>`; no
other family's markers in any doc), 0 of 583 chat units dropped for special tokens. Every v2 self-study set: 1,380 rows,
0 rows skipped for special tokens, 0 texts encoding to special tokens, no chat markup of any format in a text, and the
stage-2 loader (`kvt.data.examples.selfstudy_prompts`, each pair's canonical recipe) keeps 1,280 train + 100 held-out
rows with 0 refusals and 0 over-cap drops (on v1 the Mistral pair dropped 1 and the Qwen3.5 pairs 2 over the cap).
Tasks v3 (Qwen3-8B): 1,970 rows (145 held out), the same 505 non-chat tasks rows as v2 and 85 chat rows as real turns
(rendered as Qwen3 prior turns, the question a new native user turn); every row re-derived and verified by the builder,
0 MRCR-contaminated conversations; the loader keeps 1,825 + 145 rows. GATE MISS (recorded, not enforced:
`--report-gates`, `[provenance.rules] tasks_gates`): position deciles [.114 .108 .074 .116 .116 .099 .108 .097 .099
.068], the last decile 24 of 352 rows (6.8% < the 7% gate; v2: 25 = 7.1%, its chat rows had 1 there, v3's 0); look-
alike-after .856, absent .10 pass. DevEval v2: 500 items / 76 repositories; vs v1, `peewee.sort_models` (dropped by
v1's 28k rule) is in and `playhouse.signals.Signal.disconnect` out, the other 499 byte-equal; with the 28k Qwen3 rule
re-enabled the builder reproduces `deveval-eval-v1.json` item for item (pod test).

### v3 pins: the multichat family (2026-10-24, branch multichat-v3; D42 / D43 / D44)

Built on the pod (CPU, `source scripts/env.sh`, `--cache-dir /dev/shm/hf-hub`); WildChat-4.8M parquets in /dev/shm.
Unused pins kept on disk: `multichat-units-v1` (LMSYS + WildChat, superseded by the user's "WildChat only"),
`wildchat-multichat-units-v2` (sha `af99944c79069a3f...`, 25,747 conversations: + the junk filter 8b, 456 dropped; for a v4 round), the LMSYS-based v3 builds in
`/root/kvt/data_unused/lmsys_wildchat/`.

| pin | tokenizer / format | sha256 (data file) | built by | used by |
|---|---|---|---|---|
| `wildchat-multichat-units-v1` | none (26,171 conversations) | `e0d912ab1b22c2d9...` | `python -m kvt.data.multichat pin-units --wildchat-4.8m <snapshot of allenai/WildChat-4.8M@c827c6df> --jobs 64` (code before the 8b junk filter, commit 4efdff08) | every v3 pin |
| `generic-mix-v3-qwen3` | qwen3-1.7b / qwen3 | `3b95278da4bf4587...` | `python -m kvt.data.pool build generic-mix-v3-qwen3 --rule generic-mix-v3` | Qwen3 pairs |
| `generic-mix-v3-qwen3.5` | qwen3.5-4b / qwen3_5 | `f3063c6f93fa1bc8...` | same rule | Qwen3.5 receivers |
| `generic-mix-v3-qwen3.8` | qwen3.8-27b / qwen3_8 | `6a4c491c1665640b...` | same rule | Qwen3.8 pairs |
| `generic-mix-v3-gemma4` | gemma-4-31b / gemma4 | `d25d7a51723d755d...` | same rule | Gemma pairs |
| `generic-mix-v3-mistral-128b` | mistral-128b / mistral3 | `f073970874ec82e0...` | same rule | Ministral -> Mistral |
| `generic-mix-v3-glm5.3` | glm5.3 / glm5 | `131563469d9e8f04...` | same rule | GLM |
| `generic-selfstudy-v3-qwen3` | qwen3-8b | `8a4b690f523b24ab...` (prompt_sha `1aa550d062ae97eb`) | `python -m kvt.data.selfstudy_build add-multichat --model qwen3-8b --base generic-selfstudy-v1 --pool-pin generic-mix-v3-qwen3 --context-len 32768 --answers-cap 1024 --out-pin generic-selfstudy-v3-qwen3 --config-out configs/prompts/generic-selfstudy-v3-qwen3.toml` | Qwen3 pairs |
| `generic-selfstudy-v3-qwen3.5` | qwen3.5-4b | `1e82f157ed1f62ef...` (`e497c523d6dde445`) | same with `--model qwen3.5-4b --base generic-selfstudy-v2-qwen3.5 --pool-pin generic-mix-v3-qwen3.5` | Qwen3.5 receivers |
| `generic-selfstudy-v3-qwen3.8` | qwen3.8-27b | `fe978d811d6534ce...` (`868fe113caf10e68`) | `--model qwen3.8-27b --base generic-selfstudy-v2-qwen3.8 --pool-pin generic-mix-v3-qwen3.8` | Qwen3.8 pairs |
| `generic-selfstudy-v3-gemma4` | gemma-4-31b | `171d458f554a9af0...` (`dd8ec0ed6a50eb61`) | `--model gemma-4-31b --base generic-selfstudy-v2-gemma4 --pool-pin generic-mix-v3-gemma4` | Gemma pairs |
| `generic-selfstudy-v3-mistral-128b` | mistral-128b | `2c16cbeb4d903027...` (`d5f72088c2d1accf`) | `--model mistral-128b --base generic-selfstudy-v2-mistral-128b --pool-pin generic-mix-v3-mistral-128b` | Ministral -> Mistral |
| `generic-selfstudy-v3-glm5.3` | glm5.3 | `5768660bcd1fdf8b...` (`5d31cee18cd8588e`) | `--model glm5.3 --base generic-selfstudy-v2-glm5.3 --pool-pin generic-mix-v3-glm5.3` | GLM |

**v4 = the pairs' data (2026-10-24, user: "the clean data")**: `configs/pools/generic-mix-v4.toml` = v3's rule with the
multichat units pin `wildchat-multichat-units-v2` (sha `af99944c79069a3f...`: v1's filters + the junk filter); the prompt
sets are the same `add-multichat` command on the v4 pools (`--pool-pin generic-mix-v4-<b>`, `--out-pin
generic-selfstudy-v4-<r>`). v3 stays as legacy. Junk check (> 10% of chars in whitespace-free runs of > 50 chars, on the
cut doc): v3's 7 junk docs per build are gone; 1-2 genuine code chats per build sit at 10.9-11.9% on their cut head (kept;
1 of them in the 232 stage-1 docs of Qwen3.5 / Qwen3.8). Qwen3.5 / Qwen3.8 / Gemma v4 pins pushed to /workspace.

| pin | sha256 (data file) | prompt_sha | chats >= 32,768 tokens |
|---|---|---|---|
| `generic-mix-v4-qwen3` | `c9bb55111098a041...` | | 542 |
| `generic-mix-v4-qwen3.5` | `61fd561b875faf31...` | | 578 |
| `generic-mix-v4-qwen3.8` | `a707f7e3c708d5f9...` | | 580 |
| `generic-mix-v4-gemma4` | `b37107c0f5e167ab...` | | 597 |
| `generic-mix-v4-mistral-128b` | `9d0cf89c14a022dc...` | | 570 |
| `generic-mix-v4-glm5.3` | `c2ef08f648d9a02a...` | | 501 |
| `generic-selfstudy-v4-qwen3` | `d1a89e9931d9d346...` | `931e1f6c4d8dd0c3` | |
| `generic-selfstudy-v4-qwen3.5` | `1e978d556e1bfd63...` | `32413d8a62885254` | |
| `generic-selfstudy-v4-qwen3.8` | `b26cfc77606c9b04...` | `8560dafcb93846a9` | |
| `generic-selfstudy-v4-gemma4` | `34566eb923f933ca...` | `e692f0e0106ad782` | |
| `generic-selfstudy-v4-mistral-128b` | `bfe9046e666719b3...` | `660e0d4fd846218c` | |
| `generic-selfstudy-v4-glm5.3` | `ec34230cbb309729...` | `a6506c896ed7829e` | |

Re-keys: every pair's maps (new stage-1 pool -> new stats keys; new prompt set -> new answer sets: D37 restores the
1,380 base rows from the stored v1 / v2 sets, only the 276 multichat rows are generated). Production pipelines list the
token recipes only (D42).

Durable copies: the pins are on the pod's hot disk (`/root/kvt/data/<pin>`) only; push them with one serialized writer
(`kvt push data/<pin>` per pin, ~220 MB in all) before relying on another pod.

### Gemma merge (2026-10-23, branch gemma4 head 9a69fbb6)

Merged: the Gemma-4 adapter (`kvt/models/gemma4.py`, kinds `gemma4` / `gemma4_kv`; the fixed-capacity decode state
removed: the paged state is the only decode path), paged decode, rope / registry, chat formats `gemma4` / `gemma4_e2b`
with the multi-turn fields (pinned by `tests/models/test_chat_multiturn.py` against the vendored 31B / E2B templates;
`past_reasoning = "drop"`, rendered block `<|channel>thought\n` .. `\n<channel|>`), the `+nativehead` map arm (now strict:
a prompt must open with the whole head; an empty head = nothing native), the infra fixes (capture / held-out sizing,
`slot_rows` tail-only mapping, SDPA recompute context, no-cuDNN student, turn_mask native rows, runner skipping done
steps, engine slot shrink, restore skipping `_raw`, slot-cache `ENTRY_SHARE`), configs (models gemma-4-{e2b,e4b,31b},
pairs gemma-4-{e2b,e4b}__gemma-4-31b with `[data]`, pipeline `gemma4` on screen8 n = 100 with `sup1k_nu15_p128`),
recipes `sup1k_nu15` / `sup1k_nu15_p128`, docs/GEMMA4.md, the RUN_TRACKER Gemma section (labelled pre-canonical),
`final_plots/layers/gemma-4-e2b_gemma-4-31b.png`.
Dropped (stay on branch gemma4): pipelines gemma4-night / -h / -kvh / -frame / -nativehead, models gemma-4-e2b-h / -kvh
and their pairs, kind `gemma4_kvh` (+ the per-slot `band_record` form), the stage-1 `frame` knob, recipes
`sup1k_nu15_{r64,lr1e3,ctx,frame,p128_ctx,p128_frame}`, `sup1k_nu{24,12,8}_p32`, `sup1k_nu24_p128`, the env knobs
`KVT_STAGE1_HELDOUT` (it made a fit record depend on the shell; the held-out pass always runs again) and
`KVT_SLOT_CACHE_SHARE` (unused after the h sources; `DISK_SHARE` is a constant again), the module flag
`VALUE_RENORM` (always on). Placement: one `work_bytes(tokens, s, t, kind, s_all, t_all)` (windowed per-token bytes;
capture keeps every position).
Guards added with the merge: the data guard refuses a pool whose chat docs are not rendered like the receiver's own
template (`kvt.config.validate.same_chat_units`: a probe exchange rendered by the pool's format vs the receiver's), so
the non-Qwen `generic-mix-v1-*` builds are legacy-only; the `--add-family` self-study builders refuse a receiver whose
tokenizer is not the base set's count tokenizer (`check_base_tokenizer`); stored chat units are parsed with their
recorded format (`kvt.data.chatunits.stored_format`, `chat.parse_unit`) in `tasks_gen.plain_conversation` and the
self-study chat family (same output on all 5,417 chat units, pod check).
Re-keys: the Gemma maps (new pins, recipe); `tests/config/test_config_keys.py` PINNED_MAPPED_RESULT_KEY re-pinned
(filter_tokenizer removal, as every result key).
The two Gemma pins were built once (CPU, from this tree), not with the twice-built equal-sha check of the other pins.

### D27 / D29 / answer reuse (2026-10-23, implementer 2)

* **D27 mapping protocol** (docs/CANONICAL_RECIPE.md section 2): every mapped eval arm takes the receiver's own
  chat-head rows (the `+nativehead` arm grammar is removed; `configs/pipelines/gemma4.toml` arm is `map:sup1k_nu15_p128`);
  stage 2: `SelfStudyData.mapped = "context_only"` is the `_selfstudy` preset default (instruction native, head native,
  context mapped; chat-history rows: prior turns incl. markers mapped, D28). HeteroFold keeps `context+instruction`.
* **D29 eval size**: `globals [runner] full_n = 500`, `screen_n = 100` = answered items per pair
  (`kvt.evals.lengths.pair_walk`), `JobConfig.n_for(spec, full)`, `EvalSpec.screen_all` removed, RULER `per_cell` 13,
  MRCR `per_cell` 60; `per_cell` is not hashed (`schema.BENCH_SIZE_KEYS`).
* **Answer reuse**: `kvt.gen.answers.reuse_rows` seeds a set's missing rows from stored sets with matching per-row
  prompt_sha (header `notes` + row `served.reused_from` record it).

What re-keys:
* every MAPPED eval result (`arm_fields` gains `native_head: true`; goldens: `tests/config/test_config_keys.py`
  PINNED_ARMS / PINNED_MAPPED_RESULT_KEY);
* every KVLingo map (the `_selfstudy` preset's `stage2.data.mapped`; the Qwen3 map-key goldens in
  `tests/config/test_data_tokenizer_guard.py` are checked as "old key + this one field"); recipes that set
  `mapped = "context"` explicitly (qnative, copy, tasks) are unchanged;
* RULER / ruler_fp32 / ruler_vt / ruler_mistral / MRCR results (per_cell no longer hashed; goldens
  `tests/evals/test_longctx.py`);
* NOT: answer-set keys (the stored sets are reused as they are), stats keys, natives of other evals.
