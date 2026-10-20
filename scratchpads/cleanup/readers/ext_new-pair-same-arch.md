**Critic report: adding a pair of existing architecture types, then a full overnight run**

Short answer: a same-tokenizer Qwen pair like Qwen3-0.6B → Qwen3-32B really is config-only. Everything else (a new tokenizer, a new chat template, a new GPU layout) leaks into hand-derived constants, code tables or test-only checks. `--plan` is still a stub (`kvt/pipeline/dag.py:1-3`), and the checks it would need exist today only in tests, or nowhere.

## 1. Step-by-step change list a future agent follows

**Case A: both model TOMLs already exist (e.g. `qwen3-0.6b` → `qwen3-32b`)**

1. `cp configs/pairs/qwen3-1.7b__qwen3-32b.toml configs/pairs/qwen3-0.6b__qwen3-32b.toml`. The file stem must equal `<source>__<receiver>` (`schema.py:1084`). Then edit:
   - `source`;
   - the header comment;
   - `[backends].natives`: add the `qwen3-0.6b` key and drop `qwen3-1.7b` unless a `native:qwen3-1.7b` arm stays;
   - `[plot].source = "Qwen3-0.6B"`;
   - `[layout]`: keep 1 GPU (0.6B + 32B + map fit on one H200);
   - `[maps.*]`: keep `sup1k`; `task_*` only if wanted;
   - `[evals]`: keep `suite = "ladder"`;
   - optionally add a `[maps.smoke]` with `preset = "kvlingo-smoke"`, so the pair can join `configs/pipelines/smoke.toml`.
2. If the receiver is `qwen3-8b`: the agent must know to copy `override = { "stage2.data.answers_cap" = 4096 }` from `qwen3-1.7b__qwen3-8b.toml`. Without it the run silently generates a new cap-1024 answer set, so this pair's `sup1k` is a different recipe from the other 8B pairs.
3. Write a new `configs/pipelines/<name>.toml` with:
   - `gpus`, `retries`, `retry_backoff_s`, the three `push_*` fields, `allow_paid = false`, `screen_n = "none"`;
   - one `[[jobs]]` with `pair = "qwen3-0.6b__qwen3-32b"`, `maps = ["sup1k"]`, `controls = []`, `evals = []`;
   - one `[[plots]]` with `kind = "pair"` (the unused fields written as `"none"` / `[]`).
4. `pytest tests/config`. Today this is where the pair-level checks actually run: `test_pair_loads_and_resolves` (arms globs, `n` keys, thinking vs evals) and `test_trace_consumers_fit_their_traces`.
5. `kvt run --plan configs/pipelines/<name>.toml`, then `kvt run …`.

**Case B: the checkpoint is new (e.g. `glm5.4`, or a new Mistral)**

1. `configs/models/<name>.toml`: copy the closest one and set `hf_id`, `revision`, `tokenizer_id`/`tokenizer_revision`, `chat` (+ `chat_options`), `thinking`, `seq_prefix`, `weights`, `fp8_bwd_dtype`, `rope`, `geometry`, `context_max`, `hf_cache`, `gpus`, `prefill_chunk` (+ `skip_modules`, `weight_key_remap`).
2. If the HF `model_type` is not in `kvt/models/gqa.py` `FAMILIES` or `kvt/models/mla_dsa.py` `MODEL_TYPES`: Python edit (a `GqaFamily(...)` entry). This is undocumented as part of "existing type".
3. If the chat template differs at all (a new system line, `[THINK]` markers, a new effort string): Python edit, a new `ChatFormat` in `kvt/models/chat.py` `FORMATS`, plus DECISIONS-17 `split_turn`, plus golden cases in `tests/models/test_chat.py`. This is also undocumented.
4. If generation is paid: add an endpoint table to `configs/openrouter.toml` (`model = "<name>"`, `slug`, `provider`, `quantization`, `reasoning`, `rpm`, `workers`) and set `allow_paid = true`.
5. `kvt weights <name>`, then `kvt smoke --model <name>` (S1). The smoke is a stub (`kvt/smoke.py`).
6. If the tokenizer differs from Qwen's, hand-derive the stage-1 `context_len` that keeps the canonical 232-doc set (GLM: 31488, Mistral: 31500). Then add `override = { "stage1.docs.context_len" = N }` to every map entry of the pair, and also `"stage1.intercept" = { index = "auto" }` for MLA.
7. Pick or define an eval suite that matches `thinking` (`think_only` / `mistral13` / `off12`), and add `n` overrides per eval wherever `n_all` exceeds the dataset size (`bamboo_*` = 84, `longbench2_*` = 97).
8. Then steps 1, 3, 4 and 5 of Case A.

## 2. Where the change leaks out of its module

1. **Shared tokenizer is assumed, never checked.** `kvt/data/corpora.py:19` says "source and receiver share the tokenizer". The Qwen pairs have *different* `tokenizer_id`s (Qwen/Qwen3-0.6B vs Qwen/Qwen3-32B), so a check by id would fail on every Qwen pair. design.md:709 promises "`--plan` checks … a shared tokenizer", but nothing defines the check. A wrong pair (e.g. ERNIE-0.3B → Qwen3) would fit stats on mismatched ids and fail silently, hours in.

2. **The tokenizer-specific `context_len` is a hand-derived magic number, repeated per map.**
   - GLM writes 31488 twice (`sup1k`, `sup1k_nu16`); Mistral writes 31500 four times.
   - A new map added to those pairs (e.g. heterofold) that forgets the override silently gets a *different doc set*. It runs, gets a different `docs_sha` / `stats_key`, and does not share stats.
   - No tool computes N. Nothing reports "your docs ≠ the canonical 232".
   - If too few docs reach `context_len`, the failure comes at the stats step, not at plan.
   - Selfstudy has the same problem: "prompts longer than `context_len - cont.length` are skipped" (`schema.py:508`) is counted in the receiver tokenizer, so the train/held-out membership shifts with the tokenizer.

3. **Pair-specific data sits in the source model's TOML.** `ministral-3b.toml` borrows the *receiver's* `tokenizer_id` and chat (critic #25). Pairing Ministral-3B with a different Mistral receiver means editing `ministral-3b.toml`. That changes its `identity()`, and so the key of every existing Ministral artifact, or it forces a duplicate model TOML.

4. **Eval-selection resolution exists only in a test.** `resolve_evals` lives at `tests/config/test_presets.py:39`, not in `kvt`. `evals/arms.py`, `pipeline/dag.py` and `analysis` will each reimplement suite + add − drop → substitute and the `n` precedence.

5. **Plan-grade checks live only in pytest (`test_presets.py:98-113`, `:449-462`):**
   - arm globs must match a map;
   - `native:<model>` needs `backends.natives` and `plot.models`;
   - `n` keys must be in the selection;
   - non-toggle models get only evals with the matching `thinking`;
   - trace tokens must fit the traces eval budget.

   An agent who runs only `kvt run --plan`, or uses a pipeline under `tests/e2e/`, gets none of them. Not checked anywhere:
   - `substitute` keys present in the selection (a typo is a silent no-op);
   - `drop` entries present in the suite;
   - `JobConfig.evals` ⊆ the selection (deferred to plan);
   - map names in `JobConfig.maps` exist (the test reads raw TOML).

6. **`ModelSpec.thinking` vs `ChatFormat.supports_thinking`.** `load.py:271` `check_chat` checks the name only. A new model with `thinking = "toggle"` on a format without a toggle loads fine. Every think eval then runs as the plain turn, yet its protocol hashes `thinking = true`, so the rows are mislabeled.

7. **Length limits are not checked against `context_max`:**
   - stage-1 `context_len` vs the source's and receiver's `context_max`;
   - selfstudy `context_len` vs the receiver's;
   - eval `context_cap` (32768) vs the receiver's.

   A new 8k-context checkpoint would pass load.

8. **GPU layout.**
   - `PhaseLayout.gpus` ≤ `PipelineConfig.gpus` is unchecked (`schema.py:969-986`, `1150-1153`).
   - `ModelSpec.gpus` (natives) and `layout.*.receiver` (mapped) are two independent numbers for the same model, also unchecked.
   - Nothing estimates bytes per device, though `placement.module_bytes` on a meta build gives it on CPU.
   - There is no GPU-memory field, so `--plan` cannot catch an overnight OOM in the layout itself; the halving only rescues "auto" speed knobs.
   - `hf_cache = "shm"` on several concurrent natives (32B = 64 GB) is not summed against /dev/shm.

9. **No weights step.** `StepKind` (`kvt/pipeline/base.py:21`) has no `weights`. A new checkpoint not yet downloaded makes the first step that uses it fail, or several steps download the same weights concurrently into the same shm cache. `--plan` cannot run `cache_spec_for` (the geometry / family / RoPE assert) without `config.json` + tokenizer files in the cache.

10. **Dataset sizes are restated per pair.** `n = { bamboo_off = 84, longbench2_off = 97 }` appears in the GLM and Mistral pairs only because `n_all = 200` > `EvalSpec.n`. Whether `n_all` > `EvalSpec.n` clips or errors is undefined.

11. **Display names are duplicated.** `PlotNames.source` / `.receiver` are restated in every pair (`schema.py:1061`). A ladder plot across pairs can get conflicting names for the same model.

12. **Controls are inline, architecture-specific blobs.** LoRA `targets = ["q_proj", …, "gate_proj"]` and the full optim/data tables are pasted into each pair (`qwen3-1.7b__qwen3-8b.toml`). Copying the controls to a GLM-MoE or Mistral pair needs per-architecture module names, and there are no presets to reference (unlike `configs/methods/`).

13. **Answer-set reuse is invisible.** The 8B `answers_cap = 4096` quirk lives in each 8B pair's override. Nothing warns that the same receiver gets two different recipes under the same map name (`sup1k`).

14. **Smoke and pipeline coupling.** Smoking a new pair means editing the shared `configs/pipelines/smoke.toml` and adding `[maps.smoke]` to the pair. For MLA, `intercept index = "auto"` must be repeated there too (the GLM pair already repeats it 3×).

15. **Tests would not catch a mistake.**
   - `test_eval_selections_are_what_ran` and `test_answer_caps` hard-code pair names, so a new pair is unchecked by them.
   - There is no test that every pair's source/receiver tokenizers are identical in content.
   - There is no golden "the canonical doc ids are the same for every pair that claims the canonical recipe".

## 3. Concrete fixes (interface / schema / docs)

1. **Make `--plan` a real module, owned by one file.** Add `kvt/config/validate.py` with `check_pair(pair, models, evals, endpoints)` and `check_pipeline(pipe, ...)`. Move every assertion from `test_presets.py:98-113,449-462` into it, and add the missing ones from §2.5-2.8. `load_pair` (`load.py:381`) calls the cheap checks; `dag.build_dag` calls all of them. Tests then call `validate` and add one broken-config fixture per check under `tests/config/bad/`. Update the `dag.py:1-3` docstring to list the checks.

2. **Move `resolve_evals` into the schema:**
   - `EvalSelection.resolve(suites) -> tuple[str, ...]`
   - `EvalSelection.n_for(id, spec) -> int`, which returns `min(n.get(id, n_all or spec.n), spec.n)`

   Both are stdlib-only, so they fit the `schema.py` rules (`schema.py:1045`). Document `EvalSpec.n` as "items available after filters", then delete the per-pair 84/97 entries. Error in `_check` on `substitute` / `drop` / `n` keys outside the resolved ids.

3. **Tokenizer check:** add `registry.tokenizer_fingerprint(spec)` = h16 of the canonical vocab + added tokens + normalizer/pre-tokenizer JSON (CPU, tokenizer files only). `check_pair` requires equal fingerprints for source and receiver, and the map record provenance stores it. Fix the wording at `corpora.py:19` and design.md:709.

4. **Pull the tokenizer adaptation out of map overrides.** Add `PairConfig.stage1_context_len: Mapping[int, int]` (e.g. `{32768 = 31488}`), applied by `load.py` `_map_entry` to every pool `DocSetConfig` whose preset `context_len` equals a key, and recorded in `MapEntry.override`. Resolved methods stay identical, so this is key-neutral. Same idea for `stage1.intercept`: `PairConfig.map_override` (dotted, applied before each map's own override; the smoke preset sizes are unaffected because the map's override wins). Add `kvt data docs --pair P --map M`, which prints eligible count, `docs_sha`, and the id overlap with the preset's reference doc set (qwen3-1.7b). `--plan` resolves every stage-1 `DocSet` on CPU through the tokcache: it errors on too few docs, and warns when the ids ≠ the reference set while the map uses the canonical preset.

5. **Pair-level tokenizer/chat (key-neutral).** Add `PairConfig.shared_tokenizer: str | None` (the model whose tokenizer and chat every arm of the pair uses), plus an `effective_spec(pair, model)` helper used by keys and arms. Then `ministral-3b.toml` reverts to its own pins, and the Mistral pair sets `shared_tokenizer = "mistral-128b"`. Identities equal today's, so the migrated keys hold. If this is too late for phase 1, at least document it in `ModelSpec`'s docstring (`schema.py:265`) and in `ministral-3b.toml` as a pair-coupled TOML.

6. **Thinking:** in `check_chat` (`load.py:271`), require `thinking == "toggle"` ⇒ `fmt.supports_thinking`, and `thinking != "never"` ⇒ `think_open` is set.

7. **Lengths:** `check_pair` asserts:
   - `docs.context_len ≤ min(context_max)` over the source and receiver;
   - selfstudy `context_len ≤ receiver.context_max`;
   - `EvalSpec.context_cap ≤ receiver.context_max`.

8. **GPUs:**
   - `check_pipeline`: every `layout.*.gpus ≤ pipe.gpus` and every `ModelSpec.gpus ≤ pipe.gpus`.
   - Warn when `len(layout.eval.receiver) != receiver.gpus`.
   - Add a non-hashed `PipelineConfig.gpu_mem_gb` and have `--plan` print the per-device weight bytes from `module_bytes` + `balanced_map`, refusing above 0.9×.
   - Sum the shm-cached weights of concurrently schedulable natives.

9. **Weights:** add `"weights"` to `StepKind` (`pipeline/base.py:21`): one node per model, an `io_heavy` token, and a dependency of every step that loads the model. Add `kvt weights --meta <pipeline>` (`config.json` + tokenizer only) as the documented step before `--plan`.

10. **Answer-set visibility:**
    - Per step, `--plan` prints REUSE (`done()` true, durable path) or NEW (row count, paid?).
    - Lint: two pairs with the same receiver and the same map name but a different resolved `stage2.data` → warning.
    - Alternatively, name the 8B cap-4096 set once: a `configs/answers/` table, or a `qwen3-8b`-specific preset `kvlingo-8b` instead of the override in each pair.

11. **Move display names and controls out of pairs:**
    - `ModelSpec.label` (not identity) replaces `PlotNames.source` / `.receiver`; `plot.models` is kept for extra bars.
    - `configs/controls/<preset>.toml`, referenced like maps (`[controls.x] preset = …, override = …`), so LoRA `targets` for each architecture live in one preset.

12. **Smoke without edits:** `kvt smoke --pair P` builds an ephemeral pipeline: the pair's models, `kvlingo-smoke` + the `pair.map_override`, 2 evals, `screen_n` 10. That removes the need for `[maps.smoke]` in pairs and for edits to `smoke.toml`.

13. **Docs** (PLAN.md:172, design.md:704-709, the README recipe): spell out "existing type" = `model_type` ∈ `FAMILIES` / `MODEL_TYPES` **and** a chat template byte-equal to an existing `FORMATS` entry; otherwise the recipe is "add a family entry / a chat format + `test_chat` golden", which is still local. Replace "No Python" with that conditional. Steps 2, 6 and 7 of Case B should be the documented checklist.

## 4. Ambiguous for the user

1. **Which invariant across tokenizers: the same documents, or the same token length?** The GLM/Mistral overrides chose the same docs, with truncation shifted to 31488/31500. Should a new tokenizer always do that? Should selfstudy prompt skipping (counted in receiver tokens) follow the same rule, or be fixed by the Qwen `filter_tokenizer` as the evals are?
2. **Must the source and receiver always share a tokenizer?** If cross-tokenizer pairs are ever wanted, that is a method change (token alignment), not a pair config. Please confirm it stays out of scope.
3. **Is `n_all` a cap (clip to the dataset) or an exact request (error)?** And GLM's `n_all = 200` on DevEval (500 items): is that an intentional subset or a cost choice?
4. **Should natives of a model used with a borrowed tokenizer (Ministral) count as the same arm as natives under its own tokenizer?** The current identity says no. That is correct, but it means Ministral natives would rerun if it is ever paired elsewhere.
5. **Should an overnight run fail closed on layout memory (needs `gpu_mem_gb`) or only warn?** And should `--plan` require the weights metadata to be present (blocking on a fresh pod) or schedule `weights` steps?