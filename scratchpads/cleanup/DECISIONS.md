# Lead decisions taken while the user was away (2026-10-19), for review

These resolve critic C1 (after phase 1) and the phase-1 interface change requests. Each line says what was decided and
why. The user can reverse any of them.

1. **Recolor runs on MLA.** `recolor.requires = NONE`, which is the user's decision. Only attn_calib and the per-layer losses are gated.
2. **Controls are configured for the 1013_p1 plot-of-record pair only (Qwen 1.7B→8B).** The arms are FT distill-8B,
   FT gold and A+LoRA, taken from `~/kvt_ref/tools/ft1015/jobs.py` and the sft records. The FT distill target is the receiver's
   **eval rows** (`target = "eval_rows"`: the 8b_think protocol, i.e. first pass + retry merged) on thinking-on benches, and the
   traces protocol elsewhere, exactly as the old code did. Other pairs have no controls; adding one is a config entry.
3. **WRITER is one file per durable tree** (`<durable>/WRITER`, holding the pipeline name and pod id), per the "one active
   pod per durable tree" decision.
4. **Paid OpenRouter generation needs `PipelineConfig.allow_paid = true`.** Without it, `--plan` refuses every OpenRouter
   generation step. Pipelines also get optional eval subsets (`JobConfig.evals`) and a `screen_n` override. The smoke
   pipeline has no paid steps.
5. **The answer-set cap and sampling are hashed fields on SelfStudyData** (`answers_cap`, `answers_sampling`), with
   `cont.length <= answers_cap` enforced. A new fit's default is cap = 1024, the canonical sup1k value.
6. **Plumbing fixes from C1 §2:** `ArmId.map_run_key/control_key` (path only, not in the key);
   `LocalGenerator.from_adapter`; `train_loop(ckpt=...)`; a `Stage2Context.rollout` factory for student continuations;
   `ControlContext` with pair/layout/data/teacher; `ensure_answers` takes a Generator; `tokens_sha` uses
   canonical_json; `OpenRouterEndpoint.reasoning: Mapping[str, str|int|bool]` and `legacy: bool`; `BackendsConfig.legacy`;
   `EvalSpec.scorer: str | None`; a scorer registry `kvt/scoring/base.py`; the traces extent comes from TraceData; `--plan`
   checks that trace_tokens fits the traces eval budget; pytest `pythonpath = ["."]`.
7. **Legacy maps whose training identity differs from today's ModelSpec** (Mistral ν8 / ν16 without BOS) are addressed by an
   explicit `MapEntry.legacy_run_key` in the pair config, with the record storing the identity they were trained with. They
   are never re-keyed under the current identity, so they cannot collide with the ν16+BOS map.
8. **Eval selections per pair default to what was actually run**, and growing them is a one-line change:
   - Qwen 1.7B→8B: full18 + deveval_think/bcb_think (1013_p1);
   - Qwen 1.7B→4B/14B/32B: the ladder suite;
   - 4B-source pairs: the ladder suite;
   - Mistral: mistral13;
   - GLM: think_only (10 evals; natives exist and get migrated, mapped arms cost only GPU);
   - ERNIE: the 3 evals of its report.
9. **A `qwen3-0.6b__qwen3-1.7b` pair is added for method smokes.**
10. **zebralogic_cot keeps the legacy sampling** (the thinking sampling 0.6/0.95/20, as the old code ran it).
11. **TOML has no null**, so the string "none" means None, and "none" is forbidden as a name.
12. **Stale checkpoint slots are kept;** a `kvt gc` command (listed, dry-run by default) cleans them up later.
13. **Placement is byte-balanced for every model.** This affects speed only.
14. **The generic ridge/heterofold/rwridge presets use generic-mix-v1 stage-1 docs** (fineweb code was deleted by user
    decision). They are declared new recipes, not reproductions of the 1013 FineWeb bars, whose rows are migrated read-only.

## User requirements added 2026-10-19 (mid phase 2): explicit supervision and explicit instructions

15. **What stage 2 supervises must be one explicit config field.** It is a hashed field with no default. Add it to `ContinuationConfig` (it applies to selfstudy, traces and student continuations):
    - `supervise: Literal["think", "answer", "both"]`. These are the tokens that carry loss inside the receiver's turn:
      - `think` = the tokens of the reasoning block (`<think>`…`</think>`, inclusive);
      - `answer` = the tokens after `</think>` (for thinking-off turns, the whole turn);
      - `both` = the whole turn. This is the legacy behaviour of every old recipe.
    - `window: Literal["turn_prefix", "span"]`:
      - `turn_prefix` = teacher-force the first `length` tokens of the turn and apply the loss mask inside that window. This is legacy.
      - `span` = teacher-force everything up to the selected span, then take its first `length` tokens.
    - `supervise_question: bool`. The traces recipe supervises the question tokens too; that is legacy for `kind="traces"` and false for selfstudy.
    - Every preset sets these explicitly; the legacy presets use `both` / `turn_prefix`. The loss mask is built in one place, `data/examples.py`, and the slug/record prints it.
16. **Custom instructions added to a dataset must be visible in config, never buried in data files.**
    - Prompt sets become TOML files: `configs/prompts/<name>.toml`, e.g. `generic-selfstudy-v1.toml`. A prompt set declares:
      - the pinned context pool (file + sha);
      - per family: the instruction templates (name → text, e.g. `summarize = "Summarize the meeting above."`, ported verbatim from `~/kvt_ref/kvt/generic_data.py:165-189` TEMPLATES) and the per-family thinking flag;
      - the template assignment rule (sha256(row id) mod the family's template count, as legacy);
      - how a prompt is assembled (context + "\n\n" + instruction);
      - the context cap.
    - `data/prompts.py` assembles prompts from the TOML plus the pool. A test asserts the assembled v1 prompts equal the stored legacy prefixes on every row, byte for byte.
    - A new instruction mix (e.g. "summarize only", or no instruction) is a new prompt-set TOML with no code change. `SelfStudyData.prompts` names the TOML, and its resolved content (not just the name) is hashed into `run_key` / `answers_key`.
    - Evals work the same way: each `configs/evals/*.toml` entry shows its prompt template / instruction text (question wrapper, answer-format instruction, letters instruction) instead of hiding it in loader code. `evals/protocol.py` renders from that config, and golden tests pin the rendered prompts to the old loaders.
17. **Span splitting (think / answer / question / tail) is per chat format and is never hard-coded at call sites.** Model
    families tokenize CoT and chat differently:
    - Qwen3: `<think>` / `</think>` special ids.
    - GLM-5: its own `<think>` / `</think>` ids, a thinking-off turn = `</think>` right away (or `<think></think>`), plus
      `[gMASK]<sop>` and role tokens.
    - Mistral 3: `[THINK]` / `[/THINK]` or no reasoning block, with `<s>` and `[INST]`.
    - ERNIE: no thinking mode.

    The interface lives in `kvt/models/chat.py` on `ChatFormat`. Its methods are abstract per format and implemented for
    every family:
    - `think_markers() -> (open_ids, close_ids) | None`
    - `split_turn(turn_ids) -> TurnSpans(think: slice, answer: slice, closed: bool)`
    - `assistant_open(thinking) -> ids` (the tail that opens the turn)
    - `stop_ids()`
    - `strip_think(text)` (used by `score_after_think`)

    Rules:
    - Splitting works on token ids, using the format's special-token ids. Markers must be single special tokens; the format
      asserts this at load against the real tokenizer.
    - An unclosed think block (truncated at the cap) makes `answer` empty and `closed=False`.

    The `supervise` mask in `data/examples.py`, `score_after_think` in scoring, `think_tokens` / `think_closed` in eval rows
    and the trace builder all call `split_turn`. None of them searches for marker strings itself.

    Tests run per family on the REAL tokenizer files at the pinned revisions (tokenizer files only):
    - thinking-on, thinking-off and truncated turns;
    - spans and ids compared to `apply_chat_template` output;
    - `strip_think(decode(turn))` equals `decode(turn[answer])`;
    - the legacy `think_closed` / `think_tokens` values in migrated rows are reproduced on a sample.

## Lead decisions on the extensibility critic (scratchpads/cleanup/extensibility_critic.md, its section C)
18. **Re-keying: an additive variant never changes an existing key.**
    - Loss terms become `terms: Mapping[str, LossTermConfig]`, where an absent term means off.
    - The adapter and stopping configs become tagged unions with no filler fields.
    - Old maps keep their keys when new kinds or terms are added.
19. **Supervision details (#15):**
    - `both` reproduces the legacy mask exactly (assistant-open tail handled as the old code did; a test pins it to
      `~/kvt_ref/kvt/reasoning_corpus.py`).
    - Held-out KL uses the same mask as training.
    - Under `answer`, rows whose think block is unclosed are dropped and counted in the record
      (`on_unclosed: "drop" | "error"`, a required field).
    - Controls (A+LoRA / A+FT) honour `supervise`. HeteroFold attention calibration does not have a supervised-token
      notion (n/a).
    - The instruction is mapped by the source by default, which is legacy: `mapped = "context+instruction"`.
      `mapped = "context"` means the receiver reads the instruction natively.
20. **Tokenizers:** source and receiver must share a tokenizer, enforced by the fingerprint check in `--plan`. The
    stage-1 `context_len` per pair stays explicit (chosen so the same docs survive). Pool eligibility is counted with each
    model's own tokenizer.
21. **Evals:**
    - `n` clips the item count.
    - Task maps and controls are evaluated only on their own bench by default (`own_task`), as in 1013.
    - Ladder evals go into the suite.
22. **Ops:**
    - The runner goes from screen to full automatically (overnight use); a pipeline's `pass = "screen"` stops after the screens (2026-10-21: replaces `JobConfig.stop_after_screen` and `screen_suite` / `full`).
    - A stale WRITER is only taken over manually (`--takeover`).
23. **Thinking modes are capabilities of both the model AND the backend, checked at `--plan` and never assumed.**
    - **Model.** `ModelSpec.thinking ∈ {toggle, always, never}`.
      - GLM-5.3 = `always`: it has no real off mode. The old "thinking-off" form `<think></think>` was a declared
        deviation and is NOT used silently.
      - ERNIE and Ministral-3B = `never`.
      - Qwen3 = `toggle`.
    - **Endpoint.** `OpenRouterEndpoint` gets:
      - `thinking_modes` ⊆ {on, off}: what the provider honours;
      - `reasoning_returned ∈ {full, summary, none}`: whether the reasoning text comes back;
      - `effort`.
      The endpoint probe records what was actually served per row (reasoning tokens present or not, `reasoning` field
      vs inline). A row that comes back in the wrong mode (e.g. reasoning present when off was requested) is
      `ServedDrift`, never silently kept.
    - **Resolution rule.** One function, `resolve_thinking(requested, model, backend)`, returns the mode that will run or
      raises. Every consumer uses it: answer-set rows, eval protocols, traces, controls.
      - An eval or bench that needs thinking off on a model or endpoint that can't do it is refused at `--plan`.
        The pair config must explicitly substitute (e.g. `deveval → deveval_think` for GLM, as the GLM study did)
        or drop it.
      - Answer sets: a prompt set's per-row thinking flags are mapped through the receiver's rule:
        - `always` → every row on;
        - `never` → every row off;
        - `toggle` → per row.
        The header records the resolved per-row flags, so GLM's "all rows on" is a recorded consequence, not a
        hidden override.
      - `supervise ∈ {think, both}` is refused when the backend does not return full reasoning
        (`reasoning_returned != "full"`) or the model is `never`. `answer` is always allowed.
    - **OpenRouter turns are rebuilt into token ids** with `ChatFormat.join_turn(reasoning, content, thinking=...)`.
      This uses the family's own markers, so the turn matches what local generation would produce. Rows store the
      reasoning and content texts separately as well.
    - **Tests:**
      - per family × backend mock: on, off and unsupported combinations;
      - the GLM legacy answer set resolves to all-on;
      - a Qwen toggle set keeps per-row flags;
      - an endpoint that hides reasoning refuses `supervise = "think"`.
24. **RoPE audit fixes** (`scratchpads/cleanup/rope_audit.md`). Every current model strips and re-applies correctly; the following are hardening fixes:
    - **B1. Strip always in fp32, then round once.** This matches the old capture/training paths. The GLM adapter already does it; GQA `to_slots` must too. Bit-matching the old bf16 `map_fused` eval path is not required, and its goldens are regenerated.
    - **B2. `to_slots(cache, *, stride, positions=None)`.** When `positions` is given ([B, T], per row), strip there. If the cache was built from a left-padded batch and no positions are passed, raise `ValueError`. Stage-2 batching and the engines pass per-row positions.
    - **R1.** Allowlist the rope types the codec supports: default, linear, yarn, llama3, proportional. Refuse dynamic and longrope (their frequencies depend on length) with an explicit error.
    - **R2.** The codec takes `inv_freq` and `attention_scaling` from the model's OWN rotary class (`RotaryCls(config)` once per adapter), never recomputed from theta. Then `rotary_dim = 2 * inv_freq.numel()`, and zero-frequency pairs pass through. `RopeSpec.inv_freq` is stored.
    - **R3.** Add a load-time `_rope_selfcheck()` in every adapter, per rope slot, as specified in section 4 of `rope_audit.md`:
      - static equality with the live `rotary_emb`;
      - an 8-token position-shift functional check at 0 vs a large P;
      - a round trip;
      - the provenance hash stored in records.
    - **R4.** Explicitly refuse mrope, nested per-layer `rope_parameters`, `no_rope_layers` and unknown `rope_parameters` keys.
    - **R5.** `rope_interleave` goes into GLM's RopeSpec and must match across a pair.
    - **R6.** Add the contract position-shift test (0 vs ≥20000) for every tiny family, plus dynamic/longrope configs that must raise.

## User answers (back, 2026-10-19): these confirm or override the lead decisions above
25. **Eval scope and arm set are two separate, orthogonal pair-config fields.**
    - `evals` selects WHICH evals run.
    - `arms` selects WHAT runs on them: natives (source / receiver / extra), generic maps, task maps, controls.
    - Defaults for both are exactly what was actually run before, so after migration everything is a cache hit.
26. **Controls (A+FT full SFT, A+LoRA) are configurable for ANY pair and task, but nothing runs them by default.**
    - They are presets in `configs/controls/*.toml` (full vs lora, CE vs KD, target gold | traces | eval_rows, rank, lr, epochs), referenced from a pair's `controls` table.
    - Default arms include a control only where it was run before (1.7B→8B, which gives cache hits).
27. **Drop + count for unclosed think under `supervise = "answer"`** (confirms #19).
28. **The runner goes from screen to full automatically** (confirms #22).
29. **Generic ridge / HeteroFold / rwridge presets use generic-mix-v1 stage-1 docs** (confirms #14).
    - The old FineWeb-based generic bars and results are REMOVED.
    - They are not migrated and not plotted.
    - They stay only in the backup tag.
30. **Task maps and controls are evaluated on their own bench only by default** (confirms #21). This is configurable per map entry.
31. **Documentation is layered and short, and the parts that list things are generated from code so they never go stale.** A new agent reads ONE page, then only the page for its task.
    - `README.md` (≤ ~120 lines, the only must-read):
      - what kvt does in 5 lines;
      - a 6-command quickstart (`pod_setup`, `kvt run --plan`, `kvt run`, `kvt status`, `kvt plot`, `kvt restore`);
      - the repo map (one line per top-level dir and kvt subpackage);
      - a "what do I want to do → which doc / which file" table.
    - `docs/RUN.md`: running and resuming a pipeline on a pod, watching it, pod death, adding an eval, re-plotting, where outputs live (durable tree), costs (paid OpenRouter steps need `allow_paid`).
    - `docs/CONFIGS.md`: the 7 config kinds, each with what it is for, one minimal annotated example, and how kinds reference each other:
      - model;
      - pair;
      - method preset;
      - control preset;
      - prompt set;
      - eval;
      - pipeline.
    - `docs/EXTEND.md` (the CHANGE_GUIDE): numbered steps with the exact files for each change: a new pair, a new model type (e.g. DeepSeek), a new stage-1 fitter, a new stage-2 loss term / adapter / stopping rule, new docs / prompt set / instructions / supervision mode, a new eval or scorer, a new control.
    - `docs/reference/*.md` is GENERATED by `kvt docs` from the schema dataclass docstrings, the registries (adapters, methods, losses, benches, scorers, step kinds) and `configs/` (models, pairs, presets, evals, suites, OpenRouter endpoints). A test fails if the generated docs are stale.
    - `METHODS.md` covers the math of each method and stage (what is computed, not history). `BENCHMARKS.md` is generated from `configs/evals`.
    - `CLAUDE.md` (≤ ~80 lines): agent rules only (hard rules 1–8 restated for the new keys, git flow, the /workspace rules) plus pointers to the above.
    - Self-describing CLI so nobody has to read code:
      - `kvt list models|pairs|methods|controls|prompts|evals|suites|pipelines|endpoints`;
      - `kvt show <kind> <name>` prints the fully resolved config, its key and what it depends on;
      - `kvt run --plan` prints the DAG with each step's inputs, outputs and done state.
    - Docstrings at the top of every module say what it does and which doc covers it.
32. **Context lengths are explicit (user, 2026-10-19).**
    - `ModelSpec.context_max` = the model's REAL window, from its pinned config.json:
      - Qwen3 32768: the model card's native window. Its config.json says 40960, but that is 32k output + 8k prompt headroom, not a longer trained window.
      - Ministral-3B / Mistral-Medium 262144
      - GLM-4.7-Flash 202752
      - GLM-5.3 1048576
      - ERNIE-21B 131072
      - ERNIE-0.3B: per its config
      It is NOT the old 32768 everywhere.
    - The recipe lengths stay where they are: stage-1 `context_len` ≈ 32k (32768 / 31488 / 31500), stage-2 prompts ≤ 8192 + 1024, eval `context_cap` 32768.
    - `--plan` checks every length against `min(source, receiver).context_max`.
    - The map record and plot footer print "trained ≤ L tokens".
    - A long-context recipe is a preset change plus a long-doc pool, with no code change.
33. **No hidden constants (user, 2026-10-19).** Anything that changes WHICH data is used, how it is tokenized, truncated, filtered, ordered or supervised, or what the result is, must be one of the following:
    - (a) a config field: hashed, no default, set in the presets;
    - (b) a recorded provenance field of a pinned data file, for values baked in at build time. Example: "pool contexts were chunked to ≤ 7,500 Qwen3-1.7B tokens"; this lives in the pin manifest and is shown by `kvt show`;
    - (c) a numerics-only speed knob in `[speed]`;
    - (d) a true constant, documented.
    
    The master list is `scratchpads/cleanup/hidden_constants.md` (from the sweep workflow). A grep/AST test flags new module-level numeric constants in `kvt/` outside an allowlist.
34. **Stage-1 eligibility = the model's OWN tokenizer only** (user). Doc sets may differ per pair. Every legacy map record notes that it was trained on the old doc set (the double Qwen-count filter, context_len 31488 / 31500).
35. **The new code is CLEAN, with no legacy-behaviour switches** (user: legacy maps may be retrained cleanly anyway).
    - Legacy maps are migrated as read-only weights under `maps/legacy/<pair>/<old-id>/`. Each has a `LEGACY.md` / record listing exactly how its recipe differs from the clean code (doc filter, over-cap prompt handling, BOS, 4096-truncated answers, etc.). They stay evaluable and plottable, but the clean code never reproduces them.
    - Over-cap self-study prompts: one rule, `skip` (rows excluded and counted in the record).
    - The same "clean, no legacy switch" principle applies to every other hidden-constant mismatch found by the sweep: pick ONE clean rule, and record the legacy difference in the legacy map / result notes.
36. **k selection (ridge / rwridge):** lowest held-out NLL, then smaller k. There is no cosine or time tiebreak (user). The held-out set is the stage-1 selection docs (`n_select`, disjoint from the stage-1 train docs). It is NOT the stage-2 held-out prompts.
37. **Generic HeteroFold calibration queries** (user: "whatever is given to the big model, not the prefill", or just the answer; undecided). It is an explicit field, `AttnCalibConfig.queries: "native" | "supervised"`:
    - `native` (default preset) = EVERY position the receiver processes itself after the mapped prefix, inside the stage-2 window. With `mapped="context+instruction"` that is the assistant-open tail plus the answer tokens. With `mapped="context"` the instruction is included too.
    - `supervised` = only the positions KVLingo would supervise (`cont.supervise` mask).

    Data = the same self-study examples as KVLingo stage 2, so HeteroFold vs KVLingo differ only in the stage-2 objective.

    Task mode keeps the old question+trace positions (the same rule: the receiver-native span).

    FLAGGED for the user to confirm later; switching is one config value.
38. **Plots show ALL available items for each arm and eval** (user).
    - Each bar = that arm's mean over every item it has, with its own doc-clustered CI, and a tiny `n=…` under the bar.
    - There is no forced intersection. Paired statistics (gap recovered, map vs native diffs) are computed on the items common to the arms being compared, and the table states that n.
    - Items still pending are shown in the n label (e.g. `n=184/200`).
39. **Task traces supervise the trace tokens only** (user). `supervise_question = false`, which is what ran: the loss sits on the rows predicting the first `trace_tokens` trace tokens, including the last prompt row that predicts trace[0]. A test pins the off-by-one. The DECISIONS #15 claim that traces supervised the question was wrong.

## User answers to critic #3 (2026-10-19, evening)
40. **`supervise="both"` is allowed on never-thinking receivers**, where it equals the whole turn, i.e. the answer. Only `think` is refused.
41. **Traces work like answer sets** (user). The trace GENERATION budget is its own setting. Saved traces are keyed by it, together with the eval protocol and receiver. `TraceData.trace_tokens` is a TRAINING setting: train on the first `trace_tokens` of the saved traces. The only rule is generation budget ≥ trace_tokens (+64 margin when thinking); otherwise `--plan` refuses. So the t1024 maps' traces (budget 4096) are valid.
42. **Single-value rules that change data or results become config fields** (user). These include the truncation rule, λ scaling, tie-break, warmup rounding, the selection-order namespace/salt, the bench limits (QMSum caps, LongBench2/LongHealth limits, MAX_ARTICLE_CHARS, TASK_TRAIN_CAP) and the scorer settings (workers, timeouts, judge temperature/max_tokens). They are set ONCE in base presets / tables (`configs/evals/benches.toml`, `configs/scorers.toml`) via `extends`, so presets stay short. Only true constants and numerics-only speed knobs stay in code.
43. **Item order never changes results or keys** (user). The order only decides which items get filled first. `EvalSpec.order` is a non-hashed fill-order field and is NOT in `protocol()` / `result_key`. Rows are keyed by item id. The first-100 screens of different variants may score different items; that is fine.
44. **Lead calls (technical, no result change):**
    - `Example.loss_rows` becomes a per-row bool mask (`tuple[bool, ...]` over the continuation), so every supervise / mapped combination is expressible.
    - The harness lock stays 12 hex (legacy keys reproduce); SCHEMAS is fixed.
    - `kvt/migrate` is exempt from the model-family rule (it reads legacy formats).
    - The MLA shifted-position cache marker moves into base.
    - `tests/rope_audit` is updated for the refused dynamic/longrope types (owner: R2-gqa).
    - Docs (#31) are the phase-5 docs agent's job. CLAUDE.md is rewritten there; until then AGENT_BRIEF.md says to ignore CLAUDE.md.
