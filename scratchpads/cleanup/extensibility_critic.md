# Synthesis: making each kind of change local in the kvt rewrite (read-only critic merge)

**Overall:** the boundaries are mostly in the right places:
- No code outside `kvt/models/` branches on a model name.
- Method plug-ins see only `Slots`, `CacheSpec` and `Capability`.
- Unions dispatch on `kind`.
- Model-specific values live in TOML.

Three patterns make most future changes non-local:
1. **Closed switches in shared files.** These are `Literal`s plus `_check` branches, `_ROUTES`, `BENCHES`, `JOB_KINDS`, `StepKind`/`Phase`, and data kinds.
2. **Keys that hash too much or too little.** Every new knob re-keys every map, while mask, template and adapter changes do not re-key at all.
3. **Rules that exist only in tests or prose.** These are the plan checks, `resolve_evals` and the shared-tokenizer assumption.

Line numbers below come from the scenario critics and were spot-checked against the current tree. One correction: `ModelSpec.identity()` is at `schema.py:308`, not :298.

Scenario tags: **ARCH** = new architecture, **PAIR** = new pair or overnight run, **METH** = method iteration, **DATA** = data, prompts or supervision, **OPS** = pipeline or ops.

---

## (A) Ranked fixes

### A1. Must fix before phase-3 integration

These go first for one of two reasons. Some change keys, so after phase-4 migration writes `/workspace/kvt` they would re-key or orphan artifacts. Others shape callers that phase-2/3 agents are writing now.

| # | Where | Exact change | Serves |
|---|---|---|---|
| 1 | SCHEMAS.md §2 + `schema.py:601-682` | **Decide the key-stability policy now.** Recommended: "additive variants never re-key". Turn `LossConfig` (:627) into `terms: Mapping[str, LossTermConfig]`, a tagged union where an absent term means off. Turn `AdapterConfig` (:601) into a tagged union `LowRank\|Mlp\|Full`, with no `rank=0`/`hidden=0` filler. Turn `StopConfig` (:670) into a tagged union `EarlyStop\|FixedBest`. The loader already supports `Mapping[str, Union]` (`load.py:217`). Without this, adding a single zero-weight knob edits 11-21 presets and changes every `run_key`. | METH |
| 2 | `schema.py:670-674`, `KLDistillConfig` | Add `HeldoutConfig{every, at_step0, metric="forward_kl", source}` to `KLDistillConfig`. Move `heldout_source` out of `cont` and `eval_every` out of `StopConfig`. Rename the attn_calib cadence `snapshot_every`, because `eval_every` currently means two different things. Decouple resume saves into an unhashed `SpeedConfig.ckpt_every_s`. | METH, OPS |
| 3 | `schema.py:579` `ContinuationConfig` | Apply DECISIONS #15: add `supervise: think\|answer\|both` (no default), `window: turn_prefix\|span`, `supervise_question: bool`, and `supervise_tail: bool` (see Q-D1). `_check`: corpus data requires `both`/`turn_prefix`. Either add `cont` to `AttnCalibConfig`, `LoraKLControl` and `SftControl` (:711 ff.), or document that they always use `both`. | DATA |
| 4 | `data/base.py:55` `Example`; `train/base.py:23-33,76` | Add `Example.loss_mask: tuple[bool,...]` (length = `len(cont)`) and an optional `Example.spans: TurnSpans`. Change the `Batch.loss_mask` docstring to "copied from Example; batching never derives it". Include the mask in `Stage2Data.sha`. Pass `Batch` (or positions/spans) into `compute_loss`. Add a `cont` argument to `trace_examples` (`data/examples.py:36`). | DATA, METH |
| 5 | `keys.py:179` `teacher_key` | Add `positions: h16(loss positions)`, or define `TeacherOut` over the whole cont and slice later. Without this, an `answer` run followed by a `both` run reuses a stale teacher memo and either crashes on shape or computes a silently wrong KL. Update SCHEMAS §2. | DATA |
| 6 | `models/chat.py:49` `ChatFormat`; DECISIONS.md #17 | Add generic id-level methods driven by the existing `think_open`/`think_close` data, plus a `think_open_in_tail` field: `split_turn(turn_ids, *, thinking) -> TurnSpans(think, answer, closed)`, `join_turn(reasoning, content, *, thinking)` for OpenRouter, `strip_think(text, *, thinking)`, and `think_marker_ids(tok)` (asserted single tokens). Fix the #17 signature, which has no `thinking` flag and so cannot tell "GLM, think on" from "Qwen, think off". Add `chat_rev` to `identity()`. | DATA, ARCH |
| 7 | `evals/base.py:198,241`; `chat.py:192-216` | `Bench.extract` should take already-stripped answer text, with the caller running `fmt.strip_think`. `Scorer.score` should get the format or pre-stripped rows. Move the `"\n\n"` joiner and the context/question order out of `chat.py` into `evals/protocol.py`; chat keeps only head/tail. Add a grep gate: `grep -rnE "think>\|\[/?THINK\]" kvt --include=*.py \| grep -v models/chat.py` must be empty. | DATA, ARCH |
| 8 | `schema.py:848,905` `EvalSpec` | Add a `prompt: PromptTemplate` sub-table (`context`, `question`, `options_fmt`, `answer_instruction`, `joiner`, `order`), an optional `extract` regex, and `data: tuple[str,...]` (pins). Include `prompt` and the pin sha in `protocol()` and `result_key`. This means `Bench.version` only has to cover loader-logic changes. | DATA, OPS |
| 9 | `schema.py` (new), `load.py`, `keys.py:108`, `data/prompts.py:10`, SCHEMAS §13 | Apply DECISIONS #16. Add `PromptSetConfig` with `pool{pin,sha}`, `families.{f}.thinking/templates`, `assign`, `order`, `assemble`, `mapped = "context+instruction"\|"context"` and `context_cap`. Add `load_prompts` and a name check. Set `prompt_sha = h16([[id, assembled_text, thinking]...])`, which hashes content only, and drop the prompt-set name from `answers_key`. Set `stage2_inputs = {answers: key\|null, prompts: prompt_sha}` for every selfstudy recipe, including `cont.source="student"`. Fix SCHEMAS §13, which still says JSONL. | DATA |
| 10 | `schema.py:308` `identity()`; `stats/base.py:22`; `keys.py` | Add `"adapter"` and `"adapter_options"` to `identity()`. Add `ModelSpec.adapter_options: Mapping[str, str\|int\|bool] = {}`, validated by `adapter_cls.check_options`. Add `ModelAdapter.SLOT_SCHEME: ClassVar[str]` and hash it into `stats_key` and `run_key` next to `MOMENTS_SCHEME`. | ARCH |
| 11 | `keys.py:113` `stats_key` | Hash `docs_sha + stride + context_len`, not the whole `DocSetConfig`. Today `scan_limit` or `{}` vs `{each=40}` with identical docs forks the moments, which costs 15 min to 3.5 h of recapture. | DATA |
| 12 | `models/base.py` (`ModelAdapter`) | Add caller-facing hooks before the callers land: (a) `capture_slots(ids, *, stride) -> Slots`, defaulting to `to_slots(prefill(ids).cache, stride)`; tell agent C that `stats/capture.py` must call only this. (b) `mappable_prefix(length) -> int`, defaulting to identity, and used by `data/base.py:55`, `chat.prompt_ids` and select_k. (c) `clone_cache(cache, n=1)`. (d) `left_padded_batches: ClassVar[bool] = True`, with B=1 fallback in `train/batching.py`, the engines and `evals/choice.py`; contract test #5 runs only when True. Reword `base.py:37-39,282-291`: `positions` are token positions, and the adapter derives entry positions. Phase-3 grep gate: no `deepcopy`/`crop`/`batch_repeat_interleave` on caches outside `kvt/models/`. | ARCH |
| 13 | `kvt/pipeline/base.py:26`; `keys.py:186`; `steps.py:9`; `cli.py:128` | **Blocker.** Use logical step ids, e.g. `eval/<pair>/map:sup1k/quality_off/screen`, `fit/<pair>/<map>`, `native/<model>/<eval>/<phase>`, `plot/<plot>/<phase>`. Add a lazy `Step.result_key()`. Today eval step keys hash the map digest, which does not exist until the fit finishes. The runner writes a frozen `runs/<p>/plan.json` (`paths.run_plan_rel`). Change `kvt step` to `kvt step --pipeline P <id>`. Add `--replan` to diff added/removed nodes. | OPS |
| 14 | `paths.py:194,211,219`; `pipeline/base.py:80`; `store/sync.py`; `store/writer.py` | Add `paths.resume_rel(owner_key, job_key)` and `Step.resume_rels()`. Restore rule: `runs/<p>/` first, then `inputs ∪ outputs ∪ resume_rels` for steps not done. Push must never truncate: copy only when the durable sha equals the last pushed sha, or when the durable file is a byte prefix of hot. Use per-pod names for `events.<pod>.jsonl` and `logs/<step>/<pod>-<attempt>.log`. Add `paths.pod_id()` (reads `KVT_POD`). Put the heartbeat interval and stale threshold in config or in documented constants. The push thread re-checks WRITER before each batch. | OPS |
| 15 | new `kvt/config/validate.py`; `load.py:381`; `pipeline/dag.py:1-3` | `check_pair` and `check_pipeline` take over every assertion now in `tests/config/test_presets.py:98-113,449-462`. They also add: `substitute`/`drop`/`n` keys within the selection, `JobConfig.evals` ⊆ selection, maps exist, and length limits vs `context_max` (stage-1 `context_len`, selfstudy, eval `context_cap`). For GPUs: layout and model GPUs ≤ `pipe.gpus`, and the sum of shm-cached natives. They also run `check_data` (#17). Tests call `validate`, with one broken fixture per check under `tests/config/bad/`. | PAIR, OPS |
| 16 | `schema.py` `EvalSelection` (from `test_presets.py:39`) | Move `resolve_evals` into the schema: `EvalSelection.resolve(suites)` and `n_for(id, spec) = min(n.get(id, n_all or spec.n), spec.n)`. Document `EvalSpec.n` as items available after filters, then delete the per-pair 84/97 entries. | PAIR |
| 17 | `methods/base.py` (next to `check_capabilities`) | Add `check_data(method, pair)`. It checks: the supervise mode against the receiver's think markers and thinking rule; that the prompt set, traces eval and bench exist; `trace_tokens + 64 <= budget_first`; `cont.length <= answers_cap`; that endpoint effort matches `chat_options`; and that `supervise ∈ {think,both}` is refused when the endpoint has `reasoning.exclude`. In `load.py:271` `check_chat`: `thinking=="toggle"` requires `fmt.supports_thinking`, and `thinking!="never"` requires `think_open`. Also check `EvalSpec.bench`, `prompts`, `traces_eval` and `task` names. | DATA, PAIR |
| 18 | new `registry.tokenizer_fingerprint(spec)`; `corpora.py:19`; design.md:709 | The fingerprint is h16 of vocab + added tokens + normalizer/pre-tokenizer JSON. `check_pair` requires the source and receiver fingerprints to be equal, and the map record stores it. This cannot compare by `tokenizer_id`, because the Qwen pairs use different ids for the same tokenizer. | PAIR |
| 19 | new `kvt/data/kinds.py` (`DATA_KINDS`) | Add a registry with `deps(pair,cfg)`, `inputs_key(...)` and `build(...) -> Stage2Data`. Without it, phase-3 `dag.py`, `fit.py`, `keys.run_key` callers and `examples.py` each grow a 4-way `isinstance` switch. `Stage2Data.kind` (`train/base.py:79`) becomes `str`. | METH, DATA |
| 20 | `kvt/pipeline/steps.py` (`STEP_KINDS`); `cli.py:51-56,143-156` | Add `STEP_KINDS[kind] = StepSpec(builder, cli_args, doc, inputs_doc, outputs_doc, resume_doc)`. Add a generic `kvt step <kind> --pipeline P --pair X [...]` that builds the same Step and runs it under WRITER and push rules. `kvt fit/eval/score/answers` become thin aliases. Today `kvt fit` ignores pipeline speed, WRITER and push. | OPS |
| 21 | `schema.py:1022` `MapEntry`; `schema.py:1092` `JobConfig` docstring | Add `MapEntry.evals: tuple[str,...] \| "selection" \| "own_task"` (task presets default to `own_task`), and the same for controls. Document: evaluated arms = `pair.evals.arms ∩ (job.maps ∪ job.controls)`, plus natives and qonly. Today adding one eval schedules all 18 task maps and every control on it. | OPS |
| 22 | `keys.py:30` plot extent; dag | Plot `out` = h16 of the sorted `(result_key, score, n)` it reads. `done()` compares it to `inputs_sha` in `plots/<name>-<phase>.json`. `eval(full)` depends on `score(screen)`, not on the plot, so plots are leaves and a ladder plot no longer couples pairs. | OPS |
| 23 | `pipeline/base.py:21` `StepKind` | Add `weights`: one node per model, an `io_heavy` token, and a dependency of every step that loads the model. Add `kvt weights --meta <pipeline>` (config.json + tokenizer only) so `--plan` can run `cache_spec_for`. | PAIR, OPS |
| 24 | stage-1 record / `kvt stop --finalize` | Record `stop: {requested: "finalize", at_step}`. `--plan` warns when a finalized map is reused, and the plot footer flags it. | OPS |
| 25 | `AGENT_BRIEF.md:9-10`; design.md §4 | Put DECISIONS.md and SCHEMAS.md/`base.py` above design.md. Strike `leases/` and `runs/<p>/WRITER` from design §4, so agent J does not build them. Change design.md:711-718 and PLAN.md:173 ("extend `routing()`") to point at #A2-2. | OPS, ARCH |

### A2. Can wait (additive or key-neutral; do before the first change of that kind)

| # | Where | Change | Serves |
|---|---|---|---|
| 1 | `schema.py:281`, `models/base.py:41`, `registry.py:24` | Make `adapter: str` and `AdapterKind = str`, validated in `load.py` against `registry.ADAPTERS`. A new family is then one registry line. | ARCH |
| 2 | `models/base.py:331-342`; `methods/base.py:177-178` | Replace `_ROUTES` with `ModelAdapter.ROUTES: ClassVar` plus an empty `kvt/models/routes.py: CROSS`. Delete the duplicate same-kind refusal in methods. `routing()` validates equal `span` and state-to-state routing. | ARCH |
| 3 | `models/base.py:61-86` `Slot`/`CacheSpec` | Add defaulted fields `span=1`, `window=None`, `kind="token"\|"block"\|"state"` and `mapped=True`. Replace `bytes_per_token` with `entries(slot,T)` and `bytes_for(T)`. Needed for DeepSeek-V4-style compressed or windowed caches. | ARCH |
| 4 | `models/rope.py:152-155,183,230`; `schema.py:244`; `base.py:48-58` | Turn RoPE conventions into a `CONVENTIONS` table with orthogonal fields `pairs`/`freq_layout`/`side`/`math`. The adapter passes the rope-param sub-dict, so `rope.py` never reads `hf_config.rope_parameters` directly. | ARCH |
| 5 | new `models/weights.py`; `schema.py:288,306`; `placement.py:266-311` | Add `WEIGHT_FORMATS{name: WeightFormat(bytes_per_param(path), needs_bwd_dtype)}` and make `weights: str`. Placement takes `bytes_per_param` and the adapter's `placement_last`. | ARCH |
| 6 | `mla_dsa.py:70-71,137-150` | Add `VARIANTS: dict[model_type, MlaVariant(index_layers, bf16_in_ckpt)]`. DeepSeek-V3 and V3.2 are then one entry each; V3.2 has no `indexer_types`. | ARCH |
| 7 | `tests/models/test_registry.py:60-84`; `tests/fixtures/tiny_models.py:369-395`; `test_adapter_contract.py:171` | Remove the model-name branches and `== 12`/`== {"gqa","mla_dsa"}` pins. Add per-recipe `TinyRecipe.expected/geometry` and `FAKES[family]`. Add contract lengths that cross span/window/chunk boundaries. | ARCH |
| 8 | `train/losses.py` → `train/loss_terms/<kind>.py`; `methods/base.py:154-169` | Add a loss-term registry with `requires`/`needs`/`__call__`. `required_capabilities` loops over terms; drop the `per_layer` special case. Add `tests/train/test_loss_terms.py`. Depends on A1-1. | METH |
| 9 | `maps/trainable.py` → `maps/adapters/<kind>.py`; `artifact.py:49,57` | Add an adapter registry (`__init__(layer,cfg)`, `forward`, `fold`). Document the fold contract. Single-source the activation `Literal` in `schema.py`. Raise when `train_means` is set and `x_mean is None`. | METH |
| 10 | new `train/stopping.py` | Add a `Stopper` registry (`update`, `should_stop`, `state`, `needs_constant_lr`) used by both `train_loop` and `attn_calib`. Add one `check_stop_optim` called by `KLDistill`, `LoraKL` and `Sft` (LoraKL currently lacks it). | METH |
| 11 | `tests/contract/test_method_registry.py`; `keys.py:36` | Bijection test: schema union ↔ `STAGE1`/`STAGE2` registries ↔ ≥1 preset ↔ `check_capabilities` on FakeAdapter. Accept namespaced job kinds `"<plugin>/<unit>"`. Test method field names against `FORBIDDEN_FIELDS` (`keys.py:27`). | METH |
| 12 | `load.py:96-105` | Document, or fix, that `extends` with a changed `kind` drops nested tables such as `[stage1.docs]`. Add a `kind` to `DocSetConfig` so table overrides merge. | METH, DATA |
| 13 | `PairConfig` | Add `stage1_context_len: Mapping[int,int]` and `map_override` (dotted, applied before each map's own override). Both are key-neutral and replace the 31488/31500 and `intercept="auto"` values repeated in every map. Add `kvt data docs --pair P --map M`, which prints the eligible count, `docs_sha` and overlap with the canonical 232. | PAIR, DATA |
| 14 | `PairConfig.shared_tokenizer` | Key-neutral `effective_spec(pair, model)`, so `ministral-3b.toml` stops borrowing the receiver's tokenizer and chat. At minimum, document the coupling in the `schema.py:265` docstring. | PAIR |
| 15 | `MapEntry.answers_backend` | Per-map answers backend, so local vs OpenRouter answers can be compared on one pair. Optionally add `TraceData.backend`. | DATA |
| 16 | `data/sources.py`; `schema.py:396,560`; `data/base.py:95` | Make `source: str` validated against a `DOC_SOURCES` registry. `hf` materialises a `data/<pin>/` manifest. | DATA |
| 17 | `configs/docsets/`, `configs/data/`, `configs/controls/` | Named shared recipes referenced from presets and pairs. These remove the ~80-line copied task presets and the inline LoRA `targets` blobs. Add a `kvlingo-8b` preset instead of the per-pair `answers_cap=4096` override. Add `ModelSpec.label` instead of `PlotNames`. | DATA, PAIR |
| 18 | `evals/benches/__init__.py:9`; `scoring/base.py:30` | `@register_bench` and `@register_scorer` instead of hand-edited dicts. Add a `kvt pin build\|check`. | DATA, OPS |
| 19 | `JobConfig.phases`; `Phase` | Add `phases = ("screen","full")` with a stop-after-screen option (pending Q-O1). Later, `PipelineConfig.phases: tuple[PhaseSpec]`. | OPS |
| 20 | `paths.ledger_path(pipeline)` | Per-pipeline ledger, or document "one pipeline per pod". | OPS |
| 21 | `PipelineConfig.gpu_mem_gb` (unhashed) | `--plan` prints per-device bytes from `module_bytes` + `balanced_map` and refuses above 0.9×. | PAIR |
| 22 | `kvt smoke --pair P` | Ephemeral smoke pipeline, which removes `[maps.smoke]` from pairs and edits to the shared `smoke.toml`. | PAIR |
| 23 | SCHEMAS.md §7 | List the generic stage-1 record keys that analysis and plots may read. | METH |
| 24 | `tests/e2e/` (add to the PLAN phase-3 gate) | (a) Migrate pods: kill, wipe `$KVT_HOT`, restore, takeover; durable files are never shorter and resume is used. (b) Add-eval: the `--plan` diff equals the new nodes plus the plot. (c) The plan JSON is stable across fit completion. (d) Key sensitivity: template, supervise mode, prompt row or adapter change ⇒ key changes; no-op spelling ⇒ key stays. (e) Legacy `both` mask = the old supervised length (`~/kvt_ref/kvt/reasoning_corpus.py:656`). (f) Docs: every `STEP_KINDS` entry and CLI appears in the README. *(a-c and e should be part of the phase-3 gate itself, not deferred.)* | all |

---

## (B) CHANGE_GUIDE outline (future README / CLAUDE.md)

This outline assumes the A1 fixes are in. Steps that still need A2 fixes are marked `[A2-n]`. Every recipe ends with: `pytest tests/config tests/contract` → `kvt run <P> --plan` → read the REUSE/NEW list → `kvt run <P>`.

### 0. Where things live (one-screen map)
| Concern | Single home |
|---|---|
| Model facts (ids, revisions, rope, geometry, GPUs) | `configs/models/<name>.toml` |
| Architecture code | `kvt/models/<family>.py` + `registry.ADAPTERS` |
| Chat format and think markers | `kvt/models/chat.py` `FORMATS` (data only; `split_turn`/`strip_think` are generic) |
| Method recipe | `configs/methods/<preset>.toml` |
| Stage-1 fitter / stage-2 trainer | `kvt/methods/<kind>.py` + `schema.py` union arm |
| Loss term / adapter / stop rule | `kvt/train/loss_terms/`, `kvt/maps/adapters/`, `kvt/train/stopping.py` |
| Stage-2 data kinds | `kvt/data/kinds.py` `DATA_KINDS` |
| Prompt sets | `configs/prompts/<name>.toml` |
| Eval definitions and templates | `configs/evals/<group>.toml`, `suites.toml`; code in `kvt/evals/benches/`, `kvt/scoring/` |
| Pair (what to fit and evaluate) | `configs/pairs/<src>__<rcv>.toml` |
| Run (jobs, GPUs, plots) | `configs/pipelines/<name>.toml` |
| Plan-time checks | `kvt/config/validate.py`, `methods/base.check_capabilities/check_data` |
| Step kinds | `kvt/pipeline/steps.py` `STEP_KINDS` |
| Never edit for a local change | `models/base.py`, `train/base.py`, `keys.py`, `paths.py` (shared contracts) |

### 1. New architecture
**1a. Variant of an existing family** (e.g. DeepSeek-V3/V3.2 → `mla_dsa`; a new Qwen-like model → `gqa`)
1. `kvt/models/<family>.py`: add one `VARIANTS`/`FAMILIES` entry for the HF `model_type` `[A2-6]`.
2. `kvt/models/chat.py`: add one `FORMATS` entry, and golden cases in `tests/models/test_chat.py`. These cover `split_turn` with thinking on, off and truncated.
3. `configs/models/<name>.toml`: `adapter`, `adapter_options`, `weights`, `seq_prefix`, `rope`, `geometry`, `gpus`, `prefill_chunk`, `context_max`, `thinking`.
4. `tests/fixtures/tiny_models.py`: add one `TinyRecipe` (with its `expected`/`geometry`) `[A2-7]`.
5. `kvt weights <name>` → `kvt smoke --model <name>`.

**1b. New family** (e.g. DeepSeek-V4 compressed/windowed cache)
1. Add `kvt/models/<family>.py`, a `ModelAdapter` subclass with `kind`, `CacheSpec`/`Slot`s (using `span`/`window`/`kind`/`mapped` `[A2-3]`), `ROUTES` `[A2-2]`, `SLOT_SCHEME` and capabilities.
2. Override hooks only where the defaults fail: `capture_slots`, `mappable_prefix`, `clone_cache`, `left_padded_batches`, `placement_last`.
3. If the RoPE convention is new: add one `rope.CONVENTIONS` entry `[A2-4]`. If the weight format is new: add one `WEIGHT_FORMATS` entry `[A2-5]`.
4. Add one line to `registry.ADAPTERS` `[A2-1]`.
5. Then steps 2-5 of 1a, plus a fake in `tests/fakes` registered in `FAKES`, plus the contract suite at boundary lengths.
6. Changes to `stats/`, `train/`, `evals/` or `methods/` are not allowed. If one seems needed, the hook set is missing something: raise it as an interface change.

### 2. New pair
**2a. Both model TOMLs exist**
1. Copy the closest `configs/pairs/<src>__<rcv>.toml` and rename it; the stem must be `source__receiver`. Edit `source`, `[backends].natives`, `[layout]`, `[maps.*]` and `[evals]`.
2. A receiver-specific answer recipe (e.g. 8B cap 4096) comes from a named preset, not from a copied override `[A2-17]`.
3. For a non-Qwen tokenizer: set `stage1_context_len` and `map_override` once `[A2-13]`, then check with `kvt data docs`.
4. Add a pipeline `configs/pipelines/<name>.toml` with `[[jobs]]` and `[[plots]]`.
5. `--plan` runs `check_pair`: tokenizer fingerprints, arms, `n`, thinking, lengths, GPUs.

**2b. New checkpoint**: do §1a first, then 2a. Paid generation: add an endpoint to `configs/openrouter.toml` and set `allow_paid = true`.

### 3. New method part
- **Loss term:** add `kvt/train/loss_terms/<kind>.py` (config, `requires`, `needs`, `__call__`) and a registry import. Turn it on with `[stage2.loss.terms.<name>] kind=...` in a preset or pair override. Add a test in `tests/train/test_loss_terms.py`. Existing keys do not change.
- **Map adapter:** add a `schema.py` `AdapterConfig` union arm and `kvt/maps/adapters/<kind>.py` (`forward`, `fold`). If it cannot fold to W/means/MLP residual, that is a new artifact format and a shared change. Tests: init equals the base exactly; fold matches forward to 1e-6.
- **Stage-1 fitter:** add a `schema.py` union arm, `kvt/methods/<kind>.py` with `@register_stage1`, `configs/methods/<kind>.toml` and `tests/methods/test_<kind>.py`. The bijection test catches a missing piece. A new statistic or capture signal is a shared `stats/` change and needs approval.
- **Swap stage 1 under an existing recipe:** add `configs/methods/<name>.toml` with `extends = ...` and a new `[stage1]`. Restate `[stage1.docs]` (an `extends` rule). Then a pair `[maps.x]` entry and a job.
- **Stop rule:** add a `schema.py` `StopConfig` arm and an entry in `kvt/train/stopping.py`. Test that resume equals uninterrupted.
- **Held-out cadence or metric:** edit `[stage2.heldout]` in the preset. Resume save rate is `SpeedConfig.ckpt_every_s` and does not affect keys.

### 4. New data / prompt set / supervision
- **Stage-1 docs:** pair override `stage1.docs.families`, or a named `configs/docsets/<name>.toml` `[A2-17]`. A new source kind needs one `DOC_SOURCES` entry `[A2-16]`.
- **Prompt set:** add `configs/prompts/<name>.toml` and set `stage2.data.prompts = "<name>"`. Keys follow the content.
- **Supervision (think/answer/both, window, question):** set `stage2.cont.supervise/window/supervise_question`. The mask is built only in `data/examples.py` from `fmt.split_turn`. `check_data` refuses receivers without think markers.
- **Generic → task traces:** set `[maps.x] preset = "kvlingo-task-<bench>"`, and make sure `configs/evals/traces.toml` has `<bench>_traces` with a sufficient budget. `check_data` verifies it.
- **Answer cap / backend:** override `stage2.data.answers_cap`. For a backend, use `[maps.x] answers_backend = "openrouter:<ep>"` `[A2-15]`, an endpoint in `openrouter.toml`, and `allow_paid`.
- **New stage-2 data kind:** add one `DATA_KINDS` entry with `deps`, `inputs_key` and `build`, plus its schema arm.

### 5. New eval
- **Existing eval id on a pair:** add it to `[evals].add` (per pair, the documented default). Add it to `JobConfig.evals` only if that list is non-empty. Scope with `MapEntry.evals` if task maps should not run it.
- **New bench:**
  1. `kvt/evals/benches/<b>.py` with `@register_bench`, where `extract` takes stripped text.
  2. `kvt pin build <pin>`.
  3. A `configs/evals/<group>.toml` entry with `prompt` and `data`.
  4. Optionally `kvt/scoring/<s>.py`.
  5. A `suites.toml` line, if the eval belongs in a suite.
  6. BENCHMARKS.md.
- **Change an eval template:** edit `prompt` in the eval TOML. `result_key` changes automatically.

### 6. Run a pipeline (runbook)
1. **Fresh pod:** `scripts/pod_setup.sh` (`uv sync` ∥ `kvt weights --pipeline P` ∥ `kvt restore --pipeline P`) → `kvt run P --plan` → `kvt run P` (detached; log path documented). Monitor with `kvt status P`.
2. **Pod died:** new pod → `pod_setup.sh` (restore includes `runs/<P>/`, unfinished outputs and `resume_rels`) → `kvt run P --takeover`.
3. **Add an eval mid-study:** §5, then `kvt run P --replan`. The diff must show only the new eval nodes and the plot.
4. **Re-plot:** `kvt step plot --pipeline P --phase full`, which pushes through the same path as the runner.
5. **Stop early:** `kvt stop --pipeline P <id> [--finalize]`. A finalized map is flagged in the record and in plots.
6. **Steps reference table:** generated by `kvt steps --doc` from `STEP_KINDS`. Columns: kind, CLI, inputs, outputs, `done()`, resume unit, GPUs, key.

---

## (C) Open questions for the user (consolidated)

1. **Re-keying policy:** may migrated maps be re-keyed when the schema grows, or must existing keys hold? This decides A1-1, and design.md:487 rejected `_HASH_IF_SET`.
2. **Supervision (DECISIONS #15):**
   - Does `both` include the assistant-open tail?
   - Is held-out KL restricted to the supervised span?
   - Under `answer`, are truncated-think rows dropped or an error?
   - Should controls and HeteroFold honour `supervise`?
   - Should the new instruction be mapped by the source or read natively by the receiver?
3. **Tokenizers:**
   - Must source and receiver always share a tokenizer?
   - For a new tokenizer, is the invariant "same 232 docs" or "same token length"?
   - Should pool eligibility counts be Qwen counts or per-receiver counts?
4. **Evals:**
   - Is `n_all` a clip or an exact request?
   - Are task maps and controls evaluated only on their own bench?
   - Does an eval added to the ladder go per pair or into the suite?
5. **Ops:**
   - Should the runner go from screen to full automatically, or stop for review?
   - Should a stale WRITER be taken over automatically, or always manually?
   - May several pipelines run on one pod?
   - Is a `--finalize`d map acceptable as the recipe's map?
   - Is re-plotting off-pod on HPC needed?
6. **Architecture:**
   - Does DeepSeek-V3/V3.2 join kind `mla_dsa` (so GLM↔DeepSeek counts as same-family)?
   - For V4, what is mapped: compressed slots, or `kv` only?
   - Should DSA evals use dense or sparse selection? Either way it belongs in `adapter_options`.
   - Should relative depth be measured on absolute layer ids restricted to `Slot.layers`?
7. **Method gate:** should `MethodConfig._check` (`schema.py:753`) allow a generic stage 1 with a task stage 2, for one-variable comparisons?

Key files: `/home/xiaoqingsun004/kv_cache/kvt/config/{schema,keys,load}.py`, `/home/xiaoqingsun004/kv_cache/kvt/models/{base,chat,rope,placement,registry,mla_dsa}.py`, `/home/xiaoqingsun004/kv_cache/kvt/{data,train,evals,pipeline}/base.py`, `/home/xiaoqingsun004/kv_cache/kvt/methods/base.py`, `/home/xiaoqingsun004/kv_cache/kvt/store/{sync,writer}.py`, `/home/xiaoqingsun004/kv_cache/kvt/paths.py`, `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/{PLAN,DECISIONS,SCHEMAS,design,AGENT_BRIEF}.md`, `/home/xiaoqingsun004/kv_cache/tests/config/test_presets.py`, `/home/xiaoqingsun004/kv_cache/tests/models/test_registry.py`.