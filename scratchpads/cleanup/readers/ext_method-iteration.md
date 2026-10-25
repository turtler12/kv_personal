**Method-iteration review: kvt plug-in design (stage 1 / stage 2 / loss / adapter / stop / held-out)**

**Verdict.** The skeleton is sound. Unions dispatch on `kind` through the generic loader (load.py:191-222). Stage-1 and stage-2 plug-ins have registries (methods/base.py:106-151). No method-kind string branches exist outside `methods/` and `schema.py` (I grepped). Capability checks run on CPU.

Three design choices make most method changes non-local:
1. **Run-defining fields have no defaults, and `run_key` hashes every field.** Adding one knob forces edits to every preset that holds that sub-table. It also changes the `run_key` of every existing map, including all migrated maps.
2. **`LossConfig`, `AdapterConfig` and `StopConfig` are flat records with a `Literal` switch**, not tagged unions or registries. Each new variant becomes a field in every TOML, a branch in `_check`, and a branch in one or more code files.
3. **Stop and held-out logic is spread over `loop.py`, `attn_calib.py` and three `_check` methods**, and `eval_every` means different things to different consumers.

All of this is cheap to fix now, before phase-4 migration writes run_keys to `/workspace/kvt`. Afterwards every schema fix re-keys or orphans migrated maps.

---

## (a) New stage-2 loss term (e.g. `entropy`, `think_kl`)

**Change list today:**
1. `kvt/config/schema.py:627-649` `LossConfig`: add field `foo: float`, extend `_check`, and extend `per_layer` (647) if it needs hooks.
2. `kvt/train/losses.py` `compute_loss`: add the term.
3. If the term needs new forward outputs: edit `kvt/train/base.py:37` `StudentOut` / `TeacherOut` (phase-1 frozen file), `kvt/models/base.py:146` `PerLayerTrace` and `per_layer_capture` (323), plus every adapter implementation.
4. If it needs a capability: edit `kvt/methods/base.py:166`. There is a hard-coded `loss.per_layer -> ATTENTION_PROBS` special case.
5. Add `foo = 0.0` to all 11 presets with `[stage2.loss]`. There is no default, so any preset that omits it fails to load.
6. Update the pinned key `tests/config/test_config_keys.py:49`. Every existing run_key changes.

**Leaks:**
- **Key churn (the main one).** `keys.py:120-128` hashes `MethodConfig` with every field. A zero-weight new term changes the key of every map, so migrated `maps/<pair>/<run_key>/` stop matching their pair entries and the DAG refits them. design.md:487 drops `_HASH_IF_SET` and offers nothing in its place.
- **Capability gating is not owned by the term.** It lives in `methods/base.py:154-169` via `LossConfig.per_layer`.
- **`StudentOut` has no per-position metadata.** It carries only logits at supervised positions plus an `example` index. A term that weights think vs answer tokens, or uses position-in-cont, cannot be written inside `losses.py`. DECISIONS #15 (`supervise` / `window` / `supervise_question`) is not in `ContinuationConfig` (schema.py:579-598) yet, and `Example` (data/base.py) has no mask or span field. Today `Batch.loss_mask` is fixed to "last prefix .. cont[-2]".
- **Held-out metric.** `LossConfig`'s docstring hard-codes "selection always forward KL", so a new term never affects selection. That is fine, but it is not configurable (see (f)).

**Fix (make it one file plus one config line):**
- Replace the flat `LossConfig` with `terms: Mapping[str, LossTermConfig]`, where `LossTermConfig = KLTerm | AttnOutTerm | AttnMapTerm | HiddenTerm`, each tagged by `kind` and holding only its own fields (`weight`, `divergence`, `teacher_topk`, `layer_every`). The loader already supports `Mapping[str, Union[dataclasses]]` (load.py:217-218).
  - TOML: `[stage2.loss.terms.kl] kind="kl" weight=1.0 divergence="forward" teacher_topk="none"`.
  - An absent term is off. Existing configs and keys never change when a term type is added, with no `_HASH_IF_SET` needed.
  - Pair override: `"stage2.loss.terms.entropy" = {kind="entropy", weight=0.1}`.
- Add `kvt/train/loss_terms/<kind>.py`, each class with `kind`, `Config`, `requires: Capability`, `needs: frozenset[{"attn_out","attn_probs","hidden","logits"}]` and `__call__(cfg, student, teacher, batch) -> Tensor`, plus `@register_loss_term`. `compute_loss` becomes a sum over the registry.
- `required_capabilities` (methods/base.py:154) should loop over `term.requires` and drop the `per_layer` special case. Whoever calls `per_layer_capture` should use the union of `needs`.
- Pass `Batch` (or a `positions` tensor with span ids) to `compute_loss`. Add `Example.spans: TurnSpans | None` so masks from DECISIONS #15/#17 reach the loss without touching `StudentOut` again.
- Tests: `tests/train/test_loss_terms.py`, parametrized over the registry:
  - weight 0 gives exactly the base loss;
  - gradients are finite;
  - declared `needs` are a superset of what is accessed (a FakeAdapter raises on undeclared captures);
  - `requires` refuses an MLA pair at plan time.

## (b) New adapter kind (e.g. `per_head_lowrank`, `gated_mlp`)

**Change list today:**
1. `schema.py:601-624`: extend the `kind` Literal, add the new fields, and add an `_check` branch. Every kind must then also set the new field to 0 or `none`.
2. All 11 kl_distill presets get the new field, and every key changes.
3. `kvt/maps/trainable.py:18`: add a branch in `__init__`, `forward` and `fold`.
4. If it cannot fold into W or `MlpResidual`: edit `kvt/maps/artifact.py` (`SlotLayerMap.mlp` at 112, `structure()`, `tensors()`, `load()`, the digest and `apply`). That moves the format past `kvt-slotmap-v1` and touches the eval engine.
5. For a new activation: two parallel Literals, `schema.py:609` and `artifact.py:49`, plus the `_activate` switch at 57.

**Leaks:** a switch over `kind` in `schema._check`, `trainable.py` and possibly `artifact.py`. Duplicated activation Literals. The fold contract is unstated: which representations are allowed, and that `forward` must reuse `SlotLayerMap.apply` for centering, including G=heads for rwridge bases. `train_means=true` on an uncentered base (`x_mean` None, e.g. reldepth `center=false`) is undefined and nothing checks it.

**Fix:**
- Make `AdapterConfig` a tagged union: `LowRankAdapter{rank, init_std, alpha, train_means}`, `MlpAdapter{hidden, activation, init_std, train_means}`, `FullAdapter{train_means}`. This removes the `rank=0` / `hidden=0` / `activation="none"` filler and the `_check` switch.
- Add `kvt/maps/adapters/<kind>.py` with a registry whose classes implement `__init__(layer: SlotLayerMap, cfg)`, `forward(x_c) -> delta_y` and `fold(layer) -> SlotLayerMap`. `TrainableMap` becomes a generic loop over trainable slots.
- Document the contract in the `trainable.py` docstring: fold must produce W / x_mean / y_mean / `MlpResidual`; anything else is a new artifact format.
- Single-source the activation Literal: define it in schema.py and import it in artifact.py. artifact.py may import schema, since schema is stdlib-only.
- In the `TrainableMap` constructor, raise if `train_means` and `base.x_mean is None`.
- Tests: `tests/maps/test_adapters.py` over the registry:
  - init gives `apply` equal to the base, bitwise;
  - `fold().apply` equals `TrainableMap.forward` to 1e-6, for G=1 and G=heads bases;
  - the digest changes after one optimizer step.

## (c) New stage-1 fitter

**Change list today:**
1. `schema.py`: new `FooConfig` with `kind` and `docs: DocSetConfig`; add it to `Stage1Config` (501).
2. `kvt/methods/foo.py`: class with `kind`, `Config`, `requires`, `stats`, `target_cov`, `@register_stage1` and `fit()`.
3. `methods/base.py:110` `_PLUGIN_MODULES`: append it.
4. `configs/methods/foo.toml`.
5. If it has its own resume unit (CV over lam, iterative solve): `keys.py:36` `JOB_KINDS`.
6. If it needs statistics beyond moments / `target_cov` or captures: `stats/base.py` (`CaptureSet` is "rwridge only", with `attention_mass` built in), the `Stage1.stats` Literal (methods/base.py:91), `Stage1Context`, the `stats_key` payload and the stats pipeline step.
7. METHODS.md (phase 5).

**Leaks:** the plug-in is registered in three places (schema union, plugin `Config`, `_PLUGIN_MODULES`) and nothing checks they agree. `JOB_KINDS` is a closed set in shared `keys.py`. `stats` is a closed Literal.

**Fix:**
- Keep the union in schema.py, which is needed so configs load without torch. Add `tests/contract/test_method_registry.py`:
  - the `{kind}` sets of `get_args(Stage1Config)` and `STAGE1` are equal, and `plugin.Config is` the matching arm (same for stage 2);
  - every kind has at least one preset;
  - every preset loads and passes `check_capabilities` on FakeAdapter.
- Replace `_PLUGIN_MODULES` with `pkgutil.iter_modules(kvt.methods.__path__)` minus a helper deny-list (`base`, `ridge`, `select_k`, `nrmse`), or keep the list and let the bijection test catch a missing entry.
- `keys.py:36`: let `job_key` accept a namespaced kind `"<plugin>/<unit>"` (regex-checked) instead of a closed set.
- `Stage1Context.captures` / `CaptureSet`: document that a new capture signal is an approved shared change that belongs to `stats/`, not to the plug-in.
- Tests: `tests/methods/test_<kind>.py` (per-plugin golden), plus the contract test above running `fit` on tiny FakeAdapter moments. It should check that all trainable target slots are covered, the record JSON round-trips, and output is deterministic.

## (d) Swapping stage 1 under KVLingo (recolor + kl_distill)

**Change list:** add `configs/methods/kvlingo-recolor.toml` with `extends = "kvlingo"`, `[stage1] kind="recolor" radius jitter solve_dtype`, and a full `[stage1.docs]`. Then add a pair `[maps.x] preset=...`, add the map to `EvalSelection.arms` (if no glob covers it), add the job, and run `kvt run --plan`. No Python changes. `run_key` and `stats_key` (`target_cov`) both pick up the change.

**Leaks / traps:**
- **`extends` drops nested tables when `kind` changes.** `merge_tables` (load.py:96-105) replaces the whole `[stage1]` table, including `[stage1.docs]`, so the child must restate docs. That is undocumented in the preset guidance and surprising. Either document it in the load.py docstring and on the PLAN "what a new agent edits" list, or merge keys common to both kinds (`docs`) before validation.
- **Base-map shape varies with stage 1.** Recolor is centered (G=1), reldepth uncentered, rwridge G=heads. `kl_distill` must handle all three, but no test pins that. Add an integration case in `tests/train/`: each stage-1 kind × `kl_distill` on FakeAdapter for one step, plus a fold check.
- **Downstream may assume method-specific record fields.** The stage-1 `Record` differs by plug-in (e.g. no `k` for recolor). Analysis and plot code must read only generic record keys. Add a schema note in SCHEMAS.md §7 listing the generic keys.

## (e) New stopping rule

**Change list today:**
1. `schema.py:670-682`: Literal plus new fields. These land in 21 presets and in 10+ inline `stop = {...}` control tables in `configs/pairs/qwen3-1.7b__qwen3-8b.toml`, and every key changes.
2. Rule-specific cross-checks in three other classes:
   - `KLDistillConfig._check` (698): early_stop ⇒ constant schedule;
   - `AttnCalibConfig._check` (737): traces ⇒ early_stop;
   - `LoraKLControl` lacks the check entirely, so lora_kl with early_stop + cosine passes.
3. `train/loop.py:20,46`: `PatienceTracker` / `train_loop` branch.
4. `methods/attn_calib.py`: its own loop must re-implement the rule (critic #2 shares only `PatienceTracker`).
5. The checkpoint state of the tracker.

**Leaks:** a switch over `stop.rule` in two loops and three schema classes. Controls copy `stop` and `optim` from task presets field by field. `test_presets.py:432` catches the drift, but the fix still means hand-editing about 10 inline tables.

**Fix:**
- `StopConfig` becomes a tagged union `EarlyStop{patience, min_delta}` | `FixedBest{}`, with cadence moved out (see (f)).
- Add `kvt/train/stopping.py` with a registry and `make_stopper(cfg) -> Stopper`, where `Stopper` has `update(step, kl) -> new_best`, `should_stop`, `state()` / `load_state()` and a class attribute `needs_constant_lr: bool`.
- `train_loop` and `attn_calib` both take a `Stopper`, and `PatienceTracker` becomes `EarlyStop`'s internals.
- Replace the three `_check` rule tests with one `check_stop_optim(stop, optim)` in schema.py, called by `KLDistillConfig`, `LoraKLControl` and `SftControl`.
- `LoraKLControl`: add `same_as: str | None` (a method preset name) that supplies data / optim / stop / seed, resolved in load.py and checked for equality. Alternatively, explicitly accept the copy-plus-test approach and say so in docs.
- Tests: `tests/train/test_stopping.py` over the registry, with a resume-equals-uninterrupted check per rule.

## (f) Changing held-out / eval cadence

**Today:**
- Stage-2 held-out is spread over:
  - cadence: `StopConfig.eval_every` (hashed);
  - step-0 check: hard-coded;
  - size: `DataConfig.n_heldout`;
  - source: `ContinuationConfig.heldout_source`;
  - metric: hard-coded forward KL;
  - checkpoint cadence: tied to held-out checks (SCHEMAS §10).
- **`eval_every` has two meanings:** optimizer steps in kl_distill and lora_kl, but per-layer steps between snapshots in attn_calib (schema.py:672-674). The same edit means different things per recipe.
- Changing `eval_every` also changes the resume save rate, which is costly on GLM. The two are coupled through SCHEMAS §10.
- Downstream eval cadence: `EvalSpec.screen_n` plus `PipelineConfig.screen_n`, which correctly stays out of keys. The phases themselves are fixed: `Phase = Literal["screen","full"]` (pipeline/base.py:23), `STEP_EXTENTS` (keys.py:30), the `dag.py` order, and plot names `<plot>-<phase>`. Adding a phase, or per-eval screen gating, touches four modules.

**Fix:**
- Add `HeldoutConfig{every, at_step0, metric: Literal["forward_kl"], source: "same"|"student"}` on `KLDistillConfig`. Move `heldout_source` out of `cont` and `eval_every` out of `StopConfig`.
- `AttnCalibConfig` gets its own `snapshot_every` name.
- Decouple resume saves into `SpeedConfig.ckpt_every_s`, which is not hashed and does not change numerics, since resume equals uninterrupted.
- Pipelines: `phases: tuple[PhaseSpec{name, n|None}, ...]` in `PipelineConfig`, so `Phase` becomes a str checked against config. Lower priority; only needed if the user wants more than screen/full.

---

## Cross-cutting

1. **Key stability policy (decide before migration).** Either:
   - adopt "additive variants never re-key": tagged unions and term maps where absent means off, so new kinds and terms add no fields to existing configs; or
   - accept full re-keying on any schema change, with a `kvt migrate rekey` tool.

   Write the choice in SCHEMAS.md §2. The current state does neither.
2. **Hidden key constraint.** `FORBIDDEN_FIELDS` (keys.py:27) walks the method payload. A future method field named `env`, `speed`, `layout`, `shard` or `placement` fails at key time, not at load time. Check method dataclass field names against it in `test_config_keys.py`, or document it in the schema.py docstring.
3. **Where things go: add a table to PLAN's "what a new agent edits" (PLAN.md around line 186):** loss term → `train/loss_terms/` + test; adapter → `maps/adapters/` + test; stage 1/2 → `schema` union + `methods/<kind>.py` + preset + `tests/methods/`; stop rule → `train/stopping.py`; capability → `models/base.Capability` + adapters + contract suite. The test layout today is per phase-2 agent (`tests/<area>/`). Plug-in contract tests have no home; use `tests/contract/`.
4. **Unwritten integration code will become the next switch.** `fit.py`, `dag.py` and `steps.py` are still stubs. The `DataConfig.kind` decisions (which upstream steps a kind needs, `stage2_inputs`, the example builder) will end up as a four-way switch across `dag.py`, `fit.py`, `keys.run_key`'s caller and `data/examples.py`. Define now a `DATA_KINDS` registry in `kvt/data/` with `deps(pair, cfg)`, `inputs_key(...)` and `build(...) -> Stage2Data`, so phase-3 agents don't spread it.

## Ambiguous, for the user

- Is re-keying every map on a schema addition acceptable, or must existing maps keep their keys? This decides 1a vs 1b above, and design.md:487 explicitly rejected `_HASH_IF_SET`.
- Should a held-out metric other than forward KL ever be selectable, or is forward KL a fixed rule?
- Should lora_kl controls follow task-map recipe changes automatically (`same_as`), or stay as deliberate frozen copies?
- DECISIONS #15 supervision fields are not in `ContinuationConfig` yet. Where they land (`cont` vs a new `SuperviseConfig`) affects the `Example` / `StudentOut` shape that (a) depends on.
- Should downstream evals at intermediate stage-2 checkpoints ever be supported? Today only the selected checkpoint is folded and evaluated.

Files cited are under /home/xiaoqingsun004/kv_cache: `kvt/config/schema.py`, `kvt/config/keys.py`, `kvt/config/load.py`, `kvt/methods/base.py`, `kvt/train/{base,loop,losses}.py`, `kvt/maps/{artifact,trainable}.py`, `kvt/models/base.py`, `kvt/stats/base.py`, `kvt/pipeline/base.py`, `configs/methods/*.toml`, `configs/pairs/qwen3-1.7b__qwen3-8b.toml`, `tests/config/{test_config_keys,test_presets}.py`, `scratchpads/cleanup/{PLAN,DECISIONS,SCHEMAS,design}.md`.