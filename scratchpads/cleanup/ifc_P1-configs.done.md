# Interface change requests from P1-configs

All configs load as they are; each item below names the local workaround that is in place.

1. **`OpenRouterEndpoint.reasoning` cannot hold the QMSum judge's settings.** The judge sends
   `{"max_tokens": 1024, "exclude": true}` (old `tools/qmsum_score.py:58`), but the field is `Mapping[str, str]`.
   - Workaround: `configs/openrouter.toml` writes `reasoning = { max_tokens = "1024", exclude = "true" }`.
     `gen/openrouter.py` would send these as strings, which is wrong for the provider.
   - Proposed diff (`kvt/config/schema.py`):
     `reasoning: Mapping[str, str | int | bool]`. Then the TOML becomes `{ max_tokens = 1024, exclude = true }`.
     `identity()` is unchanged, since it already does `dict(self.reasoning)`.

2. **There is no way to mark a legacy, read-only endpoint.** The `sail-research` GLM-5.3 endpoint exists only so
   that migrated rows resolve to a named endpoint.
   - Workaround: the name prefix `legacy-` plus a comment.
   - Proposed: `OpenRouterEndpoint.legacy: bool = False` (not part of identity). `kvt run --plan` would then refuse
     any pair backend or new generation step that names a legacy endpoint.

3. **There is no pair-level declaration of migrated `legacy-multi-provider` sets** (the GLM answers and natives;
   SCHEMAS.md §4).
   - Workaround: a comment in `configs/pairs/glm4.7-flash__glm5.3.toml` `[backends]`.
   - Proposed: `BackendsConfig.legacy: Mapping[str, tuple[str, ...]] = {}`, mapping an artifact
     (`"answers"`, `"native:<model>"`) to the endpoint names its migrated rows mix. It would be recorded, not hashed,
     and read by the plot footer and by `kvt migrate` to build the `legacy-multi-provider` backend identity.

4. **A pipeline cannot restrict evals or screen size.** PLAN S6 wants "2 evals, screen_n 10", but a `JobConfig` runs
   the pair's whole suite at `EvalSpec.screen_n`, so `configs/pipelines/smoke.toml` would screen every eval of 4
   pairs.
   - Proposed:
     - `JobConfig.evals: tuple[str, ...]` (empty = the pair's selection; otherwise a subset of it);
     - `PipelineConfig.screen_n: int | None` (overrides `EvalSpec.screen_n`; not hashed, like `n`);
     - optionally `JobConfig.phases: Literal["screen", "full"]`.
   - Until then, `kvt smoke` (`kvt/smoke.py`) has to own the few-item eval checks.

5. **`EvalSpec.n` is ambiguous for `mode = "traces"`.** A traces eval covers two item sets, `task_train` and
   `task_val`.
   - Workaround: `configs/evals/traces.toml` sets `n = screen_n =` the largest stage-2 `n_train` in the 1013 rcs.
   - Proposed: document that a traces step's extent comes from the consuming `TraceData` (`n_train` train items +
     `n_heldout` val items), and that `n` is the train-split cap. Otherwise add `n_val`.

6. **The judge endpoint's `model` field has no `ModelSpec`.** It is set to `"gemini-2.5-flash"`. Nothing checks
   `OpenRouterEndpoint.model` against `configs/models/`, so this loads. If phase 2 adds that check, it should skip
   endpoints used only by scorers, or the field should become `str | None`.
