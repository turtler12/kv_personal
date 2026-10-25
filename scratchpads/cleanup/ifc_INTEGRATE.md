# Interface requests from INTEGRATE (phase 3)

1. [DONE PRE-r1: `item_list(spec, filter_tok_thunk, *, rules)`, PlotBody uses it] **`kvt/analysis/results.py:76` `item_list` calls `eval_items(...)` without the required `rules=`** (TypeError at
   plot time). Proposed: `def item_list(spec, filter_tok, *, rules)` -> `eval_items(spec, bench(spec.bench), "eval",
   filter_tok, rules=rules)`, and `PlotInputs.default` passes `load_globals()`. Workaround: `kvt/pipeline/steps.py`
   `PlotBody.run` builds `items_of` itself (`item_list_of(eval_items(..., rules=ctx.rules))`); drop it once fixed.

2. [DONE PRE-r1: `dag.configs_root(path)` used by `load_context` and PlotBody; no PlanContext field] **`kvt/pipeline/dag.py::load_context(path, root=None)` should infer the configs root from the pipeline path**
   (`path.parent.parent` when `path.parent.name == "pipelines"`), and `PlanContext` should keep it (`root: Path |
   None`). Why: `kvt step <key> --pipeline <tree>/pipelines/x.toml` (the runner's subprocess) reloads with the repo
   configs, so a test tree's pipeline cannot run through the real runner / be killed with SIGKILL; the e2e gate
   therefore simulates the kill in-process. steps.py has `configs_root(ctx)` with the same rule as a local workaround.

3. [DONE PRE-r1: `prompt_set_of(cfg)`; fit.prompt_set deleted] **`kvt/data/prompts.py::load_prompt_set(name, *, root)`**: add `prompt_set_of(cfg: PromptSetConfig) -> PromptSet`
   (the body after `load_prompts`) so callers holding a `PlanContext.prompts[name]` do not re-read TOML by root.
   Workaround: `kvt/fit.py::prompt_set` duplicates those 6 lines.

4. **SFT controls have no target-example builder** (`Stage2Data(kind="targets")` for gold / traces / eval_rows
   targets: prompt = the eval prompt of `prompts_eval` in the source's chat format, cont = the target turn, rows per
   `supervise`). Owner: kvt/data. Until it exists `steps.control_ref` raises NotImplementedError for `sft` controls
   (lora_kl controls run). The method-smoke pair's `sft_smoke` control is therefore not runnable.

5. **Student rollouts** (`cont.source = "student"` / `heldout.source = "student"`): `Stage2Context.rollout` is not
   wired in `kvt/fit.py` (no preset uses it). It needs a LocalGenerator over the loaded receiver with a
   `MappedPrefix` of each example's prefix (`kvt.evals.arms`), sampling `globals.sampling.for_thinking`, seed
   `item_seed(0, str(seed_index))`; ~25 lines in fit.py when a recipe needs it.
