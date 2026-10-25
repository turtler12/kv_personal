**Data-iteration critic: kvt rewrite (read-only review; DECISIONS #15–17)**

Only two of the six data changes are config-only today: a new pool family mix and a new answer cap. The new prompt set, the CoT-vs-answer supervision choice, eval prompt templates and the local-vs-OpenRouter comparison each need edits to shared code, or have no field yet. The worst problems are hidden ones. The teacher memo and resume keys would silently go stale when the loss mask changes. A change to an eval template would not change the result key.

## 1. What a future agent would do, step by step (current design)

**(a) Stage-1 docs: FineWeb only, or a new family mix**
1. Family mix: in the pair file `[maps.X] override = {"stage1.docs.families" = {code=80, web=120}}`. The quotas must sum to `n_train` (`schema.py:412`).
2. FineWeb only through the pool: `families = {web = 200}`. This assumes generic-mix-v1's `web` family *is* FineWeb and has at least 232 docs of 32k tokens or more.
3. FineWeb through `hf`: `override = {"stage1.docs" = {source="hf", name="HuggingFaceFW/fineweb@<rev>:train:text", families={}, scan_limit=..., ...}}`. The whole table has to be rewritten, because the merge-by-kind rule (`load.py:96`) does not apply: DocSetConfig has no `kind`.
4. To change this for every generic recipe at once, edit 4 presets by hand (`kvlingo/heterofold/ridge/rwridge.toml`), or add the override to every map of every pair.
5. Adding a new source *kind* means editing `schema.py:396`, `schema.py:560`, `data/base.py:95`, `data/sources.py` (Literal + class + `doc_source`) and `DocSetConfig._check`.

**(b) New selfstudy prompt set ("Summarize the above")**
1. Per #16: write `configs/prompts/<name>.toml`.
2. Then add a schema class, a loader and a name check. None of these exist: there is no `PromptSetConfig`, `load.py` has no `load_prompts`, and `data/prompts.py:10` still reads a pinned JSONL from `data/<pin>/`. SCHEMAS §13 still puts `instruction` into the JSONL rows, which contradicts #16.
3. Set `stage2.data.prompts = "<name>"` in a preset or override.

**(c) Supervise think / answer / both**
1. Set `stage2.cont.supervise`, `window` and `supervise_question` in the preset. **None of these fields exist yet**: `ContinuationConfig` is at `schema.py:579-598` and #15 has not been applied.
2. Then edits are needed in `data/examples.py` (mask), `train/batching.py` (the mask is currently derived there), `models/chat.py` (`split_turn` does not exist) and `keys.py` (teacher key).

**(d) Generic → task traces**
1. `[maps.X] preset = "kvlingo-task-<bench>"`. If the bench has no task preset, copy one of the roughly 80-line, fully written-out files.
2. Make sure `configs/evals/traces.toml` has `<bench>_traces` with `budget_first >= trace_tokens + 64`.
3. Changing `trace_tokens` means editing the preset (in two places: `cont.length` and `data.trace_tokens`) plus the traces eval budget.

**(e) New answer cap, or answers from OpenRouter**
1. Cap: `override = {"stage2.data.answers_cap" = 2048}`. This needs `cont.length <= cap`. Config only.
2. OpenRouter:
   - add the endpoint to `configs/openrouter.toml` (`model = <receiver>`);
   - set the pair `[backends] answers = "openrouter:<ep>"`;
   - set the pipeline `allow_paid = true`.
   
   This switches **every map of the pair** (see L5).

**(f) New eval benchmark**
1. Add `kvt/evals/benches/<b>.py` (Bench) and an entry in the `BENCHES` dict (`benches/__init__.py:9`, shared file).
2. Add the data pin. It is undeclared: nothing in config lists pins.
3. Add a `configs/evals/<group>.toml` entry and a `suites.toml` line.
4. If needed: `kvt/scoring/<s>.py` plus a `SCORERS` row (`scoring/base.py:30`).
5. In the pair, edit `evals.add`.
6. For the task variant: a traces entry plus 3 full presets (`kvlingo/heterofold/ridge-task-<b>.toml`).
7. The prompt template lives in loader code (`BenchItem.question`) and the `"\n\n"` joiner lives in `chat.py:203`. Neither is in config.

## 2. Where these changes leak outside their module

- **L1. No place in the data for the loss mask.**
  - `Example` (`data/base.py:55`) has only `prefix` and `cont`, and says "the loss covers cont".
  - `Batch.loss_mask` (`train/base.py:23-33`) is defined as "last prefix token .. cont[-2]", so batching.py would have to work out the mask itself.
  - So `supervise`, `window`, `supervise_question` and the GLM tail case all leak into `train/batching.py`, which breaks #15's "built in one place".
- **L2. The teacher memo goes stale when the mask changes.**
  - `TeacherOut` holds logits *at the supervised positions* (`train/base.py:48-57`).
  - `teacher_key` (`keys.py:179`) hashes only `(receiver, example_id, tokens_sha, teacher_topk)`.
  - Held-out teachers are kept on hot disk across refits. So an `answer` run followed by a `both` run on the same answer set loads logits for the wrong positions: either a shape crash or a silently wrong KL.
  - The same applies to `Stage2Data.sha` ("ids + tokens", `train/base.py:76`), which feeds `job_key`. Resume would accept a checkpoint trained with a different mask.
- **L3. `split_turn` cannot handle GLM with the signature in #17.**
  - For GLM, `<think>` is in the *tail* (`think_on="<think>"`, `chat.py:104,108`), so the generated turn starts inside the think block with no open marker. glm4_flash thinking-off puts `</think>` in the tail.
  - `split_turn(turn_ids)` without the thinking flag (or the tail) cannot tell "GLM on" from "Qwen off".
  - Callers would end up checking the family: a model-name branch.
- **L4. OpenRouter turns need re-assembly per family.**
  - OpenRouter returns reasoning and content as separate fields.
  - Rebuilding `<think>…</think>answer` ids (with GLM's open marker in the tail) has no `ChatFormat` method, so `gen/openrouter.py` would hard-code marker strings.
  - `reasoning.exclude=true` would make `think` and `both` impossible, and there is no plan check for that.
- **L5. The answer backend is per pair, not per map.**
  - `BackendsConfig.answers` (`schema.py:1007`) applies to every map of the pair.
  - A "local vs OpenRouter answers" comparison on one pair is impossible: the pair name is fixed to `source__receiver` (`schema.py:1086`), so you cannot make a second pair file.
  - The traces backend is `natives[receiver]`, shared with the native eval arms. Switching the traces backend also switches the native bars.
- **L6. Student-continuation selfstudy may not hash the prompts.**
  - SCHEMAS §2 defines `stage2_inputs` = answers_key only for "selfstudy, stored".
  - With `cont.source="student"`, only the prompt-set *name* is hashed (in `method`). Editing the prompt TOML would reuse the old `run_key`.
- **L7. `prompt_sha` is the "sha of the pinned file"** (`data/base.py:82`). Under #16 the file is a TOML plus a pool. A comment or whitespace edit forks keys, while a pool change that is not in the TOML might not. The prompt-set *name* is also hashed (`keys.py:108`), so renaming forks every answer set.
- **L8. Eval templates are not keyed.** `EvalSpec.protocol()` (`schema.py:905`) has no template fields. The only guard is the hand-bumped code constant `Bench.version`. A template change in config or loader that forgets the bump reuses stale results.
- **L9. Eval prompt assembly is in `models/chat.py`.** `prompt_ids` hard-codes `context.strip() + "\n\n"` and `question.strip()` (`chat.py:203-205`). A template that orders things differently, uses another joiner, or puts the instruction before the context means editing the model module.
- **L10. Answer extraction can't see the chat format.** `Bench.extract(text)` (`evals/base.py:198`, "after the think block") and `Scorer.score` (`:241`) have no chat format. Every loader or scorer will search for `</think>`, against #17.
- **L11. Supervision does not reach HeteroFold or the controls.** `AttnCalibConfig` (`schema.py:711`), `LoraKLControl` and `SftControl` have no `ContinuationConfig`. A think-only comparison against HeteroFold or the FT controls is impossible, and `trace_examples` (`data/examples.py:36`) does not take `cont`.
- **L12. The data-kind dispatch is hard-coded.** `DataConfig` union, `Stage2Data.kind` Literal (`train/base.py:79`), the planned isinstance dispatch in `fit.py`, and the `stage2_inputs` rule each name the kinds. A new data kind touches 5 files. Methods have a registry; data builders do not.
- **L13. Moments are keyed on the whole DocSetConfig.** `stats_key` (`keys.py:113`) hashes it *and* `docs_sha`. A `scan_limit` change, or `families={}` vs explicit `{each = 40}`, that yields identical docs forks the moments: a 15 min to 3.5 h recapture.
- **L14. Data is baked into code or prose.**
  - Data pins are undeclared.
  - The pool's `n_tokens` are Qwen3 counts (SCHEMAS §13), so it is unclear whether eligibility for GLM or Mistral uses Qwen counts.
  - GLM effort is set twice, in `chat_options.effort` and in the endpoint `reasoning.effort` (`openrouter.toml:7`), with no consistency check.
- **L15. Missing load-time checks.**
  - `load.py` checks `chat` and `scorer` names, but not `EvalSpec.bench`, `SelfStudyData.prompts`, `TraceData.traces_eval` (exists, mode = traces, same bench), `SftControl.prompts_eval` / `target_eval`, or a DocSetConfig `task` name being a bench with `task_splits`.
  - Nothing refuses `supervise="think"` on a receiver without think markers (ERNIE, mistral3 here) or on rows with `thinking=false`. The KL would be empty or NaN.
- **L16. Tests that would not catch mistakes.**
  - No test that `split_turn` agrees between the `<think>`-in-tail and `<think>`-in-turn formats.
  - No grep gate for marker strings outside `chat.py`.
  - No test that every key changes when a prompt template, eval template or supervise mode changes.
  - No test that the legacy `both` / `turn_prefix` mask equals the old supervised-length rule ("last conts[i] tokens", `~/kvt_ref/kvt/reasoning_corpus.py:656`).

## 3. Fixes that would make each change local

1. **`ContinuationConfig`** (`schema.py:579`): add
   - `supervise: Literal["think","answer","both"]` (no default)
   - `window: Literal["turn_prefix","span"]`
   - `supervise_question: bool`
   - `supervise_tail: bool` (see Q1)
   
   `_check`: corpus data requires `both` / `turn_prefix`. Put a `ContinuationConfig` into `AttnCalibConfig` and both controls, or record explicitly that they always use `both`.
2. **`Example`** (`data/base.py:55`): add `loss_mask: tuple[bool, ...]` (len == len(cont)). Change the `Batch.loss_mask` docstring (`train/base.py:23`) to "copied from `Example.loss_mask`; batching never derives it". Include the mask in `Stage2Data.sha`. Add `cont: ContinuationConfig` to `trace_examples` (`data/examples.py:36`).
3. **`teacher_key`** (`keys.py:179`): add `positions: h16(loss positions)`, or define TeacherOut over the whole cont and slice it later. Update SCHEMAS §2.
4. **`ChatFormat`** (`chat.py:49`): add generic id-level methods driven by the existing `think_open` / `think_close` data, so a new family is still one `FORMATS` entry:
   - `split_turn(turn_ids, thinking) -> TurnSpans(think, answer, closed)`. If the open marker is in `assistant_open(thinking)`, the think span starts at 0.
   - `join_turn(reasoning, content, thinking) -> text`, for OpenRouter.
   - `strip_think(text, thinking)`, `think_marker_ids(tok)` (asserted to be single tokens).
   
   Override per family only if a format breaks the rule. Add `chat_rev: int` to `identity()`, so a change to the split or format code changes keys.
5. **Prompt sets**:
   - Add `PromptSetConfig` to `schema.py`: pool `{pin, sha}`, `families.{f}.thinking`, `families.{f}.templates`, `assign = "sha256_mod"`, `order`, `assemble = "{context}\n\n{instruction}"`, `mapped = "context+instruction" | "context"`, `context_cap` + tokenizer.
   - Add `load_prompts` plus a name check to `load.py`.
   - Define `prompt_sha = h16([[id, assembled_text, thinking], ...])`, hashing content only and dropping the name from `answers_key` (`keys.py:108`).
   - Set `stage2_inputs = {"answers": answers_key | null, "prompts": prompt_sha}` for every selfstudy recipe, student included (fixes L6).
   - Fix the conflict in SCHEMAS §13.
6. **`EvalSpec`** (`schema.py:848`): add a `prompt: PromptTemplate` sub-table (`context`, `question`, `options_fmt`, `answer_instruction`, `joiner`, `order`) and an optional `extract` regex, and add `prompt` to `protocol()` (`:905`). Move the joiner and order logic out of `chat.py:192-216` into `evals/protocol.py`; chat keeps only head/tail. Add `data_pin` to EvalSpec and fold the pin sha into `result_key`, so `bench_version` covers loader-logic changes only.
7. **Benches**: use a `@register_bench` decorator plus import list (as in `methods/base.py:129`) instead of the hand-edited `BENCHES` dict. Add `check_bench` in `load.py`. Change `Bench.extract(text)` to take already-stripped answer text, with the caller running `fmt.strip_think`. Give `Scorer.score` the chat format, or pre-stripped rows.
8. **Answer backend per map**: add `MapEntry.answers_backend: str | None` (`schema.py:1022`), with None meaning `BackendsConfig.answers`, validated by `_check_backends`. Optionally add `TraceData.backend`. Plan check: if `supervise` is `think` or `both` and the rows think, the endpoint must not have `reasoning.exclude`.
9. **DocSource**: make `source: str` validated against a `DOC_SOURCES` registry (`data/sources.py`) instead of the four Literals. Give DocSetConfig a `kind` so table overrides merge. Have `hf` materialise to a `data/<pin>/` manifest on first use. Change `stats_key` to hash `docs_sha` + `stride` + `context_len`, not the whole config.
10. **Shared recipes**: add `configs/docsets/*.toml` and `configs/data/*.toml`, referenced by name from presets (`stage1.docs = "generic-mix-v1"`). Alternatively, allow `extends = "_kvlingo-task"` for task presets. The resolved method is still fully explicit and round-trip-tested.
11. **One `check_data(method, pair)` in `methods/base.py`**, next to `check_capabilities`. It would check:
    - the supervise marker capability against the receiver's chat format and thinking rule;
    - that the prompt / traces eval / bench exist;
    - `trace_tokens + 64 <= budget_first`;
    - `cont.length <= answers_cap`;
    - effort consistency between the endpoint and `chat_options`.
12. **Tests and gates**:
    - `grep -rnE "think>|\[/?THINK\]" kvt --include=*.py | grep -v models/chat.py` must be empty;
    - per-family `split_turn` on tail-open vs turn-open formats;
    - a key-sensitivity test (changing one template, supervise mode or pool row changes the expected key);
    - the legacy mask equals the old supervised length;
    - `families={each=40}` gives the same docs_sha as `{}`.

## 4. Questions for you

- **Q1.** Does `both` (legacy) include the assistant-open tail predictions? Legacy supervised tail + turn. #15 says "inside the receiver's turn". Should `answer` and `think` exclude the tail?
- **Q2.** With `supervise=think`, is the held-out selection KL also computed only on think tokens, or always on the whole turn?
- **Q3.** Rows whose think block was cut off (no answer, `closed=False`) under `supervise=answer`: drop them (and count them in the record), or fail?
- **Q4.** For the new instruction, should the source map it (legacy selfstudy maps context + instruction), or should the receiver read it natively like an eval question?
- **Q5.** "Only FineWeb": is generic-mix-v1's `web` family FineWeb, and does it have at least 232 docs of 32k tokens or more? If not, use `hf` and pin it.
- **Q6.** `MethodConfig._check` (`schema.py:753`) forbids generic stage-1 + task stage-2. That blocks a one-variable "data of stage 2 only" comparison. Should it be relaxed?
- **Q7.** Should controls (SFT CE / LoRA-KL) and HeteroFold respect `supervise` for a fair comparison?
- **Q8.** OpenRouter cap: the provider's reasoning token count and the re-tokenised length can both exceed `cap - tail`. Should the turn be truncated to the cap and marked `finish="length"`?
- **Q9.** Should the pool's eligibility counts for non-Qwen pairs use Qwen3 `n_tokens` or each receiver's tokenizer?